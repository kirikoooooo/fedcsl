"""Distance-module memory profiling and server-side client pruning for CSL.

A *distance module* is one ``(distance type, shapelet length)`` block inside a
``ShapeletsDistBlocks`` container (e.g. ``euclidean:L50``) and owns a stable
integer **slot index** in model forward order (euclidean scales, cosine
scales, cross scales).  The server prunes modules by slot index and dispatches
the active slot mask to each client; FedAvg aggregates each parameter back to
the same slot 1-to-1.

The module can be disabled without changing the model's feature layout: its
output slice is filled with zeros, so pruned clients keep a valid state_dict
for FedAvg while skipping the block's heavy computation and activation memory.

Peak-memory prediction follows MAST's planner (``train_MAST.py``
``plan_checkpoint_schedule`` / ``get_M_*`` formulas) adapted to CSL's two-view
q/k step with arbitrary combinations of active distance modules:

* each module keeps retained activation ``M`` (analytical MAST formula),
  measured forward peak ``S`` and backward peak ``B``;
* a lifetime simulation walks the two forward passes, then the two backward
  passes, accumulating retained activations and taking the max peak.

Public pieces:
* discovery / mask helpers: ``list_distance_modules``, ``apply_active_modules``,
  ``module_param_owner_map``;
* CUDA peak-memory profiling: ``profile_distance_module_memory``;
* peak estimation: ``ModuleMemoryProfile.estimated_peak_bytes``;
* extensible pruning via module-value algorithms: register a value function
  with ``register_module_value_algorithm`` and select modules with
  ``select_active_modules``.
"""

import contextlib
import gc
import random
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Set, Tuple

import numpy as np
import torch
from torch import optim

from blocks import ShapeletsDistBlocks

ModuleKey = Tuple[str, int]
ModuleIndex = int
MB = float(1024 ** 2)

_DIST_ALIASES = {"cross-correlation": "cross"}


def normalize_dist_type(dist_measure: str) -> str:
    return _DIST_ALIASES.get(dist_measure, dist_measure)


# ---------------------------------------------------------------------------
# Module discovery / activation mask
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DistanceModule:
    index: int
    dist_type: str
    length: int
    num_shapelets: int
    block_index: int

    @property
    def key(self) -> ModuleKey:
        return (self.dist_type, self.length)

    def __str__(self) -> str:
        return f"{self.dist_type}:L{self.length}"


@dataclass(frozen=True)
class ModuleMemoryStat:
    module: DistanceModule
    forward_peak_bytes: int
    backward_peak_bytes: int
    retained_bytes: int
    param_bytes: int


@dataclass(frozen=True)
class ModuleMemoryProfile:
    """Per-module memory statistics and MAST-based peak estimator.

    ``stats`` are stored in model forward order (euclidean scales, cosine
    scales, cross scales), which the lifetime simulation relies on.
    """

    stats: Tuple[ModuleMemoryStat, ...]
    full_step_peak_bytes: int
    pre_forward_bytes: int

    @property
    def modules(self) -> Tuple[DistanceModule, ...]:
        return tuple(stat.module for stat in self.stats)

    @property
    def stats_by_index(self) -> Dict[ModuleIndex, ModuleMemoryStat]:
        return {stat.module.index: stat for stat in self.stats}

    def estimated_peak_bytes(self, active_indices: Iterable[ModuleIndex]) -> int:
        """Predict training-step peak memory (bytes) for any active slot set.

        Mirrors MAST's compute_K lifetime simulation: peak = pre-forward
        baseline + retained activations of already-executed modules + current
        module forward/backward transient.  CSL runs two views (q and k) before
        ``loss.backward()``, so forward and backward stages are each simulated
        twice (backward in reverse module order).
        """
        active_set = {int(index) for index in active_indices}
        stats_by_index = self.stats_by_index
        unknown = active_set - set(stats_by_index)
        if unknown:
            raise ValueError(f"Unknown distance-module slots: {sorted(unknown)}")

        active = [stat for stat in self.stats if stat.module.index in active_set]
        pre = int(self.pre_forward_bytes)
        peak = pre
        retained = 0

        # q forward + k forward
        for _ in range(2):
            for stat in active:
                peak = max(peak, pre + retained + stat.forward_peak_bytes)
                retained += stat.retained_bytes
        peak = max(peak, pre + retained)

        # k backward + q backward (reverse module order), releasing retained M
        for _ in range(2):
            for stat in reversed(active):
                peak = max(peak, pre + retained + stat.backward_peak_bytes)
                retained -= stat.retained_bytes
        return int(peak)

    def module_solo_cost_bytes(self, index: ModuleIndex) -> int:
        """Estimated extra peak when only module ``index`` runs (0-1 knapsack weight)."""
        index = int(index)
        if index not in self.stats_by_index:
            raise ValueError(f"Unknown distance-module slot: {index}")
        return max(1, int(self.estimated_peak_bytes({index}) - self.pre_forward_bytes))


def _distance_containers(model: torch.nn.Module):
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, ShapeletsDistBlocks)
    ]


def list_distance_modules(model: torch.nn.Module) -> List[DistanceModule]:
    modules: List[DistanceModule] = []
    for _, container in _distance_containers(model):
        dist_type = normalize_dist_type(container.dist_measure)
        for idx, block in enumerate(container.blocks):
            modules.append(
                DistanceModule(
                    index=len(modules),
                    dist_type=dist_type,
                    length=int(block.shapelets_size),
                    num_shapelets=int(block.num_shapelets),
                    block_index=idx,
                )
            )
    return modules


def apply_active_modules(model: torch.nn.Module, active_indices: Iterable[ModuleIndex]) -> None:
    """Enable only the given distance-module slot indices on ``model``."""
    active = {int(index) for index in active_indices}
    known: Set[ModuleIndex] = set()
    index = 0
    for _, container in _distance_containers(model):
        mask = []
        for _ in container.blocks:
            known.add(index)
            mask.append(index in active)
            index += 1
        container.set_active_mask(mask)
    unknown = active - known
    if unknown:
        raise ValueError(f"Unknown distance-module slots: {sorted(unknown)}")


def module_param_owner_map(model: torch.nn.Module) -> Dict[str, ModuleIndex]:
    """Map state_dict parameter/buffer names to their owning distance-module slot."""
    owners: Dict[str, ModuleIndex] = {}
    index = 0
    for container_name, container in _distance_containers(model):
        for idx, block in enumerate(container.blocks):
            prefix = f"{container_name}.blocks.{idx}."
            for name, _ in block.named_parameters():
                owners[prefix + name] = index
            for name, _ in block.named_buffers():
                owners[prefix + name] = index
            index += 1
    return owners


# ---------------------------------------------------------------------------
# CUDA memory profiling (MAST-style measurement + retained memory formulas)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def preserve_rng_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _param_bytes(module: torch.nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in module.parameters()))


def _measure_full_step_peak_bytes(csl, x: torch.Tensor, warmup: int, measure_steps: int):
    """Measure absolute CUDA peak memory (bytes) of one CSL update_CL step.

    Several steps are measured and the maximum is kept: random Crop
    augmentation can shorten the series and lower a single step's peak, while
    module costs are measured on the full-length reference batch.
    Returns ``(peak_bytes, pre_forward_bytes)``.
    """
    device = next(csl.model.parameters()).device
    old_optimizer = csl.optimizer
    optimizer = optim.SGD(csl.model.parameters(), lr=0.0)
    csl.set_optimizer(optimizer)
    n_lengths = len(csl.shapelets_size_and_len)

    def zero_cov_list():
        return [torch.zeros(1, device=device) for _ in range(n_lengths)]

    def zero_factor():
        return torch.zeros(1, device=device)

    try:
        csl.model.train()
        for _ in range(warmup):
            csl.update_CL(x, zero_cov_list(), zero_factor(), zero_cov_list(), zero_factor())
            csl.model.zero_grad(set_to_none=True)
        peaks = []
        pre_values = []
        for _ in range(max(1, int(measure_steps))):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            pre_values.append(int(torch.cuda.memory_allocated()))
            csl.update_CL(x, zero_cov_list(), zero_factor(), zero_cov_list(), zero_factor())
            torch.cuda.synchronize()
            peaks.append(int(torch.cuda.max_memory_allocated()))
            csl.model.zero_grad(set_to_none=True)
        return max(peaks), int(np.median(pre_values))
    finally:
        csl.model.zero_grad(set_to_none=True)
        csl.set_optimizer(old_optimizer)


def _measure_block_peak_bytes(block: torch.nn.Module, x: torch.Tensor, warmup: int):
    """Measure isolated forward / backward peak deltas (bytes) of one block."""
    block.zero_grad(set_to_none=True)
    for _ in range(warmup):
        out = block(x)
        out.sum().backward()
        block.zero_grad(set_to_none=True)
        del out
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = block(x)
    torch.cuda.synchronize()
    forward_peak = max(0, int(torch.cuda.max_memory_allocated() - base))

    torch.cuda.reset_peak_memory_stats()
    backward_base = torch.cuda.memory_allocated()
    out.sum().backward()
    torch.cuda.synchronize()
    backward_peak = max(0, int(torch.cuda.max_memory_allocated() - backward_base))
    block.zero_grad(set_to_none=True)
    del out
    return forward_peak, backward_peak


def _measure_cdist_euclidean_mem(model: torch.nn.Module, x: torch.Tensor) -> int:
    """Retained output increment of one euclidean cdist call (MAST cdist_euclidean_mem)."""
    for _, container in _distance_containers(model):
        if normalize_dist_type(container.dist_measure) != "euclidean" or not container.blocks:
            continue
        block = container.blocks[0]
        with torch.no_grad():
            unfolded = x.unfold(2, block.shapelets_size, 1).contiguous()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            out = torch.cdist(
                unfolded, block.shapelets, p=2, compute_mode="donot_use_mm_for_euclid_dist"
            )
            torch.cuda.synchronize()
            delta = max(0, int(torch.cuda.memory_allocated() - base))
            del out, unfolded
        return delta
    return 0


def _mast_retained_bytes(
    module: DistanceModule, batch: int, channels: int, series_len: int, cdist_mem: int
) -> int:
    """MAST retained-activation M(length) formulas (train_MAST.get_M_*)."""
    k = int(module.length)
    t = series_len - k + 1
    s = int(module.num_shapelets)
    if module.dist_type == "euclidean":
        return 4 * batch * channels * t * k + cdist_mem
    if module.dist_type == "cosine":
        return 4 * (
            2 * s * channels
            + channels * s * k
            + batch * channels * t * k
            + batch * s
            + batch * t * s
        )
    if module.dist_type == "cross":
        return 4 * (batch * s * t + channels * s * k + batch * s)
    raise ValueError(f"Unsupported distance type: {module.dist_type}")


def profile_distance_module_memory(csl, reference_batch: torch.Tensor, *, warmup: int = 2,
                                   measure_steps: int = 5) -> ModuleMemoryProfile:
    """Profile per-distance-module peak memory on CUDA.

    ``csl`` is a dedicated profiling ``LearningShapeletsCL`` instance with the
    same architecture as the training clients (it is mutated in place:
    gradients/BN statistics change, parameters stay fixed because lr=0).
    ``reference_batch`` has shape ``(B, C, L)`` and sets the profiling batch
    size.  RNG state is preserved across profiling.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for distance-module memory profiling")

    with preserve_rng_state():
        model = csl.model
        modules = list_distance_modules(model)
        apply_active_modules(model, {module.index for module in modules})
        device = next(model.parameters()).device
        x = reference_batch.detach().to(device=device, dtype=torch.float32)

        full_step_peak, pre_forward = _measure_full_step_peak_bytes(
            csl, x, warmup, measure_steps
        )
        batch, channels, series_len = (int(v) for v in x.shape)
        cdist_mem = _measure_cdist_euclidean_mem(model, x)

        blocks = [
            block
            for _, container in _distance_containers(model)
            for block in container.blocks
        ]
        stats: List[ModuleMemoryStat] = []
        for module, block in zip(modules, blocks):
            forward_peak, backward_peak = _measure_block_peak_bytes(block, x, warmup)
            stats.append(
                ModuleMemoryStat(
                    module=module,
                    forward_peak_bytes=forward_peak,
                    backward_peak_bytes=backward_peak,
                    retained_bytes=_mast_retained_bytes(
                        module, batch, channels, series_len, cdist_mem
                    ),
                    param_bytes=_param_bytes(block),
                )
            )

        return ModuleMemoryProfile(
            stats=tuple(stats),
            full_step_peak_bytes=int(full_step_peak),
            pre_forward_bytes=int(pre_forward),
        )


# ---------------------------------------------------------------------------
# Extensible module-value algorithms + budget selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModuleValueContext:
    """Per-client context passed to a module-value algorithm each round.

    The server re-evaluates a client's submodel every round (dynamic pruning);
    future value algorithms can use ``round_idx``/``client_id`` (and extend
    this context) to rank distance-module slots.
    """

    round_idx: int = 0
    client_id: int = 0
    budget_bytes: int = 0


# Higher value = more valuable to keep; the lowest-value slots are pruned first.
ModuleValueAlgorithm = Callable[[ModuleMemoryProfile, ModuleValueContext], Dict[ModuleIndex, float]]
MODULE_VALUE_ALGORITHMS: Dict[str, ModuleValueAlgorithm] = {}


def register_module_value_algorithm(name: str):
    def decorator(fn: ModuleValueAlgorithm) -> ModuleValueAlgorithm:
        MODULE_VALUE_ALGORITHMS[name] = fn
        return fn

    return decorator


@register_module_value_algorithm("large_scale_first")
def large_scale_first_values(
    profile: ModuleMemoryProfile, context: ModuleValueContext
) -> Dict[ModuleIndex, float]:
    """Large shapelet scales have lower value -> pruned first."""
    return {stat.module.index: -float(stat.module.length) for stat in profile.stats}


@register_module_value_algorithm("small_scale_first")
def small_scale_first_values(
    profile: ModuleMemoryProfile, context: ModuleValueContext
) -> Dict[ModuleIndex, float]:
    """Small shapelet scales have lower value -> pruned first."""
    return {stat.module.index: float(stat.module.length) for stat in profile.stats}


@register_module_value_algorithm("large_memory_first")
def large_memory_first_values(
    profile: ModuleMemoryProfile, context: ModuleValueContext
) -> Dict[ModuleIndex, float]:
    """Large-memory slots have lower value -> pruned first (keep small-memory slots)."""
    return {
        stat.module.index: -float(profile.module_solo_cost_bytes(stat.module.index))
        for stat in profile.stats
    }


@register_module_value_algorithm("small_memory_first")
def small_memory_first_values(
    profile: ModuleMemoryProfile, context: ModuleValueContext
) -> Dict[ModuleIndex, float]:
    """Small-memory slots have lower value -> pruned first (keep large-memory slots)."""
    return {
        stat.module.index: float(profile.module_solo_cost_bytes(stat.module.index))
        for stat in profile.stats
    }


def select_active_modules(
    profile: ModuleMemoryProfile,
    budget_bytes: int,
    algorithm: str = "large_scale_first",
    *,
    round_idx: int = 0,
    client_id: int = 0,
) -> Set[ModuleIndex]:
    """Peel off lowest-value slots until MAST-predicted peak fits the budget."""
    if algorithm not in MODULE_VALUE_ALGORITHMS:
        raise ValueError(
            f"Unknown module-value algorithm {algorithm!r}; "
            f"available: {sorted(MODULE_VALUE_ALGORITHMS)}"
        )
    all_indices = {stat.module.index for stat in profile.stats}
    if not all_indices:
        return set()
    context = ModuleValueContext(
        round_idx=int(round_idx),
        client_id=int(client_id),
        budget_bytes=int(budget_bytes),
    )
    values = MODULE_VALUE_ALGORITHMS[algorithm](profile, context)
    missing = all_indices - set(values)
    if missing:
        raise ValueError(
            f"Module-value algorithm {algorithm!r} did not score slots {sorted(missing)}"
        )

    active = set(all_indices)
    if profile.estimated_peak_bytes(active) <= budget_bytes:
        return active

    stats_by_index = profile.stats_by_index
    order = sorted(
        profile.modules,
        key=lambda module: (
            float(values[module.index]),
            -(
                stats_by_index[module.index].forward_peak_bytes
                + stats_by_index[module.index].backward_peak_bytes
            ),
            module.index,
        ),
    )
    for module in order:
        if len(active) <= 1:
            break
        active.remove(module.index)
        if profile.estimated_peak_bytes(active) <= budget_bytes:
            break
    return active
