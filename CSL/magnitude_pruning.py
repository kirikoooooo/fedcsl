"""Dynamic weight-magnitude pruning under a hard MAST memory budget.

Each federated round the server reselects every client's active distance
modules:

* Round 1 uses the same v1 ``random`` fill as ``RandomBudgetFillPruner``,
  including the RNG key ``(seed, round, client)``.
* Later rounds score every module by the RMS weight magnitude of its
  parameters on the server's full global model: ``sqrt(mean(w^2))``.
  RMS keeps modules with different shapelet lengths comparable.  Modules
  that no client trained in the previous round keep that previous global
  weight, so their magnitude is the historical value rather than a
  missing or zeroed block.
* Lowest-magnitude modules are peeled off until the MAST-estimated peak
  fits the client budget.  The number removed is whatever the budget
  requires; it is not a fixed K.

The local client always loads the full-size global state before training,
so a module pruned last round is restored from that historical weight if
it is selected again.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Set

import torch

from distance_module import ModuleIndex, ModuleMemoryProfile
from random_pruning import RandomBudgetFillPruner

ALGORITHM_NAME = "dynamic_magnitude"


def module_weight_magnitudes(model: torch.nn.Module, module_owner_map: Dict[str, ModuleIndex]) -> Dict[ModuleIndex, float]:
    """RMS weight magnitude of each distance-module parameter block."""
    squares: Dict[ModuleIndex, float] = {}
    counts: Dict[ModuleIndex, int] = {}
    for name, param in model.named_parameters():
        slot = module_owner_map.get(name)
        if slot is None:
            continue
        slot = int(slot)
        flat = param.detach().float()
        squares[slot] = squares.get(slot, 0.0) + float(flat.pow(2).sum().item())
        counts[slot] = counts.get(slot, 0) + int(flat.numel())
    return {
        slot: (squares[slot] / max(1, counts[slot])) ** 0.5
        for slot in squares
    }


class DynamicMagnitudePruner:
    """Server-side magnitude peeler with a random first round."""

    name = ALGORITHM_NAME
    requires_client_scores = False

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        seed: int = 42,
        model: Optional[torch.nn.Module] = None,
        module_owner_map: Optional[Dict[str, ModuleIndex]] = None,
    ):
        self.profile = profile
        self.client_budgets = list(client_budgets)
        self.seed = int(seed)
        self.model = model
        self.module_owner_map = dict(module_owner_map or {})
        self.all_indices = frozenset(stat.module.index for stat in profile.stats)
        self._random = RandomBudgetFillPruner(profile, client_budgets, seed=self.seed)
        self._cost_bytes = {
            idx: profile.module_solo_cost_bytes(idx) for idx in self.all_indices
        }
        self.last_magnitudes: Dict[ModuleIndex, float] = {}

    def bind_model(self, model: torch.nn.Module, module_owner_map: Dict[str, ModuleIndex]) -> None:
        self.model = model
        self.module_owner_map = dict(module_owner_map)

    def _magnitudes(self) -> Dict[ModuleIndex, float]:
        if self.model is None or not self.module_owner_map:
            raise RuntimeError("dynamic_magnitude requires the full global model weights")
        magnitudes = module_weight_magnitudes(self.model, self.module_owner_map)
        missing = set(self.all_indices) - set(magnitudes)
        if missing:
            raise RuntimeError(f"dynamic_magnitude missing weights for slots {sorted(missing)}")
        self.last_magnitudes = magnitudes
        return magnitudes

    def _peel_lowest(self, budget_bytes: int, magnitudes: Dict[ModuleIndex, float]) -> Set[ModuleIndex]:
        active = set(self.all_indices)
        if self.profile.estimated_peak_bytes(active) <= budget_bytes:
            return active
        order = sorted(
            self.all_indices,
            key=lambda idx: (float(magnitudes[idx]), -int(self._cost_bytes[idx]), int(idx)),
        )
        for idx in order:
            if len(active) <= 1:
                break
            active.remove(idx)
            if self.profile.estimated_peak_bytes(active) <= budget_bytes:
                break
        return active

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()

        if int(round_idx) <= 1:
            active = self._random.plan_submodel(client_id, round_idx)
            print(
                f"[dynamic_magnitude] round={round_idx} client={client_id} "
                f"init=random selected={sorted(active)} "
                f"est_peak_MB={self.profile.estimated_peak_bytes(active) / (1024 * 1024):.2f} "
                f"budget_MB={budget_bytes / (1024 * 1024):.2f}",
                flush=True,
            )
            return set(active)

        magnitudes = self._magnitudes()
        active = self._peel_lowest(int(budget_bytes), magnitudes)
        mag_fmt = {int(k): round(float(magnitudes[k]), 4) for k in sorted(magnitudes)}
        print(
            f"[dynamic_magnitude] round={round_idx} client={client_id} "
            f"magnitudes={mag_fmt} selected={sorted(active)} "
            f"est_peak_MB={self.profile.estimated_peak_bytes(active) / (1024 * 1024):.2f} "
            f"budget_MB={budget_bytes / (1024 * 1024):.2f}",
            flush=True,
        )
        return active

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None) -> None:
        """Magnitudes are read from the aggregated full model on the next plan."""
        return None


PRUNING_ALGORITHMS = {
    DynamicMagnitudePruner.name: DynamicMagnitudePruner,
}
