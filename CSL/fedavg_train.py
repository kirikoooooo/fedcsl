"""Pure FedAvg training entry for the standalone CSL implementation.

This script wraps the official standalone CSL (Contrastive Shapelet Learning)
code in this directory with standard federated averaging:

* Local objective: unchanged CSL self-supervised objective implemented in
  ``train.py`` (local InfoNCE at full / multi-scale + CCA + SDL).  Each client
  trains only on its own local data.
* Server: sample-count-weighted average of client model state_dicts (standard
  FedAvg, McMahan et al. 2017).  Nothing else is shared or aggregated: no
  server teacher, no global contrastive loss, no server momentum / optimizer,
  no covariance-buffer sharing, no Extra FedCSL modules.
* Optimizer defaults: SGD with ``momentum=0`` and ``weight_decay=0``, matching
  the pure-FedAvg baseline protocol of the parent project.
* Optional local pruning: distance-module peak memory is profiled once on
  CUDA; each round the server decides each client's pruned submodel from its
  ``--memory-budget`` (GB) and an extensible module-value algorithm
  (default ``large_memory_first``), dispatches active module slot indices to
  the client, and FedAvg aggregates each module slot 1-to-1 by index.
  Pruned modules keep the feature layout (zero slice) and are excluded from
  that client's FedAvg contribution.
* ``moe_joint`` (``moe_knapsack`` is the historical CLI name): each client
  keeps a local MoE linear scorer.  The scorer maps raw (not z-normalized)
  series features (``meanstd`` or ``flatten``) to one raw logit per distance
  module (mix = 24).  The server uses those raw logits directly as an exact
  0-1 knapsack objective under the client's memory budget.  Scorer weights
  are FedAvg aggregated but **not** redispatched; global evaluation weights
  the full encoder's module features by the aggregated scorer's softmax.
  ``--scorer-noisy-gating`` adds the official Shazeer / tensor2tensor learned
  noise term (``noise_epsilon=1e-2``).
  ``--scorer-noise-scale`` multiplies that official noise; ``1.0`` keeps
  the official intensity.
  ``--scorer-load-balance-weight`` optionally adds the standard Switch
  Transformer auxiliary loss ``M * sum_i f_i P_i`` during joint training.
* ``moe_topk``: same client-local MoE scorer, but modules are considered
  in descending score rank.  A slot that would exceed the memory budget
  is skipped and ranking continues until no remaining slot fits.
* ``dynamic_magnitude``: round 1 reuses the v1 ``random`` fill.  Later
  rounds pack modules as a 0-1 knapsack with RMS weight magnitude as value
  and solo MAST memory cost as weight, considering modules in descending
  value-density order.  Each addition must keep the exact MAST peak within
  budget; an overflowing module is skipped and lower-ranked feasible modules
  are still considered.  Magnitudes come from the full global model, so a
  module pruned last round is scored with its historical weight.
  ``dynamic_magnitude_knapsack`` is the same packer.  The deprecated
  ``dynamic_magnitude_topk`` peel rule is kept only to reproduce earlier runs.
"""

import argparse
import csv
import json
import os
import pickle
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

import tsaug

from train import LearningShapeletsCL
from utils import TSC_multivariate_data_loader, z_normalize
from distance_module import (
    MB,
    MODULE_VALUE_ALGORITHMS,
    ModuleMemoryProfile,
    apply_active_modules,
    list_distance_modules,
    module_param_owner_map,
    preserve_rng_state,
    profile_distance_module_memory,
    select_active_modules,
)
from random_pruning import PRUNING_ALGORITHMS as RANDOM_PRUNING_ALGORITHMS
from moe_scorer import (
    DEFAULT_UTILITY,
    PRUNING_ALGORITHMS as MOE_PRUNING_ALGORITHMS,
    JointScorerOptimizer,
    MoELinearModuleScorer,
    attach_joint_scorer,
    detach_joint_scorer,
    fedavg_scorer_states,
    module_feature_layout,
    score_series,
    train_scorer_on_utilities,
    weight_module_features,
)
from magnitude_pruning import PRUNING_ALGORITHMS as MAGNITUDE_PRUNING_ALGORITHMS

SERVER_PRUNING_ALGORITHMS = {
    **RANDOM_PRUNING_ALGORITHMS,
    **MOE_PRUNING_ALGORITHMS,
    **MAGNITUDE_PRUNING_ALGORITHMS,
}

ALL_PRUNING_ALGORITHMS = sorted(
    set(MODULE_VALUE_ALGORITHMS) | set(SERVER_PRUNING_ALGORITHMS)
)
MOE_VALUE_ALGORITHMS = ("moe_knapsack", "moe_joint", "moe_topk")

_PROCESS_START = time.monotonic()
_CUDA_PROFILE_FIELDS = [
    "elapsed_s",
    "phase",
    "round",
    "client",
    "client_pos",
    "client_count",
    "round_progress",
    "local_epoch",
    "batch_progress",
    "allocated_mb",
    "peak_mb",
    "reserved_mb",
    "total_mb",
    "budget_mb",
    "est_peak_mb",
]
_OFFICIAL_MEMORY_SNAPSHOT = "memory_snapshot.pickle"
_OFFICIAL_MEMORY_VIZ = "memory_viz.html"
_OFFICIAL_MEMORY_MAX_ENTRIES = 500000
_OFFICIAL_MEMORY_VIZ_CDN = (
    "https://cdn.jsdelivr.net/gh/pytorch/pytorch@main/"
    "torch/utils/viz/MemoryViz.js"
)
_OFFICIAL_MEMORY_VIZ_LOCAL = "/static/vendor/memoryviz/MemoryViz.js"
_OFFICIAL_MEMORY_D3_LOCAL = "/static/vendor/memoryviz/d3.min.js"


def _localize_memory_viz_html(html):
    """Point PyTorch's generated MemoryViz page at local dashboard assets."""
    html = html.replace(_OFFICIAL_MEMORY_VIZ_CDN, _OFFICIAL_MEMORY_VIZ_LOCAL)
    if _OFFICIAL_MEMORY_D3_LOCAL not in html:
        d3_tag = f'<script src="{_OFFICIAL_MEMORY_D3_LOCAL}"></script>\n'
        marker = '<script type="module">'
        if marker in html:
            html = html.replace(marker, d3_tag + marker, 1)
        else:
            html = d3_tag + html
    return html


def _log_cuda_memory(
    round_idx,
    client_id,
    *,
    budget_bytes=None,
    est_peak_bytes=None,
):
    """Emit one compact line for dashboard live memory monitoring."""
    if not torch.cuda.is_available():
        return
    try:
        mb = 1024 * 1024
        device = torch.cuda.current_device()
        total_mb = torch.cuda.get_device_properties(device).total_memory / mb
        allocated_mb = torch.cuda.memory_allocated() / mb
        peak_mb = torch.cuda.max_memory_allocated() / mb
        reserved_mb = torch.cuda.memory_reserved() / mb
    except Exception:
        return
    budget_txt = (
        f"{budget_bytes / (1024 * 1024):.2f}"
        if budget_bytes is not None else "none"
    )
    est_txt = (
        f"{est_peak_bytes / (1024 * 1024):.2f}"
        if est_peak_bytes is not None else "none"
    )
    print(
        f"[memory] round={round_idx} client={client_id} "
        f"allocated_MB={allocated_mb:.2f} peak_MB={peak_mb:.2f} "
        f"reserved_MB={reserved_mb:.2f} total_MB={total_mb:.2f} "
        f"budget_MB={budget_txt} est_peak_MB={est_txt}",
        flush=True,
    )


class CudaMemoryProfileSampler:
    """Sample CUDA memory at high frequency while training is running."""

    def __init__(self, path, *, interval_s=0.1, device_index=None):
        self.path = Path(path) if path else None
        self.interval_s = max(0.001, float(interval_s))
        self.device_index = device_index
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._total_mb = None
        self._rows_since_flush = 0
        self._context = {
            "phase": "idle",
            "round": 0,
            "client": -1,
            "client_pos": 0,
            "client_count": 1,
            "round_progress": 0.0,
            "local_epoch": 0,
            "batch_progress": 0.0,
            "budget_bytes": None,
            "est_peak_bytes": None,
        }
        self._thread = None
        self._fh = None
        self._writer = None

    def update_context(self, **values):
        with self._lock:
            self._context.update(values)

    def _context_snapshot(self):
        with self._lock:
            return dict(self._context)

    def start(self):
        if self.path is None or self.device_index is None:
            return
        try:
            self._total_mb = (
                torch.cuda.get_device_properties(self.device_index).total_memory
                / (1024.0 * 1024.0)
            )
        except Exception:
            self._total_mb = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=_CUDA_PROFILE_FIELDS)
        self._writer.writeheader()
        self._fh.flush()
        self._thread = threading.Thread(
            target=self._run,
            name="cuda-memory-profile",
            daemon=True,
        )
        self._thread.start()

    def _run(self):
        mb = 1024.0 * 1024.0
        while not self._stop.is_set():
            context = self._context_snapshot()
            try:
                stats = torch.cuda.memory_stats(self.device_index)
                allocated_mb = stats.get("allocated_bytes.all.current", 0.0) / mb
                peak_mb = stats.get("allocated_bytes.all.peak", 0.0) / mb
                reserved_mb = stats.get("reserved_bytes.all.current", 0.0) / mb
                total_mb = self._total_mb
                if total_mb is None:
                    total_mb = (
                        torch.cuda.get_device_properties(
                            self.device_index
                        ).total_memory / mb
                    )
                budget_bytes = context.get("budget_bytes")
                est_peak_bytes = context.get("est_peak_bytes")
                self._writer.writerow(
                    {
                        "elapsed_s": f"{time.monotonic() - _PROCESS_START:.3f}",
                        "phase": str(context.get("phase") or "idle"),
                        "round": int(context.get("round") or 0),
                        "client": int(context.get("client", -1)),
                        "client_pos": int(context.get("client_pos") or 0),
                        "client_count": int(context.get("client_count") or 1),
                        "round_progress": f"{float(context.get('round_progress') or 0.0):.6f}",
                        "local_epoch": int(context.get("local_epoch") or 0),
                        "batch_progress": f"{float(context.get('batch_progress') or 0.0):.6f}",
                        "allocated_mb": f"{allocated_mb:.3f}",
                        "peak_mb": f"{peak_mb:.3f}",
                        "reserved_mb": f"{reserved_mb:.3f}",
                        "total_mb": f"{total_mb:.3f}",
                        "budget_mb": (
                            "" if budget_bytes is None
                            else f"{float(budget_bytes) / mb:.3f}"
                        ),
                        "est_peak_mb": (
                            "" if est_peak_bytes is None
                            else f"{float(est_peak_bytes) / mb:.3f}"
                        ),
                    }
                )
                self._rows_since_flush += 1
                if self._rows_since_flush >= 20:
                    self._fh.flush()
                    self._rows_since_flush = 0
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._fh is not None:
            try:
                self._fh.flush()
            finally:
                self._fh.close()
                self._fh = None
                self._writer = None


def _start_official_memory_history(
    device_index, *, max_entries=_OFFICIAL_MEMORY_MAX_ENTRIES
):
    """Enable PyTorch's official CUDA allocator history recording."""
    if device_index is None or not torch.cuda.is_available():
        return False
    recorder = getattr(torch.cuda.memory, "_record_memory_history", None)
    if recorder is None:
        return False
    try:
        recorder(
            enabled="all",
            context="alloc",
            stacks="python",
            max_entries=int(max_entries),
            device=device_index,
        )
    except TypeError:
        try:
            recorder(
                True,
                record_context=True,
                trace_alloc_max_entries=int(max_entries),
                trace_alloc_record_context=True,
                device=device_index,
            )
        except Exception as exc:
            print(
                f"[memory-profile] official recorder unavailable: {exc}",
                flush=True,
            )
            return False
    except Exception as exc:
        print(
            f"[memory-profile] official recorder unavailable: {exc}",
            flush=True,
        )
        return False
    return True


def _stop_official_memory_history(
    save_dir, *, max_entries=_OFFICIAL_MEMORY_MAX_ENTRIES
):
    """Dump PyTorch's official memory snapshot and MemoryViz HTML."""
    try:
        snapshot_fn = getattr(torch.cuda.memory, "_snapshot", None)
        if snapshot_fn is None or not save_dir:
            return
        snapshot = snapshot_fn()
        snapshot_path = os.path.join(save_dir, _OFFICIAL_MEMORY_SNAPSHOT)
        with open(snapshot_path, "wb") as fh:
            pickle.dump(snapshot, fh)
        event_count = sum(
            len(events) for events in (snapshot.get("device_traces") or [])
        )
        capped = " (capped)" if event_count >= int(max_entries) else ""
        print(
            f"[memory-profile] official snapshot saved: {snapshot_path} "
            f"events={event_count}{capped}",
            flush=True,
        )
        try:
            from torch.cuda import _memory_viz

            html = _localize_memory_viz_html(
                _memory_viz.trace_plot(snapshot, plot_segments=False)
            )
            viz_path = os.path.join(save_dir, _OFFICIAL_MEMORY_VIZ)
            with open(viz_path, "w", encoding="utf-8") as fh:
                fh.write(html)
            print(
                f"[memory-profile] official viewer saved: {viz_path}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[memory-profile] official viewer generation skipped: {exc}",
                flush=True,
            )
    except Exception as exc:
        print(
            f"[memory-profile] official snapshot dump failed: {exc}",
            flush=True,
        )
    finally:
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Reproducibility and data partitioning
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dirichlet_partition(labels, num_clients, alpha, rng, min_size=2, max_retries=100):
    """Label-skew non-IID partition via Dirichlet allocation per class.

    Every training sample is assigned to exactly one client (no duplication).
    Undersized clients are repaired by transferring samples from the largest
    client.
    """
    labels = np.asarray(labels)
    n_samples = len(labels)
    classes = np.unique(labels)

    client_indices = None
    for _ in range(max_retries):
        proportions = rng.dirichlet(
            np.full(num_clients, float(alpha)), size=len(classes)
        )
        buckets = [[] for _ in range(num_clients)]
        for cls, props in zip(classes, proportions):
            cls_idx = rng.permutation(np.flatnonzero(labels == cls))
            cuts = (np.cumsum(props)[:-1] * len(cls_idx)).astype(int)
            for cid, part in enumerate(np.split(cls_idx, cuts)):
                if len(part) > 0:
                    buckets[cid].append(part.astype(np.int64))
        client_indices = [
            np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            for parts in buckets
        ]
        if all(len(idcs) >= min_size for idcs in client_indices):
            break

    # Repair undersized clients by moving samples from the largest client.
    while True:
        receivers = [c for c in range(num_clients) if len(client_indices[c]) < min_size]
        if not receivers:
            break
        donors = [c for c in range(num_clients) if len(client_indices[c]) > min_size]
        if not donors:
            break
        receiver = min(receivers, key=lambda c: len(client_indices[c]))
        donor = max(donors, key=lambda c: len(client_indices[c]))
        pos = int(rng.integers(0, len(client_indices[donor])))
        moved = int(client_indices[donor][pos])
        client_indices[donor] = np.delete(client_indices[donor], pos)
        client_indices[receiver] = np.append(client_indices[receiver], moved)

    client_indices = [np.sort(idcs).astype(np.int64) for idcs in client_indices]

    assigned = np.concatenate(client_indices) if client_indices else np.empty(0, dtype=np.int64)
    if len(assigned) != n_samples or len(np.unique(assigned)) != n_samples:
        raise RuntimeError("Dirichlet partition must cover every sample exactly once")
    if any(len(idcs) < min_size for idcs in client_indices):
        raise RuntimeError(
            f"Cannot give every client at least {min_size} samples "
            f"(n_samples={n_samples}, num_clients={num_clients})"
        )
    return client_indices


def iid_partition(num_samples, num_clients, rng):
    """Partition all samples into `num_clients` disjoint balanced shards."""
    indices = rng.permutation(num_samples)
    shards = np.array_split(indices, num_clients)
    return [np.sort(shard).astype(np.int64) for shard in shards]


def build_client_partitions(labels, args, rng):
    n_samples = len(labels)
    min_size = max(2, int(args.min_client_samples))
    if min_size * args.num_clients > n_samples:
        raise ValueError(
            f"num_clients={args.num_clients} with min_client_samples={min_size} "
            f"requires at least {min_size * args.num_clients} training samples, "
            f"but dataset only has {n_samples}"
        )
    if args.partition == "iid":
        return iid_partition(n_samples, args.num_clients, rng)
    return dirichlet_partition(
        labels,
        num_clients=args.num_clients,
        alpha=args.dirichlet_alpha,
        rng=rng,
        min_size=min_size,
    )


# ---------------------------------------------------------------------------
# Federated client and FedAvg aggregation
# ---------------------------------------------------------------------------

class FedAvgClient:
    """One client holding local data; the server sends it the active submodel."""

    def __init__(self, client_id, X, y, csl, lr, momentum, weight_decay,
                 persistent_optimizer=False, moe_scorer=None, scorer_lr=0.1,
                 scorer_epochs=5, scorer_entropy_weight=0.01,
                 scorer_joint=False, scorer_temperature=1.0,
                 scorer_load_balance_weight=0.0,
                 scorer_raw_input=False, raw_X=None):
        self.client_id = int(client_id)
        self.X = torch.as_tensor(X, dtype=torch.float32).contiguous()
        self.raw_X = (
            torch.as_tensor(raw_X, dtype=torch.float32).contiguous()
            if raw_X is not None else None
        )
        self.scorer_raw_input = bool(scorer_raw_input)
        self.y = np.asarray(y)
        self.n_samples = int(self.X.shape[0])
        self.csl = csl
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.persistent_optimizer = bool(persistent_optimizer)
        self._persistent_optimizer = None
        self.param_slot_map = module_param_owner_map(self.csl.model)
        self.moe_scorer = moe_scorer
        self.scorer_lr = float(scorer_lr)
        self.scorer_epochs = int(scorer_epochs)
        self.scorer_entropy_weight = float(scorer_entropy_weight)
        self.scorer_joint = bool(scorer_joint)
        self.scorer_temperature = float(scorer_temperature)
        self.scorer_load_balance_weight = float(scorer_load_balance_weight)
        self._scorer_optimizer = None
        n_modules = (
            int(moe_scorer.n_modules)
            if moe_scorer is not None
            else len(list_distance_modules(self.csl.model))
        )
        self.module_utilities = {
            int(idx): float(DEFAULT_UTILITY) for idx in range(n_modules)
        }

    def _model_device(self):
        return next(self.csl.model.parameters()).device

    def score_modules(self, batch_size):
        """Score every distance module with the local MoE scorer."""
        if self.moe_scorer is None:
            return {}
        if self.raw_X is None:
            raise RuntimeError(
                "MoE scoring requires raw_X; refusing z-normalized scorer input"
            )
        return score_series(
            self.moe_scorer,
            self.raw_X,
            batch_size=batch_size,
            device=self._model_device(),
        )

    def scorer_state_dict(self):
        if self.moe_scorer is None:
            return None
        return {
            k: v.detach().clone() for k, v in self.moe_scorer.state_dict().items()
        }

    def _update_module_utilities(self, local_scores, active_modules):
        active = None if active_modules is None else {int(i) for i in active_modules}
        for slot, value in (local_scores or {}).items():
            slot = int(slot)
            if active is not None and slot not in active:
                continue
            self.module_utilities[slot] = float(value)

    def train_local_scorer(self, batch_size):
        if self.moe_scorer is None:
            return float("nan")
        if self.raw_X is None:
            raise RuntimeError(
                "MoE scorer fitting requires raw_X; refusing z-normalized input"
            )
        if self._scorer_optimizer is None:
            self._scorer_optimizer = optim.SGD(
                self.moe_scorer.parameters(),
                lr=self.scorer_lr,
                momentum=0.0,
                weight_decay=0.0,
            )
        return train_scorer_on_utilities(
            self.moe_scorer,
            self._scorer_optimizer,
            self.raw_X,
            self.module_utilities,
            batch_size=batch_size,
            device=self._model_device(),
            epochs=self.scorer_epochs,
            entropy_weight=self.scorer_entropy_weight,
        )

    def local_train(
        self,
        global_state_dict,
        active_modules,
        local_epochs,
        batch_size,
        round_idx,
        *,
        collect_module_scores=False,
        sync_client_state=True,
        progress_callback=None,
    ):
        # Server-dispatched submodel: apply the active slot mask chosen by server.
        if sync_client_state:
            self.csl.model.load_state_dict(global_state_dict)
        if active_modules is not None:
            apply_active_modules(self.csl.model, active_modules)

        if self.persistent_optimizer:
            if self._persistent_optimizer is None:
                self._persistent_optimizer = optim.SGD(
                    self.csl.model.parameters(),
                    lr=self.lr,
                    momentum=self.momentum,
                    weight_decay=self.weight_decay,
                )
            optimizer = self._persistent_optimizer
        else:
            optimizer = optim.SGD(
                self.csl.model.parameters(),
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        joint_attached = False
        if self.scorer_joint:
            if self.moe_scorer is None:
                raise RuntimeError("scorer_joint requires a local MoE scorer")
            if self._scorer_optimizer is None:
                self._scorer_optimizer = optim.SGD(
                    self.moe_scorer.parameters(),
                    lr=self.scorer_lr,
                    momentum=0.0,
                    weight_decay=0.0,
                )
            self.moe_scorer.train()
            raw_features = None
            raw_series = None
            if self.raw_X is None:
                raise RuntimeError(
                    "joint MoE training requires raw_X; refusing z-normalized input"
                )
            device = self._model_device()
            if getattr(self.moe_scorer, "feature_mode", "meanstd") == "cnn":
                raw_series = self.raw_X.to(device=device, dtype=torch.float32)
            else:
                with torch.no_grad():
                    raw_features = self.moe_scorer.prepare_features(
                        self.raw_X.to(device=device, dtype=torch.float32)
                    )
            attach_joint_scorer(
                self.csl.model,
                self.moe_scorer,
                temperature=self.scorer_temperature,
                load_balance_weight=self.scorer_load_balance_weight,
                raw_features=raw_features,
                raw_series=raw_series,
            )
            joint_attached = True
            optimizer = JointScorerOptimizer(optimizer, self._scorer_optimizer)
        self.csl.set_optimizer(optimizer)

        # Optional per-module loss-gradient score: accumulate squared gradient
        # norm per distance-module slot during the local loss backward passes.
        score_sq = {}
        handles = []
        if collect_module_scores:
            for name, param in self.csl.model.named_parameters():
                slot = self.param_slot_map.get(name)
                if slot is None:
                    continue

                def _accumulate_grad(param, slot=slot):
                    grad = param.grad
                    if grad is None:
                        return
                    sq = grad.detach().pow(2).sum()
                    if slot in score_sq:
                        score_sq[slot].add_(sq)
                    else:
                        score_sq[slot] = sq

                handles.append(param.register_post_accumulate_grad_hook(_accumulate_grad))

        # DataLoader in train.py uses drop_last=True and BN needs batch >= 2.
        effective_batch_size = max(2, min(int(batch_size), self.n_samples))
        try:
            losses = self.csl.train(
                self.X,
                epochs=int(local_epochs),
                batch_size=effective_batch_size,
                epoch_idx=int(round_idx),
                progress_callback=progress_callback,
            )
        finally:
            for handle in handles:
                handle.remove()
            if joint_attached:
                detach_joint_scorer(self.csl.model)

        mean_loss = (
            float(np.mean([float(entry[0]) for entry in losses]))
            if len(losses) > 0
            else float("nan")
        )
        mean_load_balance_loss = (
            float(
                np.mean(
                    [float(entry[1]) for entry in losses if len(entry) > 1]
                )
            )
            if len(losses) > 0
            else float("nan")
        )
        local_scores = {}
        if score_sq:
            n_batches = max(1, len(losses))
            for slot, sq in score_sq.items():
                local_scores[int(slot)] = float(torch.sqrt(sq / n_batches).item())
        if self.moe_scorer is not None:
            self._update_module_utilities(local_scores, active_modules)
            if self.scorer_joint:
                balance_log = ""
                if self.scorer_load_balance_weight > 0.0:
                    balance_log = (
                        f"load_balance_weight={self.scorer_load_balance_weight:.4g} "
                        f"load_balance_loss={mean_load_balance_loss:.4f} "
                    )
                print(
                    f"[moe_scorer] round={round_idx} client={self.client_id} "
                    f"joint=1 "
                    f"{balance_log}"
                    f"utilities="
                    f"{ {int(k): round(float(v), 4) for k, v in sorted(self.module_utilities.items())} }",
                    flush=True,
                )
            else:
                scorer_loss = self.train_local_scorer(
                    batch_size=effective_batch_size,
                )
                print(
                    f"[moe_scorer] round={round_idx} client={self.client_id} "
                    f"scorer_loss={scorer_loss:.4f} "
                    f"utilities="
                    f"{ {int(k): round(float(v), 4) for k, v in sorted(self.module_utilities.items())} }",
                    flush=True,
                )
        state_dict = {
            k: v.detach().clone() for k, v in self.csl.model.state_dict().items()
        }
        return state_dict, mean_loss, local_scores, self.scorer_state_dict()


def fedavg_aggregate(state_dicts, sample_counts, *, active_modules=None,
                     module_param_map=None, fallback_state_dict=None):
    """Slot-matched sample-count-weighted FedAvg over client state dicts.

    Every distance module has a unique slot index.  A parameter owned by slot
    ``s`` is updated 1-to-1 from those clients whose dispatched submodel
    contains slot ``s`` (weighted by sample count); shared parameters
    (BN/projection/etc.) are averaged across all clients.  If no selected
    client contains slot ``s``, the server keeps its current value from
    ``fallback_state_dict``.
    """
    if not state_dicts:
        raise ValueError("Need at least one client state dict to aggregate")
    total = float(sum(sample_counts))
    if total <= 0:
        raise ValueError("Total sample count must be positive")
    n_clients = len(state_dicts)

    aggregated = {}
    reference = state_dicts[0]
    for key, ref_tensor in reference.items():
        owner_slot = module_param_map.get(key) if module_param_map else None
        if owner_slot is not None and active_modules is not None:
            participants = [
                i for i in range(n_clients) if owner_slot in active_modules[i]
            ]
            if not participants:
                if fallback_state_dict is None:
                    raise ValueError(
                        f"No active client owns slot {owner_slot} ({key!r}) and no fallback state was given"
                    )
                aggregated[key] = fallback_state_dict[key].detach().clone()
                continue
        else:
            participants = list(range(n_clients))

        counts = [float(sample_counts[i]) for i in participants]
        participant_total = sum(counts)
        if ref_tensor.is_floating_point():
            acc = torch.zeros_like(ref_tensor, dtype=torch.float64)
            for i, count in zip(participants, counts):
                acc += state_dicts[i][key].detach().to(torch.float64) * (
                    count / participant_total
                )
            aggregated[key] = acc.to(dtype=ref_tensor.dtype)
        else:
            dominant = participants[int(np.argmax(counts))]
            aggregated[key] = state_dicts[dominant][key].detach().clone()
    return aggregated


class FedAvgServer:
    """Server owning the global model and dispatching per-client submodels.

    Each round the server decides (dynamically) which distance-module slots
    each client trains, based on the client's memory budget and the registered
    module-value algorithm, then dispatches that active-slot mask to the client.
    Client updates are aggregated back slot-by-slot 1-to-1.
    """

    def __init__(
        self,
        csl,
        memory_profile,
        client_budgets,
        value_algorithm,
        seed=42,
    ):
        self.csl = csl
        self.model = csl.model
        self.profile = memory_profile
        self.client_budgets = list(client_budgets)
        self.value_algorithm = value_algorithm
        self.seed = int(seed)
        self.module_owner_map = module_param_owner_map(self.model)
        self.all_module_indices = (
            frozenset(stat.module.index for stat in memory_profile.stats)
            if memory_profile is not None
            else None
        )
        self._last_masks = {}
        self.stateful_pruner = None
        self.requires_client_scores = False
        self.uses_client_moe_scores = False
        self.aggregated_scorer_state = None
        if self.profile is not None and value_algorithm in SERVER_PRUNING_ALGORITHMS:
            pruner_cls = SERVER_PRUNING_ALGORITHMS[value_algorithm]
            kwargs = {}
            if value_algorithm in ("random", "random_static"):
                kwargs["seed"] = self.seed
            elif value_algorithm in (
                "dynamic_magnitude",
                "dynamic_magnitude_knapsack",
                "dynamic_magnitude_topk",
            ):
                kwargs["seed"] = self.seed
                kwargs["model"] = self.model
                kwargs["module_owner_map"] = self.module_owner_map
            self.stateful_pruner = pruner_cls(
                self.profile, self.client_budgets, **kwargs
            )
            if value_algorithm in MOE_VALUE_ALGORITHMS:
                self.stateful_pruner.name = str(value_algorithm)
            self.requires_client_scores = bool(
                getattr(self.stateful_pruner, "requires_client_scores", False)
            )
            self.uses_client_moe_scores = bool(
                value_algorithm in MOE_VALUE_ALGORITHMS
                or getattr(self.stateful_pruner, "uses_client_moe_scores", False)
            )
        elif value_algorithm in MOE_VALUE_ALGORITHMS:
            self.uses_client_moe_scores = True

    def set_round_moe_logits(self, client_ids, client_logits):
        if not self.uses_client_moe_scores:
            return
        self.stateful_pruner.set_round_logits(client_ids, client_logits)

    def aggregate_moe_scorers(self, scorer_states, sample_counts):
        """Average client scorers for evaluation/logging; never redispatch."""
        valid = [
            (state, count)
            for state, count in zip(scorer_states, sample_counts)
            if state is not None
        ]
        if not valid:
            return None
        states, counts = zip(*valid)
        self.aggregated_scorer_state = fedavg_scorer_states(states, counts)
        return self.aggregated_scorer_state

    def transform(self, *args, **kwargs):
        return self.csl.transform(*args, **kwargs)

    def describe_slots(self, active_indices):
        if active_indices is None or self.profile is None:
            return "all"
        stats_by_index = self.profile.stats_by_index
        return ",".join(
            f"{idx}:{stats_by_index[idx].module.dist_type}:L{stats_by_index[idx].module.length}"
            for idx in sorted(active_indices)
        )

    def _record_plan(self, client_id, round_idx, active, budget_bytes):
        previous = self._last_masks.get(client_id)
        if previous is None or previous != active:
            est_peak = self.profile.estimated_peak_bytes(active)
            if budget_bytes is None:
                print(
                    f"[server] round {round_idx} client {client_id}: pruning disabled "
                    f"(all {len(active)} modules active)",
                    flush=True,
                )
            else:
                action = "dispatch" if previous is None else "changed"
                print(
                    f"[server] round {round_idx} client {client_id}: {action} submodel "
                    f"kept={len(active)}/{len(self.all_module_indices)} "
                    f"budget={budget_bytes / MB:.2f} MB "
                    f"est_peak={est_peak / MB:.2f} MB "
                    f"kept_slots=[{self.describe_slots(active)}]",
                    flush=True,
                )
        self._last_masks[client_id] = active

    def plan_submodel(self, client_id, round_idx):
        """Dynamically choose and log the submodel slots dispatched to a client."""
        if self.profile is None:
            return None
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            active = self.all_module_indices
        elif self.stateful_pruner is not None:
            active = frozenset(
                self.stateful_pruner.plan_submodel(client_id, round_idx)
            )
        else:
            active = frozenset(
                select_active_modules(
                    self.profile,
                    budget_bytes,
                    algorithm=self.value_algorithm,
                    round_idx=round_idx,
                    client_id=client_id,
                )
            )
        self._record_plan(client_id, round_idx, active, budget_bytes)
        return active

    def plan_round(self, client_ids, round_idx):
        """Jointly plan all selected clients when the pruner supports it."""
        if self.profile is None:
            return {client_id: None for client_id in client_ids}
        if self.stateful_pruner is not None and hasattr(self.stateful_pruner, "plan_round"):
            joint_plans = self.stateful_pruner.plan_round(client_ids, round_idx)
            dispatch = {}
            for client_id in client_ids:
                budget_bytes = self.client_budgets[client_id]
                if budget_bytes is None:
                    active = self.all_module_indices
                else:
                    active = frozenset(joint_plans.get(client_id, set()))
                self._record_plan(client_id, round_idx, active, budget_bytes)
                dispatch[client_id] = active
            return dispatch
        return {client_id: self.plan_submodel(client_id, round_idx) for client_id in client_ids}

    def aggregate(self, local_states, local_counts, active_sets, fallback_state_dict):
        if active_sets is not None and any(s is None for s in active_sets):
            active_sets = None
        return fedavg_aggregate(
            local_states,
            local_counts,
            active_modules=active_sets,
            module_param_map=self.module_owner_map,
            fallback_state_dict=fallback_state_dict,
        )

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None):
        """Feed one round's dispatches/scores back to stateful pruning algorithms."""
        if self.stateful_pruner is not None:
            self.stateful_pruner.observe_round(
                round_idx, client_masks, client_scores, client_counts,
                client_ids=client_ids,
            )


# ---------------------------------------------------------------------------
# Downstream evaluation on frozen global representation
# ---------------------------------------------------------------------------

def _encode_labels(y_train, y_test):
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    classes = np.unique(y_train)
    class_to_idx = {int(c): i for i, c in enumerate(classes.tolist())}
    y_train_enc = np.asarray([class_to_idx[int(c)] for c in y_train.tolist()], dtype=np.int64)
    y_test_enc = np.asarray([class_to_idx[int(c)] for c in y_test.tolist()], dtype=np.int64)
    return y_train_enc, y_test_enc, len(classes)


def classification_metrics_from_probs(y_true, probs):
    """Compute macro one-vs-rest classification metrics from probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    roc_aucs = []
    pr_aucs = []
    average_precisions = []
    for class_idx in range(probs.shape[1]):
        y_bin = (y_true == class_idx).astype(np.int64)
        n_pos = int(y_bin.sum())
        if n_pos == 0 or n_pos == len(y_bin):
            continue
        class_probs = probs[:, class_idx]
        roc_aucs.append(float(roc_auc_score(y_bin, class_probs)))
        precision, recall, _ = precision_recall_curve(y_bin, class_probs)
        pr_aucs.append(float(auc(recall, precision)))
        average_precisions.append(
            float(average_precision_score(y_bin, class_probs))
        )

    def mean_or_nan(values):
        return float(np.mean(values)) if values else float("nan")

    return {
        "auc_roc": mean_or_nan(roc_aucs),
        "f1": f1,
        "auc_pr": mean_or_nan(pr_aucs),
        "map": mean_or_nan(average_precisions),
    }


def linear_probe_eval(x_train, x_test, y_train, y_test, *, lr=1e-3, wd=1e-4,
                      batch_size=256, max_epoch=200, seed=42, device="cpu"):
    """Frozen representation + single linear head (matches parent project)."""
    torch_rng_state = torch.get_rng_state()
    try:
        torch.manual_seed(int(seed))
        x_train_t = torch.as_tensor(np.asarray(x_train), dtype=torch.float32)
        x_test_t = torch.as_tensor(np.asarray(x_test), dtype=torch.float32)
        y_train_enc, y_test_enc, num_classes = _encode_labels(y_train, y_test)
        y_train_t = torch.as_tensor(y_train_enc, dtype=torch.long)
        y_test_t = torch.as_tensor(y_test_enc, dtype=torch.long)

        device = torch.device(device)
        probe = nn.Linear(x_train_t.shape[1], num_classes).to(device)
        optimizer = optim.Adam(probe.parameters(), lr=float(lr), weight_decay=float(wd))
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5,
            patience=max(10, int(max_epoch) // 10), min_lr=1e-4,
        )

        eff_bs = max(4, min(int(batch_size), int(x_train_t.shape[0])))
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_train_t, y_train_t),
            batch_size=eff_bs, shuffle=True, drop_last=False,
        )

        def predict_probabilities(x_tensor, y_tensor):
            probe.eval()
            chunks = []
            eval_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(x_tensor, y_tensor),
                batch_size=max(4, min(int(batch_size), int(x_tensor.shape[0]))),
                shuffle=False, drop_last=False,
            )
            with torch.no_grad():
                for xb, _ in eval_loader:
                    logits = probe(xb.to(device))
                    chunks.append(torch.softmax(logits, dim=1).cpu())
            return torch.cat(chunks).numpy()

        def accuracy(x_tensor, y_tensor):
            probs = predict_probabilities(x_tensor, y_tensor)
            return float(accuracy_score(y_tensor.numpy(), np.argmax(probs, axis=1)))

        best_metric = -1.0
        best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        for _ in range(int(max_epoch)):
            probe.train()
            epoch_losses = []
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                loss = criterion(probe(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
            scheduler.step(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
            train_acc = accuracy(x_train_t, y_train_t)
            if train_acc >= best_metric:
                best_metric = train_acc
                best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}

        probe.load_state_dict(best_state)
        train_probs = predict_probabilities(x_train_t, y_train_t)
        test_probs = predict_probabilities(x_test_t, y_test_t)
        train_acc = float(accuracy_score(y_train_t.numpy(), np.argmax(train_probs, axis=1)))
        test_acc = float(accuracy_score(y_test_t.numpy(), np.argmax(test_probs, axis=1)))
        return train_acc, test_acc, train_probs, test_probs
    finally:
        torch.set_rng_state(torch_rng_state)


def svm_eval(x_train, x_test, y_train, y_test, c_grid=None):
    """SVM downstream evaluation (same protocol as standalone UEA.py)."""
    if c_grid is None:
        c_grid = [10 ** i for i in range(-4, 5)]
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    _, counts = np.unique(y_train, return_counts=True)
    cv = int(min(5, counts.min()))
    best_c = float(c_grid[len(c_grid) // 2])
    best_score = -1.0
    if cv >= 2:
        for C in c_grid:
            clf = SVC(C=float(C), random_state=42)
            try:
                score = float(cross_val_score(clf, x_train, y_train, cv=cv).mean())
            except Exception:
                score = -1.0
            if score > best_score:
                best_score = score
                best_c = float(C)
    clf = SVC(C=best_c, random_state=42)
    clf.fit(x_train, y_train)
    return (
        float(accuracy_score(clf.predict(x_train), y_train)),
        float(accuracy_score(clf.predict(x_test), y_test)),
    )


def _probe_metrics(args, transformation, transformation_test, y_train, y_test, use_cuda):
    # Same preprocessing as CSL UEA.py and the parent project evaluation.
    scaler = RobustScaler()
    transformation = scaler.fit_transform(transformation)
    transformation_test = scaler.transform(transformation_test)

    metrics = {}
    if args.eval_method in ("linear", "both"):
        train_acc, test_acc, train_probs, test_probs = linear_probe_eval(
            transformation,
            transformation_test,
            y_train,
            y_test,
            lr=args.probe_lr,
            wd=args.probe_wd,
            batch_size=args.probe_batch_size,
            max_epoch=args.probe_epochs,
            seed=42,
            device="cuda" if use_cuda else "cpu",
        )
        metrics["linear_train_acc"] = train_acc
        metrics["linear_test_acc"] = test_acc
        y_train_enc, y_test_enc, _ = _encode_labels(y_train, y_test)
        for split, y_true, probs in (
            ("train", y_train_enc, train_probs),
            ("test", y_test_enc, test_probs),
        ):
            extra = classification_metrics_from_probs(y_true, probs)
            for metric_name, value in extra.items():
                metrics[f"linear_{split}_{metric_name}"] = value
    if args.eval_method in ("svm", "both"):
        train_acc, test_acc = svm_eval(
            transformation, transformation_test, y_train, y_test
        )
        metrics["svm_train_acc"] = train_acc
        metrics["svm_test_acc"] = test_acc
    return metrics


def _eval_tensor(values):
    if isinstance(values, torch.Tensor):
        return values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)


def moe_weighted_representation(
    model,
    scorer,
    layout,
    X,
    raw_X,
    *,
    batch_size,
    device,
    temperature=1.0,
    include_equal=False,
):
    """Compute scorer-weighted and optional equal representations on device."""
    X_t = _eval_tensor(X)
    raw_t = _eval_tensor(raw_X)
    if X_t.dim() != 3 or raw_t.dim() != 3:
        raise ValueError("MoE representation inputs must have shape (N, C, T)")
    if int(X_t.shape[0]) != int(raw_t.shape[0]):
        raise ValueError(
            "encoder and raw MoE evaluation batches must have the same rows"
        )
    if int(X_t.shape[0]) == 0:
        raise ValueError("cannot evaluate an empty dataset")

    device = torch.device(device)
    effective_batch_size = max(1, min(int(batch_size), int(X_t.shape[0])))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_t, raw_t),
        batch_size=effective_batch_size,
        shuffle=False,
        drop_last=False,
    )
    model_was_training = model.training
    scorer_was_training = scorer.training
    model.eval()
    scorer.eval()
    weighted_chunks = []
    equal_chunks = [] if include_equal else None
    try:
        with torch.no_grad():
            for xb, raw_b in loader:
                xb = xb.to(device=device, dtype=torch.float32)
                raw_b = raw_b.to(device=device, dtype=torch.float32)
                features = model(xb, optimize=None)
                logits = scorer(raw_b, apply_noise=False)
                weighted = weight_module_features(
                    features, logits, layout, temperature=float(temperature)
                )
                weighted_chunks.append(
                    nn.functional.normalize(weighted, dim=1).cpu()
                )
                if include_equal:
                    equal_chunks.append(
                        nn.functional.normalize(features, dim=1).cpu()
                    )
    finally:
        model.train(model_was_training)
        scorer.train(scorer_was_training)
    weighted = torch.cat(weighted_chunks, dim=0).numpy()
    equal = (
        torch.cat(equal_chunks, dim=0).numpy()
        if include_equal
        else None
    )
    return weighted, equal


def _weighted_moe_features(
    args,
    server,
    X_train,
    X_test,
    raw_data,
    eval_batch_size,
    use_cuda,
):
    """Run MoE encoder + scorer weighting on the model device.

    Both joint and separate MoE use the aggregated scorer and raw series for
    inference.  Module slices are scaled by ``M * softmax(logits / T)`` and
    L2-normalized before being moved to CPU for the sklearn probe.  Official
    noisy gating is disabled at inference (``scorer.eval()``).
    """
    scorer_state = getattr(server, "aggregated_scorer_state", None)
    if scorer_state is None:
        return None
    if raw_data is None or raw_data[0] is None or raw_data[1] is None:
        raise RuntimeError(
            "MoE weighted inference requires raw evaluation data; "
            "refusing to score z-normalized series"
        )
    model_device = next(server.model.parameters()).device
    if use_cuda and model_device.type != "cuda":
        raise RuntimeError(
            "MoE weighted inference requested on CUDA but global model is on "
            f"{model_device}"
        )
    device = model_device
    raw_train = _eval_tensor(raw_data[0])
    raw_test = _eval_tensor(raw_data[1])
    if raw_train.dim() != 3 or raw_test.dim() != 3:
        raise ValueError("raw MoE evaluation data must have shape (N, C, T)")

    layout = module_feature_layout(server.model)
    in_channels = int(raw_train.shape[1])
    feature_mode = str(getattr(args, "scorer_feature_mode", "meanstd")).lower()
    scorer = MoELinearModuleScorer(
        in_channels=in_channels,
        n_modules=len(layout),
        noisy_gating=bool(getattr(args, "scorer_noisy_gating", False)),
        noise_epsilon=float(getattr(args, "scorer_noise_epsilon", 1e-2)),
        noise_scale=float(getattr(args, "scorer_noise_scale", 1.0)),
        feature_mode=feature_mode,
        series_length=(int(raw_train.shape[2]) if feature_mode == "flatten" else None),
    )
    scorer.to(device)
    scorer.load_state_dict(
        {
            k: v.detach().to(device=device)
            for k, v in scorer_state.items()
        }
    )
    scorer.eval()

    temperature = float(getattr(args, "scorer_temperature", 1.0))
    weighted_train, equal_train = moe_weighted_representation(
        server.model,
        scorer,
        layout,
        X_train,
        raw_train,
        batch_size=eval_batch_size,
        device=device,
        temperature=temperature,
        include_equal=True,
    )
    weighted_test, equal_test = moe_weighted_representation(
        server.model,
        scorer,
        layout,
        X_test,
        raw_test,
        batch_size=eval_batch_size,
        device=device,
        temperature=temperature,
        include_equal=True,
    )
    return weighted_train, weighted_test, equal_train, equal_test


def evaluate_global_model(args, server, data, use_cuda, raw_data=None):
    X_train, y_train, X_test, y_test = data
    eval_batch_size = max(1, int(getattr(args, "eval_batch_size", 16)))
    # Global eval enables all distance modules.  Every MoE run weights module
    # features with the aggregated scorer's softmax scores; equal-weight
    # metrics are retained only as auxiliary *_equal columns.
    if server.profile is not None:
        apply_active_modules(
            server.model,
            [stat.module.index for stat in server.profile.stats],
        )
    scorer_state = getattr(server, "aggregated_scorer_state", None)
    uses_weighted_eval = bool(
        getattr(server, "uses_client_moe_scores", False)
        or scorer_state is not None
    )
    if uses_weighted_eval:
        if scorer_state is None:
            raise RuntimeError(
                "MoE global evaluation requires an aggregated scorer; "
                "equal-weight concatenation is disabled"
            )
        weighted = _weighted_moe_features(
            args,
            server,
            X_train,
            X_test,
            raw_data,
            eval_batch_size,
            use_cuda,
        )
        weighted_train, weighted_test, equal_train, equal_test = weighted
        weighted_metrics = _probe_metrics(
            args, weighted_train, weighted_test, y_train, y_test, use_cuda
        )
        equal_metrics = _probe_metrics(
            args, equal_train, equal_test, y_train, y_test, use_cuda
        )
        metrics = dict(weighted_metrics)
        for key, value in equal_metrics.items():
            metrics[f"{key}_equal"] = value
        metrics["weighted_eval"] = 1
        return metrics

    transformation = server.transform(
        X_train, result_type="numpy", normalize=True, batch_size=eval_batch_size
    )
    transformation_test = server.transform(
        X_test, result_type="numpy", normalize=True, batch_size=eval_batch_size
    )
    return _probe_metrics(
        args, transformation, transformation_test, y_train, y_test, use_cuda
    )


def format_metrics(metrics):
    if not metrics:
        return "eval=skipped"
    parts = []
    if "linear_test_acc" in metrics:
        parts.append(
            f"linear_probe train_acc={metrics['linear_train_acc']:.4f} "
            f"test_acc={metrics['linear_test_acc']:.4f} "
            f"auc_roc={metrics['linear_test_auc_roc']:.4f} "
            f"f1={metrics['linear_test_f1']:.4f} "
            f"auc_pr={metrics['linear_test_auc_pr']:.4f} "
            f"map={metrics['linear_test_map']:.4f}"
        )
    if "svm_test_acc" in metrics:
        parts.append(
            f"svm train={metrics['svm_train_acc']:.4f} "
            f"test={metrics['svm_test_acc']:.4f}"
        )
    if "weighted_eval" in metrics:
        extra = f"weighted_eval={int(metrics['weighted_eval'])}"
        if "linear_test_acc_equal" in metrics:
            extra += f" equal_test_acc={metrics['linear_test_acc_equal']:.4f}"
        parts.append(extra)
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Distance-module memory profiling & per-client pruning
# ---------------------------------------------------------------------------

def parse_memory_budgets(spec, num_clients):
    """Parse scalar or per-client GB budgets into bytes (None disables pruning)."""
    if spec is None:
        return [None] * num_clients
    raw = [part.strip() for part in str(spec).split(",") if part.strip()]
    if len(raw) not in (1, num_clients):
        raise ValueError(
            f"--memory-budget expects 1 value or {num_clients} comma-separated "
            f"values, got {spec!r}"
        )
    values = [float(part) for part in raw]
    if any(value <= 0 for value in values):
        raise ValueError("--memory-budget values must be positive (used as GB)")
    if len(values) == 1:
        values *= num_clients
    return [int(round(value * 1024 ** 3)) for value in values]


def print_memory_profile(profile: ModuleMemoryProfile, batch_size: int):
    estimated_full = profile.estimated_peak_bytes(
        [module.index for module in profile.modules]
    )
    print(
        f"[profile] distance-module peaks on reference batch={batch_size} "
        f"(measured_full_step_peak={profile.full_step_peak_bytes / MB:.2f} MB, "
        f"mast_estimated_full_peak={estimated_full / MB:.2f} MB, "
        f"pre_forward={profile.pre_forward_bytes / MB:.2f} MB)",
        flush=True,
    )
    print(
        f"{'dist':<10} {'length':>6} {'num_sh':>6} "
        f"{'fwd_peak_MB':>12} {'bwd_peak_MB':>12} "
        f"{'retain_MB':>10} {'param_MB':>9}",
        flush=True,
    )
    for stat in profile.stats:
        module = stat.module
        print(
            f"{module.dist_type:<10} {module.length:>6} {module.num_shapelets:>6} "
            f"{stat.forward_peak_bytes / MB:>12.3f} "
            f"{stat.backward_peak_bytes / MB:>12.3f} "
            f"{stat.retained_bytes / MB:>10.2f} "
            f"{stat.param_bytes / MB:>9.4f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# CLI / main training loop
# ---------------------------------------------------------------------------
def build_fedavg_checkpoint(server, clients, shapelets_size_and_len, n_channels, num_classes, args):
    checkpoint = {
        "state_dict": {
            k: v.detach().cpu() for k, v in server.model.state_dict().items()
        },
        "shapelets_size_and_len": shapelets_size_and_len,
        "in_channels": int(n_channels),
        "num_classes": int(num_classes),
        "args": vars(args),
    }
    if server.aggregated_scorer_state is not None:
        checkpoint["aggregated_scorer_state"] = {
            k: v.detach().cpu()
            for k, v in server.aggregated_scorer_state.items()
        }
        checkpoint["client_scorer_states"] = [
            {
                k: v.detach().cpu()
                for k, v in client.scorer_state_dict().items()
            }
            for client in clients
            if client.scorer_state_dict() is not None
        ]
    return checkpoint


def save_round_checkpoint(save_dir, round_idx, checkpoint) -> None:
    round_dir = os.path.join(save_dir, "rounds")
    os.makedirs(round_dir, exist_ok=True)
    path = os.path.join(round_dir, f"round_{int(round_idx):03d}.pt")
    torch.save(checkpoint, path)
    print(f"[save] wrote {path}", flush=True)


def save_memory_profile(profile: ModuleMemoryProfile, path) -> None:
    payload = {
        "pre_forward_bytes": int(profile.pre_forward_bytes),
        "full_step_peak_bytes": int(profile.full_step_peak_bytes),
        "stats": [
            {
                "index": int(stat.module.index),
                "dist_type": str(stat.module.dist_type),
                "length": int(stat.module.length),
                "num_shapelets": int(stat.module.num_shapelets),
                "block_index": int(stat.module.block_index),
                "forward_peak_bytes": int(stat.forward_peak_bytes),
                "backward_peak_bytes": int(stat.backward_peak_bytes),
                "retained_bytes": int(stat.retained_bytes),
                "param_bytes": int(stat.param_bytes),
            }
            for stat in profile.stats
        ],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_memory_profile(path) -> ModuleMemoryProfile:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    from distance_module import DistanceModule, ModuleMemoryStat
    stats = tuple(
        ModuleMemoryStat(
            module=DistanceModule(
                index=int(item["index"]),
                dist_type=str(item["dist_type"]),
                length=int(item["length"]),
                num_shapelets=int(item["num_shapelets"]),
                block_index=int(item["block_index"]),
            ),
            forward_peak_bytes=int(item["forward_peak_bytes"]),
            backward_peak_bytes=int(item["backward_peak_bytes"]),
            retained_bytes=int(item["retained_bytes"]),
            param_bytes=int(item["param_bytes"]),
        )
        for item in payload["stats"]
    )
    return ModuleMemoryProfile(
        stats=stats,
        full_step_peak_bytes=int(payload.get("full_step_peak_bytes", 0)),
        pre_forward_bytes=int(payload["pre_forward_bytes"]),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Pure FedAvg training for standalone CSL (UEA classification)"
    )
    parser.add_argument("dataset", help="UEA dataset name")
    parser.add_argument("--dataset-path", default="./Multivariate_ts")
    parser.add_argument("-s", "--seed", default=42, type=int, help="random seed")

    # CSL local-objective hyperparameters (same names/defaults as UEA.py).
    parser.add_argument("-T", "--temperature", default=0.1, type=float, help="InfoNCE temperature")
    parser.add_argument("-l", "--lmd", default=1e-2, type=float, help="multi-scale alignment weight (CCA)")
    parser.add_argument("-ls", "--lmd-s", dest="lmd_s", default=1.0, type=float, help="SDL weight")
    parser.add_argument("-a", "--cov-alpha", dest="cov_alpha", default=0.5, type=float,
                        help="CSL covariance matrix decay (legacy UEA.py --alpha)")
    parser.add_argument("-d", "--dist-measure", default="mix", type=str,
                        choices=["mix", "euclidean", "cosine", "cross-correlation"])
    parser.add_argument("--num-shapelets", default=40, type=int,
                        help="number of shapelets per length scale")
    parser.add_argument("-r", "--resize", default=0, type=int,
                        help="resize series length (0 = keep original)")
    parser.add_argument("-b", "--batch-size", default=8, type=int,
                        help="local client batch size")
    parser.add_argument("--lr", default=0.01, type=float, help="local SGD learning rate")
    parser.add_argument("--wd", default=0.0, type=float,
                        help="local SGD weight decay (pure FedAvg baseline: 0)")
    parser.add_argument("--momentum", default=0.0, type=float,
                        help="local SGD momentum (pure FedAvg baseline: 0)")

    # Federated settings.
    parser.add_argument("--num-clients", default=3, type=int)
    parser.add_argument("--rounds", default=200, type=int, help="number of FedAvg rounds")
    parser.add_argument("--start-round", dest="start_round", default=1, type=int,
                        help="first round to execute (use with --resume-from to continue training)")
    parser.add_argument("--resume-from", dest="resume_from", default=None,
                        help="checkpoint path whose model/global state initializes training")
    parser.add_argument("--local-epochs", default=1, type=int,
                        help="local CSL epochs per client per round")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="early stop when smoothed round loss has not improved for "
                             "N rounds; 0 disables early stopping")
    parser.add_argument("--early-stop-window", type=int, default=10,
                        help="moving-average window (rounds) for early-stop loss")
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4,
                        help="minimum smoothed-loss improvement to reset early-stop patience")
    parser.add_argument("--stop-if-r10-not-above-r0", action="store_true",
                        help="stop after round 10 if linear test Acc has not exceeded "
                             "the round-0 linear test Acc")
    parser.add_argument("--frac", default=1.0, type=float,
                        help="fraction of clients sampled each round")
    parser.add_argument("--partition", default="dirichlet", choices=["dirichlet", "iid"],
                        help="client data partition (default label-skew Dirichlet)")
    parser.add_argument("--dirichlet-alpha", dest="dirichlet_alpha", default=0.1, type=float,
                        help="Dirichlet concentration for non-IID partition")
    parser.add_argument("--min-client-samples", dest="min_client_samples", default=2, type=int,
                        help="minimum samples per client (must be >= 2 for BatchNorm)")

    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--memory-profile-json", dest="memory_profile_json", default=None,
                        help="optional cached ModuleMemoryProfile JSON (allows pruning on CPU "
                             "without re-running CUDA profiling)")

    # Distance-module memory constraint & pruning.
    parser.add_argument("--memory-budget", default=None,
                        help="per-client GPU memory budget in GB (scalar, or "
                             "comma-separated list with one value per client); "
                             "None disables pruning")
    parser.add_argument("--disable-live-memory-profile", action="store_true",
                        help="disable the high-frequency CUDA memory sampler and "
                             "official allocator history during batch training")
    parser.add_argument("--value-algorithm", "--prune-strategy", dest="value_algorithm",
                        default="large_memory_first",
                        choices=ALL_PRUNING_ALGORITHMS,
                        help="distance-module pruning algorithm used by the server "
                             "to choose each client's pruned submodel")
    parser.add_argument("--scorer-lr", dest="scorer_lr", default=0.1, type=float,
                        help="SGD learning rate of the client-local MoE linear scorer")
    parser.add_argument("--scorer-epochs", dest="scorer_epochs", default=5, type=int,
                        help="local epochs used to fit the MoE scorer after each CSL update")
    parser.add_argument("--scorer-joint", dest="scorer_joint",
                        action="store_true",
                        help="jointly train the MoE scorer by weighting module "
                             "features with softmax scores during local CSL; "
                             "skips the separate utility regression")
    parser.add_argument("--scorer-temperature", dest="scorer_temperature",
                        default=1.0, type=float,
                        help="softmax temperature for joint MoE feature weighting")
    parser.add_argument("--scorer-load-balance-weight", dest="scorer_load_balance_weight",
                        default=0.0, type=float,
                        help="weight of the Switch Transformer auxiliary load-balancing "
                             "loss M * sum_i f_i P_i during joint training "
                             "(0 disables; standard coefficient is 0.01)")
    parser.add_argument("--scorer-raw-input", dest="scorer_raw_input",
                        action="store_true",
                        help="MoE scorer uses raw (not z-normalized) series; "
                             "kept for backward compatibility because MoE "
                             "scoring now always uses raw input")
    parser.add_argument("--scorer-feature-mode", dest="scorer_feature_mode",
                        default="meanstd", choices=["meanstd", "flatten", "cnn"],
                        help="MoE scorer input features: meanstd = pooled channel "
                             "mean/std (2*C); flatten = flattened C*T series vector "
                             "passed through Linear; cnn = small 1D CNN + adaptive "
                             "average pooling + Linear")
    parser.add_argument("--scorer-entropy-weight", dest="scorer_entropy_weight",
                        default=0.01, type=float,
                        help="entropy bonus weight when fitting the MoE scorer")
    parser.add_argument("--scorer-noisy-gating", dest="scorer_noisy_gating",
                        action="store_true",
                        help="enable official MoE learned noise on scorer logits: "
                             "N(0,1) * (softplus(x W_noise) + noise_epsilon)")
    parser.add_argument("--scorer-noise-epsilon", dest="scorer_noise_epsilon",
                        default=1e-2, type=float,
                        help="official tensor2tensor noise_epsilon floor on the "
                             "learned noise stddev (default 1e-2)")
    parser.add_argument("--scorer-noise-scale", dest="scorer_noise_scale",
                        default=1.0, type=float,
                        help="multiplier on official MoE noise stddev; "
                             "1.0 keeps Shazeer/tensor2tensor intensity")

    # Evaluation settings.
    parser.add_argument("--eval-method", default="linear",
                        choices=["linear", "svm", "both", "none"],
                        help="downstream evaluation protocol (default frozen linear probe)")
    parser.add_argument("--eval-batch-size", dest="eval_batch_size", default=16, type=int,
                        help="batch size for global evaluation transforms (default 16)")
    parser.add_argument("--eval-every", default=10, type=int,
                        help="evaluate every N rounds (0 = only final round)")
    parser.add_argument("--eval-first-rounds", type=int, default=0,
                        help="also evaluate every round <= N (e.g. 5 adds rounds 1..5)")
    parser.add_argument("--probe-lr", default=1e-3, type=float)
    parser.add_argument("--probe-wd", default=1e-4, type=float)
    parser.add_argument("--probe-epochs", default=200, type=int)
    parser.add_argument("--probe-batch-size", default=256, type=int)

    parser.add_argument("--save-dir", default=None,
                        help="optional directory for metrics.csv / config / final model")
    parser.add_argument("--resume-metrics-from", dest="resume_metrics_from", default=None,
                        help="existing metrics.csv whose completed rows are copied before "
                             "appending resumed rounds")
    parser.add_argument("--save-every-round", action="store_true",
                        help="save a complete checkpoint after every completed round")
    parser.add_argument("--save-every", dest="save_every", default=0, type=int,
                        help="also save round checkpoints every N rounds "
                             "(0 = only the final fedavg_model.pt)")

    # Ablation switches (defaults preserve the original standalone CSL FedAvg).
    parser.add_argument("--loss-base-weight", dest="loss_base_weight", default=1.0, type=float,
                        help="multiplier for the base (full-feature) InfoNCE loss")
    parser.add_argument("--loss-scale-weight", dest="loss_scale_weight", default=1.0, type=float,
                        help="multiplier for the per-scale InfoNCE losses")
    parser.add_argument("--client-state-mode", dest="client_state_mode",
                        choices=["sync", "persistent"], default="sync",
                        help="sync: load server state into each client every round (standard FedAvg); "
                             "persistent: keep each client's local model across rounds")
    parser.add_argument("--optimizer-mode", dest="optimizer_mode",
                        choices=["per_round", "persistent"], default="per_round",
                        help="per_round: new SGD each local_train call; persistent: reuse optimizer (keeps momentum state)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    if args.start_round < 1 or args.start_round > args.rounds:
        raise ValueError("--start-round must be in [1, rounds]")
    if args.start_round > 1 and not args.resume_from:
        raise ValueError("--start-round > 1 requires --resume-from")
    if args.local_epochs < 1:
        raise ValueError("--local-epochs must be >= 1")
    if args.early_stop_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if args.early_stop_window < 1:
        raise ValueError("--early-stop-window must be >= 1")
    if args.stop_if_r10_not_above_r0:
        if args.rounds < 10:
            raise ValueError("--stop-if-r10-not-above-r0 requires --rounds >= 10")
        if args.eval_method == "none":
            raise ValueError("--stop-if-r10-not-above-r0 requires evaluation")
        if args.eval_every <= 0 or 10 % args.eval_every != 0:
            raise ValueError("--stop-if-r10-not-above-r0 requires --eval-every dividing 10")
    if args.eval_first_rounds < 0:
        raise ValueError("--eval-first-rounds must be >= 0")
    if args.save_every < 0:
        raise ValueError("--save-every must be >= 0")
    if args.save_every > 0 and not args.save_dir:
        raise ValueError("--save-every requires --save-dir")
    if args.num_clients < 1:
        raise ValueError("--num-clients must be >= 1")
    if not (0.0 < args.frac <= 1.0):
        raise ValueError("--frac must be in (0, 1]")
    if args.partition == "dirichlet" and args.dirichlet_alpha <= 0:
        raise ValueError("--dirichlet-alpha must be > 0")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2 (BatchNorm requires batch size >= 2)")
    if args.min_client_samples < 2:
        raise ValueError("--min-client-samples must be >= 2 (BatchNorm requires batch size >= 2)")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if args.device == "cpu":
        use_cuda = False
    elif args.device == "cuda":
        use_cuda = True
    else:
        use_cuda = torch.cuda.is_available()

    client_budgets = parse_memory_budgets(args.memory_budget, args.num_clients)
    if (
        any(budget is not None for budget in client_budgets)
        and not use_cuda
        and args.memory_profile_json is None
    ):
        raise RuntimeError(
            "--memory-budget requires CUDA unless --memory-profile-json is provided: "
            "distance-module memory profiling is CUDA-only"
        )

    if args.wd != 0.0 or args.momentum != 0.0:
        print(
            "[warn] Pure FedAvg protocol expects --wd 0 and --momentum 0 "
            f"(got wd={args.wd}, momentum={args.momentum}).",
            flush=True,
        )
    if args.scorer_lr <= 0:
        raise ValueError("--scorer-lr must be positive")
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be >= 1")
    if args.scorer_epochs < 1:
        raise ValueError("--scorer-epochs must be >= 1")
    if args.scorer_entropy_weight < 0:
        raise ValueError("--scorer-entropy-weight must be >= 0")
    if args.scorer_noise_epsilon <= 0:
        raise ValueError("--scorer-noise-epsilon must be > 0")
    if args.scorer_noise_scale <= 0:
        raise ValueError("--scorer-noise-scale must be > 0")
    if args.scorer_noisy_gating and args.value_algorithm not in MOE_VALUE_ALGORITHMS:
        raise ValueError("--scorer-noisy-gating requires a MoE value algorithm")
    if args.scorer_joint and args.value_algorithm not in MOE_VALUE_ALGORITHMS:
        raise ValueError("--scorer-joint requires a MoE value algorithm")
    if args.scorer_temperature <= 0:
        raise ValueError("--scorer-temperature must be > 0")
    if args.scorer_load_balance_weight < 0:
        raise ValueError("--scorer-load-balance-weight must be >= 0")
    if args.scorer_load_balance_weight > 0 and not args.scorer_joint:
        raise ValueError("--scorer-load-balance-weight requires --scorer-joint")
    if (
        args.scorer_raw_input
        and args.value_algorithm not in MOE_VALUE_ALGORITHMS
    ):
        raise ValueError("--scorer-raw-input requires a MoE value algorithm")
    if args.value_algorithm in MOE_VALUE_ALGORITHMS:
        args.scorer_raw_input = True
    if args.value_algorithm in MOE_VALUE_ALGORITHMS and args.memory_budget is None:
        raise ValueError(f"--value-algorithm {args.value_algorithm} requires --memory-budget")

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    X_train, y_train, X_test, y_test = TSC_multivariate_data_loader(
        args.dataset_path, args.dataset
    )
    X_train_raw = np.asarray(X_train, dtype=np.float32).copy()
    X_test_raw = np.asarray(X_test, dtype=np.float32).copy()
    X_train = z_normalize(X_train).astype(np.float32)
    X_test = z_normalize(X_test).astype(np.float32)

    if args.resize > 0:
        reset_seed = args.seed
        X_train = tsaug.Resize(size=args.resize, seed=reset_seed).augment(
            X_train.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_test = tsaug.Resize(size=args.resize, seed=reset_seed).augment(
            X_test.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_train_raw = tsaug.Resize(size=args.resize, seed=reset_seed).augment(
            X_train_raw.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_test_raw = tsaug.Resize(size=args.resize, seed=reset_seed).augment(
            X_test_raw.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)

    num_classes = int(len(set(y_train.tolist())))
    n_ts, n_channels, len_ts = X_train.shape
    shapelets_size_and_len = {
        int(i): int(args.num_shapelets)
        for i in np.linspace(
            min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int
        )
    }

    partitions = build_client_partitions(y_train, args, rng)

    print(
        f"[config] dataset={args.dataset} n_train={n_ts} channels={n_channels} "
        f"len={len_ts} classes={num_classes}",
        flush=True,
    )
    print(
        f"[config] pure FedAvg: clients={args.num_clients} rounds={args.rounds} "
        f"local_epochs={args.local_epochs} frac={args.frac} "
        f"partition={args.partition}"
        + (f"(alpha={args.dirichlet_alpha})" if args.partition == "dirichlet" else "")
        + f" lr={args.lr} wd={args.wd} momentum={args.momentum} "
        f"batch_size={args.batch_size} dist_measure={args.dist_measure} "
        f"value_algorithm={args.value_algorithm}",
        flush=True,
    )
    print(
        f"[config] CSL local objective: T={args.temperature} lmd={args.lmd} "
        f"lmd_s={args.lmd_s} cov_alpha={args.cov_alpha} "
        f"shapelets={shapelets_size_and_len}",
        flush=True,
    )
    for cid, idcs in enumerate(partitions):
        counts = np.bincount(y_train[idcs].astype(np.int64), minlength=num_classes)
        print(
            f"[data] client {cid}: n={len(idcs)} class_counts={counts.tolist()}",
            flush=True,
        )

    def make_csl():
        return LearningShapeletsCL(
            shapelets_size_and_len=shapelets_size_and_len,
            in_channels=n_channels,
            num_classes=num_classes,
            loss_func=nn.CrossEntropyLoss(),
            to_cuda=use_cuda,
            verbose=0,
            dist_measure=args.dist_measure,
            l3=args.lmd,
            l4=args.lmd_s,
            T=args.temperature,
            alpha=args.cov_alpha,
            is_ddp=False,
            checkpoint=False,
            seed=args.seed,
            base_loss_weight=args.loss_base_weight,
            scale_loss_weight=args.loss_scale_weight,
        )

    memory_profile = None
    profile_batch_size = min(args.batch_size, len(X_train))
    if args.memory_profile_json is not None:
        memory_profile = load_memory_profile(args.memory_profile_json)
        print(
            f"[profile] loaded cached profile from {args.memory_profile_json}",
            flush=True,
        )
        print_memory_profile(memory_profile, profile_batch_size)
    elif use_cuda:
        with preserve_rng_state():
            profile_csl = make_csl()
            profile_batch = torch.as_tensor(
                X_train[:profile_batch_size], dtype=torch.float32
            )
            memory_profile = profile_distance_module_memory(profile_csl, profile_batch)
            del profile_csl
            torch.cuda.empty_cache()
        print_memory_profile(memory_profile, profile_batch_size)
    else:
        print(
            "[profile] CUDA unavailable; distance-module memory profiling skipped",
            flush=True,
        )

    server = FedAvgServer(
        make_csl(),
        memory_profile=memory_profile,
        client_budgets=client_budgets,
        value_algorithm=args.value_algorithm,
        seed=args.seed,
    )
    n_modules = len(list_distance_modules(server.model))
    use_moe_scorer = args.value_algorithm in MOE_VALUE_ALGORITHMS
    if use_moe_scorer:
        print(
            f"[moe_scorer] enabled: n_modules={n_modules} "
            f"in_channels={n_channels} aggregate=yes redispatch=no "
            f"global_eval_weighting=aggregated_clean_softmax "
            f"noisy_gating={bool(args.scorer_noisy_gating)} "
            f"noise_epsilon={args.scorer_noise_epsilon} "
            f"noise_scale={args.scorer_noise_scale} "
            f"joint={bool(args.scorer_joint)} "
            f"temperature={args.scorer_temperature} "
            f"load_balance_weight={args.scorer_load_balance_weight} "
            f"raw_input={bool(args.scorer_raw_input)} "
            f"feature_mode={args.scorer_feature_mode}",
            flush=True,
        )

    def make_client_scorer():
        if not use_moe_scorer:
            return None
        scorer = MoELinearModuleScorer(
            in_channels=n_channels,
            n_modules=n_modules,
            noisy_gating=bool(args.scorer_noisy_gating),
            noise_epsilon=float(args.scorer_noise_epsilon),
            noise_scale=float(args.scorer_noise_scale),
            feature_mode=str(args.scorer_feature_mode),
            series_length=(int(len_ts) if args.scorer_feature_mode == "flatten" else None),
        )
        if use_cuda:
            scorer = scorer.cuda()
        return scorer

    clients = [
        FedAvgClient(
            client_id=cid,
            X=X_train[idcs],
            y=y_train[idcs],
            csl=make_csl(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.wd,
            persistent_optimizer=(args.optimizer_mode == "persistent"),
            moe_scorer=make_client_scorer(),
            scorer_lr=args.scorer_lr,
            scorer_epochs=args.scorer_epochs,
            scorer_entropy_weight=args.scorer_entropy_weight,
            scorer_joint=bool(args.scorer_joint),
            scorer_temperature=float(args.scorer_temperature),
            scorer_load_balance_weight=float(args.scorer_load_balance_weight),
            scorer_raw_input=bool(args.scorer_raw_input),
            raw_X=(X_train_raw[idcs] if use_moe_scorer else None),
        )
        for cid, idcs in enumerate(partitions)
    ]

    if args.resume_from:
        resume_checkpoint = torch.load(
            args.resume_from, map_location="cpu", weights_only=False
        )
        if "state_dict" not in resume_checkpoint:
            raise ValueError(f"resume checkpoint has no state_dict: {args.resume_from}")
        resumed_shapelets = {
            int(k): int(v)
            for k, v in resume_checkpoint.get(
                "shapelets_size_and_len", shapelets_size_and_len
            ).items()
        }
        if resumed_shapelets != shapelets_size_and_len:
            raise ValueError(
                "resume checkpoint shapelets mismatch: "
                f"{resumed_shapelets} != {shapelets_size_and_len}"
            )
        server.model.load_state_dict(resume_checkpoint["state_dict"])
        if (
            use_moe_scorer
            and resume_checkpoint.get("aggregated_scorer_state") is not None
        ):
            server.aggregated_scorer_state = {
                k: v.detach().clone()
                for k, v in resume_checkpoint["aggregated_scorer_state"].items()
            }
        resumed_client_scorers = resume_checkpoint.get("client_scorer_states") or []
        if use_moe_scorer and len(resumed_client_scorers) == len(clients):
            for client, scorer_state in zip(clients, resumed_client_scorers):
                client.moe_scorer.load_state_dict(scorer_state)
        print(
            f"[resume] loaded {args.resume_from}; starting at round {args.start_round}",
            flush=True,
        )

    if use_moe_scorer and server.aggregated_scorer_state is None:
        server.aggregate_moe_scorers(
            [client.scorer_state_dict() for client in clients],
            [client.n_samples for client in clients],
        )

    save_dir = args.save_dir
    metrics_fh = None
    metrics_writer = None
    fieldnames = [
        "round",
        "avg_loss",
        "linear_train_acc",
        "linear_test_acc",
        "linear_train_auc_roc",
        "linear_test_auc_roc",
        "linear_train_f1",
        "linear_test_f1",
        "linear_train_auc_pr",
        "linear_test_auc_pr",
        "linear_train_map",
        "linear_test_map",
        "svm_train_acc",
        "svm_test_acc",
        "weighted_eval",
        "linear_train_acc_equal",
        "linear_test_acc_equal",
        "linear_train_auc_roc_equal",
        "linear_test_auc_roc_equal",
        "linear_train_f1_equal",
        "linear_test_f1_equal",
        "linear_train_auc_pr_equal",
        "linear_test_auc_pr_equal",
        "linear_train_map_equal",
        "linear_test_map_equal",
        "svm_train_acc_equal",
        "svm_test_acc_equal",
    ]
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(vars(args), fh, indent=2)
        metrics_path = os.path.join(save_dir, "metrics.csv")
        metrics_fh = open(metrics_path, "w", newline="", encoding="utf-8")
        metrics_writer = csv.DictWriter(metrics_fh, fieldnames=fieldnames)
        metrics_writer.writeheader()
        if args.resume_metrics_from:
            if not os.path.exists(args.resume_metrics_from):
                raise FileNotFoundError(args.resume_metrics_from)
            with open(args.resume_metrics_from, newline="", encoding="utf-8") as src:
                for row in csv.DictReader(src):
                    metrics_writer.writerow(
                        {key: row.get(key, "") for key in fieldnames}
                    )
        metrics_fh.flush()

    def record_metrics(round_idx, avg_loss, metrics):
        row = {"round": round_idx, "avg_loss": avg_loss}
        for key in fieldnames[2:]:
            row[key] = metrics.get(key, "")
        if metrics_writer is not None:
            metrics_writer.writerow(row)
            metrics_fh.flush()

    data = (X_train, y_train, X_test, y_test)
    raw_data = (X_train_raw, X_test_raw)
    last_metrics = {}
    last_loss = float("nan")
    loss_history = []
    best_smoothed_loss = float("inf")
    bad_rounds = 0
    stopped_round = None
    memory_device = torch.cuda.current_device() if use_cuda else None
    live_memory_profile = (
        use_cuda and save_dir and not args.disable_live_memory_profile
    )
    memory_sampler = None
    if live_memory_profile:
        memory_sampler = CudaMemoryProfileSampler(
            os.path.join(save_dir, "cuda_profile.csv"),
            interval_s=0.004,
            device_index=memory_device,
        )
    official_memory_enabled = False
    if live_memory_profile:
        official_memory_enabled = _start_official_memory_history(memory_device)
    try:
        # Initial evaluation (round 0), mirroring standalone UEA.py epoch 0.
        round0_linear_acc = None
        if args.eval_method != "none" and args.start_round == 1:
            last_metrics = evaluate_global_model(args, server, data, use_cuda, raw_data=raw_data)
            print(f"[eval round 0] {format_metrics(last_metrics)}", flush=True)
            record_metrics(0, "", last_metrics)
            if "linear_test_acc" in last_metrics:
                round0_linear_acc = float(last_metrics["linear_test_acc"])
        if save_dir and args.save_every > 0:
            save_round_checkpoint(
                save_dir,
                0,
                build_fedavg_checkpoint(
                    server, clients, shapelets_size_and_len, n_channels, num_classes, args
                ),
            )

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        if memory_sampler is not None:
            memory_sampler.update_context(
                phase="idle",
                round=int(args.start_round),
                client=-1,
                round_progress=0.0,
                budget_bytes=None,
                est_peak_bytes=None,
            )
            memory_sampler.start()

        num_selected = max(1, int(round(args.frac * args.num_clients)))
        num_selected = min(num_selected, args.num_clients)

        for round_idx in range(args.start_round, args.rounds + 1):
            if args.frac >= 1.0:
                selected = list(range(args.num_clients))
            else:
                selected = sorted(
                    int(c) for c in rng.choice(args.num_clients, size=num_selected, replace=False)
                )
            client_count = max(1, len(selected))
            if memory_sampler is not None:
                memory_sampler.update_context(
                    phase="idle",
                    round=round_idx,
                    client=-1,
                    client_pos=0,
                    client_count=client_count,
                    round_progress=0.0,
                    local_epoch=0,
                    batch_progress=0.0,
                    budget_bytes=None,
                    est_peak_bytes=None,
                )

            global_state = {
                k: v.detach().clone() for k, v in server.model.state_dict().items()
            }

            # MoE scorer: each client scores its local series first; the
            # logits become this round's knapsack values.  Scorer weights stay
            # local and are never overwritten by the aggregated copy.
            if server.uses_client_moe_scores:
                client_moe_logits = [
                    clients[cid].score_modules(args.batch_size) for cid in selected
                ]
                server.set_round_moe_logits(selected, client_moe_logits)

            # Server dynamically decides each client's pruned submodel slots
            # for this round and dispatches them (joint plan when supported).
            dispatch_masks = server.plan_round(selected, round_idx)

            local_states = []
            local_counts = []
            local_losses = []
            local_scores = []
            local_scorer_states = []
            for pos, cid in enumerate(selected):
                client = clients[cid]
                active_mask = dispatch_masks.get(cid)
                client_budget = server.client_budgets[cid]
                est_peak = None
                if server.profile is not None and active_mask is not None:
                    est_peak = server.profile.estimated_peak_bytes(active_mask)
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats()
                if memory_sampler is not None:
                    memory_sampler.update_context(
                        phase="train",
                        round=round_idx,
                        client=cid,
                        client_pos=pos,
                        client_count=client_count,
                        round_progress=pos / client_count,
                        local_epoch=0,
                        batch_progress=0.0,
                        budget_bytes=client_budget,
                        est_peak_bytes=est_peak,
                    )

                progress_callback = None
                if memory_sampler is not None:
                    def progress_callback(
                        epoch,
                        batch_idx,
                        n_batches,
                        *,
                        _round=round_idx,
                        _cid=cid,
                        _pos=pos,
                        _count=client_count,
                    ):
                        batch_frac = (
                            batch_idx / n_batches if n_batches else 1.0
                        )
                        batch_frac = max(0.0, min(1.0, float(batch_frac)))
                        client_frac = (
                            (epoch + batch_frac) / max(1, args.local_epochs)
                        )
                        client_frac = max(0.0, min(1.0, client_frac))
                        memory_sampler.update_context(
                            round=_round,
                            client=_cid,
                            client_pos=_pos,
                            client_count=_count,
                            round_progress=max(
                                0.0, min(1.0, (_pos + client_frac) / _count)
                            ),
                            local_epoch=epoch + 1,
                            batch_progress=batch_frac,
                        )

                state, loss, scores, scorer_state = client.local_train(
                    global_state,
                    dispatch_masks[cid],
                    local_epochs=args.local_epochs,
                    batch_size=args.batch_size,
                    round_idx=round_idx,
                    collect_module_scores=server.requires_client_scores,
                    sync_client_state=(args.client_state_mode == "sync"),
                    progress_callback=progress_callback,
                )
                if memory_sampler is not None:
                    memory_sampler.update_context(
                        phase="train",
                        round=round_idx,
                        client=cid,
                        client_pos=pos,
                        client_count=client_count,
                        round_progress=(pos + 1) / client_count,
                        local_epoch=args.local_epochs,
                        batch_progress=1.0,
                        budget_bytes=client_budget,
                        est_peak_bytes=est_peak,
                    )
                if use_cuda:
                    _log_cuda_memory(
                        round_idx,
                        cid,
                        budget_bytes=client_budget,
                        est_peak_bytes=est_peak,
                    )
                if memory_sampler is not None:
                    memory_sampler.update_context(
                        phase="server",
                        budget_bytes=None,
                        est_peak_bytes=None,
                    )
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats()
                local_states.append(state)
                local_counts.append(client.n_samples)
                local_losses.append(loss)
                local_scores.append(scores)
                local_scorer_states.append(scorer_state)

            server.observe_round(
                round_idx,
                [dispatch_masks[cid] for cid in selected],
                local_scores,
                local_counts,
                client_ids=selected,
            )

            # Pure FedAvg server step: weighted averaging matched slot-by-slot
            # 1-to-1 to each distance module's index.
            aggregated = server.aggregate(
                local_states,
                local_counts,
                [dispatch_masks[cid] for cid in selected],
                global_state,
            )
            server.model.load_state_dict(aggregated)
            if server.uses_client_moe_scores:
                server.aggregate_moe_scorers(local_scorer_states, local_counts)

            if save_dir and args.save_every_round:
                round_path = os.path.join(
                    save_dir, f"fedavg_model_round_{round_idx:02d}.pt"
                )
                torch.save(
                    build_fedavg_checkpoint(
                        server,
                        clients,
                        shapelets_size_and_len,
                        n_channels,
                        num_classes,
                        args,
                    ),
                    round_path,
                )
                print(f"[save] wrote {round_path}", flush=True)

            total_count = float(sum(local_counts))
            last_loss = float(
                sum(l * n for l, n in zip(local_losses, local_counts)) / total_count
            )
            smoothed_loss = None
            if args.early_stop_patience > 0:
                loss_history.append(last_loss)
                if len(loss_history) >= args.early_stop_window:
                    smoothed_loss = float(
                        np.mean(loss_history[-args.early_stop_window:])
                    )
                    if smoothed_loss < best_smoothed_loss - args.early_stop_min_delta:
                        best_smoothed_loss = smoothed_loss
                        bad_rounds = 0
                    else:
                        bad_rounds += 1
                        if bad_rounds >= args.early_stop_patience:
                            stopped_round = round_idx

            should_eval = (
                args.eval_method != "none"
                and (
                    round_idx == args.rounds
                    or stopped_round is not None
                    or round_idx <= args.eval_first_rounds
                    or (args.eval_every > 0 and round_idx % args.eval_every == 0)
                )
            )
            round_metrics = {}
            smooth_str = (
                f" smooth_loss={smoothed_loss:.4f}"
                if smoothed_loss is not None else ""
            )
            if should_eval:
                if memory_sampler is not None:
                    memory_sampler.update_context(
                        phase="evaluate",
                        budget_bytes=None,
                        est_peak_bytes=None,
                    )
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats()
                round_metrics = evaluate_global_model(args, server, data, use_cuda, raw_data=raw_data)
                last_metrics = round_metrics
                print(
                    f"[round {round_idx}/{args.rounds}] avg_loss={last_loss:.4f}"
                    f"{smooth_str} selected={selected} | {format_metrics(round_metrics)}",
                    flush=True,
                )
            else:
                print(
                    f"[round {round_idx}/{args.rounds}] avg_loss={last_loss:.4f}"
                    f"{smooth_str} selected={selected}",
                    flush=True,
                )
            if memory_sampler is not None:
                memory_sampler.update_context(
                    phase="idle",
                    budget_bytes=None,
                    est_peak_bytes=None,
                )
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()
            record_metrics(round_idx, last_loss, round_metrics)
            if (
                save_dir
                and args.save_every > 0
                and round_idx % args.save_every == 0
            ):
                save_round_checkpoint(
                    save_dir,
                    round_idx,
                    build_fedavg_checkpoint(
                        server, clients, shapelets_size_and_len, n_channels, num_classes, args
                    ),
                )
            if (
                args.stop_if_r10_not_above_r0
                and round_idx == 10
                and round0_linear_acc is not None
                and "linear_test_acc" in round_metrics
            ):
                r10_linear_acc = float(round_metrics["linear_test_acc"])
                if r10_linear_acc <= round0_linear_acc:
                    stopped_round = round_idx
                    print(
                        f"[r10-gate] stop: linear_test_acc r10={r10_linear_acc:.4f} "
                        f"did not exceed r0={round0_linear_acc:.4f}",
                        flush=True,
                    )
                    break
                print(
                    f"[r10-gate] continue: linear_test_acc r10={r10_linear_acc:.4f} "
                    f"> r0={round0_linear_acc:.4f}",
                    flush=True,
                )
            if stopped_round is not None and smoothed_loss is not None:
                print(
                    f"[early-stop] round {round_idx}: smoothed_loss={smoothed_loss:.4f} "
                    f"no improvement for {bad_rounds} rounds "
                    f"(best={best_smoothed_loss:.4f}, window={args.early_stop_window}, "
                    f"min_delta={args.early_stop_min_delta})",
                    flush=True,
                )
                break

        if save_dir:
            checkpoint = build_fedavg_checkpoint(
                server, clients, shapelets_size_and_len, n_channels, num_classes, args
            )
            torch.save(checkpoint, os.path.join(save_dir, "fedavg_model.pt"))
            print(f"[save] wrote {os.path.join(save_dir, 'fedavg_model.pt')}", flush=True)
            final_round = int(stopped_round or args.rounds)
            if args.save_every > 0 and final_round % args.save_every != 0:
                save_round_checkpoint(save_dir, final_round, checkpoint)

        print(
            f"[done] rounds={args.rounds} stopped_round={stopped_round or args.rounds} "
            f"final_avg_loss={last_loss:.4f} "
            f"{format_metrics(last_metrics)}",
            flush=True,
        )
    finally:
        if memory_sampler is not None:
            memory_sampler.stop()
        if official_memory_enabled:
            _stop_official_memory_history(save_dir)
        if metrics_fh is not None:
            metrics_fh.close()

    return server, clients, last_metrics


if __name__ == "__main__":
    main()
