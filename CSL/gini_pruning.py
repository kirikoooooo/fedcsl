"""Gini-fairness parameter/module pruning (GFS adapted from client to module selection).

This follows ``design/gini原版改进.md``: the Gini coefficient is computed over
per-client total benefits

    B_k(x) = sum_{m} x_{k,m} b_{k,m}

where ``x_{k,m} in {0, 1}`` selects distance-module slot ``m`` for client ``k``.
The GFS objective is the fairness/efficiency trade-off

    max_x  alpha * (1/K) sum_k B_k(x) + (1 - alpha) * (1 - G(B_1(x), ..., B_K(x)))

subject to the exact MAST-estimator memory budget per client:

    profile.estimated_peak_bytes({m : x_{k,m}=1}) <= B_k.

Compared with the original GFS client-subset selection, the decision object is
now a client-module pair: one client may select several parameter/module slots,
and two clients are not forced to choose the same slots.  The Gini coefficient
is still computed on the K client-level benefit totals ``B_k`` (not on the
K*M module items), as required by the design note.

Solvers
-------
* ``greedy``: repeatedly add the feasible (client, slot) pair with the largest
  objective improvement until no positive-gain feasible addition remains.
  Works for any number of clients/modules and checks the exact estimator.
* ``exact``: enumerates feasible subsets per client and combines them exactly
  for K=3 clients (and small M); falls back to greedy when the combination
  space is too large.
* ``auto`` (default): exact when feasible for K=3 and the combination count is
  below a small cap, otherwise greedy.

The server plans jointly across the participating clients (``plan_round``)
because Gini couples the clients' benefit totals.  Client-local scores are
collected after local training via ``client.local_train(...,
collect_module_scores=True)`` and stored per client in ``observe_round``.
Unobserved slots keep their last known client score, or receive the client's
mean observed score on first observation (and 1.0 on round 1 cold start).
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from distance_module import ModuleIndex, ModuleMemoryProfile

ALGORITHM_NAME = "gini"
_EXACT_COMBINATION_CAP = 6_000_000
_EXACT_MAX_MODULES = 12


def gini_coefficient(values: Sequence[float]) -> float:
    """Gini coefficient of a non-negative vector (0 = equal, 1 = unequal)."""
    vals = [max(0.0, float(v)) for v in values]
    k = len(vals)
    total = sum(vals)
    if k <= 1 or total <= 1e-12:
        return 0.0
    ordered = sorted(vals)
    weighted = sum((idx + 1) * v for idx, v in enumerate(ordered))
    g = 2.0 * weighted / (k * total) - (k + 1) / k
    return float(min(1.0, max(0.0, g)))


class GiniFairnessPruner:
    """Joint GFS-objective module selector under per-client estimator budgets."""

    name = ALGORITHM_NAME
    requires_client_scores = True

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        alpha: float = 0.5,
        solver: str = "auto",
        seed: int = 42,
    ):
        self.profile = profile
        self.client_budgets = [None if b is None else int(b) for b in client_budgets]
        self.alpha = float(alpha)
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"gini alpha must be in [0, 1], got {alpha}")
        self.solver = str(solver).lower()
        if self.solver not in ("auto", "greedy", "exact"):
            raise ValueError(
                f"Unknown gini solver {solver!r}; available: auto, greedy, exact"
            )
        self.seed = int(seed)
        self.all_indices = tuple(
            sorted(stat.module.index for stat in profile.stats)
        )
        # client_id -> {slot -> local benefit (gradient norm)}
        self._client_benefits: Dict[int, Dict[int, float]] = {}
        self._cache_round: Optional[int] = None
        self._cache_plans: Optional[Dict[int, Set[ModuleIndex]]] = None
        self._previous_plans: Dict[int, Tuple[ModuleIndex, ...]] = {}

    # ------------------------------------------------------------------
    # Objective & diagnostics
    # ------------------------------------------------------------------
    def objective(self, client_values: Sequence[float]) -> float:
        values = [max(0.0, float(v)) for v in client_values]
        if not values:
            return 0.0
        total = sum(values)
        if total <= 1e-12:
            # Gini is undefined for an all-zero vector; skip the fairness term.
            return 0.0
        k = len(values)
        mean_benefit = total / k
        gini = gini_coefficient(values)
        return self.alpha * mean_benefit + (1.0 - self.alpha) * (1.0 - gini)

    def _logits(self, plans: Mapping[int, Set[ModuleIndex]], benefits, cids) -> Dict[int, float]:
        return {
            int(cid): float(
                sum(benefits[cid].get(m, 0.0) for m in plans.get(cid, set()))
            )
            for cid in cids
        }

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def observe_round(
        self,
        round_idx,
        client_masks,
        client_scores,
        client_counts,
        client_ids=None,
    ) -> None:
        """Store per-client local scores for the next joint Gini plan."""
        n = len(client_masks)
        if client_ids is None:
            cids = list(range(n))
        else:
            cids = [int(c) for c in client_ids]
        if len(cids) != n:
            cids = list(range(n))

        observed: Dict[int, Dict[int, float]] = {}
        all_values: List[float] = []
        for cid, mask, scores in zip(cids, client_masks, client_scores):
            active = set(self.all_indices) if mask is None else {int(m) for m in mask}
            obs: Dict[int, float] = {}
            if scores:
                for m in active:
                    val = scores.get(m)
                    if val is None:
                        continue
                    val = float(val)
                    if math.isfinite(val) and val >= 0.0:
                        obs[m] = val
                        all_values.append(val)
            observed[cid] = obs

        global_mean = (
            sum(all_values) / len(all_values) if all_values else 1.0
        )
        if not math.isfinite(global_mean) or global_mean <= 0.0:
            global_mean = 1.0

        for cid in cids:
            obs = observed[cid]
            prev = self._client_benefits.get(cid, {})
            if obs:
                mean_obs = sum(obs.values()) / len(obs)
                if mean_obs <= 0.0:
                    mean_obs = global_mean
            elif prev:
                mean_obs = sum(prev.values()) / len(prev)
                if mean_obs <= 0.0:
                    mean_obs = global_mean
            else:
                mean_obs = global_mean
            benefits: Dict[int, float] = {}
            for m in self.all_indices:
                if m in obs:
                    benefits[m] = obs[m]
                elif m in prev:
                    benefits[m] = prev[m]
                else:
                    benefits[m] = mean_obs
            self._client_benefits[cid] = benefits

    def _benefits_for(self, cids: Sequence[int]) -> Dict[int, Dict[int, float]]:
        out: Dict[int, Dict[int, float]] = {}
        for cid in cids:
            cid = int(cid)
            if cid in self._client_benefits:
                out[cid] = dict(self._client_benefits[cid])
            else:
                out[cid] = {m: 1.0 for m in self.all_indices}
        return out

    # ------------------------------------------------------------------
    # Candidate feasibility
    # ------------------------------------------------------------------
    def _fits(self, client_id: int, active: Set[ModuleIndex], m: ModuleIndex) -> bool:
        budget = self.client_budgets[client_id]
        if budget is None:
            return True
        if budget <= 0:
            return False
        return self.profile.estimated_peak_bytes(active | {m}) <= budget

    def _initial_plans(self, cids: Sequence[int]) -> Dict[int, Set[ModuleIndex]]:
        plans: Dict[int, Set[ModuleIndex]] = {}
        all_set = set(self.all_indices)
        for cid in cids:
            budget = self.client_budgets[cid]
            if budget is None:
                plans[cid] = set(all_set)
            else:
                plans[cid] = set()
        return plans

    # ------------------------------------------------------------------
    # Greedy solver
    # ------------------------------------------------------------------
    def _solve_greedy(
        self,
        cids: Sequence[int],
        benefits: Mapping[int, Mapping[int, float]],
    ) -> Dict[int, Set[ModuleIndex]]:
        plans = self._initial_plans(cids)
        budgeted = [
            cid
            for cid in cids
            if self.client_budgets[cid] is not None and self.client_budgets[cid] > 0
        ]
        if not budgeted:
            return plans

        totals = {
            cid: float(sum(benefits[cid].get(m, 0.0) for m in plans[cid]))
            for cid in cids
        }
        current_obj = self.objective([totals[cid] for cid in cids])

        while True:
            best = None
            for cid in budgeted:
                active = plans[cid]
                for m in self.all_indices:
                    if m in active:
                        continue
                    if not self._fits(cid, active, m):
                        continue
                    val = float(benefits[cid].get(m, 0.0))
                    if val <= 0.0:
                        continue
                    old_b = totals[cid]
                    totals[cid] = old_b + val
                    new_obj = self.objective([totals[cid_] for cid_ in cids])
                    totals[cid] = old_b
                    gain = new_obj - current_obj
                    if gain <= 1e-12:
                        continue
                    # Deterministic tie-break: larger gain, larger benefit,
                    # smaller client id, smaller slot index.
                    key = (gain, val, -int(cid), -int(m))
                    if best is None or key > best[0]:
                        best = (key, cid, m, new_obj)
            if best is None:
                break
            _, cid, m, new_obj = best
            plans[cid].add(m)
            totals[cid] += float(benefits[cid].get(m, 0.0))
            current_obj = new_obj
        return plans

    # ------------------------------------------------------------------
    # Exact small-instance solver (K=3 clients, small module count)
    # ------------------------------------------------------------------
    def _client_options(
        self, cid: int, benefit: Mapping[int, float]
    ) -> List[Tuple[float, Tuple[ModuleIndex, ...]]]:
        budget = self.client_budgets[cid]
        if budget is None:
            subset = tuple(self.all_indices)
            return [(float(sum(benefit[m] for m in subset)), subset)]
        if budget <= 0:
            return [(0.0, tuple())]

        indices = list(self.all_indices)
        opts: List[Tuple[float, Tuple[ModuleIndex, ...]]] = []
        for mask in range(1 << len(indices)):
            subset = tuple(
                indices[i] for i in range(len(indices)) if (mask >> i) & 1
            )
            if self.profile.estimated_peak_bytes(subset) <= budget:
                opts.append((float(sum(benefit[m] for m in subset)), subset))
        opts.sort(key=lambda item: (item[1], item[0]))
        return opts

    def _solve_exact(
        self,
        cids: Sequence[int],
        benefits: Mapping[int, Mapping[int, float]],
    ) -> Optional[Dict[int, Set[ModuleIndex]]]:
        if len(cids) != 3 or len(self.all_indices) > _EXACT_MAX_MODULES:
            return None
        options = []
        combo_count = 1
        for cid in cids:
            opts = self._client_options(cid, benefits[cid])
            if not opts:
                return None
            options.append(opts)
            combo_count *= len(opts)
            if combo_count > _EXACT_COMBINATION_CAP:
                return None
        b0 = np.asarray([o[0] for o in options[0]], dtype=np.float64)[:, None, None]
        b1 = np.asarray([o[0] for o in options[1]], dtype=np.float64)[None, :, None]
        b2 = np.asarray([o[0] for o in options[2]], dtype=np.float64)[None, None, :]
        total = b0 + b1 + b2
        bmax = np.maximum(np.maximum(b0, b1), b2)
        bmin = np.minimum(np.minimum(b0, b1), b2)
        valid = total > 1e-12
        gini = np.zeros_like(total)
        gini[valid] = 2.0 * (bmax[valid] - bmin[valid]) / (3.0 * total[valid])
        np.clip(gini, 0.0, 1.0, out=gini)
        obj = self.alpha * (total / 3.0) + (1.0 - self.alpha) * (1.0 - gini)
        obj[~valid] = 0.0
        best_idx = int(np.argmax(obj))
        i0, i1, i2 = np.unravel_index(best_idx, obj.shape)
        chosen = (options[0][int(i0)], options[1][int(i1)], options[2][int(i2)])
        return {
            int(cid): set(chosen[pos][1]) for pos, cid in enumerate(cids)
        }

    # ------------------------------------------------------------------
    # Joint planning
    # ------------------------------------------------------------------
    def plan_round(
        self, client_ids: Iterable[int], round_idx: int
    ) -> Dict[int, Set[ModuleIndex]]:
        cids = [int(c) for c in client_ids]
        if not cids:
            return {}
        benefits = self._benefits_for(cids)

        solver_used = self.solver
        plans: Optional[Dict[int, Set[ModuleIndex]]] = None
        if self.solver in ("auto", "exact"):
            plans = self._solve_exact(cids, benefits)
            if plans is not None:
                solver_used = "exact"
            elif self.solver == "exact":
                raise RuntimeError(
                    "gini exact solver unavailable for this instance "
                    f"(clients={len(cids)}, modules={len(self.all_indices)})"
                )
            else:
                solver_used = "greedy"
        if plans is None:
            if solver_used == "auto":
                solver_used = "greedy"
            plans = self._solve_greedy(cids, benefits)

        self._log_round(round_idx, cids, benefits, plans, solver_used)

        self._cache_round = int(round_idx)
        self._cache_plans = {cid: set(plans[cid]) for cid in cids}
        self._previous_plans = {
            cid: tuple(sorted(plans[cid])) for cid in cids
        }
        return plans

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        client_id = int(client_id)
        if self._cache_round != int(round_idx) or self._cache_plans is None:
            self.plan_round(range(len(self.client_budgets)), round_idx)
        return set(self._cache_plans.get(client_id, set()))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def _local_max_plan(
        self, cids: Sequence[int], benefits: Mapping[int, Mapping[int, float]]
    ) -> Dict[int, Set[ModuleIndex]]:
        plans: Dict[int, Set[ModuleIndex]] = {}
        all_set = set(self.all_indices)
        for cid in cids:
            budget = self.client_budgets[cid]
            if budget is None:
                plans[cid] = set(all_set)
                continue
            if budget <= 0:
                plans[cid] = set()
                continue
            order = sorted(
                self.all_indices,
                key=lambda m: (-float(benefits[cid].get(m, 0.0)), int(m)),
            )
            active: Set[ModuleIndex] = set()
            for m in order:
                if self._fits(cid, active, m):
                    active.add(m)
            plans[cid] = active
        return plans

    def _log_round(
        self,
        round_idx: int,
        cids: Sequence[int],
        benefits: Mapping[int, Mapping[int, float]],
        plans: Mapping[int, Set[ModuleIndex]],
        solver_used: str,
    ) -> None:
        b_plan = self._logits(plans, benefits, cids)
        values = [b_plan[cid] for cid in cids]
        mean_b = sum(values) / len(values) if values else 0.0
        g = gini_coefficient(values)
        obj = self.objective(values)

        local_plans = self._local_max_plan(cids, benefits)
        b_local = self._logits(local_plans, benefits, cids)
        local_values = [b_local[cid] for cid in cids]
        local_mean = sum(local_values) / len(local_values) if local_values else 0.0
        local_g = gini_coefficient(local_values)
        local_obj = self.objective(local_values)

        selected_fmt = "{" + ", ".join(
            f"{cid}:{sorted(plans[cid])}" for cid in cids
        ) + "}"
        changed = {
            cid: tuple(sorted(plans[cid])) != self._previous_plans.get(cid)
            for cid in cids
        }
        print(
            f"[gini] round={round_idx} solver={solver_used} alpha={self.alpha:.2f} "
            f"selected={selected_fmt} changed={changed} "
            f"B={{{', '.join(f'{cid}:{b_plan[cid]:.4f}' for cid in cids)}}} "
            f"mean={mean_b:.4f} gini={g:.4f} objective={obj:.4f} | "
            f"local_B={{{', '.join(f'{cid}:{b_local[cid]:.4f}' for cid in cids)}}} "
            f"local_mean={local_mean:.4f} local_gini={local_g:.4f} "
            f"local_objective={local_obj:.4f}",
            flush=True,
        )


PRUNING_ALGORITHMS = {
    GiniFairnessPruner.name: GiniFairnessPruner,
}
