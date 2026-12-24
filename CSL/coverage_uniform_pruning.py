"""Federated Optimization Coverage-Uniform Pruning (FOCUP / 联邦优化覆盖均匀剪枝).

Round-local planner (no cross-round state).  For the participating clients it
decides a binary assignment ``h[c, k]`` (module slot ``c`` is trained by client
``k``) such that the MAST-based memory estimator stays within each client's
budget:

    P_k(S_k) = profile.estimated_peak_bytes(S_k) <= V_k,
    S_k = {c : a[c, k] * h[c, k] = 1}.

Coverage of module ``c`` is ``z_c = 1[sum_k a[c, k] h[c, k] > 0]``.  The
coverage rate is ``rho = mean(z)`` and the source document's uniformity loss is

    L_uniform(z) = (1/|A|) sum_c (z_c - rho)^2 = rho (1 - rho).

The optimized round objective is

    max_{h,z} sum_c (G_c + mu) z_c - lambda * L_uniform(z)
    s.t.      P_k(S_k) <= V_k  for every client k
              z_c = 1[sum_k a[c,k] h[c,k] > 0],  h, z in {0, 1}.

``x_c`` from the design document is identified with ``z_c`` (a kept module must
be actually trained in this round; this prevents rewarding untouched slots).
The extra coverage weight ``mu >= 0`` addresses the zero-coverage degeneracy
noted in the document (variance alone is minimised both at rho=0 and rho=1).

``G_c`` is the current-round global module value.  It is computed round-locally
from ``--coverage-value-algorithm`` (default ``uniform``: G_c = 1 for all c; any
registered ``distance_module.MODULE_VALUE_ALGORITHMS`` name may also be used).
No previous-round scores or masks are carried over.

Planning is deterministic and stateless across rounds (``observe_round`` is a
no-op).  The joint multi-client plan is exposed through ``plan_round`` so the
server can coordinate coverage across clients before dispatching masks.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set

from distance_module import (
    MODULE_VALUE_ALGORITHMS,
    ModuleIndex,
    ModuleMemoryProfile,
    ModuleValueContext,
)

ALGORITHM_NAME = "coverage_uniform"


class FederatedCoverageUniformPruner:
    """Round-local joint coverage/uniformity planner under estimator budgets."""

    name = ALGORITHM_NAME
    requires_client_scores = False

    _GRAD_NORMALIZATIONS = ("sqrt_memory", "memory", "sqrt_param", "param", "none")

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        lambda_uniform: float = 0.5,
        mu_coverage: float = 1.0,
        value_algorithm: str = "uniform",
        seed: int = 42,
        grad_normalization: str = "sqrt_memory",
    ):
        self.profile = profile
        self.client_budgets = [None if b is None else int(b) for b in client_budgets]
        self.lambda_uniform = max(0.0, float(lambda_uniform))
        self.mu_coverage = max(0.0, float(mu_coverage))
        self.value_algorithm = str(value_algorithm)
        self.seed = int(seed)
        self.grad_normalization = str(grad_normalization)
        if self.grad_normalization not in self._GRAD_NORMALIZATIONS:
            raise ValueError(
                f"Unknown grad_normalization {self.grad_normalization!r}; "
                f"available: {list(self._GRAD_NORMALIZATIONS)}"
            )
        allowed_values = ["uniform", "grad_norm"] + sorted(MODULE_VALUE_ALGORITHMS)
        if self.value_algorithm not in allowed_values:
            raise ValueError(
                f"Unknown coverage value algorithm {self.value_algorithm!r}; "
                f"available: {allowed_values}"
            )
        self.requires_client_scores = self.value_algorithm == "grad_norm"
        self.all_indices = tuple(sorted(stat.module.index for stat in profile.stats))
        self._stats_by_index = profile.stats_by_index
        self._current_values: Optional[Dict[ModuleIndex, float]] = None
        self._last_raw_values: Optional[Dict[ModuleIndex, float]] = None
        self._last_active_slots: Set[ModuleIndex] = set()
        self._cache_round: Optional[int] = None
        self._cache_plans: Optional[Dict[int, Set[ModuleIndex]]] = None

    # ------------------------------------------------------------------
    # Values & objective
    # ------------------------------------------------------------------
    def _grad_divisor(self, c: ModuleIndex) -> float:
        stat = self._stats_by_index[c]
        if self.grad_normalization == "none":
            return 1.0
        mem = max(1, int(self.profile.module_solo_cost_bytes(c)))
        param = max(1, int(stat.param_bytes))
        if self.grad_normalization == "sqrt_memory":
            return math.sqrt(float(mem))
        if self.grad_normalization == "memory":
            return float(mem)
        if self.grad_normalization == "sqrt_param":
            return math.sqrt(float(param))
        if self.grad_normalization == "param":
            return float(param)
        return 1.0

    def _global_values(self, round_idx: int) -> Dict[ModuleIndex, float]:
        if self.value_algorithm == "uniform":
            return {idx: 1.0 for idx in self.all_indices}
        if self.value_algorithm == "grad_norm":
            if self._current_values is None:
                raise RuntimeError("grad_norm values are only available after observe_round")
            return dict(self._current_values)
        fn = MODULE_VALUE_ALGORITHMS[self.value_algorithm]
        context = ModuleValueContext(
            round_idx=int(round_idx),
            client_id=-1,
            budget_bytes=0,
        )
        raw = fn(self.profile, context)
        missing = set(self.all_indices) - set(raw)
        if missing:
            raise ValueError(
                f"Coverage value algorithm {self.value_algorithm!r} did not score slots "
                f"{sorted(missing)}"
            )
        return {idx: float(raw[idx]) for idx in self.all_indices}

    def _uniformity_loss(self, covered_count: int) -> float:
        total = len(self.all_indices)
        if total <= 0:
            return 0.0
        rho = float(covered_count) / float(total)
        return rho * (1.0 - rho)

    def _objective(self, covered: Set[ModuleIndex], values: Mapping[ModuleIndex, float]) -> float:
        value_term = sum(values[c] + self.mu_coverage for c in covered)
        return value_term - self.lambda_uniform * self._uniformity_loss(len(covered))

    def _marginal_gain(
        self, c: ModuleIndex, covered_count: int, values: Mapping[ModuleIndex, float]
    ) -> float:
        next_count = covered_count + 1
        delta_uniform = self._uniformity_loss(next_count) - self._uniformity_loss(covered_count)
        return (values[c] + self.mu_coverage) - self.lambda_uniform * delta_uniform

    # ------------------------------------------------------------------
    # Memory-estimator feasibility (the modified constraint)
    # ------------------------------------------------------------------
    def _fits(self, client_id: int, active: Set[ModuleIndex], c: ModuleIndex) -> bool:
        budget = self.client_budgets[client_id]
        if budget is None:
            return True
        if budget <= 0:
            return False
        return self.profile.estimated_peak_bytes(active | {c}) <= budget

    def _peak_increase(self, client_id: int, active: Set[ModuleIndex], c: ModuleIndex) -> int:
        return self.profile.estimated_peak_bytes(active | {c}) - self.profile.estimated_peak_bytes(active)

    def _candidate(self, client_id: int, c: ModuleIndex) -> bool:
        budget = self.client_budgets[client_id]
        if budget is None:
            return True
        if budget <= 0:
            return False
        return self.profile.estimated_peak_bytes({c}) <= budget

    def _random_plan(self, client_ids: Sequence[int], round_idx: int) -> Dict[int, Set[ModuleIndex]]:
        """Round-0 (pre-value) random feasible selection under the estimator."""
        plans: Dict[int, Set[ModuleIndex]] = {}
        all_set = set(self.all_indices)
        for k in client_ids:
            k = int(k)
            budget = self.client_budgets[k]
            if budget is None:
                plans[k] = set(all_set)
                continue
            active: Set[ModuleIndex] = set()
            if budget <= 0:
                plans[k] = active
                continue
            rng = random.Random(f"{self.seed}:{int(round_idx)}:{k}")
            order = list(self.all_indices)
            rng.shuffle(order)
            for c in order:
                if self._fits(k, active, c):
                    active.add(c)
            plans[k] = active
        return plans

    # ------------------------------------------------------------------
    # Joint planning
    # ------------------------------------------------------------------
    def plan_round(
        self, client_ids: Iterable[int], round_idx: int
    ) -> Dict[int, Set[ModuleIndex]]:
        cids = [int(c) for c in client_ids]
        all_set = set(self.all_indices)
        if not all_set:
            return {c: set() for c in cids}

        if self.value_algorithm == "grad_norm" and self._current_values is None:
            plans = self._random_plan(cids, round_idx)
            self._cache_round = int(round_idx)
            self._cache_plans = {cid: set(plans[cid]) for cid in cids}
            self._log_trace(round_idx, "random_init", plans, {idx: 0.0 for idx in self.all_indices})
            return plans

        values = self._global_values(round_idx)
        active: Dict[int, Set[ModuleIndex]] = {c: set() for c in cids}
        candidate_allowed: Dict[int, Set[ModuleIndex]] = {
            c: {idx for idx in self.all_indices if self._candidate(c, idx)} for c in cids
        }

        # Full-model clients (budget None) keep every module active.
        full_clients = [c for c in cids if self.client_budgets[c] is None]
        for c in full_clients:
            active[c] = set(all_set)
        budgeted = [c for c in cids if self.client_budgets[c] is not None and self.client_budgets[c] > 0]

        covered: Set[ModuleIndex] = set(all_set) if full_clients else set()
        order = sorted(
            self.all_indices,
            key=lambda idx: (-(values[idx] + self.mu_coverage), idx),
        )

        # Phase 1: greedy coverage assignment (each newly covered module is
        # assigned to one feasible client; estimator is checked exactly).
        while True:
            best = None
            for c in order:
                if c in covered:
                    continue
                gain = self._marginal_gain(c, len(covered), values)
                if gain <= 1e-12:
                    continue
                for k in budgeted:
                    if c not in candidate_allowed[k] or c in active[k]:
                        continue
                    if not self._fits(k, active[k], c):
                        continue
                    # Best-fit tie-break: smaller peak increase, then fewer
                    # active modules, then smaller client id.
                    inc = self._peak_increase(k, active[k], c)
                    score = (gain, -float(inc), -len(active[k]), -k)
                    if best is None or score > best[0]:
                        best = (score, k, c)
            if best is None:
                break
            _, k, c = best
            active[k].add(c)
            covered.add(c)

        # Phase 2: local move insertion.  Try moving an already assigned
        # module to another client to free room for an uncovered module.
        changed = True
        while changed:
            changed = False
            for c in order:
                if c in covered:
                    continue
                gain = self._marginal_gain(c, len(covered), values)
                if gain <= 1e-12:
                    continue
                for k in budgeted:
                    if c not in candidate_allowed[k] or c in active[k]:
                        continue
                    if self._fits(k, active[k], c):
                        active[k].add(c)
                        covered.add(c)
                        changed = True
                        break
                    # Move one module x from k to another budgeted client.
                    for x in sorted(active[k]):
                        for k2 in budgeted:
                            if k2 == k or x in active[k2]:
                                continue
                            if x not in candidate_allowed[k2]:
                                continue
                            reduced = active[k] - {x}
                            if not self._fits(k, reduced, c):
                                continue
                            if not self._fits(k2, active[k2], x):
                                continue
                            active[k] = reduced | {c}
                            active[k2].add(x)
                            covered.add(c)
                            changed = True
                            break
                        if changed:
                            break
                    if changed:
                        break
                if changed:
                    break

        # Phase 3: use remaining budget with additional (duplicate) high-value
        # modules.  This does not change coverage z/objective but lets each
        # client utilize its estimator-checked budget like the other pruners.
        for k in budgeted:
            for c in order:
                if c in active[k] or c not in candidate_allowed[k]:
                    continue
                if self._fits(k, active[k], c):
                    active[k].add(c)

        plans = {cid: set(active[cid]) for cid in cids}
        self._cache_round = int(round_idx)
        self._cache_plans = {cid: set(plans[cid]) for cid in cids}
        self._log_trace(round_idx, self.value_algorithm, plans, values)
        return plans

    def _log_trace(self, round_idx, source, plans, values):
        counts = [
            sum(1 for cid in plans if c in plans[cid]) for c in self.all_indices
        ]
        vals = [round(float(values.get(c, 0.0)), 4) for c in self.all_indices]
        print(
            f"[coverage_uniform] round={round_idx} source={source} "
            f"coverage={sum(1 for x in counts if x > 0)}/{len(self.all_indices)} "
            f"counts={counts} values={vals}",
            flush=True,
        )

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        """Single-client fallback: plan for all known budget indices, then return one."""
        client_id = int(client_id)
        if self._cache_round != int(round_idx) or self._cache_plans is None:
            self.plan_round(range(len(self.client_budgets)), round_idx)
        return set(self._cache_plans.get(client_id, set()))

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None) -> None:
        """Aggregate client gradient-norm scores for grad_norm value mode.

        Active slots (participating in aggregation) keep their sample-weighted
        global gradient norm, divided by a memory/parameter size proxy to remove
        module-size bias (``grad_normalization``).  Slots not participating in
        the previous round receive the mean value of the participating slots.
        Values are then rescaled so the participating-slot mean equals 1.
        """
        if self.value_algorithm != "grad_norm":
            return None
        num: Dict[ModuleIndex, float] = {}
        den: Dict[ModuleIndex, float] = {}
        active_slots: Set[ModuleIndex] = set()
        for mask, scores, count in zip(client_masks, client_scores, client_counts):
            active = set(mask) if mask is not None else set(self.all_indices)
            active_slots |= active
            scores = scores or {}
            w = float(count)
            for slot in active:
                val = scores.get(slot)
                if val is None:
                    continue
                num[slot] = num.get(slot, 0.0) + w * float(val)
                den[slot] = den.get(slot, 0.0) + w
        raw: Dict[ModuleIndex, float] = {}
        for slot in active_slots:
            if den.get(slot, 0.0) > 0.0:
                raw[slot] = num[slot] / den[slot]
        self._last_raw_values = dict(raw)
        self._last_active_slots = set(raw.keys())
        if not raw:
            # No gradient signal this round: keep previous values or uniform.
            if self._current_values is None:
                self._current_values = {c: 1.0 for c in self.all_indices}
            return None
        normalized = {slot: raw[slot] / self._grad_divisor(slot) for slot in raw}
        mean_val = sum(normalized.values()) / len(normalized)
        if not math.isfinite(mean_val) or mean_val <= 0.0:
            mean_val = 1.0
        scaled = {slot: normalized[slot] / mean_val for slot in normalized}
        # Uncovered / non-aggregated slots: mean of participating values (= 1.0
        # after rescaling above).
        self._current_values = {
            c: float(scaled.get(c, 1.0)) for c in self.all_indices
        }
        return None


PRUNING_ALGORITHMS = {
    FederatedCoverageUniformPruner.name: FederatedCoverageUniformPruner,
}
