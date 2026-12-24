"""0-1 knapsack loss-dynamic pruning algorithm (server-side, stateful).

State maintained by the server across rounds:

* global module pool split into
  - ``active_pool`` (A): slots activated by at least one selected client in the
    previous round;
  - ``suspended_pool`` (B): slots that existed historically but were activated
    by no client in the previous round (temporarily pruned / suspended).
  Initially A = all slots, B = empty.
* global score ``v_bar[s]``: sample-weighted average of client-local loss
  scores for slots that were active this round; suspended slots keep their last
  known score.  A client-local score is the loss-gradient norm of a module:
  ``sqrt(mean_b ||grad_{theta_s} L_k^b||_2^2)``.

Per-client planning for a fixed hard budget ``C_k``:

1. From A, take slots with global score ``v_bar[s] > tau`` and greedily pack
   them as 0-1 knapsack items ordered by value density ``v_bar[s] / cost[s]``;
   every addition must satisfy ``MAST_estimated_peak(selected) <= C_k``.
2. Only if all threshold-qualified A slots were selected (so budget still has
   slack), fill the remaining budget from B in priority order (stored global
   score descending, then smaller memory cost first), again respecting the
   hard peak budget.
3. If not all threshold-qualified A slots fit, B is not consulted this round.

The 0-1 knapsack weight ``cost[s]`` is the MAST solo peak cost of slot ``s``
above the pre-forward baseline (``ModuleMemoryProfile.module_solo_cost_bytes``).
"""

from typing import Dict, Mapping, Optional, Sequence, Set

from distance_module import ModuleIndex, ModuleMemoryProfile

ALGORITHM_NAME = "knapsack_loss_dynamic"


class KnapsackLossDynamicPruner:
    """Server-side state machine for 0-1 knapsack loss-dynamic pruning."""

    name = ALGORITHM_NAME
    requires_client_scores = True

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        threshold: float = 0.0,
        initial_score: float = 1.0,
    ):
        self.profile = profile
        self.client_budgets = list(client_budgets)
        self.threshold = float(threshold)
        self.all_indices = frozenset(stat.module.index for stat in profile.stats)
        # Initial pool: all slots available (A), nothing suspended yet (B).
        self.active_pool: Set[ModuleIndex] = set(self.all_indices)
        self.suspended_pool: Set[ModuleIndex] = set()
        self.global_scores: Dict[ModuleIndex, float] = {
            idx: float(initial_score) for idx in self.all_indices
        }
        self._cost_bytes: Dict[ModuleIndex, int] = {
            idx: profile.module_solo_cost_bytes(idx) for idx in self.all_indices
        }

    def _fits(self, selected: Set[ModuleIndex], idx: ModuleIndex, budget_bytes: int) -> bool:
        return self.profile.estimated_peak_bytes(selected | {idx}) <= budget_bytes

    def _ratio_key(self, idx: ModuleIndex):
        score = self.global_scores[idx]
        cost = max(1, self._cost_bytes[idx])
        return (score / cost, score, -idx)

    def _priority_key(self, idx: ModuleIndex):
        # B priority: higher stored global score first; ties prefer smaller cost.
        return (self.global_scores[idx], -self._cost_bytes[idx], -idx)

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()

        qualified_a = {
            idx
            for idx in self.active_pool
            if self.global_scores[idx] > self.threshold
        }

        # Phase 1: pack threshold-qualified A modules by value density.
        selected: Set[ModuleIndex] = set()
        for idx in sorted(qualified_a, key=self._ratio_key, reverse=True):
            if self._fits(selected, idx, budget_bytes):
                selected.add(idx)

        # Phase 2: only when every threshold-qualified A module was selected
        # and the budget still has room, fill from suspended B by priority.
        if selected == qualified_a:
            current_peak = self.profile.estimated_peak_bytes(selected)
            if current_peak < budget_bytes and self.suspended_pool:
                for idx in sorted(
                    self.suspended_pool, key=self._priority_key, reverse=True
                ):
                    if self._fits(selected, idx, budget_bytes):
                        selected.add(idx)
        scores_fmt = {
            int(k): round(float(self.global_scores[k]), 4)
            for k in sorted(self.all_indices)
        }
        print(
            f"[knapsack_loss_dynamic] round={round_idx} client={client_id} "
            f"scores={scores_fmt} active_pool={sorted(self.active_pool)} "
            f"suspended_pool={sorted(self.suspended_pool)} "
            f"qualified={sorted(qualified_a)} selected={sorted(selected)} "
            f"est_peak_MB={self.profile.estimated_peak_bytes(selected) / (1024 * 1024):.2f} "
            f"budget_MB={budget_bytes / (1024 * 1024):.2f}",
            flush=True,
        )
        return selected

    def observe_round(
        self,
        round_idx: int,
        client_masks: Sequence[Optional[Set[ModuleIndex]]],
        client_scores: Sequence[Mapping[ModuleIndex, float]],
        client_counts: Sequence[int],
        client_ids=None,
    ) -> None:
        """Update global scores and the A/B pools after a training round."""
        score_num: Dict[ModuleIndex, float] = {}
        score_den: Dict[ModuleIndex, float] = {}
        activated: Set[ModuleIndex] = set()

        for mask, scores, count in zip(client_masks, client_scores, client_counts):
            active = set(self.all_indices) if mask is None else set(int(i) for i in mask)
            activated |= active
            weight = float(count)
            for idx, value in (scores or {}).items():
                idx = int(idx)
                if idx not in active or value is None:
                    continue
                score_num[idx] = score_num.get(idx, 0.0) + weight * float(value)
                score_den[idx] = score_den.get(idx, 0.0) + weight

        for idx, den in score_den.items():
            if den > 0.0:
                self.global_scores[idx] = score_num[idx] / den

        # A: activated by at least one client this round; B: all other slots.
        self.active_pool = set(activated)
        self.suspended_pool = set(self.all_indices) - activated


PRUNING_ALGORITHMS = {
    KnapsackLossDynamicPruner.name: KnapsackLossDynamicPruner,
}
