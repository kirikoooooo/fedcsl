"""Uniform random budget-filling pruning algorithms (server-side).

``random`` (v1)
    Per client and per round the server starts from an empty active set and
    repeatedly samples one slot uniformly at random from the remaining slots:

    * if adding the sampled slot keeps the MAST-estimated peak memory within the
      client's budget, the slot is kept and sampling continues;
    * otherwise the sampled slot is discarded and selection stops immediately
      (no retry / skipping to other slots).

``random_v2``
    Same random sampling, but an overflowing draw is skipped instead of
    stopping.  The server keeps drawing remaining slots until none of them
    can be added without exceeding the memory budget.

``random_static``
    Uses the v1 ``random`` sampler for round 1 and freezes that per-client
    active set for every later round.  The first-round RNG is identical to
    ``random`` for the same seed, profile, client, and budget.

The RNG is seeded from ``(seed, round_idx, client_id)`` so a run is
reproducible and each client/round gets an independent random subset.
"""

import random
from typing import Optional, Sequence, Set

from distance_module import ModuleIndex, ModuleMemoryProfile

ALGORITHM_NAME = "random"
ALGORITHM_NAME_V2 = "random_v2"
ALGORITHM_NAME_STATIC = "random_static"


class RandomBudgetFillPruner:
    """Server-side random subset selector under a hard memory budget."""

    name = ALGORITHM_NAME
    requires_client_scores = False

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        seed: int = 42,
    ):
        self.profile = profile
        self.client_budgets = list(client_budgets)
        self.seed = int(seed)
        self.all_indices = frozenset(stat.module.index for stat in profile.stats)

    def _rng_for(self, client_id: int, round_idx: int) -> random.Random:
        return random.Random(f"{self.seed}:{int(round_idx)}:{int(client_id)}")

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()

        rng = self._rng_for(client_id, round_idx)
        remaining = sorted(self.all_indices)
        active: Set[ModuleIndex] = set()
        while remaining:
            pos = rng.randrange(len(remaining))
            idx = remaining[pos]
            if self.profile.estimated_peak_bytes(active | {idx}) <= budget_bytes:
                active.add(idx)
                remaining.pop(pos)
            else:
                # Discard the sampled slot that would overflow and stop selecting.
                break
        return active

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None) -> None:
        """No state update: each round re-samples from scratch."""
        return None


class RandomBudgetFillSkipPruner:
    """Random fill that skips overflow draws and continues until none fit."""

    name = ALGORITHM_NAME_V2
    requires_client_scores = False

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        seed: int = 42,
    ):
        self.profile = profile
        self.client_budgets = list(client_budgets)
        self.seed = int(seed)
        self.all_indices = frozenset(stat.module.index for stat in profile.stats)

    def _rng_for(self, client_id: int, round_idx: int) -> random.Random:
        return random.Random(f"{self.seed}:{int(round_idx)}:{int(client_id)}:v2")

    def _fits(self, active: Set[ModuleIndex], idx: ModuleIndex, budget_bytes: int) -> bool:
        return self.profile.estimated_peak_bytes(active | {idx}) <= budget_bytes

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()

        rng = self._rng_for(client_id, round_idx)
        remaining = sorted(self.all_indices)
        active: Set[ModuleIndex] = set()
        while remaining:
            feasible = [
                idx for idx in remaining if self._fits(active, idx, budget_bytes)
            ]
            if not feasible:
                break
            idx = feasible[rng.randrange(len(feasible))]
            active.add(idx)
            remaining.remove(idx)
        return active

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None) -> None:
        """No state update: each round re-samples from scratch."""
        return None


class RandomStaticBudgetFillPruner(RandomBudgetFillPruner):
    """Sample the v1 random subset once in round 1 and keep it fixed."""

    name = ALGORITHM_NAME_STATIC

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
        *,
        seed: int = 42,
    ):
        super().__init__(profile, client_budgets, seed=seed)
        self._fixed_plans = {}

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()
        key = int(client_id)
        if key not in self._fixed_plans:
            # Round 1 matches RandomBudgetFillPruner for the same run seed.
            self._fixed_plans[key] = frozenset(
                super().plan_submodel(client_id, 1)
            )
        return set(self._fixed_plans[key])

    def observe_round(self, round_idx, client_masks, client_scores, client_counts,
                      client_ids=None) -> None:
        """Keep the round-1 masks unchanged for all subsequent rounds."""
        return None


PRUNING_ALGORITHMS = {
    RandomBudgetFillPruner.name: RandomBudgetFillPruner,
    RandomBudgetFillSkipPruner.name: RandomBudgetFillSkipPruner,
    RandomStaticBudgetFillPruner.name: RandomStaticBudgetFillPruner,
}
