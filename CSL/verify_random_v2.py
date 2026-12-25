"""Synthetic checks for random vs random_v2 budget filling."""
from __future__ import annotations

from distance_module import DistanceModule, ModuleMemoryProfile, ModuleMemoryStat, MB
from random_pruning import RandomBudgetFillPruner, RandomBudgetFillSkipPruner


def make_profile(n_modules: int = 8) -> ModuleMemoryProfile:
    stats = []
    for i in range(n_modules):
        stats.append(
            ModuleMemoryStat(
                module=DistanceModule(
                    index=i,
                    dist_type="cosine",
                    length=20 * (i + 1),
                    num_shapelets=10,
                    block_index=i,
                ),
                forward_peak_bytes=int((1.4 + 0.08 * i) * MB),
                backward_peak_bytes=int((0.6 + 0.02 * i) * MB),
                retained_bytes=int((0.5 + 0.05 * i) * MB),
                param_bytes=800 + 20 * i,
            )
        )
    return ModuleMemoryProfile(
        stats=tuple(stats),
        full_step_peak_bytes=0,
        pre_forward_bytes=int(17.0 * MB),
    )


def main() -> None:
    profile = make_profile(8)
    # Budget that can hold about two cheap modules, not the whole set.
    budget = int(profile.estimated_peak_bytes([0, 1]))
    v1 = RandomBudgetFillPruner(profile, [budget], seed=42)
    v2 = RandomBudgetFillSkipPruner(profile, [budget], seed=42)

    v1_counts = []
    v2_counts = []
    v2_peaks = []
    for round_idx in range(1, 41):
        s1 = v1.plan_submodel(0, round_idx)
        s2 = v2.plan_submodel(0, round_idx)
        assert profile.estimated_peak_bytes(s1) <= budget
        assert profile.estimated_peak_bytes(s2) <= budget
        leftover = [
            idx
            for idx in set(range(8)) - s2
            if profile.estimated_peak_bytes(s2 | {idx}) <= budget
        ]
        assert not leftover, (round_idx, sorted(s2), leftover)
        v1_counts.append(len(s1))
        v2_counts.append(len(s2))
        v2_peaks.append(profile.estimated_peak_bytes(s2))

    assert max(v2_counts) >= max(v1_counts)
    assert sum(v2_counts) > sum(v1_counts), (sum(v1_counts), sum(v2_counts))
    print(
        {
            "ok": True,
            "v1_mean_kept": sum(v1_counts) / len(v1_counts),
            "v2_mean_kept": sum(v2_counts) / len(v2_counts),
            "budget_mb": budget / MB,
        }
    )


if __name__ == "__main__":
    main()
