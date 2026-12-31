"""Synthetic checks for static random budget filling."""
from __future__ import annotations

from distance_module import DistanceModule, ModuleMemoryProfile, ModuleMemoryStat, MB
from random_pruning import RandomBudgetFillPruner, RandomStaticBudgetFillPruner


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
    budget = int(profile.estimated_peak_bytes([0, 1]))
    dynamic = RandomBudgetFillPruner(profile, [budget], seed=42)
    static = RandomStaticBudgetFillPruner(profile, [budget], seed=42)

    first = static.plan_submodel(0, 1)
    assert first == dynamic.plan_submodel(0, 1)
    assert profile.estimated_peak_bytes(first) <= budget
    for round_idx in range(2, 21):
        assert static.plan_submodel(0, round_idx) == first

    print(
        {
            "ok": True,
            "kept": sorted(first),
            "budget_mb": budget / MB,
        }
    )


if __name__ == "__main__":
    main()
