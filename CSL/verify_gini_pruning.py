"""Synthetic feasibility / fairness checks for Gini-module pruning.

Checks:
  1. Gini formula on known examples.
  2. Exact-estimator constraint satisfaction for greedy and exact solvers.
  3. Greedy vs exact objective gap on random small instances.
  4. Whether the Gini objective lowers client-benefit inequality relative to
     independent per-client local-max selection, and the efficiency/fairness
     trade-off across alpha values.
  5. Multi-round synthetic run with changing benefits, showing selection
     changes and per-round Gini.

Run:
  E:/code_tools/miniconda3/envs/CSL/python.exe verify_gini_pruning.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from distance_module import DistanceModule, ModuleMemoryProfile, ModuleMemoryStat, MB
from gini_pruning import GiniFairnessPruner, gini_coefficient

OUT = Path(__file__).resolve().parent / "design" / "gini_verify_results.json"


def make_profile(rng: random.Random, n_modules: int) -> ModuleMemoryProfile:
    stats = []
    for i in range(n_modules):
        stats.append(
            ModuleMemoryStat(
                module=DistanceModule(i, "cosine", 10 * (i + 1), 10, i),
                forward_peak_bytes=int(rng.uniform(2.0, 10.0) * MB),
                backward_peak_bytes=int(rng.uniform(1.0, 8.0) * MB),
                retained_bytes=int(rng.uniform(0.3, 4.0) * MB),
                param_bytes=rng.randint(500, 5000),
            )
        )
    return ModuleMemoryProfile(
        stats=tuple(stats),
        full_step_peak_bytes=0,
        pre_forward_bytes=int(rng.uniform(8.0, 20.0) * MB),
    )


def feasible_budget(profile: ModuleMemoryProfile, rng: random.Random, k: int) -> int:
    idxs = rng.sample(range(len(profile.stats)), max(1, min(k, len(profile.stats))))
    return int(profile.estimated_peak_bytes(idxs))


def check_budget_violations(profile, budgets, plans):
    out = []
    for cid, plan in plans.items():
        b = budgets[cid]
        if b is None:
            continue
        if b <= 0:
            if plan:
                out.append((cid, "budget<=0 nonempty"))
        elif profile.estimated_peak_bytes(plan) > b:
            out.append(
                (
                    cid,
                    profile.estimated_peak_bytes(plan) / MB,
                    b / MB,
                )
            )
    return out


def plan_with_benefits(pruner, cids, benefits):
    pruner._client_benefits = {
        int(cid): {int(m): float(v) for m, v in benefits[cid].items()}
        for cid in cids
    }
    return pruner.plan_round(cids, 1)


def test_formula():
    return {
        "examples": {
            "[30,10,10]": round(gini_coefficient([30, 10, 10]), 6),
            "[10,10,10]": round(gini_coefficient([10, 10, 10]), 6),
            "[30,0,0]": round(gini_coefficient([30, 0, 0]), 6),
            "[0,0,0]": round(gini_coefficient([0, 0, 0]), 6),
        }
    }


def test_constraints_and_optimality():
    rng = random.Random(2026)
    violation_greedy = 0
    violation_exact = 0
    scenarios = 0
    exact_better = 0
    greedy_equal = 0
    gaps: List[float] = []
    constraint_examples = []
    for trial in range(120):
        n = rng.randint(3, 7)
        k = 3
        profile = make_profile(rng, n)
        budgets = [feasible_budget(profile, rng, rng.randint(1, min(n, 4))) for _ in range(k)]
        benefits = {
            cid: {m: rng.uniform(0.05, 4.0) for m in range(n)}
            for cid in range(k)
        }
        cids = list(range(k))

        greedy = GiniFairnessPruner(profile, budgets, alpha=rng.uniform(0.0, 1.0), solver="greedy")
        exact = GiniFairnessPruner(profile, budgets, alpha=greedy.alpha, solver="exact")
        pg = plan_with_benefits(greedy, cids, benefits)
        pe = plan_with_benefits(exact, cids, benefits)
        scenarios += 1
        vg = check_budget_violations(profile, budgets, pg)
        ve = check_budget_violations(profile, budgets, pe)
        violation_greedy += len(vg)
        violation_exact += len(ve)
        if vg or ve:
            constraint_examples.extend((trial, vg, ve))

        bg = [sum(benefits[cid][m] for m in pg[cid]) for cid in cids]
        be = [sum(benefits[cid][m] for m in pe[cid]) for cid in cids]
        obj_g = greedy.objective(bg)
        obj_e = exact.objective(be)
        gap = obj_e - obj_g
        gaps.append(gap)
        if gap > 1e-9:
            exact_better += 1
        else:
            greedy_equal += 1
    return {
        "scenarios": scenarios,
        "greedy_constraint_violations": violation_greedy,
        "exact_constraint_violations": violation_exact,
        "constraint_examples": constraint_examples[:3],
        "exact_better_count": exact_better,
        "greedy_equal_or_better_count": greedy_equal,
        "max_exact_minus_greedy_objective": round(max(gaps), 6) if gaps else 0.0,
        "mean_exact_minus_greedy_objective": round(float(np.mean(gaps)), 6) if gaps else 0.0,
    }


def test_fairness_tradeoff():
    rng = random.Random(404)
    n = 8
    profile = make_profile(rng, n)
    budgets = [feasible_budget(profile, rng, 4) for _ in range(3)]
    # Client 0 has much higher local benefits for every module than clients 1/2.
    base = {
        0: [5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4],
        1: [1.0, 1.2, 1.4, 1.6, 1.1, 1.3, 1.5, 1.7],
        2: [0.8, 0.9, 1.0, 1.1, 0.85, 0.95, 1.05, 1.15],
    }
    benefits = {cid: {m: base[cid][m] for m in range(n)} for cid in range(3)}
    results = {}
    local_pruner = GiniFairnessPruner(profile, budgets, alpha=0.5, solver="greedy")
    local_plans = local_pruner._local_max_plan(range(3), benefits)
    local_b = [sum(benefits[cid][m] for m in local_plans[cid]) for cid in range(3)]
    results["local_max"] = {
        "plans": {cid: sorted(local_plans[cid]) for cid in range(3)},
        "B": [round(x, 4) for x in local_b],
        "mean": round(float(np.mean(local_b)), 4),
        "gini": round(gini_coefficient(local_b), 4),
    }
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        pruner = GiniFairnessPruner(profile, budgets, alpha=alpha, solver="greedy")
        plans = plan_with_benefits(pruner, list(range(3)), benefits)
        b = [sum(benefits[cid][m] for m in plans[cid]) for cid in range(3)]
        results[f"gini_alpha_{alpha}"] = {
            "plans": {cid: sorted(plans[cid]) for cid in range(3)},
            "B": [round(x, 4) for x in b],
            "mean": round(float(np.mean(b)), 4),
            "gini": round(gini_coefficient(b), 4),
            "objective": round(float(pruner.objective(b)), 4),
        }
    return {
        "budgets_MB": [round(b / MB, 2) for b in budgets],
        "results": results,
    }


def test_multiround_synthetic():
    rng = random.Random(505)
    n = 8
    profile = make_profile(rng, n)
    budgets = [feasible_budget(profile, rng, 4) for _ in range(3)]
    pruner = GiniFairnessPruner(profile, budgets, alpha=0.5, solver="greedy")
    benefits = {
        0: {m: 2.0 + 0.1 * m for m in range(n)},
        1: {m: 0.8 + 0.05 * (n - m) for m in range(n)},
        2: {m: 0.5 + 0.03 * m for m in range(n)},
    }
    history = []
    for t in range(1, 9):
        pruner._client_benefits = {
            cid: dict(benefits[cid]) for cid in range(3)
        }
        plans = pruner.plan_round(range(3), t)
        b = [sum(benefits[cid][m] for m in plans[cid]) for cid in range(3)]
        history.append(
            {
                "round": t,
                "selected": {cid: sorted(plans[cid]) for cid in range(3)},
                "B": [round(x, 4) for x in b],
                "gini": round(gini_coefficient(b), 4),
                "mean": round(float(np.mean(b)), 4),
            }
        )
        # Fake training feedback: selected modules get noisy score updates and
        # the other modules drift slightly; per-client/non-IID feedback differs.
        new_benefits = {}
        for cid in range(3):
            new_benefits[cid] = {}
            for m in range(n):
                if m in plans[cid]:
                    feedback = rng.uniform(-0.15, 0.25)
                else:
                    feedback = rng.uniform(-0.10, 0.10)
                new_benefits[cid][m] = max(
                    0.01, benefits[cid][m] * (1.0 + feedback)
                )
        benefits = new_benefits
    return {"history": history}


def main():
    results = {
        "formula": test_formula(),
        "constraints_and_optimality": test_constraints_and_optimality(),
        "fairness_tradeoff": test_fairness_tradeoff(),
        "multiround_synthetic": test_multiround_synthetic(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print("=== formula ===")
    print(results["formula"])
    print("\n=== constraints & exact-vs-greedy ===")
    print(results["constraints_and_optimality"])
    print("\n=== fairness tradeoff ===")
    for key, val in results["fairness_tradeoff"]["results"].items():
        print(key, {k: v for k, v in val.items() if k != "objective"})
    print("\n=== synthetic multiround ===")
    for row in results["multiround_synthetic"]["history"]:
        print(row["round"], row["selected"], "B=", row["B"], "gini=", row["gini"])
    print(f"\n[done] wrote {OUT}")


if __name__ == "__main__":
    main()
