"""Verification suite for Federated Coverage-Uniform Pruning (coverage_uniform).

Checks:
  1. Memory-estimator constraint satisfaction (random profiles/budgets).
  2. Global coordination vs per-client independent memory-constrained max-value.
  3. Coverage-uniformity effectiveness measured by coverage rate / L_uniform.
  4. Effect of the lambda uniformity penalty (sweep lambda and mu).

Run:
  E:/code_tools/miniconda3/envs/CSL/python.exe CSL/verify_coverage_uniform.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from distance_module import DistanceModule, ModuleMemoryProfile, ModuleMemoryStat, MB
from coverage_uniform_pruning import FederatedCoverageUniformPruner

OUT = Path(__file__).resolve().parent / "design" / "coverage_uniform_verify_results.json"


class FixedValuePruner(FederatedCoverageUniformPruner):
    def __init__(self, *args, values=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_values = dict(values or {})

    def _global_values(self, round_idx):
        return dict(self._fixed_values)


def make_profile(n_modules: int, *, fwd=6.0, bwd=4.0, ret=2.0, pre=20.0):
    stats = tuple(
        ModuleMemoryStat(
            module=DistanceModule(
                index=i, dist_type="cosine", length=10 * (i + 1),
                num_shapelets=10, block_index=i,
            ),
            forward_peak_bytes=int(fwd * MB),
            backward_peak_bytes=int(bwd * MB),
            retained_bytes=int(ret * MB),
            param_bytes=1024,
        )
        for i in range(n_modules)
    )
    return ModuleMemoryProfile(stats=stats, full_step_peak_bytes=0, pre_forward_bytes=int(pre * MB))


def random_profile(rng: random.Random, n_modules: int):
    stats = []
    for i in range(n_modules):
        stats.append(
            ModuleMemoryStat(
                module=DistanceModule(i, "cosine", 10 * (i + 1), 10, i),
                forward_peak_bytes=int(rng.uniform(2, 12) * MB),
                backward_peak_bytes=int(rng.uniform(1, 10) * MB),
                retained_bytes=int(rng.uniform(0.5, 6) * MB),
                param_bytes=1000,
            )
        )
    return ModuleMemoryProfile(
        stats=tuple(stats),
        full_step_peak_bytes=0,
        pre_forward_bytes=int(rng.uniform(10, 25) * MB),
    )


def local_max_value_solution(profile, budgets, values):
    """Independent per-client greedy: each client maximizes its own sum of G_c."""
    out = {}
    order = sorted(values, key=lambda c: (-values[c], c))
    for k, budget in enumerate(budgets):
        if budget is None:
            out[k] = set(values)
            continue
        active = set()
        if budget > 0:
            for c in order:
                if profile.estimated_peak_bytes(active | {c}) <= budget:
                    active.add(c)
        out[k] = active
    return out


def summarize_plans(profile, plans, values, lam, mu):
    n = len(profile.stats)
    union = set().union(*plans.values()) if plans else set()
    m = len(union)
    rho = m / n if n else 0.0
    l_uniform = rho * (1.0 - rho)
    objective = sum(values[c] + mu for c in union) - lam * l_uniform
    counts = [sum(1 for S in plans.values() if c in S) for c in range(n)]
    return {
        "coverage_count": m,
        "coverage_rate": rho,
        "L_uniform": l_uniform,
        "objective": objective,
        "covered": sorted(union),
        "coverage_counts": counts,
        "count_std": (sum((x - sum(counts) / n) ** 2 for x in counts) / n) ** 0.5 if n else 0.0,
        "client_sizes": {int(k): len(v) for k, v in plans.items()},
    }


def check_constraints(profile, budgets, plans):
    violations = []
    for k, plan in plans.items():
        budget = budgets[k]
        peak = profile.estimated_peak_bytes(plan)
        if budget is None:
            if plan != set(range(len(profile.stats))):
                violations.append((k, "None budget did not keep all", sorted(plan)))
        elif budget <= 0:
            if plan:
                violations.append((k, "budget<=0 not empty", sorted(plan)))
        elif peak > budget:
            violations.append((k, "estimated_peak > budget", peak, budget, sorted(plan)))
    return violations


def test_constraints():
    rng = random.Random(123)
    total = 0
    violations = []
    deterministic_fail = 0
    infeasible_baseline_cases = 0
    for trial in range(300):
        n = rng.randint(2, 24)
        k = rng.randint(1, 4)
        profile = random_profile(rng, n)
        full_peak = profile.estimated_peak_bytes(set(range(n)))
        pre = profile.pre_forward_bytes
        budgets = []
        for _ in range(k):
            r = rng.random()
            if r < 0.10:
                budgets.append(None)
            elif r < 0.18:
                budgets.append(0)
            elif r < 0.28:
                budgets.append(-1)
            else:
                # Feasible budget: at least the fixed pre-forward baseline.
                budgets.append(int(rng.uniform(max(pre, 0.15 * full_peak), 1.2 * full_peak)))
        # A positive budget below pre_forward is mathematically infeasible even
        # for an empty model (P(empty)=pre_forward); test empty fallback separately.
        if any(b is not None and 0 < b < pre for b in budgets):
            infeasible_baseline_cases += 1
        pruner = FederatedCoverageUniformPruner(
            profile, budgets, lambda_uniform=0.5, mu_coverage=1.0
        )
        plans = pruner.plan_round(range(k), trial + 1)
        v = check_constraints(profile, budgets, plans)
        total += 1
        if v:
            violations.extend((trial, x) for x in v)
        if pruner.plan_round(range(k), trial + 1) != plans:
            deterministic_fail += 1
    return {
        "scenarios": total,
        "feasible_budget_constraint_violations": len(violations),
        "determinism_failures": deterministic_fail,
        "infeasible_baseline_cases": infeasible_baseline_cases,
        "examples": violations[:3],
    }


def test_global_vs_local():
    # Scenario A: uniform values, 12 modules, 3 clients, budget fits 4 modules each.
    profile = make_profile(12)
    budget = int(profile.estimated_peak_bytes(set(range(4))))
    budgets = [budget, budget, budget]
    values = {i: 1.0 for i in range(12)}
    lam, mu = 0.5, 1.0
    pruner = FixedValuePruner(
        profile, budgets, lambda_uniform=lam, mu_coverage=mu, values=values
    )
    plans = pruner.plan_round(range(3), 1)
    local = local_max_value_solution(profile, budgets, values)
    return {
        "budget_MB": round(budget / MB, 2),
        "per_client_capacity_modules": 4,
        "focup": summarize_plans(profile, plans, values, lam, mu),
        "local_max_value": summarize_plans(profile, local, values, lam, mu),
        "focup_sets": {int(k): sorted(v) for k, v in plans.items()},
        "local_sets": {int(k): sorted(v) for k, v in local.items()},
    }


def test_coverage_effectiveness_random():
    rng = random.Random(7)
    better_cov = equal_cov = worse_cov = 0
    lower_L = equal_L = higher_L = 0
    obj_better = obj_equal = obj_worse = 0
    cov_gains = []
    obj_gains = []
    L_gains = []
    count_std_focup = []
    count_std_local = []
    for trial in range(200):
        n = rng.randint(4, 16)
        k = rng.randint(2, 4)
        profile = random_profile(rng, n)
        full_peak = profile.estimated_peak_bytes(set(range(n)))
        budgets = [int(rng.uniform(0.25, 0.8) * full_peak) for _ in range(k)]
        values = {i: rng.uniform(0.5, 5.0) for i in range(n)}
        lam, mu = 0.5, 1.0
        pruner = FixedValuePruner(
            profile, budgets, lambda_uniform=lam, mu_coverage=mu, values=values
        )
        plans = pruner.plan_round(range(k), 1)
        local = local_max_value_solution(profile, budgets, values)
        sf = summarize_plans(profile, plans, values, lam, mu)
        sl = summarize_plans(profile, local, values, lam, mu)
        cov_gains.append(sf["coverage_rate"] - sl["coverage_rate"])
        L_gains.append(sl["L_uniform"] - sf["L_uniform"])
        obj_gains.append(sf["objective"] - sl["objective"])
        if sf["objective"] > sl["objective"] + 1e-12:
            obj_better += 1
        elif abs(sf["objective"] - sl["objective"]) <= 1e-12:
            obj_equal += 1
        else:
            obj_worse += 1
        count_std_focup.append(sf["count_std"])
        count_std_local.append(sl["count_std"])
        if sf["coverage_count"] > sl["coverage_count"]:
            better_cov += 1
        elif sf["coverage_count"] == sl["coverage_count"]:
            equal_cov += 1
        else:
            worse_cov += 1
        if sf["L_uniform"] < sl["L_uniform"] - 1e-12:
            lower_L += 1
        elif abs(sf["L_uniform"] - sl["L_uniform"]) <= 1e-12:
            equal_L += 1
        else:
            higher_L += 1
    return {
        "scenarios": 200,
        "coverage_count_better_equal_worse": [better_cov, equal_cov, worse_cov],
        "L_uniform_lower_equal_higher": [lower_L, equal_L, higher_L],
        "global_objective_better_equal_worse_vs_local": [obj_better, obj_equal, obj_worse],
        "mean_global_objective_gain_vs_local": sum(obj_gains) / len(obj_gains),
        "mean_coverage_rate_gain_vs_local": sum(cov_gains) / len(cov_gains),
        "mean_L_uniform_reduction_vs_local": sum(L_gains) / len(L_gains),
        "mean_module_coverage_count_std_focup": sum(count_std_focup) / len(count_std_focup),
        "mean_module_coverage_count_std_local": sum(count_std_local) / len(count_std_local),
    }


def test_lambda_penalty():
    rng = random.Random(9)
    lam_values = [0.0, 0.5, 5.0, 50.0]
    diff_from_zero = {lam: 0 for lam in lam_values}
    coverage_change = {lam: [] for lam in lam_values}
    L_change = {lam: [] for lam in lam_values}
    # Also check mu effectiveness at fixed lambda.
    mu_values = [0.0, 1.0, 5.0]
    mu_cov = {mu: [] for mu in mu_values}
    trials = 100
    for trial in range(trials):
        n = 8
        k = 3
        profile = random_profile(rng, n)
        full_peak = profile.estimated_peak_bytes(set(range(n)))
        budgets = [int(rng.uniform(0.2, 0.6) * full_peak) for _ in range(k)]
        values = {i: rng.uniform(0.5, 5.0) for i in range(n)}
        base = None
        for lam in lam_values:
            pruner = FixedValuePruner(
                profile, budgets, lambda_uniform=lam, mu_coverage=1.0, values=values
            )
            plans = pruner.plan_round(range(k), 1)
            s = summarize_plans(profile, plans, values, lam, 1.0)
            if lam == 0.0:
                base = s
            else:
                if s["covered"] != base["covered"] or s["client_sizes"] != base["client_sizes"]:
                    diff_from_zero[lam] += 1
                coverage_change[lam].append(s["coverage_count"] - base["coverage_count"])
                L_change[lam].append(s["L_uniform"] - base["L_uniform"])
        for mu in mu_values:
            pruner = FixedValuePruner(
                profile, budgets, lambda_uniform=0.5, mu_coverage=mu, values=values
            )
            plans = pruner.plan_round(range(k), 1)
            s = summarize_plans(profile, plans, values, 0.5, mu)
            mu_cov[mu].append(s["coverage_rate"])
    out = {
        "trials": trials,
        "lambda": {
            str(lam): {
                "different_from_lambda0": diff_from_zero[lam],
                "mean_coverage_count_delta": (
                    sum(coverage_change[lam]) / trials if lam != 0.0 else 0.0
                ),
                "mean_L_uniform_delta": (
                    sum(L_change[lam]) / trials if lam != 0.0 else 0.0
                ),
            }
            for lam in lam_values
        },
        "mu_mean_coverage_rate": {
            str(mu): sum(mu_cov[mu]) / trials for mu in mu_values
        },
    }
    return out


def main():
    results = {
        "constraints": test_constraints(),
        "global_vs_local": test_global_vs_local(),
        "coverage_effectiveness_random": test_coverage_effectiveness_random(),
        "lambda_penalty": test_lambda_penalty(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
