"""Synthetic checks for the client-local MoE linear module scorer.

Checks:
  1. Mix-style scorer emits 24 logits from a raw series batch.
  2. Logits shift to strictly positive knapsack values while preserving rank.
  3. Knapsack packing respects the MAST memory estimator budget.
  4. Higher-logit modules are preferred when memory allows.
  5. Scorer regression moves logits toward the supervised utilities.
  6. FedAvg of scorer states is a sample-weighted mean; a client that keeps
     its local scorer is not overwritten by the aggregate.

Run:
  E:/code_tools/miniconda3/envs/CSL/python.exe verify_moe_scorer.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import optim

from distance_module import DistanceModule, ModuleMemoryProfile, ModuleMemoryStat, MB
from moe_scorer import (
    MoELinearModuleScorer,
    MoeKnapsackPruner,
    fedavg_scorer_states,
    shift_knapsack_values,
    train_scorer_on_utilities,
)

OUT = Path(__file__).resolve().parent / "design" / "moe_scorer_verify_results.json"


def make_profile(n_modules: int = 24) -> ModuleMemoryProfile:
    stats = []
    dist_cycle = ("euclidean", "cosine", "cross")
    for i in range(n_modules):
        stats.append(
            ModuleMemoryStat(
                module=DistanceModule(
                    index=i,
                    dist_type=dist_cycle[i % 3],
                    length=10 * ((i // 3) + 1),
                    num_shapelets=10,
                    block_index=i,
                ),
                forward_peak_bytes=int((2.0 + 0.15 * i) * MB),
                backward_peak_bytes=int((1.5 + 0.10 * i) * MB),
                retained_bytes=int((0.4 + 0.05 * i) * MB),
                param_bytes=800 + 20 * i,
            )
        )
    return ModuleMemoryProfile(
        stats=tuple(stats),
        full_step_peak_bytes=0,
        pre_forward_bytes=int(8.0 * MB),
    )


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    results = {"checks": []}

    scorer = MoELinearModuleScorer(in_channels=3, n_modules=24)
    x = torch.randn(8, 3, 64)
    logits = scorer(x)
    assert tuple(logits.shape) == (8, 24), tuple(logits.shape)
    results["checks"].append({"name": "logit_shape_24", "ok": True})

    raw = {i: float(logits[0, i].item()) for i in range(24)}
    shifted = shift_knapsack_values(raw, range(24))
    assert all(v > 0 for v in shifted.values())
    order_raw = sorted(raw, key=raw.get)
    order_shift = sorted(shifted, key=shifted.get)
    assert order_raw == order_shift
    results["checks"].append({"name": "shift_preserves_rank", "ok": True})

    profile = make_profile(24)
    budgets = [int(profile.estimated_peak_bytes(range(8)))]
    pruner = MoeKnapsackPruner(profile, budgets)
    # Give later / cheaper-looking slots larger logits, then confirm budget.
    client_logits = {i: float(i) for i in range(24)}
    pruner.set_round_logits([0], [client_logits])
    selected = pruner.plan_submodel(0, round_idx=1)
    peak = profile.estimated_peak_bytes(selected)
    assert peak <= budgets[0], (peak, budgets[0], sorted(selected))
    results["checks"].append(
        {
            "name": "budget_respected",
            "ok": True,
            "selected": sorted(selected),
            "peak_mb": peak / MB,
            "budget_mb": budgets[0] / MB,
        }
    )

    # With a loose budget that can hold every module, all 24 stay selected.
    loose = [int(profile.estimated_peak_bytes(range(24)) + MB)]
    pruner_loose = MoeKnapsackPruner(profile, loose)
    pruner_loose.set_round_logits([0], [client_logits])
    selected_all = pruner_loose.plan_submodel(0, round_idx=1)
    assert selected_all == set(range(24))
    results["checks"].append({"name": "loose_budget_keeps_all", "ok": True})

    # Tight budget: higher value-density modules should be preferred.
    tight = [int(profile.estimated_peak_bytes([23]))]
    high_last = {i: 0.0 for i in range(24)}
    high_last[23] = 10.0
    pruner_tight = MoeKnapsackPruner(profile, tight)
    pruner_tight.set_round_logits([0], [high_last])
    selected_tight = pruner_tight.plan_submodel(0, round_idx=1)
    assert 23 in selected_tight
    results["checks"].append(
        {
            "name": "high_logit_preferred",
            "ok": True,
            "selected": sorted(selected_tight),
        }
    )

    utilities = {i: float(i) for i in range(24)}
    scorer_fit = MoELinearModuleScorer(in_channels=3, n_modules=24)
    opt = optim.SGD(scorer_fit.parameters(), lr=0.05)
    X = torch.randn(32, 3, 48)
    before = scorer_fit(X).mean(dim=0).detach()
    target = torch.tensor([float(i) for i in range(24)])
    target = (target - target.mean()) / target.std(unbiased=False)
    mse_before = float(torch.mean((before - target) ** 2).item())
    train_scorer_on_utilities(
        scorer_fit,
        opt,
        X,
        utilities,
        batch_size=8,
        device=torch.device("cpu"),
        epochs=8,
        entropy_weight=0.0,
    )
    after = scorer_fit(X).mean(dim=0).detach()
    mse_after = float(torch.mean((after - target) ** 2).item())
    assert mse_after < mse_before, (mse_before, mse_after)
    results["checks"].append(
        {
            "name": "utility_regression",
            "ok": True,
            "mse_before": mse_before,
            "mse_after": mse_after,
        }
    )

    s0 = MoELinearModuleScorer(in_channels=2, n_modules=24)
    s1 = MoELinearModuleScorer(in_channels=2, n_modules=24)
    with torch.no_grad():
        for p in s0.parameters():
            p.fill_(1.0)
        for p in s1.parameters():
            p.fill_(3.0)
    aggregated = fedavg_scorer_states(
        [s0.state_dict(), s1.state_dict()],
        [1, 3],
    )
    expected = 0.25 * 1.0 + 0.75 * 3.0
    got = float(aggregated["linear.weight"][0, 0].item())
    assert abs(got - expected) < 1e-6, (got, expected)
    local_before = {k: v.detach().clone() for k, v in s0.state_dict().items()}
    # Simulate "aggregate but do not redispatch": local s0 stays unchanged.
    for key, tensor in local_before.items():
        assert torch.equal(tensor, s0.state_dict()[key])
        assert not torch.equal(tensor, aggregated[key])
    results["checks"].append(
        {
            "name": "aggregate_without_redispatch",
            "ok": True,
            "aggregated_weight": got,
        }
    )

    results["all_ok"] = all(item["ok"] for item in results["checks"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2), flush=True)
    if not results["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
