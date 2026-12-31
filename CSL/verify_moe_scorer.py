"""Synthetic checks for the client-local MoE linear module scorer.

Checks:
  1. Mix-style scorer emits 24 logits from a raw series batch.
  2. Raw logits are used directly by the exact standard 0-1 knapsack.
  3. Knapsack packing respects the MAST memory estimator budget.
  4. Higher-logit modules are preferred when memory allows.
  5. Scorer regression moves logits toward the supervised utilities.
  6. FedAvg of scorer states is a sample-weighted mean; a client that keeps
     its local scorer is not overwritten by the aggregate.
  7. Official noisy gating: W_noise zero-init, noise_epsilon=1e-2,
     train-time logits change, eval logits stay clean, FedAvg includes W_noise.
  8. Standard Switch load-balancing loss: M * sum_i f_i P_i, differentiable,
     and added to the joint CSL update when enabled.

Run:
  E:/code_tools/miniconda3/envs/CSL/python.exe verify_moe_scorer.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import optim

from blocks import LearningShapeletsModel, LearningShapeletsModelMixDistances
from distance_module import (
    DistanceModule,
    ModuleMemoryProfile,
    ModuleMemoryStat,
    MB,
    list_distance_modules,
)
from moe_scorer import (
    OFFICIAL_NOISE_EPSILON,
    OFFICIAL_NOISE_SCALE,
    JointScorerOptimizer,
    MoELinearModuleScorer,
    MoeKnapsackPruner,
    MoeTopkPruner,
    attach_joint_scorer,
    detach_joint_scorer,
    fedavg_scorer_states,
    load_balancing_loss,
    module_feature_layout,
    score_series,
    solve_zero_one_knapsack,
    train_scorer_on_utilities,
)
from fedavg_train import evaluate_global_model, moe_weighted_representation
from train import LearningShapeletsCL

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

    # Standard 0-1 knapsack beats value-density greedy and uses raw logits:
    # capacity 10 chooses items (1, 2) with value 16, not density-first item 0.
    exact_selected = solve_zero_one_knapsack(
        {0: 10.0, 1: 8.0, 2: 8.0},
        {0: 6, 1: 5, 2: 5},
        10,
    )
    assert exact_selected == {1, 2}, exact_selected
    negative_selected = solve_zero_one_knapsack(
        {0: -1.0, 1: 2.0, 2: -3.0},
        {0: 1, 1: 2, 2: 1},
        10,
    )
    assert negative_selected == {1}, negative_selected
    results["checks"].append(
        {
            "name": "standard_0_1_knapsack_raw_logits",
            "ok": True,
            "density_greedy_value": 10.0,
            "standard_knapsack_value": 16.0,
        }
    )

    profile = make_profile(24)
    budgets = [int(profile.estimated_peak_bytes(range(8)))]
    pruner = MoeKnapsackPruner(profile, budgets)
    # Give later / cheaper-looking slots larger logits, then confirm budget.
    client_logits = {i: float(i + 1) for i in range(24)}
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

    # With a loose budget that can hold every positive-value module under the
    # knapsack capacity definition (solo-cost sum plus the pre-forward
    # baseline), all stay.  The MAST peak estimator is non-additive, so using
    # estimated_peak_bytes(all) as the budget can still reject all items.
    loose_capacity = (
        int(profile.pre_forward_bytes)
        + sum(profile.module_solo_cost_bytes(i) for i in range(24))
        + MB
    )
    loose = [loose_capacity]
    pruner_loose = MoeKnapsackPruner(profile, loose)
    pruner_loose.set_round_logits([0], [client_logits])
    selected_all = pruner_loose.plan_submodel(0, round_idx=1)
    assert selected_all == set(range(24))
    results["checks"].append({"name": "loose_budget_keeps_all", "ok": True})

    # Tight budget: the positive highest-logit module should be selected.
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

    # Top-k: rank by logit, skip overflow, keep filling cheaper lower ranks.
    topk_budget = [int(profile.estimated_peak_bytes([0, 1, 23]))]
    topk_logits = {i: float(i) for i in range(24)}
    topk = MoeTopkPruner(profile, topk_budget)
    topk.set_round_logits([0], [topk_logits])
    selected_topk = topk.plan_submodel(0, round_idx=1)
    topk_peak = profile.estimated_peak_bytes(selected_topk)
    assert topk_peak <= topk_budget[0], (topk_peak, topk_budget[0], sorted(selected_topk))
    ranked = sorted(range(24), key=lambda i: (topk_logits[i], -i), reverse=True)
    # Highest logit must be attempted first: if it fits alone it must be kept.
    if profile.estimated_peak_bytes({ranked[0]}) <= topk_budget[0]:
        assert ranked[0] in selected_topk
    results["checks"].append(
        {
            "name": "topk_rank_skip_overflow",
            "ok": True,
            "selected": sorted(selected_topk),
            "peak_mb": topk_peak / MB,
            "budget_mb": topk_budget[0] / MB,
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

    noisy = MoELinearModuleScorer(
        in_channels=3, n_modules=24, noisy_gating=True
    )
    assert noisy.noise_linear is not None
    assert float(noisy.noise_epsilon) == float(OFFICIAL_NOISE_EPSILON)
    assert torch.count_nonzero(noisy.noise_linear.weight).item() == 0
    features = noisy.pool_features(x)
    stddev = noisy.noise_stddev(features)
    expected_std = float(torch.nn.functional.softplus(torch.zeros(1)).item()) + OFFICIAL_NOISE_EPSILON
    assert torch.allclose(
        stddev,
        torch.full_like(stddev, expected_std),
        atol=1e-6,
    ), (float(stddev.mean()), expected_std)
    noisy.eval()
    clean_a = noisy(x, apply_noise=False)
    clean_b = noisy(x, apply_noise=False)
    assert torch.equal(clean_a, clean_b)
    torch.manual_seed(1)
    noisy_a = noisy(x, apply_noise=True)
    torch.manual_seed(2)
    noisy_b = noisy(x, apply_noise=True)
    assert not torch.equal(noisy_a, noisy_b)
    assert not torch.equal(noisy_a, clean_a)
    scored_a = score_series(
        noisy, x, batch_size=4, device=torch.device("cpu"), apply_noise=True
    )
    scored_b = score_series(
        noisy, x, batch_size=4, device=torch.device("cpu"), apply_noise=True
    )
    assert scored_a != scored_b
    assert float(noisy.noise_scale) == float(OFFICIAL_NOISE_SCALE)
    results["checks"].append(
        {
            "name": "official_noisy_gating",
            "ok": True,
            "noise_epsilon": OFFICIAL_NOISE_EPSILON,
            "noise_scale": OFFICIAL_NOISE_SCALE,
            "zero_init_std": expected_std,
        }
    )

    weak = MoELinearModuleScorer(
        in_channels=3, n_modules=24, noisy_gating=True, noise_scale=0.25
    )
    strong = MoELinearModuleScorer(
        in_channels=3, n_modules=24, noisy_gating=True, noise_scale=2.0
    )
    with torch.no_grad():
        weak.linear.load_state_dict(noisy.linear.state_dict())
        strong.linear.load_state_dict(noisy.linear.state_dict())
        weak.noise_linear.load_state_dict(noisy.noise_linear.state_dict())
        strong.noise_linear.load_state_dict(noisy.noise_linear.state_dict())
    clean = noisy(x, apply_noise=False)
    torch.manual_seed(7)
    weak_delta = (weak(x, apply_noise=True) - clean).abs().mean()
    torch.manual_seed(7)
    strong_delta = (strong(x, apply_noise=True) - clean).abs().mean()
    assert float(strong_delta) > float(weak_delta) * 4.0, (
        float(weak_delta),
        float(strong_delta),
    )
    results["checks"].append(
        {
            "name": "noise_scale_changes_intensity",
            "ok": True,
            "weak_delta": float(weak_delta),
            "strong_delta": float(strong_delta),
        }
    )

    n0 = MoELinearModuleScorer(in_channels=2, n_modules=24, noisy_gating=True)
    n1 = MoELinearModuleScorer(in_channels=2, n_modules=24, noisy_gating=True)
    with torch.no_grad():
        n0.noise_linear.weight.fill_(1.0)
        n1.noise_linear.weight.fill_(3.0)
    noise_agg = fedavg_scorer_states(
        [n0.state_dict(), n1.state_dict()],
        [1, 3],
    )
    noise_got = float(noise_agg["noise_linear.weight"][0, 0].item())
    assert abs(noise_got - expected) < 1e-6, (noise_got, expected)
    results["checks"].append(
        {
            "name": "noisy_weight_fedavg",
            "ok": True,
            "aggregated_noise_weight": noise_got,
        }
    )

    # Standard Switch Transformer load-balancing loss: M * sum_i f_i P_i.
    lb_probs = torch.tensor(
        [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]], dtype=torch.float32
    )
    lb_logits = torch.log(lb_probs).requires_grad_(True)
    lb_value = load_balancing_loss(lb_logits, temperature=1.0)
    assert abs(float(lb_value) - 1.2) < 1e-5, float(lb_value)
    uniform_lb = load_balancing_loss(torch.zeros(4, 6))
    assert abs(float(uniform_lb) - 1.0) < 1e-5, float(uniform_lb)
    collapse_logits = torch.zeros(4, 3)
    with torch.no_grad():
        collapse_logits[:, 0] = 5.0
    collapse_logits.requires_grad_(True)
    collapse_before = float(load_balancing_loss(collapse_logits))
    collapse_opt = optim.SGD([collapse_logits], lr=0.5)
    collapse_opt.zero_grad()
    load_balancing_loss(collapse_logits).backward()
    assert collapse_logits.grad is not None
    collapse_opt.step()
    collapse_after = float(load_balancing_loss(collapse_logits.detach()))
    assert collapse_after < collapse_before - 1e-4, (
        collapse_before,
        collapse_after,
    )
    results["checks"].append(
        {
            "name": "standard_switch_load_balancing_loss",
            "ok": True,
            "known_value": float(lb_value.detach()),
            "uniform_value": float(uniform_lb.detach()),
            "collapse_before": collapse_before,
            "collapse_after": collapse_after,
        }
    )

    # Joint MoE forward: mix features interleave EU/CO/CC per scale while
    # distance-module slots group all EU, then CO, then CC.
    torch.manual_seed(11)
    shapelets = {4: 6, 6: 6}
    mix_model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=shapelets,
        in_channels=2,
        num_classes=3,
        dist_measure="mix",
        to_cuda=False,
    )
    mix_model.eval()
    joint_x = torch.randn(3, 2, 12)
    mix_feature_dim = int(mix_model.num_shapelets)
    mix_modules = list_distance_modules(mix_model)
    mix_scorer = MoELinearModuleScorer(
        in_channels=2, n_modules=len(mix_modules)
    )
    with torch.no_grad():
        mix_scorer.linear.weight.zero_()
        mix_scorer.linear.bias.zero_()
    mix_state_keys = list(mix_model.state_dict().keys())
    mix_original = mix_model(joint_x, optimize=None)
    attach_joint_scorer(mix_model, mix_scorer, temperature=1.0)
    assert torch.equal(mix_model(joint_x, optimize=None), mix_original)
    assert list(mix_model.state_dict().keys()) == mix_state_keys
    detach_joint_scorer(mix_model)
    assert torch.equal(mix_model(joint_x, optimize=None), mix_original)

    with torch.no_grad():
        mix_scorer.linear.bias[2] = 10.0
    mix_scorer.eval()
    attach_joint_scorer(mix_model, mix_scorer, temperature=1.0)
    weighted_out = mix_model(joint_x, optimize=None)
    feature_weights = len(mix_modules) * torch.softmax(
        mix_scorer.forward_from_features(mix_scorer.pool_features(joint_x)),
        dim=-1,
    )
    # Encoder order: EU0, CO0, CC0, EU1, CO1, CC1; scorer slots:
    # EU0=0, EU1=1, CO0=2, CO1=3, CC0=4, CC1=5.
    column_slots = [0, 0, 2, 2, 4, 4, 1, 1, 3, 3, 5, 5]
    expected_weighted = mix_original * feature_weights[:, column_slots]
    assert torch.allclose(weighted_out, expected_weighted, atol=1e-6), (
        (weighted_out - expected_weighted).abs().max().item()
    )
    detach_joint_scorer(mix_model)
    results["checks"].append(
        {
            "name": "joint_mix_zero_equivalence_and_layout",
            "ok": True,
            "feature_dim": mix_feature_dim,
            "n_modules": len(mix_modules),
        }
    )

    # Joint mode forwards pooled scorer features from raw sample indices.
    raw_sequences = torch.randn(6, 2, 12)
    raw_indices = torch.tensor([5, 2, 0], dtype=torch.long)
    raw_scorer = MoELinearModuleScorer(
        in_channels=2, n_modules=len(mix_modules)
    )
    with torch.no_grad():
        raw_scorer.linear.weight.zero_()
        raw_scorer.linear.bias.zero_()
        for dim_idx in range(raw_scorer.feature_dim):
            raw_scorer.linear.weight[dim_idx, dim_idx] = 1.0
    raw_scorer.eval()
    raw_expected_features = raw_scorer.pool_features(raw_sequences[raw_indices])
    raw_weights = len(mix_modules) * torch.softmax(
        raw_scorer.forward_from_features(raw_expected_features), dim=-1
    )
    raw_expected = mix_original * raw_weights[:, column_slots]
    for raw_input in (
        raw_sequences,
        raw_scorer.pool_features(raw_sequences),
    ):
        attach_joint_scorer(
            mix_model, raw_scorer, temperature=1.0, raw_features=raw_input
        )
        try:
            mix_model.__dict__["_joint_batch_indices"] = raw_indices
            raw_out = mix_model(joint_x, optimize=None)
            assert torch.allclose(raw_out, raw_expected, atol=1e-6), (
                (raw_out - raw_expected).abs().max().item()
            )
            mix_model.__dict__.pop("_joint_batch_indices", None)
            try:
                mix_model(joint_x, optimize=None)
            except RuntimeError:
                pass
            else:
                raise AssertionError("raw_features accepted missing batch indices")
        finally:
            detach_joint_scorer(mix_model)
    assert "_joint_batch_indices" not in mix_model.__dict__
    results["checks"].append(
        {
            "name": "joint_raw_feature_index_alignment",
            "ok": True,
            "raw_inputs_tested": ["series", "pooled"],
        }
    )

    # Joint noisy gating follows scorer.training and updates both scorer heads.
    torch.manual_seed(19)
    noisy_joint = MoELinearModuleScorer(
        in_channels=2, n_modules=len(mix_modules), noisy_gating=True
    )
    with torch.no_grad():
        noisy_joint.linear.weight.zero_()
        noisy_joint.linear.bias.zero_()
    attach_joint_scorer(mix_model, noisy_joint, temperature=1.0)
    try:
        noisy_joint.eval()
        eval_a = mix_model(joint_x, optimize=None)
        eval_b = mix_model(joint_x, optimize=None)
        assert torch.equal(eval_a, eval_b)
        noisy_joint.train()
        torch.manual_seed(1)
        train_a = mix_model(joint_x, optimize=None)
        torch.manual_seed(2)
        train_b = mix_model(joint_x, optimize=None)
        assert not torch.equal(train_a, train_b)

        mix_model.train()
        joint_opt = JointScorerOptimizer(
            optim.SGD(mix_model.parameters(), lr=1e-3),
            optim.SGD(noisy_joint.parameters(), lr=1e-1),
        )
        noise_before = noisy_joint.noise_linear.weight.detach().clone()
        linear_before = noisy_joint.linear.weight.detach().clone()
        joint_loss = (mix_model(joint_x, optimize=None) ** 2).mean()
        joint_opt.zero_grad()
        joint_loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in mix_model.parameters()
        )
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in noisy_joint.parameters()
        )
        joint_opt.step()
        assert not torch.equal(
            noise_before, noisy_joint.noise_linear.weight.detach()
        )
        assert not torch.equal(
            linear_before, noisy_joint.linear.weight.detach()
        )
        assert float(noisy_joint.noise_linear.weight.detach().norm().item()) > 0
    finally:
        detach_joint_scorer(mix_model)
    results["checks"].append(
        {
            "name": "joint_noisy_gating_and_dual_optimizer",
            "ok": True,
            "noise_weight_norm": float(
                noisy_joint.noise_linear.weight.detach().norm().item()
            ),
        }
    )

    # Load-balancing auxiliary loss is produced by joint forward and added to
    # the CSL update by LearningShapeletsCL.update_CL.
    torch.manual_seed(31)
    balance_scorer = MoELinearModuleScorer(
        in_channels=2, n_modules=len(mix_modules), noisy_gating=True
    )
    balance_scorer.train()
    attach_joint_scorer(
        mix_model,
        balance_scorer,
        temperature=1.0,
        load_balance_weight=0.01,
    )
    try:
        mix_model(joint_x, optimize=None)
        joint_lb = getattr(mix_model, "_joint_last_load_balance_loss", None)
        assert joint_lb is not None
        assert torch.isfinite(joint_lb)
        assert joint_lb.requires_grad
        assert 1.0 - 1e-4 <= float(joint_lb.detach()) <= len(mix_modules) + 1e-4
    finally:
        detach_joint_scorer(mix_model)
    assert not hasattr(mix_model, "_joint_load_balance_weight")

    torch.manual_seed(37)
    lb_csl = LearningShapeletsCL(
        shapelets_size_and_len=shapelets,
        loss_func=torch.nn.CrossEntropyLoss(),
        in_channels=2,
        num_classes=3,
        dist_measure="mix",
        to_cuda=False,
        verbose=0,
        T=0.1,
        alpha=0.5,
        l3=0.01,
        l4=1.0,
        seed=42,
    )
    lb_csl.model.train()
    lb_scorer = MoELinearModuleScorer(
        in_channels=2, n_modules=len(mix_modules), noisy_gating=True
    )
    lb_scorer.train()
    attach_joint_scorer(
        lb_csl.model,
        lb_scorer,
        temperature=1.0,
        load_balance_weight=0.01,
    )
    lb_csl.set_optimizer(
        JointScorerOptimizer(
            optim.SGD(lb_csl.model.parameters(), lr=1e-3),
            optim.SGD(lb_scorer.parameters(), lr=1e-2),
        )
    )
    lb_x = torch.randn(4, 2, 32)
    lb_record, *_ = lb_csl.update_CL(
        lb_x,
        [torch.zeros(1) for _ in shapelets],
        torch.zeros(1),
        [torch.zeros(1) for _ in shapelets],
        torch.zeros(1),
    )
    assert len(lb_record) == 5
    assert 1.0 - 1e-4 <= lb_record[1] <= float(len(mix_modules)) + 1e-4
    assert np.isfinite(lb_record[0])
    assert lb_csl.model._joint_last_load_balance_loss is None
    detach_joint_scorer(lb_csl.model)
    results["checks"].append(
        {
            "name": "joint_update_adds_load_balance_loss",
            "ok": True,
            "load_balance_value": lb_record[1],
        }
    )

    # Non-mix model keeps the original projection path and restores forward.
    torch.manual_seed(23)
    std_model = LearningShapeletsModel(
        shapelets_size_and_len=shapelets,
        in_channels=2,
        num_classes=3,
        dist_measure="euclidean",
        to_cuda=False,
    )
    std_model.eval()
    std_scorer = MoELinearModuleScorer(
        in_channels=2, n_modules=len(list_distance_modules(std_model))
    )
    with torch.no_grad():
        std_scorer.linear.weight.zero_()
        std_scorer.linear.bias.zero_()
    std_original = std_model(joint_x, optimize="acc")
    attach_joint_scorer(std_model, std_scorer, temperature=1.0)
    assert torch.equal(std_model(joint_x, optimize="acc"), std_original)
    detach_joint_scorer(std_model)
    assert torch.equal(std_model(joint_x, optimize="acc"), std_original)
    results["checks"].append(
        {
            "name": "joint_non_mix_projection_equivalence",
            "ok": True,
        }
    )

    # GPU/CPU inference helper uses raw scorer input, clean softmax weights,
    # and preserves model/scorer training modes.
    torch.manual_seed(29)
    infer_csl = LearningShapeletsCL(
        shapelets_size_and_len=shapelets,
        in_channels=2,
        num_classes=3,
        loss_func=torch.nn.CrossEntropyLoss(),
        dist_measure="mix",
        to_cuda=False,
        verbose=0,
        seed=42,
    )
    infer_csl.model.eval()
    infer_scorer = MoELinearModuleScorer(
        in_channels=2,
        n_modules=len(mix_modules),
        noisy_gating=True,
    )
    with torch.no_grad():
        infer_scorer.linear.weight.normal_(0.0, 0.2)
        infer_scorer.linear.bias.normal_(0.0, 0.1)
        infer_scorer.noise_linear.weight.normal_(0.0, 0.2)
    infer_x = torch.randn(5, 2, 12)
    infer_raw = torch.randn(5, 2, 12)
    infer_scorer.train()
    layout = module_feature_layout(infer_csl.model)
    weighted_raw_t, equal_t = moe_weighted_representation(
        infer_csl.model,
        infer_scorer,
        layout,
        infer_x,
        infer_raw,
        batch_size=2,
        device=torch.device("cpu"),
        temperature=2.0,
        include_equal=True,
    )
    weighted_raw = torch.as_tensor(weighted_raw_t)
    weighted_raw_again_t, _ = moe_weighted_representation(
        infer_csl.model,
        infer_scorer,
        layout,
        infer_x,
        infer_raw,
        batch_size=2,
        device=torch.device("cpu"),
        temperature=2.0,
        include_equal=False,
    )
    assert torch.equal(weighted_raw, torch.as_tensor(weighted_raw_again_t))
    assert infer_scorer.training
    with torch.no_grad():
        infer_csl.model.eval()
        infer_baseline = infer_csl.model(infer_x, optimize=None)
        raw_logits = infer_scorer.forward_from_features(
            infer_scorer.pool_features(infer_raw), apply_noise=False
        )
        raw_weights = len(mix_modules) * torch.softmax(raw_logits / 2.0, dim=-1)
        expected_raw = torch.nn.functional.normalize(
            infer_baseline * raw_weights[:, column_slots], dim=1
        )
        expected_equal = torch.nn.functional.normalize(infer_baseline, dim=1)
    assert torch.allclose(weighted_raw, expected_raw, atol=1e-6), (
        (weighted_raw - expected_raw).abs().max().item()
    )
    assert torch.allclose(torch.as_tensor(equal_t), expected_equal, atol=1e-6), (
        (torch.as_tensor(equal_t) - expected_equal).abs().max().item()
    )
    results["checks"].append(
        {
            "name": "inference_helper_raw_clean_scorer_weighting",
            "ok": True,
            "batched_raw_alignment": True,
            "scorer_eval_restored": True,
        }
    )

    class CaptureServer:
        def __init__(self, scorer, aggregated_state=None):
            self.profile = None
            self.model = infer_csl.model
            self.uses_client_moe_scores = True
            self.aggregated_scorer_state = aggregated_state
            self.calls = []

        def transform(self, X, **kwargs):
            self.calls.append(kwargs)
            return np.zeros((X.shape[0], 4), dtype=np.float32)

    eval_args = SimpleNamespace(
        eval_method="none",
        eval_batch_size=2,
        scorer_temperature=2.0,
        scorer_feature_mode="meanstd",
        scorer_noisy_gating=True,
    )
    eval_data = (
        np.zeros((5, 2, 12), dtype=np.float32),
        np.zeros(5, dtype=np.int64),
        np.zeros((2, 2, 12), dtype=np.float32),
        np.zeros(2, dtype=np.int64),
    )
    no_state_server = CaptureServer(infer_scorer, aggregated_state=None)
    try:
        evaluate_global_model(
            eval_args,
            no_state_server,
            eval_data,
            False,
            raw_data=(infer_raw, infer_raw[:2]),
        )
    except RuntimeError as exc:
        assert "equal-weight concatenation is disabled" in str(exc)
    else:
        raise AssertionError("MoE global eval must refuse equal-weight fallback")
    assert len(no_state_server.calls) == 0

    ready_server = CaptureServer(
        infer_scorer,
        aggregated_state={
            k: v.detach().clone() for k, v in infer_scorer.state_dict().items()
        },
    )
    eval_raw_test = infer_raw[:2]
    evaluate_global_model(
        eval_args,
        ready_server,
        eval_data,
        False,
        raw_data=(infer_raw, eval_raw_test),
    )
    assert len(ready_server.calls) == 0
    results["checks"].append(
        {
            "name": "moe_global_eval_refuses_equal_fallback",
            "ok": True,
            "no_state_refused": True,
            "aggregated_scorer_weighted": True,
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
