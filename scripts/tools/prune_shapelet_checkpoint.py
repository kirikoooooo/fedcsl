#!/usr/bin/env python3
"""Generate a complete-Shapelet knapsack plan and physically prune a checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.shapelet_knapsack import (  # noqa: E402
    compute_shapelet_importances,
    extract_encoder_state,
    infer_shapelet_layout,
    plan_shapelet_knapsack,
    prune_encoder_state_dict,
    prune_ssl_state_dict,
    save_plan,
    torch_load,
    unwrap_state_dict,
    validate_pruned_state,
)
from dataset_utils import (  # noqa: E402
    LoadDataset_Epilepsy,
    LoadDataset_HAR,
    LoadDataset_SleepEDF,
    LoadDataset_UEA,
)


def _load_training_data(
    dataset: str,
    num_clients: int,
    alpha: float,
    *,
    sleepedf_train_fraction: float = 1.0,
    sleepedf_test_fraction: float = 1.0,
    sleepedf_subset_seed: int = 42,
):
    with contextlib.redirect_stdout(io.StringIO()):
        if dataset == "HAR":
            X_all, _y, _Xt, _yt, _Xf, _yf = LoadDataset_HAR(num_clients, alpha)
        elif dataset == "Epilepsy-TSTCC":
            X_all, _y, _Xt, _yt, _Xf, _yf = LoadDataset_Epilepsy(num_clients, alpha)
        elif dataset == "SleepEDF":
            X_all, _y, _Xt, _yt, _Xf, _yf = LoadDataset_SleepEDF(
                num_clients,
                alpha,
                train_fraction=float(sleepedf_train_fraction),
                test_fraction=float(sleepedf_test_fraction),
                subset_seed=int(sleepedf_subset_seed),
            )
        else:
            X_all, _y, _Xt, _yt, _Xf, _yf = LoadDataset_UEA(
                dataset, num_clients, dirchlet_alpha=alpha
            )
    if hasattr(X_all, "detach"):
        X_all = X_all.detach().cpu().numpy()
    return np.asarray(X_all, dtype=np.float32)


def _atomic_torch_save(obj, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _validate_wrapper_state(full_state, pruned_encoder, plan) -> dict:
    retained = int(plan["retained_slots"])
    checked = 0
    encoder_subs = set()
    target_subs = set()
    for key, value in full_state.items():
        if key.startswith("encoder."):
            sub = key[len("encoder."):]
            encoder_subs.add(sub)
            if sub not in pruned_encoder:
                raise RuntimeError(f"pruned wrapper missing encoder tensor {sub}")
            if tuple(value.shape) != tuple(pruned_encoder[sub].shape):
                raise RuntimeError(
                    f"wrapper encoder shape mismatch for {sub}: "
                    f"{tuple(value.shape)} != {tuple(pruned_encoder[sub].shape)}"
                )
            checked += 1
        elif key.startswith("target_encoder."):
            sub = key[len("target_encoder."):]
            target_subs.add(sub)
            if sub not in pruned_encoder:
                raise RuntimeError(f"pruned wrapper missing target encoder tensor {sub}")
            if tuple(value.shape) != tuple(pruned_encoder[sub].shape):
                raise RuntimeError(
                    f"wrapper target_encoder shape mismatch for {sub}: "
                    f"{tuple(value.shape)} != {tuple(pruned_encoder[sub].shape)}"
                )
            checked += 1
        elif key in ("projector.0.weight", "target_projector.0.weight"):
            if int(value.shape[1]) != retained:
                raise RuntimeError(
                    f"wrapper {key} input dim {int(value.shape[1])} != retained slots {retained}"
                )
            checked += 1
    if target_subs and target_subs != encoder_subs:
        raise RuntimeError(
            "wrapper target_encoder key set differs from encoder key set: "
            f"missing={sorted(encoder_subs - target_subs)} "
            f"extra={sorted(target_subs - encoder_subs)}"
        )
    return {"wrapper_tensors_checked": checked, "retained_feature_dim": retained}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Complete-Shapelet global knapsack pruning from importance scores."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--load-state", required=True, help="Full encoder or SSL wrapper checkpoint")
    parser.add_argument("--prune-rate", type=float, required=True)
    parser.add_argument("--plan-out", required=True)
    parser.add_argument("--pruned-encoder-out", required=True)
    parser.add_argument("--pruned-full-out", default=None)
    parser.add_argument("--importance-method", choices=["std", "mean_abs"], default="std")
    parser.add_argument("--min-slots-per-scale", type=int, default=3)
    parser.add_argument("--budget-mode", choices=["closest", "at_most"], default="closest")
    parser.add_argument(
        "--allocation-mode",
        choices=[
            "parameter_constrained",
            "slot_balanced",
            "balanced_branch",
            "global_importance",
        ],
        default="parameter_constrained",
        help=(
            "Budget allocation strategy: parameter_constrained (actual parameter budget + "
            "per-scale deleted/retained branch balance), slot_balanced (exact slot budget + "
            "per-scale branch balance), balanced_branch (legacy slot-rate tie-break), or "
            "global_importance."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-client", type=int, default=10)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--sleepedf-train-fraction", type=float, default=0.1)
    parser.add_argument("--sleepedf-test-fraction", type=float, default=0.2)
    parser.add_argument("--sleepedf-subset-seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    outputs = [args.plan_out, args.pruned_encoder_out]
    if args.pruned_full_out:
        outputs.append(args.pruned_full_out)
    if not args.force:
        existing = [path for path in outputs if os.path.exists(path)]
        if existing:
            raise SystemExit(f"[shapelet-prune] outputs already exist (use --force): {existing}")

    print(f"[shapelet-prune] loading checkpoint: {args.load_state}", flush=True)
    raw_obj = torch_load(args.load_state)
    raw_state = unwrap_state_dict(raw_obj)
    encoder_state, is_wrapper = extract_encoder_state(raw_state)
    layout = infer_shapelet_layout(encoder_state)
    print(
        f"[shapelet-prune] layout: scales={list(layout['shapelets_size_and_len'].items())} "
        f"branches={list(layout['mix_branch_counts'].values())} D={layout['in_channels']} "
        f"C={layout['num_classes']} wrapper={is_wrapper}",
        flush=True,
    )

    print(f"[shapelet-prune] loading training split for {args.dataset}", flush=True)
    X_all = _load_training_data(
        args.dataset,
        int(args.num_client),
        float(args.dirichlet_alpha),
        sleepedf_train_fraction=float(args.sleepedf_train_fraction),
        sleepedf_test_fraction=float(args.sleepedf_test_fraction),
        sleepedf_subset_seed=int(args.sleepedf_subset_seed),
    )
    if X_all.ndim != 3 or int(X_all.shape[1]) != int(layout["in_channels"]):
        raise SystemExit(
            f"[shapelet-prune] dataset shape {X_all.shape} incompatible with encoder channels "
            f"{layout['in_channels']}"
        )
    print(
        f"[shapelet-prune] importance on X_train shape={X_all.shape}, method={args.importance_method}, "
        f"min_slots_per_scale={args.min_slots_per_scale}, budget_mode={args.budget_mode}, "
        f"allocation_mode={args.allocation_mode}",
        flush=True,
    )
    importance = compute_shapelet_importances(
        encoder_state,
        X_all,
        batch_size=int(args.batch_size),
        device=args.device,
        method=args.importance_method,
        max_samples=args.max_samples,
        seed=int(args.seed),
    )
    plan = plan_shapelet_knapsack(
        importance["scores"],
        layout["shapelets_size_and_len"],
        layout["mix_branch_counts"],
        layout["in_channels"],
        float(args.prune_rate),
        min_slots_per_scale=int(args.min_slots_per_scale),
        budget_mode=args.budget_mode,
        allocation_mode=args.allocation_mode,
        importance_meta=importance["meta"],
    )
    plan["dataset"] = args.dataset
    plan["source_checkpoint"] = os.path.abspath(args.load_state)
    plan["source_is_ssl_wrapper"] = bool(is_wrapper)
    plan["pruned_encoder_path"] = os.path.abspath(args.pruned_encoder_out)
    plan["pruned_full_path"] = os.path.abspath(args.pruned_full_out) if args.pruned_full_out else None

    if is_wrapper:
        pruned_full, pruned_encoder = prune_ssl_state_dict(raw_state, plan)
        wrapper_validation = _validate_wrapper_state(pruned_full, pruned_encoder, plan)
    else:
        pruned_encoder = prune_encoder_state_dict(encoder_state, plan)
        pruned_full = dict(pruned_encoder)
        wrapper_validation = {"wrapper_tensors_checked": 0, "retained_feature_dim": int(plan["retained_slots"])}

    sample_batch = torch.from_numpy(X_all[: min(4, X_all.shape[0])].copy()).float()
    forward_validation = validate_pruned_state(
        pruned_encoder,
        plan,
        sample_batch=sample_batch,
        num_classes=layout["num_classes"],
    )
    plan["validation"] = {
        "encoder_forward": forward_validation,
        "ssl_wrapper": wrapper_validation,
    }

    save_plan(plan, args.plan_out)
    _atomic_torch_save(pruned_encoder, args.pruned_encoder_out)
    if args.pruned_full_out:
        _atomic_torch_save(pruned_full, args.pruned_full_out)
    elif is_wrapper:
        default_full = os.path.splitext(args.pruned_encoder_out)[0] + "_full.pt"
        _atomic_torch_save(pruned_full, default_full)
        plan["pruned_full_path"] = os.path.abspath(default_full)
        save_plan(plan, args.plan_out)

    summary = {
        "dataset": args.dataset,
        "method_label": plan.get("method_label"),
        "allocation_mode": plan.get("allocation_mode"),
        "budget_metric": plan.get("budget_metric"),
        "target_prune_rate": plan["target_prune_rate"],
        "actual_prune_rate": plan["actual_prune_rate"],
        "total_parameters": plan.get("total_parameters", plan["total_cost"]),
        "target_deleted_parameters": plan.get("target_deleted_parameters", plan["target_budget"]),
        "actual_deleted_parameters": plan.get("actual_deleted_parameters", plan["actual_deleted_cost"]),
        "actual_deleted_cost": plan["actual_deleted_cost"],
        "target_budget": plan["target_budget"],
        "abs_budget_error": plan["abs_budget_error"],
        "exact_budget_feasible": plan.get("exact_budget_feasible"),
        "original_slots": plan["original_slots"],
        "retained_slots": plan["retained_slots"],
        "deleted_slots": plan["deleted_slots"],
        "feature_dim": forward_validation["feature_dim"],
        "plan_out": os.path.abspath(args.plan_out),
        "pruned_encoder_out": os.path.abspath(args.pruned_encoder_out),
        "pruned_full_out": plan.get("pruned_full_path"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
