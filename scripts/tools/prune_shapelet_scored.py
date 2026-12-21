#!/usr/bin/env python3
"""Prune complete Shapelets using externally computed score JSON.

This is the isolated companion to ``algo.shapelet_scoring``.  It reuses the
exact global knapsack planner and physical pruner from ``algo.shapelet_knapsack``
while skipping training-data response extraction, so the default
``prune_shapelet_checkpoint.py`` (response std / mean_abs) remains untouched.
"""

from __future__ import annotations

import argparse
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
    BRANCH_ORDER,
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


def _atomic_torch_save(obj, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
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


def _normalize_scores(
    raw_scores: dict,
    layout: dict,
) -> dict:
    normalized = {}
    for length in layout["scale_lengths"]:
        length = int(length)
        entry = raw_scores.get(str(length), raw_scores.get(length))
        if entry is None:
            raise SystemExit(f"score JSON missing scale length {length}")
        normalized[length] = {}
        widths = layout["mix_branch_counts"][length]
        for branch, expected in zip(BRANCH_ORDER, widths):
            values = entry.get(branch)
            if values is None:
                raise SystemExit(f"score JSON missing scale {length} branch {branch}")
            arr = np.asarray(values, dtype=np.float64).reshape(-1)
            if arr.size != int(expected):
                raise SystemExit(
                    f"score size mismatch at scale {length} branch {branch}: "
                    f"{arr.size} != {expected}"
                )
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f"non-finite scores at scale {length} branch {branch}")
            normalized[length][branch] = arr
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--load-state", required=True)
    parser.add_argument("--score-json", required=True)
    parser.add_argument("--prune-rate", type=float, required=True)
    parser.add_argument("--plan-out", required=True)
    parser.add_argument("--pruned-encoder-out", required=True)
    parser.add_argument("--pruned-full-out", default=None)
    parser.add_argument("--min-slots-per-scale", type=int, default=3)
    parser.add_argument("--budget-mode", choices=["closest", "at_most"], default="closest")
    parser.add_argument(
        "--allocation-mode",
        choices=[
            "parameter_constrained",
            "slot_balanced",
            "balanced_branch",
            "load_balanced",
            "global_importance",
        ],
        default="parameter_constrained",
    )
    parser.add_argument("--series-length", type=int, default=None)
    parser.add_argument(
        "--scale-load-balance",
        choices=["none", "uniform", "demand_weighted"],
        default=None,
        help="Target scale-load share mode for allocation_mode=load_balanced",
    )
    parser.add_argument(
        "--scale-demand-json",
        default=None,
        help="Optional JSON mapping {scale_length: nonnegative_demand}",
    )
    parser.add_argument(
        "--branch-load-coeffs",
        default="eu=1.0,co=0.6,cc=0.5",
        help="Comma-separated branch compute/memory proxy coefficients",
    )
    parser.add_argument("--branch-load-weight", type=float, default=0.5)
    parser.add_argument("--branch-count-weight", type=float, default=0.5)
    parser.add_argument("--branch-importance-weight", type=float, default=0.1)
    parser.add_argument("--scale-load-weight", type=float, default=1.0)
    parser.add_argument("--scale-rate-weight", type=float, default=0.0)
    parser.add_argument("--scale-min-share", type=float, default=None)
    parser.add_argument("--scale-max-share", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    branch_load_coefficients = {}
    for part in str(args.branch_load_coeffs).split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise SystemExit(f"invalid --branch-load-coeffs item: {part}")
        key, value = part.split("=", 1)
        branch_load_coefficients[key.strip().lower()] = float(value)
    scale_demand = None
    if args.scale_demand_json:
        with open(args.scale_demand_json, "r", encoding="utf-8") as handle:
            scale_demand = json.load(handle)

    outputs = [args.plan_out, args.pruned_encoder_out]
    if args.pruned_full_out:
        outputs.append(args.pruned_full_out)
    if not args.force:
        existing = [path for path in outputs if os.path.exists(path)]
        if existing:
            raise SystemExit(f"[shapelet-prune-scored] outputs already exist (use --force): {existing}")

    with open(args.score_json, "r", encoding="utf-8") as handle:
        score_payload = json.load(handle)
    raw_scores = score_payload.get("scores", score_payload)
    score_meta = score_payload.get("meta")
    if not isinstance(score_meta, dict):
        score_meta = {
            "method": score_payload.get("method", "external_scores"),
            "score_source": score_payload.get("score_source", "external_json"),
            "score_json": os.path.abspath(args.score_json),
        }
    else:
        score_meta = dict(score_meta)
        score_meta["score_json"] = os.path.abspath(args.score_json)
        score_meta.setdefault("method", score_payload.get("method", "external_scores"))
        score_meta.setdefault("score_source", score_payload.get("score_source", "external_json"))

    print(f"[shapelet-prune-scored] loading checkpoint: {args.load_state}", flush=True)
    raw_obj = torch_load(args.load_state)
    raw_state = unwrap_state_dict(raw_obj)
    encoder_state, is_wrapper = extract_encoder_state(raw_state)
    layout = infer_shapelet_layout(encoder_state)
    scores = _normalize_scores(raw_scores, layout)
    print(
        f"[shapelet-prune-scored] layout: scales={list(layout['shapelets_size_and_len'].items())} "
        f"branches={list(layout['mix_branch_counts'].values())} D={layout['in_channels']} "
        f"C={layout['num_classes']} wrapper={is_wrapper}",
        flush=True,
    )
    print(
        f"[shapelet-prune-scored] score_method={score_meta.get('method')} "
        f"source={score_meta.get('score_source')} prune_rate={args.prune_rate} "
        f"allocation_mode={args.allocation_mode} min_slots={args.min_slots_per_scale}",
        flush=True,
    )

    plan = plan_shapelet_knapsack(
        scores,
        layout["shapelets_size_and_len"],
        layout["mix_branch_counts"],
        layout["in_channels"],
        float(args.prune_rate),
        min_slots_per_scale=int(args.min_slots_per_scale),
        budget_mode=args.budget_mode,
        allocation_mode=args.allocation_mode,
        importance_meta=score_meta,
        series_length=args.series_length,
        scale_load_balance=args.scale_load_balance,
        scale_demand=scale_demand,
        branch_load_coefficients=branch_load_coefficients,
        branch_load_weight=float(args.branch_load_weight),
        branch_count_weight=float(args.branch_count_weight),
        branch_importance_weight=float(args.branch_importance_weight),
        scale_load_weight=float(args.scale_load_weight),
        scale_rate_weight=float(args.scale_rate_weight),
        scale_min_share=args.scale_min_share,
        scale_max_share=args.scale_max_share,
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
        wrapper_validation = {
            "wrapper_tensors_checked": 0,
            "retained_feature_dim": int(plan["retained_slots"]),
        }

    seq_len = max(int(k) for k in layout["shapelets_size_and_len"].keys()) + 2
    sample_batch = torch.randn(1, int(layout["in_channels"]), seq_len)
    forward_validation = validate_pruned_state(
        pruned_encoder,
        plan,
        sample_batch=sample_batch,
        num_classes=int(layout["num_classes"] or 2),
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
        "importance_method": score_meta.get("method"),
        "score_source": score_meta.get("score_source"),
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
        "deleted_branch_totals": plan.get("deleted_branch_totals"),
        "retained_branch_totals": plan.get("retained_branch_totals"),
        "load_balance": {
            key: plan.get("load_balance", {}).get(key)
            for key in (
                "enabled",
                "target_mode",
                "series_length",
                "total_original_load",
                "total_retained_load",
                "actual_load_prune_rate",
                "target_load_sse_relative",
                "actual_share_sse",
                "share_bounds_satisfied",
            )
        },
        "feature_dim": forward_validation["feature_dim"],
        "plan_out": os.path.abspath(args.plan_out),
        "pruned_encoder_out": os.path.abspath(args.pruned_encoder_out),
        "pruned_full_out": plan.get("pruned_full_path"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
