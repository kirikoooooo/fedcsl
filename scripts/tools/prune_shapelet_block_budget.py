#!/usr/bin/env python3
"""Generate a budgeted complete-block Shapelet plan and partial skipmask."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.shapelet_block_prune import (  # noqa: E402
    BLOCK_METHODS,
    plan_shapelet_block_budget,
)
from algo.shapelet_knapsack import (  # noqa: E402
    extract_encoder_state,
    infer_shapelet_layout,
    load_plan,
    prune_encoder_state_dict,
    prune_ssl_state_dict,
    save_plan,
    torch_load,
    unwrap_state_dict,
    validate_pruned_state,
)
from algo.shapelet_scalar_mask import (  # noqa: E402
    apply_scalar_masks_to_model,
    apply_scalar_masks_to_state_dict,
    build_partial_block_masks,
    save_scalar_mask,
)
from blocks import LearningShapeletsModelMixDistances  # noqa: E402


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
                raise RuntimeError(f"wrapper encoder shape mismatch for {sub}")
            checked += 1
        elif key.startswith("target_encoder."):
            sub = key[len("target_encoder."):]
            target_subs.add(sub)
            if sub not in pruned_encoder:
                raise RuntimeError(f"pruned wrapper missing target encoder tensor {sub}")
            if tuple(value.shape) != tuple(pruned_encoder[sub].shape):
                raise RuntimeError(f"wrapper target_encoder shape mismatch for {sub}")
            checked += 1
        elif key in ("projector.0.weight", "target_projector.0.weight"):
            if int(value.shape[1]) != retained:
                raise RuntimeError(
                    f"wrapper {key} input dim {int(value.shape[1])} != retained slots {retained}"
                )
            checked += 1
    if target_subs and target_subs != encoder_subs:
        raise RuntimeError("wrapper target_encoder key set differs from encoder key set")
    return {"wrapper_tensors_checked": checked, "retained_feature_dim": retained}


def _validate_masked_forward(
    pruned_encoder,
    plan,
    scalar_mask,
    sample_batch: torch.Tensor,
) -> dict:
    num_classes = infer_shapelet_layout(pruned_encoder)["num_classes"]
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=plan["shapelets_size_and_len"],
        in_channels=int(plan["in_channels"]),
        num_classes=int(num_classes or 2),
        dist_measure="mix",
        to_cuda=False,
        mix_branch_counts=plan["mix_branch_counts"],
    )
    model.load_state_dict(dict(pruned_encoder), strict=True)
    apply_scalar_masks_to_model(model, scalar_mask)
    model.eval()
    with torch.no_grad():
        output = model(sample_batch, optimize=None, masking=False)
    return {
        "forward_shape": list(output.shape),
        "masked_coordinates": int(sum(int((~mask).sum().item()) for mask in scalar_mask.values())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Budgeted complete-block Shapelet pruning with partial skipmask residual."
    )
    parser.add_argument("--load-state", required=True, help="Full encoder or SSL wrapper checkpoint")
    parser.add_argument(
        "--reference-plan",
        required=True,
        help="Parameter-constrained plan whose actual_deleted_parameters is the scalar budget target",
    )
    parser.add_argument("--method", choices=list(BLOCK_METHODS), required=True)
    parser.add_argument("--plan-out", required=True)
    parser.add_argument("--pruned-encoder-out", required=True)
    parser.add_argument("--pruned-full-out", default=None)
    parser.add_argument("--partial-mask-out", required=True)
    parser.add_argument("--min-slots-per-scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    outputs = [args.plan_out, args.pruned_encoder_out, args.partial_mask_out]
    if args.pruned_full_out:
        outputs.append(args.pruned_full_out)
    if not args.force:
        existing = [path for path in outputs if os.path.exists(path)]
        if existing:
            raise SystemExit(f"[shapelet-block-prune] outputs already exist (use --force): {existing}")

    reference_plan = load_plan(args.reference_plan)
    target = reference_plan.get("actual_deleted_parameters")
    if target is None:
        target = reference_plan.get("actual_deleted_cost")
    if target is None:
        raise SystemExit(f"[shapelet-block-prune] reference plan has no deletion budget: {args.reference_plan}")
    target = int(round(float(target)))

    raw_obj = torch_load(args.load_state)
    raw_state = unwrap_state_dict(raw_obj)
    encoder_state, is_wrapper = extract_encoder_state(raw_state)
    layout = infer_shapelet_layout(encoder_state)
    print(
        f"[shapelet-block-prune] loading checkpoint={args.load_state} method={args.method} "
        f"target={target} reference={args.reference_plan} wrapper={is_wrapper}",
        flush=True,
    )

    planned = plan_shapelet_block_budget(
        encoder_state,
        target_deleted_parameters=target,
        method=args.method,
        seed=int(args.seed),
        min_slots_per_scale=int(args.min_slots_per_scale),
    )
    plan = planned["plan"]
    partial_specs = planned["partial_specs"]
    plan["source_checkpoint"] = os.path.abspath(args.load_state)
    plan["reference_plan"] = os.path.abspath(args.reference_plan)
    plan["source_is_ssl_wrapper"] = bool(is_wrapper)
    plan["pruned_encoder_path"] = os.path.abspath(args.pruned_encoder_out)
    plan["pruned_full_path"] = os.path.abspath(args.pruned_full_out) if args.pruned_full_out else None

    if int(plan["block_prune"]["full_block_deleted_parameters"]) + int(
        plan["block_prune"]["partial_deleted_parameters"]
    ) != target:
        raise RuntimeError("block budget accounting does not sum to target")

    if is_wrapper:
        pruned_full, pruned_encoder = prune_ssl_state_dict(raw_state, plan)
        wrapper_validation = _validate_wrapper_state(pruned_full, pruned_encoder, plan)
    else:
        pruned_encoder = prune_encoder_state_dict(encoder_state, plan)
        pruned_full = dict(pruned_encoder)
        wrapper_validation = {"wrapper_tensors_checked": 0, "retained_feature_dim": int(plan["retained_slots"])}

    seq_len = max(int(length) for length in layout["scale_lengths"]) + 2
    sample_batch = torch.zeros(2, int(layout["in_channels"]), seq_len, dtype=torch.float32)
    forward_validation = validate_pruned_state(
        pruned_encoder,
        plan,
        sample_batch=sample_batch,
        num_classes=int(layout["num_classes"] or 2),
    )

    scalar_mask = None
    masked_validation = None
    if partial_specs:
        scalar_mask = build_partial_block_masks(pruned_encoder, partial_specs)
        pruned_encoder = apply_scalar_masks_to_state_dict(pruned_encoder, scalar_mask)
        pruned_full = apply_scalar_masks_to_state_dict(pruned_full, scalar_mask)
        masked_validation = _validate_masked_forward(
            pruned_encoder, plan, scalar_mask, sample_batch
        )
        save_scalar_mask(
            scalar_mask,
            args.partial_mask_out,
            target_deleted_parameters=int(target),
            method=str(args.method),
            seed=int(args.seed),
            partial_slot_count=int(len(partial_specs)),
        )
        plan["partial_mask_path"] = os.path.abspath(args.partial_mask_out)
    else:
        plan["partial_mask_path"] = None
    plan["block_prune"]["partial_mask_path"] = plan["partial_mask_path"]
    plan["validation"] = {
        "encoder_forward": forward_validation,
        "ssl_wrapper": wrapper_validation,
        "masked_forward": masked_validation,
        "budget_accounting": {
            "target_deleted_parameters": int(target),
            "full_block_deleted_parameters": int(plan["block_prune"]["full_block_deleted_parameters"]),
            "partial_deleted_parameters": int(plan["block_prune"]["partial_deleted_parameters"]),
            "actual_deleted_parameters": int(target),
            "abs_budget_error": 0.0,
        },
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
        "method": plan["method"],
        "method_label": plan["method_label"],
        "target_deleted_parameters": int(target),
        "full_block_deleted_parameters": int(plan["block_prune"]["full_block_deleted_parameters"]),
        "partial_deleted_parameters": int(plan["block_prune"]["partial_deleted_parameters"]),
        "partial_slot_count": int(plan["block_prune"]["partial_slot_count"]),
        "full_block_deleted_slots": int(plan["block_prune"]["full_block_deleted_slots"]),
        "retained_slots": int(plan["retained_slots"]),
        "original_slots": int(plan["original_slots"]),
        "actual_deleted_parameters": int(plan["actual_deleted_parameters"]),
        "abs_budget_error": float(plan["abs_budget_error"]),
        "per_scale_worst_slot_branch_imbalance": max(
            max(int(item["deleted_branch_imbalance"]), int(item["retained_branch_imbalance"]))
            for item in plan["per_scale"]
        ),
        "per_scale_worst_parameter_branch_imbalance": max(
            max(
                int(item.get("deleted_branch_parameter_imbalance", 0)),
                int(item.get("retained_branch_parameter_imbalance", 0)),
            )
            for item in plan["per_scale"]
        ),
        "global_deleted_branch_parameter_imbalance": int(
            plan.get("global_deleted_branch_parameter_imbalance", 0)
        ),
        "global_retained_branch_parameter_imbalance": int(
            plan.get("global_retained_branch_parameter_imbalance", 0)
        ),
        "plan_out": os.path.abspath(args.plan_out),
        "pruned_encoder_out": os.path.abspath(args.pruned_encoder_out),
        "pruned_full_out": plan.get("pruned_full_path"),
        "partial_mask_out": plan.get("partial_mask_path"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
