"""Budgeted complete-block Shapelet pruning with partial skipmask residual.

This compares against the scalar-parameter baselines without changing the
complete-Shapelet semantics for the main budgeted deletion: whole ``D x L``
blocks are removed until no further block fits under the reference parameter
budget.  Any remaining scalar residual is removed from retained blocks using a
``skipmask`` so that the total deleted parameter count matches the reference
``parameter_constrained`` plan exactly.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from .shapelet_knapsack import (
    BRANCH_ORDER,
    _BLOCK_KEY_RE,
    infer_shapelet_layout,
    plan_shapelet_knapsack,
)


BLOCK_METHODS = ("magnitude", "random")
BLOCK_METHOD_LABELS = {
    "magnitude": "块幅度预算剪枝（余量 skipmask）",
    "random": "块随机预算剪枝（余量 skipmask）",
}

_BRANCH_RAW = {
    "eu": "euclidean",
    "co": "cosine",
    "cc": "cross_correlation",
}


def _extract_block_data(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
) -> tuple[dict[tuple[int, str], str], dict[tuple[int, str, int], np.ndarray]]:
    key_by_meta: dict[tuple[int, str], str] = {}
    blocks: dict[tuple[int, str, int], np.ndarray] = {}
    length_by_index = {int(index): int(length) for index, length in enumerate(layout["scale_lengths"])}

    for key, value in encoder_state.items():
        match = _BLOCK_KEY_RE.match(str(key))
        if not match or not hasattr(value, "shape"):
            continue
        branch_raw, index_raw = match.groups()
        branch = {
            "euclidean": "eu",
            "cosine": "co",
            "cross_correlation": "cc",
        }[branch_raw]
        length = length_by_index[int(index_raw)]
        tensor = value.detach().cpu().float()
        if branch == "cc":
            flat = tensor.reshape(int(tensor.shape[0]), -1)
        else:
            flat = tensor.permute(1, 0, 2).reshape(int(tensor.shape[1]), -1)
        expected = int(layout["mix_branch_counts"][length][BRANCH_ORDER.index(branch)])
        if int(flat.shape[0]) != expected:
            raise ValueError(
                f"{key}: block count {int(flat.shape[0])} != layout width {expected}"
            )
        if int(flat.shape[1]) != int(layout["in_channels"]) * int(length):
            raise ValueError(
                f"{key}: flattened block size {int(flat.shape[1])} != D*L="
                f"{int(layout['in_channels']) * int(length)}"
            )
        key_by_meta[(length, branch)] = str(key)
        for slot_index in range(expected):
            blocks[(length, branch, slot_index)] = flat[slot_index].numpy().copy()
    return key_by_meta, blocks


def _block_scores(
    layout: Mapping[str, Any],
    blocks: Mapping[tuple[int, str, int], np.ndarray],
    method: str,
    seed: int,
) -> dict[int, dict[str, list[float]]]:
    scores: dict[int, dict[str, list[float]]] = OrderedDict()
    rng = np.random.default_rng(int(seed))
    for length in layout["scale_lengths"]:
        length = int(length)
        scores[length] = {}
        for branch_rank, branch in enumerate(BRANCH_ORDER):
            width = int(layout["mix_branch_counts"][length][branch_rank])
            values = []
            for slot_index in range(width):
                if method == "magnitude":
                    values.append(float(np.mean(np.abs(blocks[(length, branch, slot_index)]))))
                else:
                    values.append(float(rng.random()))
            scores[length][branch] = values
    return scores


def plan_shapelet_block_budget(
    encoder_state: Mapping[str, Any],
    *,
    target_deleted_parameters: int,
    method: str = "magnitude",
    seed: int = 42,
    min_slots_per_scale: int = 3,
) -> Dict[str, Any]:
    """Select whole Shapelet blocks with a balanced budget and partial residual mask.

    Whole blocks are chosen by an at-most actual-parameter-budget DP with the
    same per-scale EU/CO/CC balance as ``parameter_constrained``.  The residual
    ``target - deleted_full_blocks`` is removed as scalar coordinates from
    retained blocks and is intended to be applied as a ``skipmask``.
    """
    method = str(method).lower()
    if method not in BLOCK_METHODS:
        raise ValueError(f"block prune method must be one of {BLOCK_METHODS}, got {method!r}")
    target = int(target_deleted_parameters)
    if target < 0:
        raise ValueError("target_deleted_parameters must be non-negative")

    layout = infer_shapelet_layout(encoder_state)
    in_channels = int(layout["in_channels"])
    total_cost = int(
        sum(
            in_channels * int(length) * int(layout["shapelets_size_and_len"][length])
            for length in layout["scale_lengths"]
        )
    )
    if target > total_cost:
        raise ValueError(
            f"target_deleted_parameters={target} exceeds total Shapelet parameters {total_cost}"
        )

    key_by_meta, blocks = _extract_block_data(encoder_state, layout)
    scores = _block_scores(layout, blocks, method, seed)
    target_rate = float(target) / float(total_cost) if total_cost else 0.0
    plan = plan_shapelet_knapsack(
        scores,
        layout["shapelets_size_and_len"],
        layout["mix_branch_counts"],
        in_channels,
        target_rate,
        min_slots_per_scale=int(min_slots_per_scale),
        budget_mode="at_most",
        allocation_mode="parameter_constrained",
        importance_meta={
            "block_method": method,
            "block_score_definition": (
                "mean(abs(block weights))" if method == "magnitude" else "uniform random(seed)"
            ),
            "seed": int(seed),
        },
    )
    full_deleted_parameters = int(plan["actual_deleted_parameters"])
    if full_deleted_parameters > target:
        raise RuntimeError(
            f"full-block plan deleted {full_deleted_parameters} > target {target}"
        )
    residual = int(target - full_deleted_parameters)

    per_scale_by_length = {int(item["length"]): item for item in plan["per_scale"]}
    original_branch_parameters = {
        branch: int(plan["full_block_deleted_branch_parameters"][branch])
        + int(plan["retained_branch_parameters"][branch])
        for branch in BRANCH_ORDER
    } if "full_block_deleted_branch_parameters" in plan else {
        branch: int(plan["deleted_branch_parameters"][branch])
        + int(plan["retained_branch_parameters"][branch])
        for branch in BRANCH_ORDER
    }
    full_deleted_branch_parameters = {
        branch: int(plan["deleted_branch_parameters"][branch]) for branch in BRANCH_ORDER
    }
    partial_deleted_branch_parameters = {branch: 0 for branch in BRANCH_ORDER}
    partial_deleted_scale = {int(length): 0 for length in layout["scale_lengths"]}
    partial_rng = np.random.default_rng(int(seed) + 1009)
    partial_specs: list[dict[str, Any]] = []
    effective_branch_deleted = {
        branch: int(full_deleted_branch_parameters[branch]) for branch in BRANCH_ORDER
    }
    effective_scale_deleted = {
        int(length): int(per_scale_by_length[int(length)]["deleted_cost"])
        for length in layout["scale_lengths"]
    }

    if residual > 0:
        unused: list[dict[str, Any]] = []
        for length in layout["scale_lengths"]:
            length = int(length)
            scale_entry = per_scale_by_length[length]
            retained_by_branch = scale_entry["retained_indices"]
            for branch_rank, branch in enumerate(BRANCH_ORDER):
                retained = [int(v) for v in retained_by_branch[branch]]
                for pruned_slot_index, original_slot_index in enumerate(retained):
                    unused.append(
                        {
                            "length": length,
                            "branch": branch,
                            "branch_rank": branch_rank,
                            "pruned_slot_index": pruned_slot_index,
                            "original_slot_index": original_slot_index,
                            "cost": int(in_channels * length),
                            "block_score": float(
                                scores[length][branch][original_slot_index]
                            ),
                        }
                    )

        def _partial_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
            length = int(item["length"])
            branch = str(item["branch"])
            original_branch_cost = int(original_branch_parameters[branch])
            original_scale_cost = int(per_scale_by_length[length]["original_cost"])
            branch_rate = (
                float(effective_branch_deleted[branch]) / float(original_branch_cost)
                if original_branch_cost
                else 0.0
            )
            scale_rate = (
                float(effective_scale_deleted[length]) / float(original_scale_cost)
                if original_scale_cost
                else 0.0
            )
            return (
                round(branch_rate, 12),
                round(scale_rate, 12),
                float(item["block_score"]),
                int(item["length"]),
                int(item["branch_rank"]),
                int(item["original_slot_index"]),
            )

        while residual > 0:
            if not unused:
                raise RuntimeError(
                    f"partial skipmask could not absorb remaining residual {residual}"
                )
            unused.sort(key=_partial_sort_key)
            fitting = [item for item in unused if int(item["cost"]) >= residual]
            chosen = fitting[0] if fitting else unused[0]
            unused.remove(chosen)
            take = min(int(residual), int(chosen["cost"]))
            block = blocks[
                (int(chosen["length"]), str(chosen["branch"]), int(chosen["original_slot_index"]))
            ]
            if method == "magnitude":
                coordinate_indices = np.argsort(np.abs(block), kind="stable")[:take]
            else:
                coordinate_indices = partial_rng.choice(
                    int(block.size), size=int(take), replace=False
                )
                coordinate_indices = np.sort(coordinate_indices)
            partial_specs.append(
                {
                    "key": key_by_meta[(int(chosen["length"]), str(chosen["branch"]))],
                    "slot_index": int(chosen["pruned_slot_index"]),
                    "original_slot_index": int(chosen["original_slot_index"]),
                    "scale_length": int(chosen["length"]),
                    "branch": str(chosen["branch"]),
                    "coordinate_indices": [int(v) for v in coordinate_indices.tolist()],
                }
            )
            partial_deleted_branch_parameters[str(chosen["branch"])] += int(take)
            partial_deleted_scale[int(chosen["length"])] += int(take)
            effective_branch_deleted[str(chosen["branch"])] += int(take)
            effective_scale_deleted[int(chosen["length"])] += int(take)
            residual -= int(take)

    partial_deleted_parameters = int(target - full_deleted_parameters)
    effective_deleted_branch_parameters = {
        branch: int(
            full_deleted_branch_parameters[branch] + partial_deleted_branch_parameters[branch]
        )
        for branch in BRANCH_ORDER
    }
    effective_retained_branch_parameters = {
        branch: int(original_branch_parameters[branch] - effective_deleted_branch_parameters[branch])
        for branch in BRANCH_ORDER
    }
    for length in layout["scale_lengths"]:
        length = int(length)
        scale_entry = per_scale_by_length[length]
        full_scale_deleted = int(scale_entry["deleted_cost"])
        partial_scale_deleted = int(partial_deleted_scale[length])
        scale_entry["full_block_deleted_cost"] = full_scale_deleted
        scale_entry["partial_deleted_cost"] = partial_scale_deleted
        scale_entry["full_block_deleted_branch_parameters"] = {
            branch: int(scale_entry["deleted_branch_parameters"][branch])
            for branch in BRANCH_ORDER
        }
        for branch in BRANCH_ORDER:
            original_branch_scale = int(
                scale_entry["deleted_branch_parameters"][branch]
                + scale_entry["retained_branch_parameters"][branch]
            )
            # Allocate the partial scalar residual to the scale's affected branch
            # using the partial specs selected for this scale.
            partial_branch_scale = sum(
                len(spec["coordinate_indices"])
                for spec in partial_specs
                if int(spec["scale_length"]) == length and str(spec["branch"]) == branch
            )
            effective_deleted_scale = int(
                scale_entry["deleted_branch_parameters"][branch] + partial_branch_scale
            )
            scale_entry.setdefault("partial_deleted_branch_parameters", {})[branch] = int(
                partial_branch_scale
            )
            scale_entry["deleted_branch_parameters"][branch] = effective_deleted_scale
            scale_entry["retained_branch_parameters"][branch] = int(
                original_branch_scale - effective_deleted_scale
            )
        scale_entry["deleted_cost"] = int(full_scale_deleted + partial_scale_deleted)
        scale_entry["retained_cost"] = int(scale_entry["original_cost"] - scale_entry["deleted_cost"])
        scale_entry["scale_cost_prune_rate"] = (
            float(scale_entry["deleted_cost"]) / float(scale_entry["original_cost"])
            if int(scale_entry["original_cost"])
            else 0.0
        )
        effective_deleted_scale_params = {
            branch: int(scale_entry["deleted_branch_parameters"][branch])
            for branch in BRANCH_ORDER
        }
        effective_retained_scale_params = {
            branch: int(scale_entry["retained_branch_parameters"][branch])
            for branch in BRANCH_ORDER
        }
        deleted_param_deviation = int(
            sum(
                (3 * int(effective_deleted_scale_params[branch]) - int(scale_entry["deleted_cost"])) ** 2
                for branch in BRANCH_ORDER
            )
        )
        retained_param_deviation = int(
            sum(
                (3 * int(effective_retained_scale_params[branch]) - int(scale_entry["retained_cost"])) ** 2
                for branch in BRANCH_ORDER
            )
        )
        scale_entry["deleted_branch_parameter_imbalance"] = int(
            max(effective_deleted_scale_params.values())
            - min(effective_deleted_scale_params.values())
        )
        scale_entry["retained_branch_parameter_imbalance"] = int(
            max(effective_retained_scale_params.values())
            - min(effective_retained_scale_params.values())
        )
        scale_entry["deleted_branch_parameter_deviation_num"] = deleted_param_deviation
        scale_entry["retained_branch_parameter_deviation_num"] = retained_param_deviation
        scale_entry["branch_parameter_balance_score"] = int(
            deleted_param_deviation + retained_param_deviation
        )

    global_deleted_branch_parameters = {
        branch: int(effective_deleted_branch_parameters[branch]) for branch in BRANCH_ORDER
    }
    global_retained_branch_parameters = {
        branch: int(effective_retained_branch_parameters[branch]) for branch in BRANCH_ORDER
    }
    global_deleted_parameter_deviation = int(
        sum((3 * int(global_deleted_branch_parameters[branch]) - int(target)) ** 2 for branch in BRANCH_ORDER)
    )
    global_retained_parameter_deviation = int(
        sum(
            (3 * int(global_retained_branch_parameters[branch]) - int(total_cost - target)) ** 2
            for branch in BRANCH_ORDER
        )
    )

    block_meta = {
        "method": method,
        "method_label": BLOCK_METHOD_LABELS[method],
        "seed": int(seed),
        "mask_mode": "skipmask",
        "target_deleted_parameters": int(target),
        "full_block_deleted_parameters": int(full_deleted_parameters),
        "partial_deleted_parameters": int(partial_deleted_parameters),
        "actual_deleted_parameters": int(target),
        "abs_budget_error": 0.0,
        "exact_budget_feasible": True,
        "full_block_abs_budget_error": float(target - full_deleted_parameters),
        "full_block_deleted_slots": int(plan["actual_deleted_slots"]),
        "full_block_deleted_branch_parameters": full_deleted_branch_parameters,
        "partial_deleted_branch_parameters": partial_deleted_branch_parameters,
        "total_deleted_branch_parameters": effective_deleted_branch_parameters,
        "original_branch_parameters": original_branch_parameters,
        "partial_slot_count": int(len(partial_specs)),
        "partial_specs": partial_specs,
    }

    plan["full_block_plan_summary"] = {
        "actual_deleted_parameters": int(full_deleted_parameters),
        "actual_deleted_slots": int(plan["actual_deleted_slots"]),
        "abs_budget_error": float(target - full_deleted_parameters),
        "deleted_branch_parameters": dict(full_deleted_branch_parameters),
        "retained_branch_parameters": dict(plan["retained_branch_parameters"]),
        "deleted_branch_totals": dict(plan["deleted_branch_totals"]),
        "retained_branch_totals": dict(plan["retained_branch_totals"]),
    }
    plan["method"] = f"block_{method}_budget_skipmask"
    plan["method_label"] = BLOCK_METHOD_LABELS[method]
    plan["allocation_mode"] = f"block_{method}_skipmask"
    plan["base_allocation_mode"] = "parameter_constrained"
    plan["mask_mode"] = "skipmask"
    plan["target_deleted_parameters"] = float(target)
    plan["actual_deleted_parameters"] = int(target)
    plan["actual_deleted_cost"] = int(target)
    plan["actual_prune_rate"] = float(target) / float(total_cost) if total_cost else 0.0
    plan["actual_parameter_prune_rate"] = plan["actual_prune_rate"]
    plan["abs_budget_error"] = 0.0
    plan["abs_budget_error_rate"] = 0.0
    plan["abs_parameter_budget_error"] = 0.0
    plan["abs_parameter_budget_error_rate"] = 0.0
    plan["exact_budget_feasible"] = True
    plan["exact_parameter_budget_feasible"] = True
    plan["deleted_branch_parameters"] = effective_deleted_branch_parameters
    plan["retained_branch_parameters"] = effective_retained_branch_parameters
    plan["full_block_deleted_branch_parameters"] = full_deleted_branch_parameters
    plan["partial_deleted_branch_parameters"] = partial_deleted_branch_parameters
    plan["global_deleted_branch_parameters"] = global_deleted_branch_parameters
    plan["global_retained_branch_parameters"] = global_retained_branch_parameters
    plan["global_deleted_branch_parameter_imbalance"] = int(
        max(global_deleted_branch_parameters.values()) - min(global_deleted_branch_parameters.values())
    )
    plan["global_retained_branch_parameter_imbalance"] = int(
        max(global_retained_branch_parameters.values()) - min(global_retained_branch_parameters.values())
    )
    plan["global_deleted_branch_parameter_deviation_num"] = global_deleted_parameter_deviation
    plan["global_retained_branch_parameter_deviation_num"] = global_retained_parameter_deviation
    plan["global_branch_parameter_balance_score"] = int(
        global_deleted_parameter_deviation + global_retained_parameter_deviation
    )
    if isinstance(plan.get("parameter_constrained"), dict):
        plan["parameter_constrained"].update(
            {
                "target_deleted_parameters": float(target),
                "actual_deleted_parameters": int(target),
                "abs_budget_error": 0.0,
                "abs_budget_error_rate": 0.0,
                "exact_budget_feasible": True,
                "full_block_deleted_parameters": int(full_deleted_parameters),
                "partial_deleted_parameters": int(partial_deleted_parameters),
            }
        )
    plan["block_prune"] = block_meta

    return {
        "plan": plan,
        "partial_specs": partial_specs,
        "block_prune": block_meta,
        "layout": layout,
    }
