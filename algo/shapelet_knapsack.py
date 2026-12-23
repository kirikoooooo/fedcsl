"""Complete-Shapelet structural pruning with exact global knapsack budgeting.

The pruning unit is one complete Shapelet ``D x L`` (all channels and all time
positions).  A Shapelet is either kept or removed; no partial temporal/channel
cut is performed.  The default ``parameter_constrained`` planner enforces the
target as an actual parameter-count budget, reports the unavoidable discrete
budget error, and balances deleted/retained counts across the
euclidean/cosine/cross-correlation branches at every scale length.  The
``balanced_branch`` planner retains the earlier per-scale slot-rate tie-break,
and ``global_importance`` ranks all branch slots together for reproducibility.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import torch

from blocks import LearningShapeletsModelMixDistances


BRANCH_ORDER = ("eu", "co", "cc")
ALLOCATION_MODES = (
    "parameter_constrained",
    "slot_balanced",
    "balanced_branch",
    "load_balanced",
    "global_importance",
)
METHOD_LABELS = {
    "parameter_constrained": "参数限制剪枝",
    "slot_balanced": "槽位均衡剪枝",
    "balanced_branch": "尺度分支均衡剪枝",
    "load_balanced": "全局负载均衡剪枝",
    "global_importance": "全局重要性剪枝",
}
DEFAULT_BRANCH_LOAD_COEFFICIENTS = {"eu": 1.0, "co": 0.6, "cc": 0.5}
_BLOCK_KEY_RE = re.compile(
    r"^shapelets_(euclidean|cosine|cross_correlation)\.blocks\.(\d+)\.shapelets(?:\.weight)?$"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def unwrap_state_dict(obj: Any) -> Dict[str, Any]:
    """Unwrap common checkpoint containers until a raw state dict is reached."""
    if not isinstance(obj, dict):
        raise ValueError(f"checkpoint is not a dict: {type(obj).__name__}")
    current = obj
    for _ in range(8):
        nested = None
        for key in (
            "state_dict",
            "model_state_dict",
            "encoder_state",
            "encoder_state_dict",
            "server_state",
            "server_model_state",
        ):
            value = current.get(key)
            if isinstance(value, dict):
                nested = value
                break
        if nested is None:
            return current
        current = nested
    raise ValueError("checkpoint nesting is too deep")


def extract_encoder_state(state: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Return (bare encoder state, was_ssl_wrapper)."""
    state = unwrap_state_dict(dict(state))
    if any(str(key).startswith("encoder.") for key in state):
        encoder = {
            str(key)[len("encoder."):]: value
            for key, value in state.items()
            if str(key).startswith("encoder.")
        }
        if not encoder:
            raise ValueError("SSL wrapper checkpoint has no encoder.* tensors")
        return encoder, True
    return dict(state), False


def extract_target_encoder_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the target-encoder state with its wrapper prefix removed."""
    state = unwrap_state_dict(dict(state))
    return {
        str(key)[len("target_encoder."):]: value
        for key, value in state.items()
        if str(key).startswith("target_encoder.")
    }


def infer_shapelet_layout(encoder_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Infer scales, branch widths, channel count and output classes from an encoder state."""
    found = {"eu": {}, "co": {}, "cc": {}}
    for key, value in encoder_state.items():
        if not hasattr(value, "shape"):
            continue
        match = _BLOCK_KEY_RE.match(str(key))
        if not match:
            continue
        branch_raw, index_raw = match.groups()
        branch = {
            "euclidean": "eu",
            "cosine": "co",
            "cross_correlation": "cc",
        }[branch_raw]
        index = int(index_raw)
        shape = tuple(int(dim) for dim in value.shape)
        if branch in ("eu", "co"):
            if len(shape) != 3:
                raise ValueError(f"unexpected {key} shape {shape}; expected [C, N, L]")
            channels, count, length = shape
        else:
            if len(shape) != 3:
                raise ValueError(f"unexpected {key} shape {shape}; expected [N, C, L]")
            count, channels, length = shape
        found[branch][index] = {"channels": channels, "count": count, "length": length}

    all_indices = sorted(set().union(*(set(v) for v in found.values())))
    if not all_indices:
        raise ValueError("no shapelet weights found in encoder state")
    if all_indices != list(range(len(all_indices))):
        raise ValueError(f"non-contiguous shapelet block indices: {all_indices}")

    scale_lengths = []
    branch_counts = []
    channels_seen = set()
    for index in all_indices:
        lengths = set()
        counts = []
        for branch in BRANCH_ORDER:
            info = found[branch].get(index)
            if info is None:
                raise ValueError(f"block {index} missing branch {branch}")
            lengths.add(info["length"])
            channels_seen.add(info["channels"])
            counts.append(info["count"])
        if len(lengths) != 1:
            raise ValueError(f"block {index} has inconsistent lengths: {sorted(lengths)}")
        scale_lengths.append(next(iter(lengths)))
        branch_counts.append(tuple(counts))
    if len(channels_seen) != 1:
        raise ValueError(f"inconsistent channel counts: {sorted(channels_seen)}")
    if len(set(scale_lengths)) != len(scale_lengths):
        raise ValueError(f"duplicate scale lengths: {scale_lengths}")

    shapelets_size_and_len = OrderedDict(
        (length, int(sum(counts))) for length, counts in zip(scale_lengths, branch_counts)
    )
    mix_branch_counts = OrderedDict(
        (length, tuple(int(v) for v in counts))
        for length, counts in zip(scale_lengths, branch_counts)
    )

    num_classes = None
    for key in ("linear.weight", "projection2.0.weight"):
        value = encoder_state.get(key)
        if hasattr(value, "shape") and len(value.shape) == 2:
            num_classes = int(value.shape[0])
            break
    return {
        "scale_lengths": scale_lengths,
        "branch_counts_by_index": branch_counts,
        "shapelets_size_and_len": shapelets_size_and_len,
        "mix_branch_counts": mix_branch_counts,
        "in_channels": int(next(iter(channels_seen))),
        "num_classes": num_classes,
        "block_indices": all_indices,
    }


def _as_branch_score_map(scores: Any, layout: Mapping[str, Any]) -> Dict[int, Dict[str, np.ndarray]]:
    normalized: Dict[int, Dict[str, np.ndarray]] = {}
    for index, length in enumerate(layout["scale_lengths"]):
        scale_scores = scores.get(length) if length in scores else scores.get(str(length))
        if scale_scores is None:
            scale_scores = scores.get(index)
        if scale_scores is None:
            raise ValueError(f"missing importance scores for scale length {length}")
        branch_widths = layout["mix_branch_counts"][length]
        normalized[length] = {}
        for branch, expected in zip(BRANCH_ORDER, branch_widths):
            arr = np.asarray(scale_scores[branch], dtype=np.float64).reshape(-1)
            if arr.size != int(expected):
                raise ValueError(
                    f"scale {length} branch {branch}: importance size {arr.size} != {expected}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite importance at scale {length} branch {branch}")
            normalized[length][branch] = arr
    return normalized


def build_full_encoder_model(
    encoder_state: Mapping[str, Any],
    *,
    to_cuda: bool = False,
    device: str | torch.device | None = None,
) -> Tuple[LearningShapeletsModelMixDistances, Dict[str, Any]]:
    layout = infer_shapelet_layout(encoder_state)
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=layout["shapelets_size_and_len"],
        in_channels=layout["in_channels"],
        num_classes=int(layout["num_classes"] or 2),
        dist_measure="mix",
        to_cuda=bool(to_cuda),
        device=device,
        mix_branch_counts=layout["mix_branch_counts"],
    )
    target_device = next(model.parameters()).device
    device_state = {
        key: value.to(target_device) if hasattr(value, "to") else value
        for key, value in encoder_state.items()
    }
    model.load_state_dict(device_state, strict=True)
    model.eval()
    return model, layout


def compute_shapelet_importances(
    encoder_state: Mapping[str, Any],
    X,
    *,
    batch_size: int = 128,
    device: str | torch.device | None = None,
    method: str = "std",
    max_samples: int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute per-Shapelet branch-response importance on training samples only.

    ``std`` is the population standard deviation of each raw branch response over
    samples.  ``mean_abs`` is the mean absolute branch response.  Both operate on
    the branch outputs before the cross-scale LayerNorm.
    """
    method = str(method).lower()
    if method not in {"std", "mean_abs"}:
        raise ValueError(f"unsupported importance method: {method}")

    use_cuda = torch.cuda.is_available() and (
        device is None or torch.device(device).type == "cuda"
    )
    resolved_device = torch.device(device) if device is not None else torch.device(
        "cuda" if use_cuda else "cpu"
    )
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        resolved_device = torch.device("cpu")
        use_cuda = False

    model, layout = build_full_encoder_model(
        encoder_state, to_cuda=use_cuda, device=resolved_device
    )
    X_np = np.asarray(X, dtype=np.float32)
    if X_np.ndim != 3:
        raise ValueError(f"expected X shape [N, C, T], got {X_np.shape}")
    n_total = int(X_np.shape[0])
    if n_total <= 0:
        raise ValueError("importance sample set is empty")
    if max_samples is not None and int(max_samples) > 0 and n_total > int(max_samples):
        rng = np.random.default_rng(int(seed))
        picked = np.sort(rng.choice(n_total, size=int(max_samples), replace=False))
        X_np = X_np[picked]
    n_samples = int(X_np.shape[0])
    if X_np.shape[1] != layout["in_channels"]:
        raise ValueError(
            f"input channels {X_np.shape[1]} != encoder channels {layout['in_channels']}"
        )

    accum: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    for length in layout["scale_lengths"]:
        accum[length] = {}
        for branch, width in zip(BRANCH_ORDER, layout["mix_branch_counts"][length]):
            width = int(width)
            accum[length][branch] = {
                "sum": np.zeros(width, dtype=np.float64),
                "sumsq": np.zeros(width, dtype=np.float64),
                "abssum": np.zeros(width, dtype=np.float64),
            }

    batch_size = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch = torch.from_numpy(X_np[start : start + batch_size]).to(resolved_device)
            for index, length in enumerate(layout["scale_lengths"]):
                responses = {
                    "eu": model.shapelets_euclidean.forward_scale(batch, index, False),
                    "co": model.shapelets_cosine.forward_scale(batch, index, False),
                    "cc": model.shapelets_cross_correlation.forward_scale(batch, index, False),
                }
                for branch in BRANCH_ORDER:
                    values = torch.squeeze(responses[branch], 1).detach().float().cpu().numpy()
                    if values.shape[1] == 0:
                        continue
                    values = values.astype(np.float64, copy=False)
                    bucket = accum[length][branch]
                    bucket["sum"] += values.sum(axis=0)
                    bucket["sumsq"] += np.square(values).sum(axis=0)
                    bucket["abssum"] += np.abs(values).sum(axis=0)

    scores: Dict[int, Dict[str, np.ndarray]] = {}
    for length in layout["scale_lengths"]:
        scores[length] = {}
        for branch in BRANCH_ORDER:
            bucket = accum[length][branch]
            mean = bucket["sum"] / float(n_samples)
            if method == "std":
                var = np.maximum(bucket["sumsq"] / float(n_samples) - np.square(mean), 0.0)
                values = np.sqrt(var)
            else:
                values = bucket["abssum"] / float(n_samples)
            scores[length][branch] = values.astype(np.float64)

    meta = {
        "method": method,
        "formula": "std(branch_response)" if method == "std" else "mean(abs(branch_response))",
        "response_space": "raw_branch_output_before_cross_scale_layernorm",
        "sample_set": "training_split_X_all",
        "n_samples_available": n_total,
        "n_samples_used": n_samples,
        "max_samples": None if max_samples is None else int(max_samples),
        "batch_size": batch_size,
        "seed": int(seed),
    }
    return {
        "scores": scores,
        "meta": meta,
        "layout": layout,
    }


def _select_parameter_constrained_branch_counts(
    widths: Sequence[int],
    prefix_by_branch: Mapping[str, Sequence[float]],
    max_deleted: int,
    scale_index: int,
) -> list[tuple[int, int, int]]:
    """Pick the best EU/CO/CC deletion split for every total deletion count.

    The split minimizes a combined deviation of both deleted and retained
    branch counts from equal thirds, subject to branch capacities.  Ties are
    broken by deleted importance and then by a cyclic remainder preference so
    that non-divisible-by-three deletions rotate across scales.
    """
    widths_tuple = tuple(int(width) for width in widths)
    if len(widths_tuple) != len(BRANCH_ORDER):
        raise ValueError(f"expected {len(BRANCH_ORDER)} branch widths, got {widths_tuple}")
    if min(widths_tuple) < 0:
        raise ValueError(f"branch widths must be non-negative, got {widths_tuple}")
    total_slots = int(sum(widths_tuple))
    best_by_deleted: dict[int, tuple[tuple[Any, ...], tuple[int, int, int]]] = {}
    for deleted_eu in range(min(widths_tuple[0], max_deleted) + 1):
        for deleted_co in range(min(widths_tuple[1], max_deleted - deleted_eu) + 1):
            max_deleted_cc = min(widths_tuple[2], max_deleted - deleted_eu - deleted_co)
            for deleted_cc in range(max_deleted_cc + 1):
                counts = (deleted_eu, deleted_co, deleted_cc)
                deleted_total = deleted_eu + deleted_co + deleted_cc
                retained = tuple(
                    int(widths_tuple[rank]) - counts[rank] for rank in range(len(BRANCH_ORDER))
                )
                retained_total = total_slots - deleted_total
                deleted_deviation_num = sum(
                    (3 * counts[rank] - deleted_total) ** 2
                    for rank in range(len(BRANCH_ORDER))
                )
                retained_deviation_num = sum(
                    (3 * retained[rank] - retained_total) ** 2
                    for rank in range(len(BRANCH_ORDER))
                )
                balance_score_num = deleted_deviation_num + retained_deviation_num
                max_imbalance = max(
                    max(counts) - min(counts),
                    max(retained) - min(retained),
                )
                deleted_importance = sum(
                    float(prefix_by_branch[branch][counts[rank]])
                    for rank, branch in enumerate(BRANCH_ORDER)
                )
                floor_share = deleted_total // len(BRANCH_ORDER)
                cyclic_penalty = sum(
                    (counts[rank] - floor_share) * ((rank - scale_index) % len(BRANCH_ORDER))
                    for rank in range(len(BRANCH_ORDER))
                )
                key = (
                    int(balance_score_num),
                    int(max_imbalance),
                    round(float(deleted_importance), 12),
                    int(cyclic_penalty),
                    counts,
                )
                existing = best_by_deleted.get(deleted_total)
                if existing is None or key < existing[0]:
                    best_by_deleted[deleted_total] = (key, counts)
    missing = [deleted_total for deleted_total in range(max_deleted + 1) if deleted_total not in best_by_deleted]
    if missing:
        raise RuntimeError(
            f"parameter_constrained planner could not allocate deletion counts {missing} "
            f"for widths {widths_tuple}"
        )
    return [best_by_deleted[deleted_total][1] for deleted_total in range(max_deleted + 1)]


def _normalized_triplet_deviation(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    total = float(arr.sum())
    if arr.size != 3 or total <= 1e-12:
        return 0.0
    return float(np.sum(np.square(3.0 * arr - total)) / (total * total))


def _branch_split_candidates(
    widths: Sequence[int],
    prefix_by_branch: Mapping[str, Sequence[float]],
    deleted_total: int,
    scale_index: int,
    *,
    limit: int = 32,
    branch_unit_load: Sequence[float] | None = None,
    branch_load_weight: float = 0.5,
    branch_count_weight: float = 0.5,
    branch_importance_weight: float = 0.1,
) -> list[dict[str, Any]]:
    """Enumerate near-balanced EU/CO/CC deletion splits for a fixed scale total."""
    widths_tuple = tuple(int(width) for width in widths)
    if len(widths_tuple) != len(BRANCH_ORDER):
        raise ValueError(f"expected {len(BRANCH_ORDER)} branch widths, got {widths_tuple}")
    d = int(deleted_total)
    n_slots = int(sum(widths_tuple))
    if d < 0 or d > n_slots:
        raise ValueError(f"deleted_total={d} outside [0, {n_slots}]")
    retained_total = n_slots - d
    load_tuple = None
    if branch_unit_load is not None:
        load_tuple = tuple(float(v) for v in branch_unit_load)
        if len(load_tuple) != len(BRANCH_ORDER) or min(load_tuple) < 0.0:
            raise ValueError(f"invalid branch_unit_load: {load_tuple}")
    total_importance = float(
        sum(float(prefix_by_branch[branch][widths_tuple[r]]) for r, branch in enumerate(BRANCH_ORDER))
    )
    total_importance = max(total_importance, 1e-12)
    candidates = []
    for c_eu in range(max(0, d - widths_tuple[1] - widths_tuple[2]), min(widths_tuple[0], d) + 1):
        for c_co in range(
            max(0, d - c_eu - widths_tuple[2]), min(widths_tuple[1], d - c_eu) + 1
        ):
            c_cc = d - c_eu - c_co
            if c_cc < 0 or c_cc > widths_tuple[2]:
                continue
            counts = (int(c_eu), int(c_co), int(c_cc))
            retained = tuple(int(widths_tuple[r]) - counts[r] for r in range(3))
            deleted_dev = int(sum((3 * counts[r] - d) ** 2 for r in range(3)))
            retained_dev = int(sum((3 * retained[r] - retained_total) ** 2 for r in range(3)))
            balance_score = int(deleted_dev + retained_dev)
            max_imbalance = int(max(max(counts) - min(counts), max(retained) - min(retained)))
            importance = float(
                sum(
                    float(prefix_by_branch[branch][counts[r]])
                    for r, branch in enumerate(BRANCH_ORDER)
                )
            )
            floor_share = d // 3
            cyclic_penalty = int(
                sum(
                    (counts[r] - floor_share) * ((r - int(scale_index)) % 3)
                    for r in range(3)
                )
            )
            item = {
                "counts": counts,
                "balance_score": balance_score,
                "max_imbalance": max_imbalance,
                "importance": importance,
                "cyclic_penalty": cyclic_penalty,
            }
            if load_tuple is not None:
                deleted_load = tuple(float(counts[r]) * load_tuple[r] for r in range(3))
                retained_load = tuple(float(retained[r]) * load_tuple[r] for r in range(3))
                count_norm = float(balance_score) / float(max(1, n_slots * n_slots))
                load_norm = _normalized_triplet_deviation(deleted_load) + _normalized_triplet_deviation(
                    retained_load
                )
                importance_norm = float(importance) / total_importance
                branch_objective = (
                    float(branch_count_weight) * count_norm
                    + float(branch_load_weight) * load_norm
                    + float(branch_importance_weight) * importance_norm
                )
                item.update(
                    {
                        "deleted_load": float(sum(deleted_load)),
                        "retained_load": float(sum(retained_load)),
                        "deleted_branch_loads": [float(v) for v in deleted_load],
                        "retained_branch_loads": [float(v) for v in retained_load],
                        "load_balance_score": float(load_norm),
                        "branch_objective": float(branch_objective),
                    }
                )
            candidates.append(item)
    if load_tuple is None:
        candidates.sort(
            key=lambda item: (
                item["max_imbalance"],
                item["balance_score"],
                round(item["importance"], 12),
                item["cyclic_penalty"],
                item["counts"],
            )
        )
    else:
        candidates.sort(
            key=lambda item: (
                round(float(item["branch_objective"]), 12),
                item["max_imbalance"],
                round(item["importance"], 12),
                item["cyclic_penalty"],
                item["counts"],
            )
        )
    if limit > 0 and len(candidates) > int(limit):
        candidates = candidates[: int(limit)]
    return candidates


def _assign_global_branch_counts(
    scales: Sequence[int],
    deleted_counts: Mapping[int, int],
    candidates_by_scale: Mapping[int, Mapping[int, Sequence[Mapping[str, Any]]]],
    widths_by_length: Mapping[int, Sequence[int]],
) -> tuple[Dict[int, tuple[int, int, int]], Dict[str, Any]]:
    """Choose one near-even branch split per scale while balancing global EU/CO/CC.

    Per-scale EU/CO/CC balance is a hard priority: a scale never trades a
    worse local imbalance for a better global total when a locally balanced
    split exists.  Global deleted/retained totals and deleted importance are
    tie-breakers after every scale selects its best local split.
    """
    capacities_total = [
        int(sum(int(widths_by_length[length][rank]) for length in scales))
        for rank in range(3)
    ]
    total_deleted = int(sum(int(deleted_counts[length]) for length in scales))
    states: Dict[
        tuple[int, int],
        tuple[int, int, int, float, list[tuple[int, int, int]]],
    ] = {
        (0, 0): (0, 0, 0, 0.0, [])
    }
    for length in scales:
        d = int(deleted_counts[length])
        options = list(candidates_by_scale[length][d])
        if not options:
            raise RuntimeError(f"scale {length}: no branch split candidates for d={d}")
        min_option_max_imbalance = min(int(option["max_imbalance"]) for option in options)
        locally_balanced_options = [
            option for option in options if int(option["max_imbalance"]) == min_option_max_imbalance
        ]
        new_states: Dict[
            tuple[int, int],
            tuple[int, int, int, float, list[tuple[int, int, int]]],
        ] = {}
        for (eu, co), (
            worst_imbalance,
            max_imbalance_sum,
            balance_sum,
            importance_sum,
            path,
        ) in states.items():
            for option in locally_balanced_options:
                counts = tuple(int(v) for v in option["counts"])
                key = (eu + counts[0], co + counts[1])
                value = (
                    max(int(worst_imbalance), int(option["max_imbalance"])),
                    int(max_imbalance_sum + int(option["max_imbalance"])),
                    int(balance_sum + int(option["balance_score"])),
                    float(importance_sum + float(option["importance"])),
                    path + [counts],
                )
                current = new_states.get(key)
                if current is None or (
                    value[0],
                    value[1],
                    value[2],
                    round(value[3], 12),
                ) < (
                    current[0],
                    current[1],
                    current[2],
                    round(current[3], 12),
                ):
                    new_states[key] = value
        states = new_states

    best = None
    for (eu, co), (
        worst_imbalance,
        max_imbalance_sum,
        balance_sum,
        importance_sum,
        path,
    ) in states.items():
        cc = int(total_deleted - eu - co)
        if cc < 0:
            continue
        deleted_totals = (int(eu), int(co), int(cc))
        if any(deleted_totals[r] > capacities_total[r] for r in range(3)):
            continue
        retained_totals = tuple(capacities_total[r] - deleted_totals[r] for r in range(3))
        retained_total = int(sum(retained_totals))
        deleted_dev = int(
            sum((3 * deleted_totals[r] - total_deleted) ** 2 for r in range(3))
        )
        retained_dev = int(
            sum((3 * retained_totals[r] - retained_total) ** 2 for r in range(3))
        )
        score = (
            int(worst_imbalance),
            int(max_imbalance_sum),
            deleted_dev,
            retained_dev,
            int(balance_sum),
            round(float(importance_sum), 12),
            deleted_totals,
        )
        if best is None or score < best[0]:
            best = (score, path, deleted_totals, retained_totals)
    if best is None:
        raise RuntimeError("global branch balancing DP has no feasible assignment")
    score, path, deleted_totals, retained_totals = best
    assignment = {
        int(length): tuple(int(v) for v in counts)
        for length, counts in zip(scales, path)
    }
    meta = {
        "global_deleted_branch_totals": {
            branch: int(deleted_totals[r]) for r, branch in enumerate(BRANCH_ORDER)
        },
        "global_retained_branch_totals": {
            branch: int(retained_totals[r]) for r, branch in enumerate(BRANCH_ORDER)
        },
        "global_deleted_branch_imbalance": int(max(deleted_totals) - min(deleted_totals)),
        "global_retained_branch_imbalance": int(max(retained_totals) - min(retained_totals)),
        "global_deleted_branch_deviation_num": int(score[2]),
        "global_retained_branch_deviation_num": int(score[3]),
        "global_branch_balance_score": int(score[2] + score[3]),
        "global_per_scale_branch_balance_sum": int(score[4]),
        "global_per_scale_branch_imbalance_sum": int(score[1]),
        "global_per_scale_worst_branch_imbalance": int(score[0]),
        "global_selected_deleted_importance": float(score[5]),
    }
    return assignment, meta


def plan_shapelet_knapsack(
    importance_scores: Mapping[Any, Mapping[str, Sequence[float]]],
    shapelets_size_and_len: Mapping[int, int],
    mix_branch_counts: Mapping[int, Sequence[int]],
    in_channels: int,
    target_prune_rate: float,
    *,
    min_slots_per_scale: int | Mapping[int, int] = 3,
    budget_mode: str = "closest",
    allocation_mode: str = "parameter_constrained",
    importance_meta: Mapping[str, Any] | None = None,
    series_length: int | None = None,
    scale_load_balance: str | None = None,
    scale_demand: Mapping[Any, float] | None = None,
    branch_load_coefficients: Mapping[str, float] | None = None,
    branch_load_weight: float = 0.5,
    branch_count_weight: float = 0.5,
    branch_importance_weight: float = 0.1,
    scale_load_weight: float = 1.0,
    scale_rate_weight: float = 0.0,
    scale_min_share: float | None = None,
    scale_max_share: float | None = None,
) -> Dict[str, Any]:
    """Solve complete-Shapelet global knapsack pruning.

    Parameters cost per complete Shapelet is ``D * L``.  ``closest`` minimizes
    ``|actual_cost - target_budget|`` first and deleted importance second.
    ``at_most`` restricts deletion cost to not exceed the target budget and
    maximizes budget utilization before minimizing deleted importance.

    ``allocation_mode`` controls the secondary allocation rule:

    - ``parameter_constrained`` (default): enforce the target as an actual
      parameter count ``sum(D * L_i)`` and minimise discrete budget error;
      at every scale length, balance both deleted and retained counts across
      euclidean/cosine/cross-correlation subject to branch capacity.  There is
      no per-scale slot-half target.

    - ``balanced_branch``: keep each scale's prune rate close to
      ``target_prune_rate`` while matching the global budget, split each
      scale's deleted slots as evenly as possible across
      euclidean/cosine/cross-correlation subject to branch capacity, and keep
      the most important slots inside each branch.
    - ``load_balanced``: match the actual parameter-count budget while
      minimising each scale's retained compute/memory proxy deviation from a
      target load share (``uniform`` or ``demand_weighted``).  EU/CO/CC branch
      splits trade off count balance against branch load imbalance.  The
      default proxy is ``kappa_b * D * L * (T - L + 1)`` and requires
      ``series_length`` (``T``) for a hardware-meaningful result.
    - ``global_importance``: legacy behaviour; put all branch slots into one
      importance order and delete the globally least important slots.
    """
    target_prune_rate = float(target_prune_rate)
    if not 0.0 <= target_prune_rate <= 1.0:
        raise ValueError("target_prune_rate must be in [0, 1]")
    budget_mode = str(budget_mode).lower()
    if budget_mode not in {"closest", "at_most"}:
        raise ValueError("budget_mode must be 'closest' or 'at_most'")
    allocation_mode = str(allocation_mode).lower()
    if allocation_mode not in ALLOCATION_MODES:
        raise ValueError(f"allocation_mode must be one of {ALLOCATION_MODES}")
    if scale_load_balance is None:
        scale_load_balance = "uniform" if allocation_mode == "load_balanced" else "none"
    scale_load_balance = str(scale_load_balance).lower()
    if scale_load_balance not in {"none", "uniform", "demand_weighted"}:
        raise ValueError("scale_load_balance must be 'none', 'uniform' or 'demand_weighted'")
    load_balance_enabled = allocation_mode == "load_balanced"
    if allocation_mode != "load_balanced" and scale_load_balance != "none":
        raise ValueError("scale_load_balance is only supported with allocation_mode='load_balanced'")
    if load_balance_enabled and scale_load_balance == "none":
        scale_load_balance = "uniform"
    branch_counts = dict(DEFAULT_BRANCH_LOAD_COEFFICIENTS)
    if branch_load_coefficients is not None:
        for branch, value in branch_load_coefficients.items():
            branch_counts[str(branch).lower()] = float(value)
    for branch in BRANCH_ORDER:
        if float(branch_counts.get(branch, 0.0)) < 0.0:
            raise ValueError(f"branch load coefficient for {branch} must be non-negative")

    scales = sorted(int(length) for length in shapelets_size_and_len)
    widths_by_length = OrderedDict()
    for length in scales:
        raw_counts = mix_branch_counts.get(length, mix_branch_counts.get(str(length), ()))
        widths_by_length[length] = tuple(int(v) for v in raw_counts)
    for length in scales:
        widths = widths_by_length[length]
        if len(widths) != 3 or min(widths) < 0 or sum(widths) != int(shapelets_size_and_len[length]):
            raise ValueError(
                f"scale {length}: invalid branch widths {widths} for shapelets_size_and_len="
                f"{shapelets_size_and_len[length]}"
            )

    if isinstance(min_slots_per_scale, Mapping):
        min_map = {
            length: int(min_slots_per_scale.get(length, min_slots_per_scale.get(str(length), 0)))
            for length in scales
        }
    else:
        min_map = {length: int(min_slots_per_scale) for length in scales}

    scores = _as_branch_score_map(importance_scores, {
        "scale_lengths": scales,
        "mix_branch_counts": widths_by_length,
    })
    D = int(in_channels)
    if D <= 0:
        raise ValueError("in_channels must be positive")

    total_slots = int(sum(shapelets_size_and_len.values()))
    total_units = int(sum(int(length) * int(shapelets_size_and_len[length]) for length in scales))
    total_cost = int(D * total_units)
    target_deleted_parameters = float(target_prune_rate) * float(total_cost)
    target_deleted_slots = float(target_prune_rate) * float(total_slots)
    target_budget = target_deleted_parameters
    is_slot_budget = allocation_mode == "slot_balanced"
    dp_capacity = total_slots if is_slot_budget else total_units

    resolved_series_length = None
    series_length_source = "not_required"
    unit_load_by_length: Dict[int, tuple[float, float, float]] = {}
    original_load_by_length: Dict[int, float] = {}
    target_load_share: Dict[int, float] = {}
    target_retained_load_by_length: Dict[int, float] = {}
    total_original_load = 0.0
    if load_balance_enabled:
        if series_length is None:
            max_scale = max(scales) if scales else 1
            resolved_series_length = int(max_scale + max(1, max_scale // 4))
            series_length_source = "inferred_from_max_scale"
        else:
            resolved_series_length = int(series_length)
            series_length_source = "explicit"
        if resolved_series_length < max(scales, default=0):
            raise ValueError(
                f"series_length={resolved_series_length} is shorter than max scale {max(scales)}"
            )
        for length in scales:
            windows = max(1, int(resolved_series_length) - int(length) + 1)
            unit_load_by_length[length] = tuple(
                float(branch_counts[branch]) * float(D) * float(length) * float(windows)
                for branch in BRANCH_ORDER
            )
            original_load_by_length[length] = float(
                sum(
                    float(width) * unit_load_by_length[length][rank]
                    for rank, width in enumerate(widths_by_length[length])
                )
            )
        total_original_load = float(sum(original_load_by_length.values()))
        if total_original_load <= 1e-12:
            raise ValueError("total original load proxy is zero")
        if scale_load_balance == "uniform":
            raw_shares = {length: 1.0 for length in scales}
        else:
            raw_shares = {}
            for length in scales:
                value = 1.0
                if scale_demand is not None:
                    value = scale_demand.get(length, scale_demand.get(str(length), 1.0))
                raw_shares[length] = max(0.0, float(value))
        raw_share_total = float(sum(raw_shares.values()))
        if raw_share_total <= 1e-12:
            raw_shares = {length: 1.0 for length in scales}
            raw_share_total = float(len(scales))
        for length in scales:
            target_load_share[length] = raw_shares[length] / raw_share_total
            target_retained_load_by_length[length] = (
                target_load_share[length]
                * (1.0 - float(target_prune_rate))
                * total_original_load
            )
        if scale_min_share is not None or scale_max_share is not None:
            lo = 0.0 if scale_min_share is None else float(scale_min_share)
            hi = 1.0 if scale_max_share is None else float(scale_max_share)
            if lo < 0.0 or hi > 1.0 or lo > hi:
                raise ValueError(
                    f"invalid scale share bounds: min={scale_min_share}, max={scale_max_share}"
                )

    scale_slots: Dict[int, list[dict[str, Any]]] = {}
    branch_slots: Dict[int, Dict[str, list[dict[str, Any]]]] = {}
    balanced_counts_by_scale: Dict[int, list[tuple[int, int, int]]] = {}
    load_balanced_assignment: Dict[int, tuple[int, int, int]] = {}
    branch_split_candidates_by_scale: Dict[int, Dict[int, list[dict[str, Any]]]] = {}
    scale_options: Dict[int, list[tuple[int, int, float, float]]] = {}
    max_delete_by_scale: Dict[int, int] = {}
    for scale_index, length in enumerate(scales):
        slots = []
        per_branch: Dict[str, list[dict[str, Any]]] = {branch: [] for branch in BRANCH_ORDER}
        for branch_rank, branch in enumerate(BRANCH_ORDER):
            all_slots = int(widths_by_length[length][branch_rank])
            values = scores[length][branch]
            for slot_index in range(all_slots):
                slot = {
                    "scale_length": int(length),
                    "branch": branch,
                    "slot_index": int(slot_index),
                    "importance": float(values[slot_index]),
                    "cost": int(D * length),
                }
                slots.append(slot)
                per_branch[branch].append(slot)
        for branch in BRANCH_ORDER:
            per_branch[branch].sort(
                key=lambda item: (item["importance"], item["slot_index"])
            )
        slots.sort(key=lambda item: (item["importance"], BRANCH_ORDER.index(item["branch"]), item["slot_index"]))
        n_slots = len(slots)
        keep_floor = max(0, int(min_map[length]))
        if keep_floor > n_slots:
            raise ValueError(
                f"scale {length}: min_slots_per_scale={keep_floor} exceeds available slots {n_slots}"
            )
        max_del = n_slots - keep_floor
        scale_slots[length] = slots
        branch_slots[length] = per_branch
        max_delete_by_scale[length] = max_del

        if allocation_mode == "global_importance":
            prefix = np.zeros(max_del + 1, dtype=np.float64)
            running = 0.0
            for d, slot in enumerate(slots[:max_del]):
                running += float(slot["importance"])
                prefix[d + 1] = running
            scale_options[length] = [
                (d, int(d * length), 0.0, float(prefix[d]))
                for d in range(max_del + 1)
            ]
        elif allocation_mode == "balanced_branch":
            # Equalise deletion counts across the three branches while
            # respecting branch capacities.  A per-scale cyclic offset spreads
            # remainder deletions across scales so no branch is systematically
            # favoured when a scale deletion count is not divisible by three.
            branch_widths = {
                branch: int(widths_by_length[length][rank])
                for rank, branch in enumerate(BRANCH_ORDER)
            }
            prefix_by_branch = {}
            for branch in BRANCH_ORDER:
                prefix = [0.0]
                for slot in per_branch[branch]:
                    prefix.append(prefix[-1] + float(slot["importance"]))
                prefix_by_branch[branch] = prefix

            counts = [0, 0, 0]
            balanced_counts = [tuple(counts)]
            options: list[tuple[int, int, float, float]] = [(0, 0, 0.0, 0.0)]
            offset = int(scale_index % len(BRANCH_ORDER))
            for d in range(1, max_del + 1):
                eligible = [
                    rank
                    for rank, branch in enumerate(BRANCH_ORDER)
                    if counts[rank] < branch_widths[branch]
                ]
                if not eligible:
                    raise RuntimeError(f"scale {length}: unable to allocate deletion {d}/{max_del}")
                best_rank = min(
                    eligible,
                    key=lambda rank: (
                        counts[rank],
                        (rank - offset) % len(BRANCH_ORDER),
                    ),
                )
                counts[best_rank] += 1
                balanced_counts.append(tuple(counts))
                deleted_importance = sum(
                    prefix_by_branch[branch][counts[rank]]
                    for rank, branch in enumerate(BRANCH_ORDER)
                )
                scale_rate = float(d) / float(n_slots) if n_slots else 0.0
                rate_deviation = (scale_rate - target_prune_rate) ** 2
                options.append(
                    (d, int(d * length), float(rate_deviation), float(deleted_importance))
                )
            balanced_counts_by_scale[length] = balanced_counts
            scale_options[length] = options
        elif allocation_mode == "load_balanced":
            branch_widths = [int(widths_by_length[length][rank]) for rank in range(len(BRANCH_ORDER))]
            prefix_by_branch = {}
            for branch in BRANCH_ORDER:
                prefix = [0.0]
                for slot in per_branch[branch]:
                    prefix.append(prefix[-1] + float(slot["importance"]))
                prefix_by_branch[branch] = prefix
            candidates_by_d = {
                d: _branch_split_candidates(
                    branch_widths,
                    prefix_by_branch,
                    d,
                    scale_index,
                    limit=64,
                    branch_unit_load=unit_load_by_length[length],
                    branch_load_weight=float(branch_load_weight),
                    branch_count_weight=float(branch_count_weight),
                    branch_importance_weight=float(branch_importance_weight),
                )
                for d in range(max_del + 1)
            }
            branch_split_candidates_by_scale[length] = candidates_by_d
            reference_total_load = max(
                (1.0 - float(target_prune_rate)) * float(total_original_load), 1e-12
            )
            all_options: list[tuple[int, int, float, float]] = []
            constrained_options: list[tuple[int, int, float, float]] = []
            for d in range(max_del + 1):
                best = candidates_by_d[d][0]
                retained_load = float(best["retained_load"])
                target_load = float(target_retained_load_by_length[length])
                load_penalty = ((retained_load - target_load) / float(total_original_load)) ** 2
                scale_rate = float(d) / float(n_slots) if n_slots else 0.0
                rate_penalty = (scale_rate - float(target_prune_rate)) ** 2
                penalty = (
                    float(scale_load_weight) * float(load_penalty)
                    + float(scale_rate_weight) * float(rate_penalty)
                )
                option = (int(d), int(d * length), float(penalty), float(best["importance"]))
                all_options.append(option)
                approx_share = retained_load / reference_total_load
                within_bounds = True
                if scale_min_share is not None and approx_share < float(scale_min_share) - 1e-12:
                    within_bounds = False
                if scale_max_share is not None and approx_share > float(scale_max_share) + 1e-12:
                    within_bounds = False
                if within_bounds:
                    constrained_options.append(option)
            scale_options[length] = constrained_options if constrained_options else all_options
        else:
            branch_widths = [int(widths_by_length[length][rank]) for rank in range(len(BRANCH_ORDER))]
            prefix_by_branch = {}
            for branch in BRANCH_ORDER:
                prefix = [0.0]
                for slot in per_branch[branch]:
                    prefix.append(prefix[-1] + float(slot["importance"]))
                prefix_by_branch[branch] = prefix
            candidates_by_d = {
                d: _branch_split_candidates(
                    branch_widths,
                    prefix_by_branch,
                    d,
                    scale_index,
                    limit=32,
                )
                for d in range(max_del + 1)
            }
            branch_split_candidates_by_scale[length] = candidates_by_d
            options = []
            for d in range(max_del + 1):
                best = candidates_by_d[d][0]
                shift = int(d) if is_slot_budget else int(d * length)
                balance_penalty = 0.0
                if is_slot_budget and n_slots:
                    scale_rate = float(d) / float(n_slots)
                    balance_penalty = float((scale_rate - target_prune_rate) ** 2)
                options.append(
                    (int(d), shift, float(balance_penalty), float(best["importance"]))
                )
            scale_options[length] = options

    # DP over integer units ``deleted_cost / D``.  For each exact unit budget,
    # minimise the per-scale prune-rate deviation first, then deleted
    # importance.  Backpointers store the per-scale deletion count.
    inf = np.float64(np.inf)
    prev_balance = np.full(dp_capacity + 1, inf, dtype=np.float64)
    prev_importance = np.full(dp_capacity + 1, inf, dtype=np.float64)
    prev_balance[0] = 0.0
    prev_importance[0] = 0.0
    layers = []
    for length in scales:
        new_balance = np.full(dp_capacity + 1, inf, dtype=np.float64)
        new_importance = np.full(dp_capacity + 1, inf, dtype=np.float64)
        take = np.full(dp_capacity + 1, -1, dtype=np.int32)
        for d, shift, balance_penalty, deleted_importance in scale_options[length]:
            if shift > dp_capacity:
                break
            prev_balance_slice = prev_balance[: dp_capacity + 1 - shift]
            prev_importance_slice = prev_importance[: dp_capacity + 1 - shift]
            finite = np.isfinite(prev_balance_slice) & np.isfinite(prev_importance_slice)
            cand_balance = np.full_like(prev_balance_slice, inf)
            cand_importance = np.full_like(prev_importance_slice, inf)
            cand_balance[finite] = prev_balance_slice[finite] + balance_penalty
            cand_importance[finite] = prev_importance_slice[finite] + deleted_importance
            target_balance = new_balance[shift:]
            target_importance = new_importance[shift:]
            balance_diff = np.full_like(cand_balance, inf)
            both_finite = np.isfinite(cand_balance) & np.isfinite(target_balance)
            balance_diff[both_finite] = np.abs(
                cand_balance[both_finite] - target_balance[both_finite]
            )
            mask = (cand_balance < target_balance - 1e-12) | (
                (balance_diff <= 1e-12) & (cand_importance < target_importance)
            )
            mask &= finite
            if np.any(mask):
                target_balance[mask] = cand_balance[mask]
                target_importance[mask] = cand_importance[mask]
                take_view = take[shift:]
                take_view[mask] = d
        layers.append(take)
        prev_balance = new_balance
        prev_importance = new_importance

    feasible_units = np.flatnonzero(
        np.isfinite(prev_balance) & np.isfinite(prev_importance)
    )
    if feasible_units.size == 0:
        raise RuntimeError("knapsack DP has no feasible solution")
    target_dp_budget = target_deleted_slots if is_slot_budget else target_deleted_parameters
    unit_scale = 1.0 if is_slot_budget else float(D)
    if budget_mode == "at_most":
        allowed = [
            int(u) for u in feasible_units if float(int(u) * unit_scale) <= target_dp_budget + 1e-9
        ]
        if not allowed:
            allowed = [0]
        best_units = min(
            allowed,
            key=lambda u: (
                -float(int(u) * unit_scale),
                float(prev_balance[u]),
                float(prev_importance[u]),
            ),
        )
    else:
        best_units = min(
            (int(u) for u in feasible_units),
            key=lambda u: (
                abs(float(u * unit_scale) - target_dp_budget),
                float(prev_balance[u]),
                float(prev_importance[u]),
                float(u * unit_scale),
            ),
        )

    deleted_counts = {}
    remaining = int(best_units)
    for index in range(len(scales) - 1, -1, -1):
        length = scales[index]
        d = int(layers[index][remaining])
        if d < 0:
            raise RuntimeError(f"failed to reconstruct deletion count at scale {length}")
        deleted_counts[length] = d
        remaining -= int(d) if is_slot_budget else int(d * length)
    if remaining != 0:
        raise RuntimeError(f"DP reconstruction left non-zero budget {remaining}")

    if allocation_mode == "load_balanced":
        for length in scales:
            d = int(deleted_counts[length])
            load_balanced_assignment[length] = tuple(
                int(v) for v in branch_split_candidates_by_scale[length][d][0]["counts"]
            )

    global_branch_assignment: Dict[int, tuple[int, int, int]] = {}
    global_branch_meta: Dict[str, Any] = {}
    if allocation_mode in ("parameter_constrained", "slot_balanced"):
        global_branch_assignment, global_branch_meta = _assign_global_branch_counts(
            scales,
            deleted_counts,
            branch_split_candidates_by_scale,
            widths_by_length,
        )

    per_scale = []
    deleted_slots = []
    retained_counts = OrderedDict()
    retained_branch_counts = OrderedDict()
    deleted_branch_counts = OrderedDict()
    retained_branch_totals = {branch: 0 for branch in BRANCH_ORDER}
    deleted_branch_totals = {branch: 0 for branch in BRANCH_ORDER}
    retained_branch_parameters_total = {branch: 0 for branch in BRANCH_ORDER}
    deleted_branch_parameters_total = {branch: 0 for branch in BRANCH_ORDER}
    actual_deleted_cost = 0
    actual_deleted_slots = 0
    scale_load_rows: list[dict[str, Any]] = []
    for length in scales:
        slots = scale_slots[length]
        d = int(deleted_counts[length])
        if allocation_mode == "global_importance":
            deleted = slots[:d]
            retained = slots[d:]
            kept_indices = {branch: [] for branch in BRANCH_ORDER}
            for item in retained:
                kept_indices[item["branch"]].append(int(item["slot_index"]))
            for branch in BRANCH_ORDER:
                kept_indices[branch].sort()
            deleted_counts_branch = {branch: 0 for branch in BRANCH_ORDER}
            for item in deleted:
                deleted_counts_branch[item["branch"]] += 1
        else:
            if allocation_mode == "balanced_branch":
                branch_counts_for_d = balanced_counts_by_scale[length][d]
            elif allocation_mode in ("parameter_constrained", "slot_balanced"):
                branch_counts_for_d = global_branch_assignment[length]
            elif allocation_mode == "load_balanced":
                branch_counts_for_d = load_balanced_assignment[length]
            else:
                raise RuntimeError(f"unsupported allocation mode {allocation_mode}")
            deleted = []
            kept_indices = {branch: [] for branch in BRANCH_ORDER}
            deleted_counts_branch = {}
            for rank, branch in enumerate(BRANCH_ORDER):
                count = int(branch_counts_for_d[rank])
                branch_items = branch_slots[length][branch]
                deleted.extend(branch_items[:count])
                kept_indices[branch] = sorted(
                    int(item["slot_index"]) for item in branch_items[count:]
                )
                deleted_counts_branch[branch] = count
        actual_deleted_cost += int(sum(item["cost"] for item in deleted))
        actual_deleted_slots += int(len(deleted))
        kept_branch_counts = tuple(len(kept_indices[branch]) for branch in BRANCH_ORDER)
        deleted_branch_counts_tuple = tuple(
            int(deleted_counts_branch[branch]) for branch in BRANCH_ORDER
        )
        kept_total = int(sum(kept_branch_counts))
        scale_prune_rate = float(d) / float(len(slots)) if slots else 0.0
        retained_counts[length] = kept_total
        retained_branch_counts[length] = kept_branch_counts
        deleted_branch_counts[length] = deleted_branch_counts_tuple
        unit_cost = int(D * length)
        deleted_branch_parameters_scale = {
            branch: int(deleted_branch_counts_tuple[rank] * unit_cost)
            for rank, branch in enumerate(BRANCH_ORDER)
        }
        retained_branch_parameters_scale = {
            branch: int(kept_branch_counts[rank] * unit_cost)
            for rank, branch in enumerate(BRANCH_ORDER)
        }
        for rank, branch in enumerate(BRANCH_ORDER):
            retained_branch_totals[branch] += int(kept_branch_counts[rank])
            deleted_branch_totals[branch] += int(deleted_branch_counts_tuple[rank])
            retained_branch_parameters_total[branch] += int(retained_branch_parameters_scale[branch])
            deleted_branch_parameters_total[branch] += int(deleted_branch_parameters_scale[branch])
        deleted_branch_imbalance = int(max(deleted_branch_counts_tuple) - min(deleted_branch_counts_tuple))
        retained_branch_imbalance = int(max(kept_branch_counts) - min(kept_branch_counts))
        deleted_branch_deviation_num = int(
            sum((3 * value - d) ** 2 for value in deleted_branch_counts_tuple)
        )
        retained_branch_deviation_num = int(
            sum((3 * value - kept_total) ** 2 for value in kept_branch_counts)
        )
        branch_balance_score = int(deleted_branch_deviation_num + retained_branch_deviation_num)
        per_scale.append({
            "length": int(length),
            "original_slots": int(len(slots)),
            "original_branch_counts": {
                branch: int(width) for branch, width in zip(BRANCH_ORDER, widths_by_length[length])
            },
            "retained_slots": kept_total,
            "retained_branch_counts": {
                branch: int(width) for branch, width in zip(BRANCH_ORDER, kept_branch_counts)
            },
            "deleted_branch_counts": {
                branch: int(width) for branch, width in zip(BRANCH_ORDER, deleted_branch_counts_tuple)
            },
            "deleted_branch_parameters": deleted_branch_parameters_scale,
            "retained_branch_parameters": retained_branch_parameters_scale,
            "deleted_slots": int(d),
            "target_prune_rate": float(target_prune_rate),
            "scale_prune_rate": scale_prune_rate,
            "scale_rate_deviation": float((scale_prune_rate - target_prune_rate) ** 2),
            "min_retained": int(min_map[length]),
            "original_cost": int(D * length * len(slots)),
            "retained_cost": int(D * length * kept_total),
            "deleted_cost": int(D * length * d),
            "scale_cost_prune_rate": float(D * length * d) / float(D * length * len(slots))
            if slots else 0.0,
            "deleted_branch_imbalance": deleted_branch_imbalance,
            "retained_branch_imbalance": retained_branch_imbalance,
            "deleted_branch_deviation_num": deleted_branch_deviation_num,
            "retained_branch_deviation_num": retained_branch_deviation_num,
            "branch_balance_score": branch_balance_score,
            "retained_indices": kept_indices,
        })
        if load_balance_enabled:
            unit_load = unit_load_by_length[length]
            original_load = float(original_load_by_length[length])
            retained_load = float(
                sum(float(kept_branch_counts[rank]) * unit_load[rank] for rank in range(3))
            )
            deleted_load = float(original_load - retained_load)
            target_load = float(target_retained_load_by_length[length])
            load_deviation = (retained_load - target_load) / float(total_original_load)
            load_penalty = load_deviation * load_deviation
            per_scale[-1].update(
                {
                    "original_load": original_load,
                    "retained_load": retained_load,
                    "deleted_load": deleted_load,
                    "target_load": target_load,
                    "target_load_share": float(target_load_share[length]),
                    "target_load_deviation": float(load_deviation),
                    "target_load_penalty": float(load_penalty),
                    "branch_load_coefficients": {
                        branch: float(branch_counts[branch]) for branch in BRANCH_ORDER
                    },
                    "branch_unit_loads": {
                        branch: float(unit_load[rank]) for rank, branch in enumerate(BRANCH_ORDER)
                    },
                }
            )
            scale_load_rows.append(
                {
                    "length": int(length),
                    "original_load": original_load,
                    "retained_load": retained_load,
                    "deleted_load": deleted_load,
                    "target_load": target_load,
                    "target_load_share": float(target_load_share[length]),
                    "target_load_deviation": float(load_deviation),
                    "target_load_penalty": float(load_penalty),
                }
            )
        for item in deleted:
            deleted_slots.append({
                "scale_length": int(item["scale_length"]),
                "branch": str(item["branch"]),
                "slot_index": int(item["slot_index"]),
                "importance": float(item["importance"]),
                "cost": int(item["cost"]),
            })

    retained_slots = int(sum(retained_counts.values()))
    actual_parameter_prune_rate = (
        float(actual_deleted_cost) / float(total_cost) if total_cost else 0.0
    )
    actual_slot_prune_rate = (
        float(actual_deleted_slots) / float(total_slots) if total_slots else 0.0
    )
    abs_parameter_budget_error = abs(
        float(actual_deleted_cost) - float(target_deleted_parameters)
    )
    abs_parameter_budget_error_rate = (
        abs_parameter_budget_error / float(total_cost) if total_cost else 0.0
    )
    abs_slot_budget_error = abs(
        float(actual_deleted_slots) - float(target_deleted_slots)
    )
    abs_slot_budget_error_rate = (
        abs_slot_budget_error / float(total_slots) if total_slots else 0.0
    )
    exact_parameter_budget_feasible = bool(abs_parameter_budget_error <= 1e-9)
    exact_slot_budget_feasible = bool(abs_slot_budget_error <= 1e-9)

    if allocation_mode == "slot_balanced":
        budget_metric = "slot_count"
        target_budget = float(target_deleted_slots)
        abs_budget_error = abs_slot_budget_error
        abs_budget_error_rate = abs_slot_budget_error_rate
        exact_budget_feasible = exact_slot_budget_feasible
        actual_prune_rate = actual_slot_prune_rate
    else:
        budget_metric = "actual_parameter_count"
        target_budget = float(target_deleted_parameters)
        abs_budget_error = abs_parameter_budget_error
        abs_budget_error_rate = abs_parameter_budget_error_rate
        exact_budget_feasible = exact_parameter_budget_feasible
        actual_prune_rate = actual_parameter_prune_rate

    rate_deviation_sse = float(sum(float(item["scale_rate_deviation"]) for item in per_scale))
    max_rate_deviation = float(
        max((abs(float(item["scale_prune_rate"]) - target_prune_rate) for item in per_scale), default=0.0)
    )
    load_balance_meta: Dict[str, Any] = {"enabled": bool(load_balance_enabled)}
    if load_balance_enabled:
        total_retained_load = float(sum(row["retained_load"] for row in scale_load_rows))
        total_deleted_load = float(total_original_load - total_retained_load)
        actual_load_share_sse = 0.0
        max_actual_share_deviation = 0.0
        share_violations = []
        for row in scale_load_rows:
            actual_share = (
                float(row["retained_load"]) / total_retained_load
                if total_retained_load > 1e-12
                else 0.0
            )
            share_deviation = actual_share - float(row["target_load_share"])
            row["actual_load_share"] = float(actual_share)
            row["load_share_deviation"] = float(share_deviation)
            actual_load_share_sse += share_deviation * share_deviation
            max_actual_share_deviation = max(max_actual_share_deviation, abs(share_deviation))
            violated = False
            if scale_min_share is not None and actual_share < float(scale_min_share) - 1e-9:
                violated = True
            if scale_max_share is not None and actual_share > float(scale_max_share) + 1e-9:
                violated = True
            if violated:
                share_violations.append(
                    {
                        "length": int(row["length"]),
                        "actual_load_share": float(actual_share),
                        "target_load_share": float(row["target_load_share"]),
                    }
                )
        load_balance_meta.update(
            {
                "target_mode": scale_load_balance,
                "series_length": int(resolved_series_length),
                "series_length_source": series_length_source,
                "branch_load_coefficients": {
                    branch: float(branch_counts[branch]) for branch in BRANCH_ORDER
                },
                "branch_load_weight": float(branch_load_weight),
                "branch_count_weight": float(branch_count_weight),
                "branch_importance_weight": float(branch_importance_weight),
                "scale_load_weight": float(scale_load_weight),
                "scale_rate_weight": float(scale_rate_weight),
                "scale_min_share": None if scale_min_share is None else float(scale_min_share),
                "scale_max_share": None if scale_max_share is None else float(scale_max_share),
                "total_original_load": float(total_original_load),
                "total_retained_load": float(total_retained_load),
                "total_deleted_load": float(total_deleted_load),
                "actual_load_prune_rate": (
                    float(total_deleted_load) / float(total_original_load)
                    if total_original_load > 1e-12
                    else 0.0
                ),
                "target_load_sse_relative": float(sum(row["target_load_penalty"] for row in scale_load_rows)),
                "actual_share_sse": float(actual_load_share_sse),
                "max_actual_share_deviation": float(max_actual_share_deviation),
                "share_bounds_satisfied": bool(not share_violations),
                "share_violations": share_violations,
                "per_scale": scale_load_rows,
            }
        )
        for per_row, load_row in zip(per_scale, scale_load_rows):
            per_row["actual_load_share"] = float(load_row["actual_load_share"])
            per_row["load_share_deviation"] = float(load_row["load_share_deviation"])
    if allocation_mode == "parameter_constrained":
        method_name = "complete_shapelet_parameter_constrained_knapsack"
        objective_order = (
            "maximize_deleted_parameters_under_budget_then_deleted_importance_with_per_scale_branch_balance"
            if budget_mode == "at_most"
            else "minimize_abs_actual_parameter_budget_error_then_deleted_importance_with_per_scale_branch_balance"
        )
        branch_balance = {
            "scope": "per_scale_length_and_global",
            "rule": "minimize_deleted_and_retained_count_deviation_across_eu_co_cc_subject_to_capacity",
            "deleted_definition": "uniform deleted slots across eu/co/cc at each scale length",
            "retained_definition": "uniform retained slots across eu/co/cc at each scale length",
            "tie_break": "deleted_importance_then_cyclic_remainder",
        }
    elif allocation_mode == "slot_balanced":
        method_name = "complete_shapelet_slot_balanced_knapsack"
        objective_order = (
            "maximize_deleted_slots_under_budget_then_deleted_importance_with_per_scale_and_global_branch_balance"
            if budget_mode == "at_most"
            else "minimize_abs_slot_budget_error_then_deleted_importance_with_per_scale_and_global_branch_balance"
        )
        branch_balance = {
            "scope": "per_scale_length_and_global",
            "rule": "minimize_deleted_and_retained_count_deviation_across_eu_co_cc_subject_to_capacity",
            "deleted_definition": "strict slot budget; uniform deleted slots across eu/co/cc per scale and globally",
            "retained_definition": "uniform retained slots across eu/co/cc per scale and globally",
            "tie_break": "deleted_importance_then_cyclic_remainder",
        }
    elif allocation_mode == "balanced_branch":
        method_name = "complete_shapelet_global_knapsack"
        objective_order = (
            "maximize_deleted_cost_under_budget_then_minimize_scale_rate_deviation_then_deleted_importance"
            if budget_mode == "at_most"
            else "minimize_abs_budget_error_then_minimize_scale_rate_deviation_then_deleted_importance"
        )
        branch_balance = {
            "scope": "per_scale_length",
            "rule": "equalize_deleted_slots_across_eu_co_cc_subject_to_capacity_with_cyclic_remainder",
        }
    elif allocation_mode == "load_balanced":
        method_name = "complete_shapelet_load_balanced_knapsack"
        objective_order = (
            "maximize_deleted_parameters_under_budget_then_minimize_scale_load_deviation_then_branch_load_and_count_balance_then_deleted_importance"
            if budget_mode == "at_most"
            else "minimize_abs_actual_parameter_budget_error_then_minimize_scale_load_deviation_then_branch_load_and_count_balance_then_deleted_importance"
        )
        branch_balance = {
            "scope": "per_scale_length",
            "rule": "weighted_combination_of_eu_co_cc_count_and_load_deviation_subject_to_capacity",
            "count_weight": float(branch_count_weight),
            "load_weight": float(branch_load_weight),
            "importance_weight": float(branch_importance_weight),
            "branch_load_coefficients": {
                branch: float(branch_counts[branch]) for branch in BRANCH_ORDER
            },
        }
    else:
        method_name = "complete_shapelet_global_knapsack"
        objective_order = (
            "maximize_deleted_cost_under_budget_then_minimize_deleted_importance"
            if budget_mode == "at_most"
            else "minimize_abs_budget_error_then_minimize_deleted_importance"
        )
        branch_balance = {"scope": "per_scale_length", "rule": "none"}

    scale_balance = {
        "enabled": allocation_mode in ("balanced_branch", "slot_balanced", "load_balanced"),
        "target_metric": (
            "slot_prune_rate"
            if allocation_mode == "balanced_branch"
            else "slot_count_global"
            if allocation_mode == "slot_balanced"
            else "scale_load_share"
            if allocation_mode == "load_balanced"
            else "actual_parameter_budget_global"
            if allocation_mode == "parameter_constrained"
            else "none"
        ),
        "target_prune_rate": float(target_prune_rate),
        "rate_deviation_sse": rate_deviation_sse,
        "max_rate_deviation": max_rate_deviation,
    }
    if allocation_mode == "parameter_constrained":
        scale_balance["note"] = (
            "No per-scale slot-half target; global budget is actual parameter count "
            "and per-scale branch counts are balanced for both deletion and retention."
        )
    elif allocation_mode == "slot_balanced":
        scale_balance["note"] = (
            "Global budget is an exact slot count (for example 160/320 at p=0.5); "
            "per-scale slot-rate deviation is only a tie-break and EU/CO/CC counts "
            "are balanced per scale and globally."
        )
    elif allocation_mode == "load_balanced":
        scale_balance["note"] = (
            "Global budget is the actual parameter count; after matching it, the DP "
            "minimises retained compute/memory proxy deviation from the target scale "
            "load shares, then deleted importance."
        )

    global_deleted_branch_totals = {
        branch: int(value) for branch, value in deleted_branch_totals.items()
    }
    global_retained_branch_totals = {
        branch: int(value) for branch, value in retained_branch_totals.items()
    }
    if global_branch_meta:
        expected_deleted = {
            str(k): int(v)
            for k, v in global_branch_meta.get("global_deleted_branch_totals", {}).items()
        }
        expected_retained = {
            str(k): int(v)
            for k, v in global_branch_meta.get("global_retained_branch_totals", {}).items()
        }
        if expected_deleted and expected_deleted != global_deleted_branch_totals:
            raise RuntimeError(
                "global branch metadata disagrees with per-scale deletion totals: "
                f"{expected_deleted} != {global_deleted_branch_totals}"
            )
        if expected_retained and expected_retained != global_retained_branch_totals:
            raise RuntimeError(
                "global branch metadata disagrees with per-scale retention totals: "
                f"{expected_retained} != {global_retained_branch_totals}"
            )
    global_deleted_branch_imbalance = int(
        max(global_deleted_branch_totals.values()) - min(global_deleted_branch_totals.values())
    )
    global_retained_branch_imbalance = int(
        max(global_retained_branch_totals.values()) - min(global_retained_branch_totals.values())
    )
    global_deleted_branch_deviation_num = int(
        global_branch_meta.get(
            "global_deleted_branch_deviation_num",
            sum((3 * int(global_deleted_branch_totals[b]) - actual_deleted_slots) ** 2 for b in BRANCH_ORDER),
        )
    )
    global_retained_branch_deviation_num = int(
        global_branch_meta.get(
            "global_retained_branch_deviation_num",
            sum((3 * int(global_retained_branch_totals[b]) - retained_slots) ** 2 for b in BRANCH_ORDER),
        )
    )
    global_branch_balance_score = int(
        global_branch_meta.get(
            "global_branch_balance_score",
            global_deleted_branch_deviation_num + global_retained_branch_deviation_num,
        )
    )

    plan = {
        "schema_version": 1,
        "method": method_name,
        "method_label": METHOD_LABELS[allocation_mode],
        "created_at": utc_now(),
        "budget_mode": budget_mode,
        "allocation_mode": allocation_mode,
        "budget_metric": budget_metric,
        "cost_definition": "c_i = D * L_i (actual complete Shapelet parameters; no temporal/channel cut)",
        "in_channels": D,
        "target_prune_rate": target_prune_rate,
        "total_cost": total_cost,
        "total_parameters": total_cost,
        "total_slots": total_slots,
        "target_budget": target_budget,
        "target_deleted_parameters": float(target_deleted_parameters),
        "target_deleted_slots": float(target_deleted_slots),
        "actual_deleted_cost": int(actual_deleted_cost),
        "actual_deleted_parameters": int(actual_deleted_cost),
        "actual_deleted_slots": int(actual_deleted_slots),
        "actual_prune_rate": float(actual_prune_rate),
        "actual_parameter_prune_rate": float(actual_parameter_prune_rate),
        "actual_slot_prune_rate": float(actual_slot_prune_rate),
        "abs_budget_error": abs_budget_error,
        "abs_budget_error_rate": abs_budget_error_rate,
        "abs_parameter_budget_error": float(abs_parameter_budget_error),
        "abs_parameter_budget_error_rate": float(abs_parameter_budget_error_rate),
        "abs_slot_budget_error": float(abs_slot_budget_error),
        "abs_slot_budget_error_rate": float(abs_slot_budget_error_rate),
        "exact_budget_feasible": exact_budget_feasible,
        "exact_parameter_budget_feasible": exact_parameter_budget_feasible,
        "exact_slot_budget_feasible": exact_slot_budget_feasible,
        "original_slots": total_slots,
        "retained_slots": retained_slots,
        "deleted_slots": actual_deleted_slots,
        "objective_order": objective_order,
        "branch_balance": branch_balance,
        "scale_balance": scale_balance,
        "load_balance": load_balance_meta,
        "parameter_constrained": {
            "enabled": allocation_mode == "parameter_constrained",
            "budget_metric": "actual_parameter_count",
            "parameter_cost_definition": "c_i = D * L_i (complete Shapelet)",
            "target_deleted_parameters": float(target_deleted_parameters),
            "actual_deleted_parameters": int(actual_deleted_cost),
            "total_parameters": int(total_cost),
            "abs_budget_error": float(abs_parameter_budget_error),
            "abs_budget_error_rate": float(abs_parameter_budget_error_rate),
            "exact_budget_feasible": exact_parameter_budget_feasible,
            "branch_balance_per_scale": allocation_mode == "parameter_constrained",
            "branch_balance_global": allocation_mode == "parameter_constrained",
        },
        "slot_balanced": {
            "enabled": allocation_mode == "slot_balanced",
            "budget_metric": "slot_count",
            "target_deleted_slots": float(target_deleted_slots),
            "actual_deleted_slots": int(actual_deleted_slots),
            "total_slots": int(total_slots),
            "abs_budget_error": float(abs_slot_budget_error),
            "abs_budget_error_rate": float(abs_slot_budget_error_rate),
            "exact_budget_feasible": exact_slot_budget_feasible,
            "branch_balance_per_scale": allocation_mode == "slot_balanced",
            "branch_balance_global": allocation_mode == "slot_balanced",
        },
        "min_slots_per_scale": {str(length): int(min_map[length]) for length in scales},
        "original_shapelets_size_and_len": {
            str(length): int(shapelets_size_and_len[length]) for length in scales
        },
        "original_mix_branch_counts": {
            str(length): [int(v) for v in widths_by_length[length]] for length in scales
        },
        "shapelets_size_and_len": {
            str(length): int(retained_counts[length]) for length in scales
        },
        "mix_branch_counts": {
            str(length): [int(v) for v in retained_branch_counts[length]] for length in scales
        },
        "deleted_mix_branch_counts": {
            str(length): [int(v) for v in deleted_branch_counts[length]] for length in scales
        },
        "retained_branch_totals": {branch: int(value) for branch, value in retained_branch_totals.items()},
        "deleted_branch_totals": {branch: int(value) for branch, value in deleted_branch_totals.items()},
        "global_deleted_branch_totals": global_deleted_branch_totals,
        "global_retained_branch_totals": global_retained_branch_totals,
        "global_deleted_branch_imbalance": global_deleted_branch_imbalance,
        "global_retained_branch_imbalance": global_retained_branch_imbalance,
        "global_deleted_branch_deviation_num": global_deleted_branch_deviation_num,
        "global_retained_branch_deviation_num": global_retained_branch_deviation_num,
        "global_branch_balance_score": global_branch_balance_score,
        "retained_branch_parameters": {
            branch: int(value) for branch, value in retained_branch_parameters_total.items()
        },
        "deleted_branch_parameters": {
            branch: int(value) for branch, value in deleted_branch_parameters_total.items()
        },
        "per_scale": per_scale,
        "deleted_slots_detail": deleted_slots,
        "importance": dict(importance_meta or {}),
    }
    return plan


def save_plan(plan: Mapping[str, Any], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def load_plan(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        plan = json.load(handle)
    if not isinstance(plan, dict):
        raise ValueError(f"invalid knapsack plan: {path}")
    if "shapelets_size_and_len" not in plan or "mix_branch_counts" not in plan:
        raise ValueError(f"knapsack plan missing shapelet layout: {path}")
    plan["shapelets_size_and_len"] = OrderedDict(
        sorted((int(k), int(v)) for k, v in plan["shapelets_size_and_len"].items())
    )
    plan["mix_branch_counts"] = OrderedDict(
        sorted((int(k), tuple(int(v) for v in vals)) for k, vals in plan["mix_branch_counts"].items())
    )
    return plan


def validate_plan_layout(plan: Mapping[str, Any]) -> None:
    sizes = plan["shapelets_size_and_len"]
    counts = plan["mix_branch_counts"]
    if sorted(int(k) for k in sizes) != sorted(int(k) for k in counts):
        raise ValueError("plan shapelets_size_and_len and mix_branch_counts have different scales")
    for length, total in sizes.items():
        branch_counts = tuple(int(v) for v in counts[length])
        if len(branch_counts) != 3 or min(branch_counts) < 0 or sum(branch_counts) != int(total):
            raise ValueError(
                f"plan scale {length}: branch counts {branch_counts} do not sum to {total}"
            )


def _branch_global_indices(layout: Mapping[str, Any], plan_by_length: Mapping[int, Mapping[str, Any]]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    eu_parts, co_parts, cc_parts = [], [], []
    eu_offset = co_offset = cc_offset = 0
    global_offset = 0
    global_parts = []
    for length, original_counts in zip(layout["scale_lengths"], layout["branch_counts_by_index"]):
        entry = plan_by_length[length]
        kept = entry["retained_indices"]
        keep_eu = np.asarray(kept["eu"], dtype=np.int64)
        keep_co = np.asarray(kept["co"], dtype=np.int64)
        keep_cc = np.asarray(kept["cc"], dtype=np.int64)
        eu_parts.append(eu_offset + keep_eu)
        co_parts.append(co_offset + keep_co)
        cc_parts.append(cc_offset + keep_cc)
        global_parts.extend([
            global_offset + keep_eu,
            global_offset + original_counts[0] + keep_co,
            global_offset + original_counts[0] + original_counts[1] + keep_cc,
        ])
        eu_offset += int(original_counts[0])
        co_offset += int(original_counts[1])
        cc_offset += int(original_counts[2])
        global_offset += int(sum(original_counts))
    branch_indices = {
        "eu": np.concatenate(eu_parts) if eu_parts else np.zeros(0, dtype=np.int64),
        "co": np.concatenate(co_parts) if co_parts else np.zeros(0, dtype=np.int64),
        "cc": np.concatenate(cc_parts) if cc_parts else np.zeros(0, dtype=np.int64),
    }
    global_indices = np.concatenate(global_parts) if global_parts else np.zeros(0, dtype=np.int64)
    return global_indices, branch_indices


def _index_select(tensor: torch.Tensor, dim: int, indices: np.ndarray) -> torch.Tensor:
    idx = torch.as_tensor(indices, dtype=torch.long, device=tensor.device)
    return tensor.index_select(dim, idx).clone()


def _plan_entries_by_length(plan: Mapping[str, Any]) -> Dict[int, Mapping[str, Any]]:
    return {int(entry["length"]): entry for entry in plan["per_scale"]}


def prune_encoder_state_dict(
    encoder_state: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> Dict[str, Any]:
    """Physically remove complete Shapelets from a bare encoder state dict."""
    validate_plan_layout(plan)
    layout = infer_shapelet_layout(encoder_state)
    plan_scales = sorted(int(k) for k in plan["shapelets_size_and_len"])
    if plan_scales != sorted(layout["scale_lengths"]):
        raise ValueError(
            f"plan scales {plan_scales} do not match checkpoint scales {layout['scale_lengths']}"
        )
    original_plan_sizes = plan.get("original_shapelets_size_and_len")
    if original_plan_sizes:
        expected = OrderedDict(
            sorted((int(k), int(v)) for k, v in original_plan_sizes.items())
        )
        if expected != layout["shapelets_size_and_len"]:
            raise ValueError(
                f"checkpoint layout {layout['shapelets_size_and_len']} does not match "
                f"plan original layout {expected}"
            )
    original_plan_branches = plan.get("original_mix_branch_counts")
    if original_plan_branches:
        expected_branches = OrderedDict(
            sorted((int(k), tuple(int(v) for v in vals)) for k, vals in original_plan_branches.items())
        )
        if expected_branches != layout["mix_branch_counts"]:
            raise ValueError("checkpoint branch widths do not match plan original branch widths")

    plan_by_length = _plan_entries_by_length(plan)
    _, branch_indices = _branch_global_indices(layout, plan_by_length)
    global_indices, _ = _branch_global_indices(layout, plan_by_length)
    length_by_index = {idx: length for idx, length in enumerate(layout["scale_lengths"])}

    pruned: Dict[str, Any] = {}
    block_re = re.compile(
        r"^shapelets_(euclidean|cosine|cross_correlation)\.blocks\.(\d+)\.(.+)$"
    )
    for key, value in encoder_state.items():
        if not hasattr(value, "shape"):
            pruned[key] = value
            continue
        tensor = value.detach().clone()
        if key in ("ln1.weight", "ln1.bias"):
            pruned[key] = _index_select(tensor, 0, branch_indices["eu"])
            continue
        if key in ("ln2.weight", "ln2.bias"):
            pruned[key] = _index_select(tensor, 0, branch_indices["co"])
            continue
        if key in ("ln3.weight", "ln3.bias"):
            pruned[key] = _index_select(tensor, 0, branch_indices["cc"])
            continue
        if key == "linear.weight":
            pruned[key] = _index_select(tensor, 1, global_indices)
            continue
        if key in ("projection.0.weight", "projection.0.bias"):
            pruned[key] = _index_select(tensor, 0, global_indices)
            continue
        if key == "projection2.0.weight":
            pruned[key] = _index_select(tensor, 1, global_indices)
            continue

        match = block_re.match(str(key))
        if not match:
            pruned[key] = tensor
            continue
        branch_raw, index_raw, suffix = match.groups()
        branch = {
            "euclidean": "eu",
            "cosine": "co",
            "cross_correlation": "cc",
        }[branch_raw]
        length = length_by_index[int(index_raw)]
        keep = np.asarray(plan_by_length[length]["retained_indices"][branch], dtype=np.int64)
        if suffix == "shapelets":
            if branch in ("eu", "co"):
                pruned[key] = _index_select(tensor, 1, keep)
            else:
                pruned[key] = tensor
        elif suffix == "shapelets.weight":
            pruned[key] = _index_select(tensor, 0, keep)
        elif suffix == "shapelets.bias":
            pruned[key] = _index_select(tensor, 0, keep)
        elif suffix.startswith("prodictor."):
            if suffix.endswith(".weight"):
                pruned[key] = _index_select(_index_select(tensor, 0, keep), 1, keep)
            elif suffix.endswith(".bias"):
                pruned[key] = _index_select(tensor, 0, keep)
            else:
                pruned[key] = tensor
        else:
            pruned[key] = tensor
    return pruned


def prune_ssl_state_dict(
    full_state: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Prune a full SSL wrapper state and return (pruned_full_state, pruned_encoder_state)."""
    full_state = unwrap_state_dict(dict(full_state))
    encoder_state, is_wrapper = extract_encoder_state(full_state)
    pruned_encoder = prune_encoder_state_dict(encoder_state, plan)
    if not is_wrapper:
        return dict(pruned_encoder), dict(pruned_encoder)

    target_encoder_source = extract_target_encoder_state(full_state)
    pruned_target_encoder = (
        prune_encoder_state_dict(target_encoder_source, plan)
        if target_encoder_source
        else None
    )

    layout = infer_shapelet_layout(encoder_state)
    plan_by_length = _plan_entries_by_length(plan)
    global_indices, _ = _branch_global_indices(layout, plan_by_length)
    pruned_full: Dict[str, Any] = {}
    for key, value in full_state.items():
        key = str(key)
        if key.startswith("encoder."):
            sub = key[len("encoder."):]
            if sub in pruned_encoder:
                pruned_full[key] = pruned_encoder[sub]
            continue
        if key.startswith("target_encoder."):
            sub = key[len("target_encoder."):]
            if pruned_target_encoder is not None and sub in pruned_target_encoder:
                pruned_full[key] = pruned_target_encoder[sub]
            continue
        if key in ("projector.0.weight", "target_projector.0.weight"):
            pruned_full[key] = _index_select(value.detach().clone(), 1, global_indices)
            continue
        pruned_full[key] = value.detach().clone() if hasattr(value, "detach") else value
    return pruned_full, pruned_encoder


def validate_pruned_state(
    pruned_encoder_state: Mapping[str, Any],
    plan: Mapping[str, Any],
    *,
    sample_batch: torch.Tensor | None = None,
    num_classes: int | None = None,
) -> Dict[str, Any]:
    """Build the pruned encoder, load state strictly, and run a forward check."""
    validate_plan_layout(plan)
    in_channels = int(plan["in_channels"])
    if num_classes is None:
        inferred = infer_shapelet_layout(pruned_encoder_state)["num_classes"]
        num_classes = int(inferred or 2)
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=plan["shapelets_size_and_len"],
        in_channels=in_channels,
        num_classes=int(num_classes),
        dist_measure="mix",
        to_cuda=False,
        mix_branch_counts=plan["mix_branch_counts"],
    )
    model.load_state_dict(dict(pruned_encoder_state), strict=True)
    model.eval()
    if sample_batch is None:
        seq_len = max(int(k) for k in plan["shapelets_size_and_len"].keys()) + 2
        sample_batch = torch.randn(2, in_channels, seq_len)
    with torch.no_grad():
        out = model(sample_batch, optimize=None, masking=False)
    expected = int(sum(int(v) for v in plan["shapelets_size_and_len"].values()))
    if tuple(out.shape) != (int(sample_batch.shape[0]), expected):
        raise RuntimeError(
            f"pruned forward shape {tuple(out.shape)} != expected ({int(sample_batch.shape[0])}, {expected})"
        )
    return {
        "feature_dim": expected,
        "forward_shape": list(out.shape),
        "state_tensors": len(pruned_encoder_state),
    }
