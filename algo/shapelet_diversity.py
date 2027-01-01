"""Shapelet prototype diversity metrics based on normalized singular-value entropy.

For a client's Shapelet prototype matrix ``W in R^{M x d}``, let
``sigma_1, ..., sigma_r`` be its singular values where ``r = min(M, d)``.
The metric is defined as

    p_i = sigma_i / sum_j sigma_j
    D = -sum_i p_i log(p_i) / log(r)

The CSL encoder uses multiple Shapelet lengths, so ``W`` is constructed per
scale by flattening every complete Shapelet in EU / CO / CC to length
``channels * scale_length`` and stacking them as rows.  The client-level score
is the average across scales weighted by the number of Shapelets per scale.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


BRANCH_ORDER = ("eu", "co", "cc")
_BRANCH_BY_KEY = {
    "euclidean": "eu",
    "cosine": "co",
    "cross_correlation": "cc",
}
_MIX_KEY_RE = re.compile(
    r"^shapelets_(euclidean|cosine|cross_correlation)\.blocks\.(\d+)\.shapelets(?:\.weight)?$"
)


def _to_numpy_float64(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().to(torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def singular_value_entropy(matrix: Any, *, eps: float = 1e-12) -> Dict[str, Any]:
    """Compute normalized singular-value entropy for a matrix ``M x d``.

    Returns a score in ``[0, 1]``.  A value of 1 means the singular values are
    uniformly distributed (maximal diversity / highest effective rank for the
    given ``r``); 0 means all singular energy is concentrated in one direction.
    """

    arr = _to_numpy_float64(matrix)
    if arr.ndim != 2:
        raise ValueError(f"singular_value_entropy expects a 2D matrix, got shape {arr.shape}")
    m, d = int(arr.shape[0]), int(arr.shape[1])
    r = int(min(m, d))
    if m == 0 or d == 0 or r == 0:
        return {
            "m": m,
            "d": d,
            "r": r,
            "D": 0.0,
            "entropy_nats": 0.0,
            "effective_rank": 0.0,
            "sigma_sum": 0.0,
            "sigma_max": 0.0,
            "sigma_min": 0.0,
        }

    sigma = np.linalg.svd(arr, compute_uv=False, full_matrices=False)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64)[:r], 0.0)
    sigma_sum = float(sigma.sum())
    if sigma_sum <= float(eps) or not np.isfinite(sigma_sum):
        return {
            "m": m,
            "d": d,
            "r": r,
            "D": 0.0,
            "entropy_nats": 0.0,
            "effective_rank": 0.0,
            "sigma_sum": sigma_sum if np.isfinite(sigma_sum) else 0.0,
            "sigma_max": 0.0,
            "sigma_min": 0.0,
        }

    p = sigma / sigma_sum
    nz = p > 0.0
    entropy_nats = -float(np.sum(p[nz] * np.log(p[nz])))
    if r > 1:
        diversity = entropy_nats / math.log(r)
    else:
        diversity = 0.0
    diversity = float(min(1.0, max(0.0, diversity)))
    return {
        "m": m,
        "d": d,
        "r": r,
        "D": diversity,
        "entropy_nats": float(entropy_nats),
        "effective_rank": float(math.exp(entropy_nats)),
        "sigma_sum": sigma_sum,
        "sigma_max": float(sigma[0]),
        "sigma_min": float(sigma[-1]),
    }


def _resolve_encoder_prefix(state_dict: Mapping[str, Any]) -> Optional[str]:
    keys = [str(key) for key in state_dict.keys()]
    for prefix in ("", "encoder.", "target_encoder."):
        for branch in ("euclidean", "cosine", "cross_correlation"):
            marker = f"{prefix}shapelets_{branch}.blocks."
            if any(key.startswith(marker) for key in keys):
                return prefix
    return None


def extract_scale_shapelet_matrices(
    state_dict: Mapping[str, Any],
) -> "OrderedDict[int, Dict[str, Any]]":
    """Extract per-scale ``W`` matrices from main encoder shapelet parameters.

    For EU / CO tensors shaped ``[C, N, L]``, rows are Shapelets and columns are
    flattened ``(channel, time)`` coordinates, giving ``W_L in R^{N x (C*L)}``.
    CC tensors shaped ``[N, C, L]`` are flattened directly in the same row
    convention.  Branches are then stacked by rows at each scale.
    """

    prefix = _resolve_encoder_prefix(state_dict)
    if prefix is None:
        raise ValueError("no main-encoder shapelet parameters found in state dict")

    scales: Dict[int, Dict[str, Any]] = {}
    for key, value in state_dict.items():
        key_str = str(key)
        if prefix and not key_str.startswith(prefix):
            continue
        subkey = key_str[len(prefix) :] if prefix else key_str
        match = _MIX_KEY_RE.match(subkey)
        if not match or not torch.is_tensor(value):
            continue
        raw_branch, block_raw = match.groups()
        branch = _BRANCH_BY_KEY[raw_branch]
        block_index = int(block_raw)
        arr = value.detach().cpu().to(torch.float64).numpy()
        if arr.ndim != 3:
            raise ValueError(f"unexpected shapelet tensor shape for {key}: {arr.shape}")
        if branch in ("eu", "co"):
            channels, num_shapelets, length = (int(v) for v in arr.shape)
            matrix = np.transpose(arr, (1, 0, 2)).reshape(num_shapelets, channels * length)
        else:
            num_shapelets, channels, length = (int(v) for v in arr.shape)
            matrix = arr.reshape(num_shapelets, channels * length)

        entry = scales.setdefault(
            block_index,
            {
                "scale_index": block_index,
                "scale_length": length,
                "channels": channels,
                "branches": {},
            },
        )
        if entry["scale_length"] != length or entry["channels"] != channels:
            raise ValueError(
                f"inconsistent shape at scale index {block_index}: "
                f"expected (C={entry['channels']}, L={entry['scale_length']}), "
                f"got (C={channels}, L={length}) for {key}"
            )
        entry["branches"][branch] = matrix

    if not scales:
        raise ValueError("no mixed-distance shapelet parameters found in state dict")
    return OrderedDict((idx, scales[idx]) for idx in sorted(scales))


def compute_client_shapelet_diversity(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute per-scale and overall normalized singular-value entropy."""

    scale_entries = extract_scale_shapelet_matrices(state_dict)
    by_scale: List[Dict[str, Any]] = []
    for scale_index, entry in scale_entries.items():
        branch_matrices = entry["branches"]
        present = [branch for branch in BRANCH_ORDER if branch in branch_matrices]
        if not present:
            continue
        combined = np.concatenate([branch_matrices[branch] for branch in present], axis=0)
        combined_stats = singular_value_entropy(combined)
        branch_stats: Dict[str, Dict[str, Any]] = {}
        for branch in present:
            stats = singular_value_entropy(branch_matrices[branch])
            stats["shapelet_count"] = int(branch_matrices[branch].shape[0])
            branch_stats[branch] = stats
        by_scale.append(
            {
                "scale_index": int(scale_index),
                "scale_length": int(entry["scale_length"]),
                "channels": int(entry["channels"]),
                "shapelet_count": int(combined.shape[0]),
                "feature_dim": int(combined.shape[1]),
                **{k: v for k, v in combined_stats.items() if k not in {"m", "d"}},
                "branches": branch_stats,
            }
        )

    if not by_scale:
        raise ValueError("no shapelet scale matrices were constructed")

    total_shapelets = float(sum(row["shapelet_count"] for row in by_scale))
    diversity = (
        float(sum(row["D"] * row["shapelet_count"] for row in by_scale) / total_shapelets)
        if total_shapelets > 0.0
        else 0.0
    )
    diversity_macro = float(np.mean([row["D"] for row in by_scale]))

    by_branch: Dict[str, Dict[str, Any]] = {}
    for branch in BRANCH_ORDER:
        rows = [row["branches"][branch] for row in by_scale if branch in row["branches"]]
        if not rows:
            continue
        weight_total = float(sum(row["shapelet_count"] for row in rows))
        by_branch[branch] = {
            "D": float(sum(row["D"] * row["shapelet_count"] for row in rows) / weight_total),
            "shapelet_count": int(weight_total),
            "scales": len(rows),
        }

    return {
        "D": diversity,
        "D_macro": diversity_macro,
        "by_scale": by_scale,
        "by_branch": by_branch,
    }


def _summarize_values(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None, "median": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
    }


def build_round_diversity_record(
    *,
    round_index: int,
    client_states: Sequence[Optional[Mapping[str, Any]]],
    dataset: str,
    stage: str = "after_local_update",
) -> Dict[str, Any]:
    """Build a JSON-serializable per-round record for all clients."""

    clients: List[Dict[str, Any]] = []
    for client_id, state in enumerate(client_states):
        if state is None:
            continue
        info = compute_client_shapelet_diversity(state)
        clients.append({"client_id": int(client_id), **info})

    if not clients:
        raise ValueError("no client states available for diversity computation")

    scale_indices = sorted(
        {int(row["scale_index"]) for client in clients for row in client["by_scale"]}
    )
    per_scale: Dict[str, Dict[str, Any]] = {}
    for scale_index in scale_indices:
        rows = [
            row
            for client in clients
            for row in client["by_scale"]
            if int(row["scale_index"]) == scale_index
        ]
        if not rows:
            continue
        per_scale[str(scale_index)] = {
            "scale_index": int(scale_index),
            "scale_length": int(rows[0]["scale_length"]),
            "clients": _summarize_values([float(row["D"]) for row in rows]),
        }

    per_branch: Dict[str, Dict[str, Any]] = {}
    for branch in BRANCH_ORDER:
        values = [
            float(client["by_branch"][branch]["D"])
            for client in clients
            if branch in client["by_branch"]
        ]
        if values:
            per_branch[branch] = _summarize_values(values)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "stage": str(stage),
        "round_index": int(round_index),
        "round_number": int(round_index) + 1,
        "num_clients": len(clients),
        "clients": clients,
        "summary": {
            "D": _summarize_values([float(client["D"]) for client in clients]),
            "D_macro": _summarize_values([float(client["D_macro"]) for client in clients]),
            "by_scale": per_scale,
            "by_branch": per_branch,
        },
    }


def append_round_diversity_record(path: str, record: Mapping[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


__all__ = [
    "BRANCH_ORDER",
    "append_round_diversity_record",
    "build_round_diversity_record",
    "compute_client_shapelet_diversity",
    "extract_scale_shapelet_matrices",
    "singular_value_entropy",
]
