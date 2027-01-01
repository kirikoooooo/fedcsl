"""Isolated Shapelet scoring mechanisms for structural pruning.

This module intentionally does not change the default response-``std``
pruner.  It provides two opt-in scoring families:

1. SAX pattern prior (``sax_ig`` / ``sax_freq``)
   Univariate SAX motifs are discovered per scale on the training split.
   Every trained Shapelet slot, regardless of its distance branch
   (EU / CO / CC), is scored against the same SAX motif bank.  The score is
   therefore explicitly branch-agnostic: SAX does not distinguish distance
   modules.  A Shapelet slot is represented by a channel-norm-weighted mean of
   its per-channel z-normalized templates before matching against the motifs.

2. Dynamic update activity (``dynamic_activity``)
   Consecutive per-round encoder checkpoints are compared slot by slot.  The
   primary score is the mean per-parameter RMS update over all transitions;
   slots whose Shapelet parameters rarely move are considered inactive and
   are pruned first.  The same pass records CUDA timing and memory so the
   per-round scoring cost can be reported alongside accuracy.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from algo.shapelet_knapsack import BRANCH_ORDER, extract_encoder_state, torch_load


_ROUND_RE = re.compile(r"_round(\d+)\.pt$")


def _zscore_rows(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (arr - mean) / std


def _unit_rows(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.where(norm < eps, 1.0, norm)


def _rank01(values: np.ndarray) -> np.ndarray:
    """Rank-normalize a 1-D vector into [0, 1] with average ties."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks / float(n - 1)


def _rerank_diversity(
    values: np.ndarray,
    patterns: np.ndarray,
    penalty: float,
) -> np.ndarray:
    base = _rank01(values)
    arr = np.asarray(patterns, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    elif arr.ndim != 2:
        raise ValueError(f"expected 2-D or 3-D shapelet patterns, got {arr.shape}")
    desc = _unit_rows(_zscore_rows(arr))
    n_slots = int(desc.shape[0])
    if n_slots <= 1 or float(penalty) <= 0.0:
        return base
    sim = np.clip(desc @ desc.T, -1.0, 1.0)
    order = np.argsort(-base, kind="mergesort")
    adjusted = np.empty(n_slots, dtype=np.float64)
    selected: List[int] = []
    for idx in order:
        idx_int = int(idx)
        if selected:
            redundancy = float(np.max(np.maximum(0.0, sim[idx_int, selected])))
        else:
            redundancy = 0.0
        adjusted[idx_int] = base[idx_int] * (1.0 - float(penalty) * redundancy)
        selected.append(idx_int)
    return _rank01(adjusted)


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-(probs * np.log2(probs)).sum())


def _integer_labels(labels: Any) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    try:
        return arr.astype(np.int64)
    except (TypeError, ValueError):
        uniq, inv = np.unique(arr.astype(str), return_inverse=True)
        return inv.astype(np.int64)


def extract_sax_windows(
    X: np.ndarray,
    y: Any,
    length: int,
    *,
    max_windows: int = 4096,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Sample z-normalized univariate windows from [N, C, T] training data."""
    X_arr = np.asarray(X)
    if X_arr.ndim != 3:
        raise ValueError(f"expected X shape [N, C, T], got {X_arr.shape}")
    n_samples, n_channels, total_length = (int(v) for v in X_arr.shape)
    length = int(length)
    if length <= 0 or length > total_length:
        raise ValueError(f"invalid window length {length} for series length {total_length}")
    y_int = _integer_labels(y)
    if y_int.shape[0] != n_samples:
        raise ValueError(f"label count {y_int.shape[0]} != sample count {n_samples}")

    n_starts = total_length - length + 1
    budget = max(1, min(int(max_windows), n_samples * n_channels * n_starts))
    rng = np.random.default_rng(int(seed) + length)
    sample_idx = rng.integers(0, n_samples, size=budget)
    channel_idx = rng.integers(0, n_channels, size=budget)
    start_idx = rng.integers(0, n_starts, size=budget)
    offsets = np.arange(length, dtype=np.int64)[None, :]
    windows = X_arr[
        sample_idx[:, None],
        channel_idx[:, None],
        start_idx[:, None] + offsets,
    ].astype(np.float32, copy=False)
    windows = _zscore_rows(windows).astype(np.float32)
    labels = y_int[sample_idx]
    stats = {
        "length": length,
        "n_windows": int(windows.shape[0]),
        "n_samples": n_samples,
        "n_channels": n_channels,
        "series_length": total_length,
        "n_starts": int(n_starts),
        "seed": int(seed) + length,
        "label_coverage": int(np.unique(labels).size),
    }
    return windows, labels, stats


def _sax_word_groups(
    windows: np.ndarray,
    *,
    alphabet: int = 4,
    n_seg: int | None = None,
) -> Tuple[List[bytes], Dict[bytes, List[int]], int, float]:
    from tslearn.piecewise import SymbolicAggregateApproximation

    t0 = time.perf_counter()
    if n_seg is None:
        n_seg = min(16, max(1, windows.shape[1] // 2))
    n_seg = max(1, min(int(windows.shape[1]), int(n_seg)))
    sax = SymbolicAggregateApproximation(
        n_segments=int(n_seg), alphabet_size_avg=int(alphabet)
    )
    words = np.asarray(sax.fit_transform(windows), dtype=np.uint8).reshape(
        windows.shape[0], n_seg
    )
    keys = [bytes(row) for row in words]
    groups: Dict[bytes, List[int]] = {}
    for idx, key in enumerate(keys):
        groups.setdefault(key, []).append(idx)
    return keys, groups, int(n_seg), float(time.perf_counter() - t0)


def _motif_bank_from_groups(
    windows: np.ndarray,
    labels: np.ndarray,
    groups: Mapping[bytes, Sequence[int]],
    *,
    method: str,
    n_seg: int,
    max_motifs: int,
    min_word_count: int,
    alphabet: int,
) -> Dict[str, Any]:
    method = str(method).lower()
    if method not in {"sax_ig", "sax_cig", "sax_mig", "sax_freq"}:
        raise ValueError(f"unsupported SAX method: {method}")
    n_windows = int(windows.shape[0])
    unique, class_counts = np.unique(labels, return_counts=True)
    n_classes = int(unique.size)
    overall = np.zeros(n_classes, dtype=np.float64)
    for idx, value in enumerate(unique):
        overall[idx] = class_counts[idx]
    base_entropy = _entropy(overall)
    remap = {int(value): idx for idx, value in enumerate(unique)}
    y_compact = np.array([remap[int(v)] for v in labels], dtype=np.int64)

    min_count = max(2, int(min_word_count))
    candidates: List[Dict[str, Any]] = []
    for key, indices in groups.items():
        count = len(indices)
        if count < min_count:
            continue
        idx_arr = np.asarray(indices, dtype=np.int64)
        members = windows[idx_arr]
        proto = _zscore_rows(members.mean(axis=0, keepdims=True)).reshape(-1)
        member_labels = y_compact[idx_arr]
        cls_counts = np.bincount(member_labels, minlength=n_classes).astype(np.float64)
        complement = overall - cls_counts
        ig = float(
            base_entropy
            - (count / float(n_windows)) * _entropy(cls_counts)
            - ((n_windows - count) / float(n_windows)) * _entropy(complement)
        )
        cond_ig = float(base_entropy - _entropy(cls_counts))
        cond_ig_adj = cond_ig * (float(count) / float(count + min_count))
        candidates.append(
            {
                "key": key,
                "count": int(count),
                "proto": proto.astype(np.float32),
                "ig": float(ig),
                "cond_ig": float(cond_ig),
                "cond_ig_adj": float(cond_ig_adj),
            }
        )
    if not candidates:
        # Extremely small/degenerate data: fall back to singleton groups.
        for key, indices in groups.items():
            members = windows[np.asarray(indices, dtype=np.int64)]
            proto = _zscore_rows(members.mean(axis=0, keepdims=True)).reshape(-1)
            candidates.append(
                {
                    "key": key,
                    "count": int(len(indices)),
                    "proto": proto.astype(np.float32),
                    "ig": 0.0,
                    "cond_ig": 0.0,
                    "cond_ig_adj": 0.0,
                    "mixed": 0.0,
                }
            )
    if not candidates:
        raise ValueError("no SAX candidate motifs were produced")

    max_count = max(int(item["count"]) for item in candidates)
    if method in {"sax_ig", "sax_cig", "sax_mig"}:
        if method == "sax_mig":
            max_ig_all = max(max(float(item["ig"]), 0.0) for item in candidates)
            max_cig_all = max(max(float(item["cond_ig_adj"]), 0.0) for item in candidates)
            for item in candidates:
                ig_norm = max(float(item["ig"]), 0.0) / max_ig_all if max_ig_all > 0 else 0.0
                cig_norm = (
                    max(float(item["cond_ig_adj"]), 0.0) / max_cig_all
                    if max_cig_all > 0
                    else 0.0
                )
                item["mixed"] = float(math.sqrt(ig_norm * cig_norm))
        metric = {"sax_ig": "ig", "sax_cig": "cond_ig_adj", "sax_mig": "mixed"}[method]
        candidates.sort(key=lambda item: (item[metric], item["count"]), reverse=True)
        positive = [item for item in candidates if item[metric] > 0.0]
        selected = positive[: int(max_motifs)]
        if not selected:
            selected = sorted(
                candidates, key=lambda item: (item["count"], item[metric]), reverse=True
            )[: int(max_motifs)]
        max_metric = max(float(item[metric]) for item in selected)
        weights = [
            (1.0 + max(float(item[metric]), 0.0) / max_metric) if max_metric > 0.0 else 1.0
            for item in selected
        ]
    else:
        candidates.sort(key=lambda item: (item["count"], item["ig"]), reverse=True)
        selected = candidates[: int(max_motifs)]
        denom = math.log1p(float(max_count)) if max_count > 0 else 1.0
        weights = [1.0 + math.log1p(float(item["count"])) / denom for item in selected]

    protos = np.stack([item["proto"] for item in selected], axis=0).astype(np.float32)
    weights_arr = np.asarray(weights, dtype=np.float32)
    selected_coverage = float(sum(int(item["count"]) for item in selected)) / float(n_windows)
    stats = {
        "method": method,
        "branch_aware": False,
        "n_seg": int(n_seg),
        "alphabet": int(alphabet),
        "n_windows": n_windows,
        "n_classes": n_classes,
        "n_unique_words": int(len(groups)),
        "n_candidate_words": int(len(candidates)),
        "n_motifs": int(len(selected)),
        "min_word_count": int(min_count),
        "max_word_count": int(max_count),
        "selected_coverage": float(selected_coverage),
        "base_label_entropy": float(base_entropy),
        "max_ig": float(max(float(item["ig"]) for item in selected)),
        "mean_ig": float(np.mean([float(item["ig"]) for item in selected])),
        "max_cond_ig": float(max(float(item["cond_ig"]) for item in selected)),
        "mean_cond_ig": float(np.mean([float(item["cond_ig"]) for item in selected])),
        "weight_min": float(weights_arr.min()) if weights_arr.size else None,
        "weight_max": float(weights_arr.max()) if weights_arr.size else None,
        "top_motif_counts": [int(item["count"]) for item in selected[:8]],
        "top_motif_igs": [round(float(item["ig"]), 6) for item in selected[:8]],
        "top_motif_cond_igs": [
            round(float(item["cond_ig"]), 6) for item in selected[:8]
        ],
    }
    return {
        "length": int(windows.shape[1]),
        "prototypes": protos,
        "weights": weights_arr,
        "stats": stats,
    }


def build_sax_motif_banks(
    X: np.ndarray,
    y: Any,
    scale_lengths: Sequence[int],
    *,
    methods: Sequence[str] = ("sax_ig", "sax_freq"),
    max_windows: int = 4096,
    alphabet: int = 4,
    max_motifs: int = 64,
    min_word_count: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build one or more SAX motif banks, sharing window extraction across methods."""
    scale_lengths = [int(v) for v in scale_lengths]
    methods = [str(v).lower() for v in methods]
    t_start = time.perf_counter()
    windows_by_scale: Dict[int, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    groups_by_scale: Dict[int, Tuple[Any, Any, int, float]] = {}
    for length in scale_lengths:
        windows, labels, wstats = extract_sax_windows(
            X, y, length, max_windows=max_windows, seed=seed
        )
        keys, groups, n_seg, sax_sec = _sax_word_groups(windows, alphabet=alphabet)
        wstats = dict(wstats)
        wstats["sax_transform_sec"] = round(float(sax_sec), 4)
        windows_by_scale[length] = (windows, labels, wstats)
        groups_by_scale[length] = (keys, groups, n_seg, sax_sec)
    extraction_sec = float(time.perf_counter() - t_start)

    banks: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        scale_banks: Dict[str, Any] = {}
        for length in scale_lengths:
            windows, labels, wstats = windows_by_scale[length]
            _keys, groups, n_seg, _sax_sec = groups_by_scale[length]
            bank = _motif_bank_from_groups(
                windows,
                labels,
                groups,
                method=method,
                n_seg=n_seg,
                max_motifs=max_motifs,
                min_word_count=min_word_count,
                alphabet=alphabet,
            )
            bank["stats"].update(
                {
                    "n_windows_sampled": int(wstats["n_windows"]),
                    "label_coverage": int(wstats["label_coverage"]),
                    "sax_transform_sec": float(wstats["sax_transform_sec"]),
                }
            )
            scale_banks[str(length)] = bank
        banks[method] = {
            "schema_version": 1,
            "method": method,
            "branch_aware": False,
            "description": (
                "Univariate SAX word-motif bank on z-normalized training windows; "
                "used as a shared pattern prior for all EU/CO/CC Shapelet slots."
            ),
            "window_extraction_and_sax_sec": round(extraction_sec, 4),
            "max_windows": int(max_windows),
            "alphabet": int(alphabet),
            "max_motifs": int(max_motifs),
            "seed": int(seed),
            "scales": scale_banks,
        }
    return {
        "banks": banks,
        "meta": {
            "methods": methods,
            "scale_lengths": scale_lengths,
            "max_windows": int(max_windows),
            "alphabet": int(alphabet),
            "max_motifs": int(max_motifs),
            "min_word_count": int(min_word_count),
            "seed": int(seed),
            "window_extraction_and_sax_sec": round(extraction_sec, 4),
            "build_sec": round(float(time.perf_counter() - t_start), 4),
            "n_train_samples": int(np.asarray(X).shape[0]),
            "n_channels": int(np.asarray(X).shape[1]),
            "series_length": int(np.asarray(X).shape[2]),
        },
    }


def save_sax_motif_bank(bank: Mapping[str, Any], path: str) -> None:
    payload = dict(bank)
    scales_out: Dict[str, Any] = {}
    for scale, entry in bank.get("scales", {}).items():
        scales_out[str(scale)] = {
            "length": int(entry["length"]),
            "prototypes": np.asarray(entry["prototypes"], dtype=np.float32).tolist(),
            "weights": np.asarray(entry["weights"], dtype=np.float32).tolist(),
            "stats": dict(entry.get("stats", {})),
        }
    payload["scales"] = scales_out
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    os.replace(tmp, path)


def load_sax_motif_bank(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    scales_out: Dict[int, Any] = {}
    for scale, entry in obj.get("scales", {}).items():
        scales_out[int(scale)] = {
            "length": int(entry["length"]),
            "prototypes": np.asarray(entry["prototypes"], dtype=np.float32),
            "weights": np.asarray(entry["weights"], dtype=np.float32),
            "stats": dict(entry.get("stats", {})),
        }
    obj["scales"] = scales_out
    return obj


def pool_shapelet_patterns(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    max_channels: int | None = None,
    include_channels: bool = False,
) -> Dict[str, Any]:
    """Build a branch-agnostic temporal descriptor for every Shapelet slot."""
    scale_lengths = [int(v) for v in layout["scale_lengths"]]
    out: Dict[int, Dict[str, np.ndarray]] = {}
    channel_out: Dict[int, Dict[str, np.ndarray]] = {}
    channel_weight_out: Dict[int, Dict[str, np.ndarray]] = {}
    stats: Dict[int, Dict[str, Any]] = {}
    for index, length in enumerate(scale_lengths):
        out[length] = {}
        channel_out[length] = {}
        channel_weight_out[length] = {}
        stats[length] = {}
        for branch in BRANCH_ORDER:
            if branch == "eu":
                key = f"shapelets_euclidean.blocks.{index}.shapelets"
            elif branch == "co":
                key = f"shapelets_cosine.blocks.{index}.shapelets"
            else:
                key = f"shapelets_cross_correlation.blocks.{index}.shapelets.weight"
            if key not in encoder_state:
                raise ValueError(f"missing shapelet parameter tensor: {key}")
            tensor = encoder_state[key]
            if hasattr(tensor, "detach"):
                tensor = tensor.detach().float().cpu().numpy()
            else:
                tensor = np.asarray(tensor, dtype=np.float32)
            if branch == "cc":
                # Conv1d weight: [N, C, L] -> [C, N, L]
                if tensor.ndim != 3:
                    raise ValueError(f"unexpected CC shapelet shape: {tensor.shape}")
                weights = tensor.transpose(1, 0, 2)
            else:
                if tensor.ndim != 3:
                    raise ValueError(f"unexpected {branch} shapelet shape: {tensor.shape}")
                weights = tensor
            n_channels, n_slots, win_len = (int(v) for v in weights.shape)
            if win_len != length:
                raise ValueError(
                    f"scale {length} branch {branch}: template length {win_len} != {length}"
                )
            weights64 = weights.astype(np.float64, copy=False)
            channel_indices = np.arange(n_channels, dtype=np.int64)
            if max_channels is not None and int(max_channels) > 0 and n_channels > int(max_channels):
                channel_rms = np.sqrt(np.mean(np.square(weights64), axis=(1, 2)))
                channel_indices = np.argsort(channel_rms)[::-1][: int(max_channels)]
                channel_indices.sort()
            selected = weights[channel_indices]  # [C_sel, N, L]
            channel_norm = np.sqrt(
                np.mean(np.square(selected.astype(np.float64, copy=False)), axis=2)
            )  # [C_sel, N]
            norm_sum = channel_norm.sum(axis=0, keepdims=True)
            channel_weights = np.divide(
                channel_norm,
                norm_sum,
                out=np.full_like(channel_norm, 1.0 / max(1, selected.shape[0])),
                where=norm_sum > 1e-12,
            )
            centered = selected - selected.mean(axis=2, keepdims=True)
            std = selected.std(axis=2, keepdims=True)
            normalized = centered / np.where(std < 1e-8, 1.0, std)
            consensus = np.einsum("cn,cnl->nl", channel_weights, normalized)
            descriptors = _zscore_rows(consensus).astype(np.float32)
            out[length][branch] = descriptors
            if include_channels:
                channel_out[length][branch] = np.transpose(normalized, (1, 0, 2)).astype(
                    np.float32
                )
                channel_weight_out[length][branch] = channel_weights.T.astype(np.float32)
            stats[length][branch] = {
                "n_channels_total": n_channels,
                "n_channels_used": int(selected.shape[0]),
                "channel_norm_mean": float(channel_norm.mean()),
                "channel_norm_max": float(channel_norm.max()),
                "descriptor_shape": [int(descriptors.shape[0]), int(descriptors.shape[1])],
            }
    result = {"patterns": out, "stats": stats}
    if include_channels:
        result["channel_patterns"] = channel_out
        result["channel_weights"] = channel_weight_out
    return result


def _motif_match_summary(
    descriptors: np.ndarray,
    protos: np.ndarray,
    weights: np.ndarray,
    *,
    aggregation: str = "mixed",
    similarity_mode: str = "shifted",
) -> Dict[str, np.ndarray]:
    aggregation = str(aggregation).lower()
    similarity_mode = str(similarity_mode).lower()
    top_match = re.fullmatch(r"top([0-9]+)", aggregation)
    if aggregation not in {"mixed", "peak", "mean"} and top_match is None:
        raise ValueError(f"unsupported SAX motif aggregation: {aggregation}")
    if similarity_mode not in {"shifted", "cos", "positive", "abs"}:
        raise ValueError(f"unsupported SAX similarity mode: {similarity_mode}")
    descriptors = _unit_rows(_zscore_rows(descriptors))
    protos = _unit_rows(_zscore_rows(protos))
    cos = np.clip(descriptors @ protos.T, -1.0, 1.0)
    if similarity_mode == "cos":
        sim01 = cos
    elif similarity_mode == "positive":
        sim01 = np.maximum(cos, 0.0)
    elif similarity_mode == "abs":
        sim01 = np.abs(cos)
    else:
        sim01 = 0.5 * (1.0 + cos)
    weighted_sim = sim01 * weights[None, :]
    peak = weighted_sim.max(axis=1)
    mean_sim = weighted_sim.mean(axis=1)
    if aggregation == "peak":
        score = peak
    elif aggregation == "mean":
        score = mean_sim
    elif top_match is not None:
        top_k = max(1, int(top_match.group(1)))
        if top_k >= weighted_sim.shape[1]:
            score = mean_sim
        else:
            top_values = np.sort(weighted_sim, axis=1)[:, -top_k:]
            score = top_values.mean(axis=1)
    else:
        score = 0.5 * peak + 0.5 * mean_sim
    best_idx = weighted_sim.argmax(axis=1)
    best_cos = cos[np.arange(cos.shape[0]), best_idx]
    return {
        "score": score.astype(np.float64),
        "peak": peak.astype(np.float64),
        "mean": mean_sim.astype(np.float64),
        "std": weighted_sim.std(axis=1).astype(np.float64),
        "best_idx": best_idx.astype(np.int64),
        "best_cos": best_cos.astype(np.float64),
    }


def score_shapelets_with_sax(
    encoder_state: Mapping[str, Any],
    motif_bank: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    method: str,
    max_channels: int | None = None,
    descriptor_mode: str = "consensus",
    channel_agg: str = "mixed",
    motif_agg: str = "mixed",
    channel_weight_mode: str = "norm",
    channel_policy: str | None = None,
    similarity_mode: str = "shifted",
    similarity_policy: str | None = None,
    diversity_penalty: float = 0.0,
    standardize: bool = False,
) -> Dict[str, Any]:
    """Score every Shapelet slot against a single branch-agnostic SAX bank."""
    t0 = time.perf_counter()
    descriptor_mode = str(descriptor_mode).lower()
    channel_agg = str(channel_agg).lower()
    motif_agg = str(motif_agg).lower()
    channel_weight_mode = str(channel_weight_mode).lower()
    similarity_mode = str(similarity_mode).lower()
    channel_policy = None if channel_policy is None else str(channel_policy).lower()
    similarity_policy = None if similarity_policy is None else str(similarity_policy).lower()
    diversity_penalty = float(diversity_penalty)
    if diversity_penalty < 0.0 or diversity_penalty > 1.0:
        raise ValueError(f"diversity_penalty must be in [0, 1], got {diversity_penalty}")
    if descriptor_mode not in {"consensus", "channelwise"}:
        raise ValueError(f"unsupported SAX descriptor mode: {descriptor_mode}")
    if channel_agg not in {"mixed", "max", "mean"}:
        raise ValueError(f"unsupported SAX channel aggregation: {channel_agg}")
    if motif_agg not in {"mixed", "peak", "mean"} and re.fullmatch(r"top[0-9]+", motif_agg) is None:
        raise ValueError(f"unsupported SAX motif aggregation: {motif_agg}")
    if channel_weight_mode not in {"norm", "norm2", "equal"}:
        raise ValueError(f"unsupported SAX channel weight mode: {channel_weight_mode}")
    if similarity_mode not in {"shifted", "cos", "positive", "abs"}:
        raise ValueError(f"unsupported SAX similarity mode: {similarity_mode}")
    if channel_policy not in {
        None,
        "branch_aligned",
        "co_equal",
        "all_equal",
        "branch_norm2",
    }:
        raise ValueError(f"unsupported SAX channel policy: {channel_policy}")
    if similarity_policy not in {None, "cos_co", "positive_co", "cos_eu_co"}:
        raise ValueError(f"unsupported SAX similarity policy: {similarity_policy}")
    if channel_policy in {"branch_aligned", "all_equal", "branch_norm2"}:
        descriptor_mode = "channelwise"
        channel_agg = "mean"
    pooled = pool_shapelet_patterns(
        encoder_state,
        layout,
        max_channels=max_channels,
        include_channels=True,
    )
    banks = motif_bank.get("scales", motif_bank)
    if not isinstance(banks, Mapping) or not banks:
        raise ValueError("motif bank has no per-scale entries")
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_stats: Dict[str, Dict[str, Any]] = {}
    for index, length in enumerate(layout["scale_lengths"]):
        length = int(length)
        bank_entry = banks.get(length, banks.get(str(length)))
        if bank_entry is None:
            raise ValueError(f"motif bank missing scale {length}")
        protos = np.asarray(bank_entry["prototypes"], dtype=np.float64)
        weights = np.asarray(bank_entry["weights"], dtype=np.float64).reshape(-1)
        if protos.shape[0] == 0:
            raise ValueError(f"motif bank scale {length} has zero motifs")
        if protos.shape[1] != length:
            raise ValueError(
                f"motif bank scale {length} prototype length {protos.shape[1]} != {length}"
            )
        protos = _zscore_rows(protos)
        weights = weights / max(float(weights.sum()), 1e-12)
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            branch_weight_mode = channel_weight_mode
            if channel_policy == "branch_aligned":
                branch_weight_mode = "equal" if branch == "co" else "norm"
            elif channel_policy == "co_equal" and branch == "co":
                branch_weight_mode = "equal"
            elif channel_policy == "all_equal":
                branch_weight_mode = "equal"
            elif channel_policy == "branch_norm2":
                branch_weight_mode = "equal" if branch == "co" else "norm2"
            branch_similarity_mode = similarity_mode
            if similarity_policy == "cos_co" and branch == "co":
                branch_similarity_mode = "cos"
            elif similarity_policy == "positive_co" and branch == "co":
                branch_similarity_mode = "positive"
            elif similarity_policy == "cos_eu_co" and branch in {"eu", "co"}:
                branch_similarity_mode = "cos"
            channel_patterns = np.asarray(
                pooled["channel_patterns"][length][branch], dtype=np.float64
            )
            base_channel_weights = np.asarray(
                pooled["channel_weights"][length][branch], dtype=np.float64
            )
            n_channels = int(channel_patterns.shape[1])
            if branch_weight_mode == "equal":
                channel_weights = np.full(
                    base_channel_weights.shape, 1.0 / max(1, n_channels), dtype=np.float64
                )
            elif branch_weight_mode == "norm2":
                squared = np.square(base_channel_weights)
                denom = squared.sum(axis=1, keepdims=True)
                channel_weights = np.divide(
                    squared,
                    denom,
                    out=np.full_like(squared, 1.0 / max(1, n_channels)),
                    where=denom > 1e-12,
                )
            else:
                channel_weights = base_channel_weights
            if descriptor_mode == "consensus":
                if branch_weight_mode == "norm":
                    patterns = np.asarray(
                        pooled["patterns"][length][branch], dtype=np.float64
                    )
                else:
                    patterns = np.einsum("nc,ncl->nl", channel_weights, channel_patterns)
                    patterns = _zscore_rows(patterns)
                match = _motif_match_summary(
                    patterns,
                    protos,
                    weights,
                    aggregation=motif_agg,
                    similarity_mode=branch_similarity_mode,
                )
                score = match["score"]
                best_cos = match["best_cos"]
                diversity_patterns = patterns
                aux[length][branch] = {
                    "peak_weighted_similarity": match["peak"].tolist(),
                    "mean_weighted_similarity": match["mean"].tolist(),
                    "best_motif_index": match["best_idx"].tolist(),
                    "best_motif_cosine": best_cos.tolist(),
                    "channel_weight_mode": branch_weight_mode,
                    "channel_norm_mean": float(
                        pooled["stats"][length][branch]["channel_norm_mean"]
                    ),
                    "channel_norm_max": float(
                        pooled["stats"][length][branch]["channel_norm_max"]
                    ),
                }
            else:
                n_slots = int(channel_patterns.shape[0])
                flat_match = _motif_match_summary(
                    channel_patterns.reshape(n_slots * n_channels, length),
                    protos,
                    weights,
                    aggregation=motif_agg,
                    similarity_mode=branch_similarity_mode,
                )
                channel_scores = flat_match["score"].reshape(n_slots, n_channels)
                channel_best_cos = flat_match["best_cos"].reshape(n_slots, n_channels)
                ch_max = channel_scores.max(axis=1)
                ch_mean = np.sum(channel_scores * channel_weights, axis=1)
                if channel_agg == "max":
                    score = ch_max
                elif channel_agg == "mean":
                    score = ch_mean
                else:
                    score = 0.5 * ch_max + 0.5 * ch_mean
                best_channel = channel_scores.argmax(axis=1)
                best_cos = channel_best_cos[np.arange(n_slots), best_channel]
                diversity_patterns = channel_patterns
                aux[length][branch] = {
                    "per_channel_peak_similarity": channel_scores.tolist(),
                    "best_channel": best_channel.tolist(),
                    "best_channel_motif_cosine": best_cos.tolist(),
                    "channel_score_max": ch_max.tolist(),
                    "channel_score_weighted_mean": ch_mean.tolist(),
                    "channel_weight_mode": branch_weight_mode,
                    "channel_norm_mean": float(
                        pooled["stats"][length][branch]["channel_norm_mean"]
                    ),
                    "channel_norm_max": float(
                        pooled["stats"][length][branch]["channel_norm_max"]
                    ),
                }
            if diversity_penalty > 0.0:
                score = _rerank_diversity(score, diversity_patterns, diversity_penalty)
            elif standardize:
                score = _rank01(score)
            scores[length][branch] = score.astype(np.float64)
            branch_stats.setdefault(branch, []).extend(score.tolist())
    elapsed = float(time.perf_counter() - t0)
    summary = {}
    for branch, values in branch_stats.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    meta = {
        "method": method,
        "score_source": "sax_pattern_prior",
        "branch_aware": False,
        "formula": "0.5*max_m(sim01*normalized_weight_m)+0.5*mean_m(sim01*normalized_weight_m)",
        "shapelet_descriptor": (
            "per_channel_zscore_templates_scored_against_bank_and_aggregated_across_channels"
            if descriptor_mode == "channelwise"
            else "channel_norm_weighted_mean_of_per_channel_zscore_templates"
        ),
        "descriptor_mode": descriptor_mode,
        "channel_aggregation": channel_agg if descriptor_mode == "channelwise" else None,
        "motif_aggregation": motif_agg,
        "channel_weight_mode": channel_weight_mode,
        "channel_policy": channel_policy,
        "similarity_mode": similarity_mode,
        "similarity_policy": similarity_policy,
        "diversity_penalty": diversity_penalty,
        "standardization": "rank_within_scale_branch" if standardize else "none",
        "motif_matching": "cosine_similarity_between_zscore_descriptors_and_sax_prototypes",
        "max_channels": None if max_channels is None else int(max_channels),
        "scoring_sec": round(elapsed, 4),
        "motif_bank_method": motif_bank.get("method"),
        "scale_motif_stats": {
            str(length): dict(banks[length]["stats"])
            if length in banks
            else dict(banks[str(length)]["stats"])
            for length in layout["scale_lengths"]
        },
        "score_summary_by_branch": summary,
    }
    return {
        "scores": scores,
        "aux": aux,
        "meta": meta,
        "pooled_channel_stats": pooled["stats"],
    }


def _extract_slot_tensors(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    device: torch.device,
    include_cc_bias: bool = True,
) -> Dict[int, Dict[str, torch.Tensor]]:
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for index, length in enumerate(layout["scale_lengths"]):
        length = int(length)
        out[length] = {}
        eu = encoder_state.get(f"shapelets_euclidean.blocks.{index}.shapelets")
        co = encoder_state.get(f"shapelets_cosine.blocks.{index}.shapelets")
        cc_w = encoder_state.get(
            f"shapelets_cross_correlation.blocks.{index}.shapelets.weight"
        )
        if eu is None or co is None or cc_w is None:
            raise ValueError(f"missing shapelet tensors at scale index {index} (L={length})")
        eu_t = eu.detach().float().to(device).permute(1, 0, 2).reshape(eu.shape[1], -1)
        co_t = co.detach().float().to(device).permute(1, 0, 2).reshape(co.shape[1], -1)
        cc_t = cc_w.detach().float().to(device).reshape(cc_w.shape[0], -1)
        if include_cc_bias:
            bias = encoder_state.get(
                f"shapelets_cross_correlation.blocks.{index}.shapelets.bias"
            )
            if bias is not None:
                cc_t = torch.cat([cc_t, bias.detach().float().to(device).reshape(-1, 1)], dim=1)
        out[length]["eu"] = eu_t.contiguous()
        out[length]["co"] = co_t.contiguous()
        out[length]["cc"] = cc_t.contiguous()
    return out


def find_round_checkpoints(round_dir: str, pattern: str = "*_round*.pt") -> List[Tuple[int, str]]:
    import glob

    matches: List[Tuple[int, str]] = []
    for path in glob.glob(os.path.join(round_dir, pattern)):
        match = _ROUND_RE.search(os.path.basename(path))
        if not match:
            continue
        matches.append((int(match.group(1)), path))
    matches.sort(key=lambda item: item[0])
    return matches


def compute_dynamic_activity_scores(
    round_checkpoints: Sequence[Tuple[int, str]],
    layout: Mapping[str, Any],
    *,
    device: str = "cuda:0",
    include_cc_bias: bool = True,
) -> Dict[str, Any]:
    """Accumulate per-Shapelet update activity across consecutive round checkpoints."""
    if len(round_checkpoints) < 2:
        raise ValueError("dynamic activity scoring needs at least two round checkpoints")
    resolved_device = torch.device(device)
    use_cuda = resolved_device.type == "cuda" and torch.cuda.is_available()
    if resolved_device.type == "cuda" and not use_cuda:
        raise RuntimeError(f"CUDA device requested but not available: {device}")
    if use_cuda:
        torch.cuda.synchronize(resolved_device)

    scale_lengths = [int(v) for v in layout["scale_lengths"]]
    rms_history: Dict[int, Dict[str, List[np.ndarray]]] = {
        length: {branch: [] for branch in BRANCH_ORDER} for length in scale_lengths
    }
    l2_sum: Dict[int, Dict[str, np.ndarray]] = {}
    prev_norm_sum: Dict[int, Dict[str, np.ndarray]] = {}
    active_count: Dict[int, Dict[str, np.ndarray]] = {}
    for length in scale_lengths:
        l2_sum[length] = {}
        prev_norm_sum[length] = {}
        active_count[length] = {}
        widths = layout["mix_branch_counts"][length]
        for rank, branch in enumerate(BRANCH_ORDER):
            width = int(widths[rank])
            l2_sum[length][branch] = np.zeros(width, dtype=np.float64)
            prev_norm_sum[length][branch] = np.zeros(width, dtype=np.float64)
            active_count[length][branch] = np.zeros(width, dtype=np.float64)

    per_round_cost: List[Dict[str, Any]] = []
    manifest: List[Dict[str, Any]] = []
    t_overall = time.perf_counter()
    prev_round = None
    prev_tensors: Dict[int, Dict[str, torch.Tensor]] | None = None
    prev_label = None

    for round_number, path in round_checkpoints:
        t_load = time.perf_counter()
        raw = torch_load(path)
        encoder_state, is_wrapper = extract_encoder_state(raw)
        load_sec = float(time.perf_counter() - t_load)
        manifest.append(
            {
                "round": int(round_number),
                "path": os.path.abspath(path),
                "size_mb": round(os.path.getsize(path) / (1024.0 * 1024.0), 3),
                "is_ssl_wrapper": bool(is_wrapper),
            }
        )
        if prev_tensors is None:
            t_to_dev = time.perf_counter()
            prev_tensors = _extract_slot_tensors(
                encoder_state,
                layout,
                device=resolved_device,
                include_cc_bias=include_cc_bias,
            )
            to_device_sec = float(time.perf_counter() - t_to_dev)
            prev_label = (int(round_number), path)
            per_round_cost.append(
                {
                    "transition": None,
                    "round_from": None,
                    "round_to": int(round_number),
                    "load_sec": round(load_sec, 6),
                    "extract_to_device_sec": round(to_device_sec, 6),
                    "score_cuda_sec": 0.0,
                    "total_sec": round(load_sec + to_device_sec, 6),
                    "cuda_measured": bool(use_cuda),
                    "cuda_base_mb": None,
                    "cuda_peak_total_mb": None,
                    "cuda_peak_extra_mb": None,
                }
            )
            continue

        t_extract = time.perf_counter()
        cur_tensors = _extract_slot_tensors(
            encoder_state,
            layout,
            device=resolved_device,
            include_cc_bias=include_cc_bias,
        )
        extract_to_device_sec = float(time.perf_counter() - t_extract)

        if use_cuda:
            torch.cuda.synchronize(resolved_device)
            torch.cuda.reset_peak_memory_stats(resolved_device)
            base_alloc = int(torch.cuda.memory_allocated(resolved_device))
        else:
            base_alloc = 0
        t_score = time.perf_counter()
        transition_rms: Dict[int, Dict[str, np.ndarray]] = {}
        with torch.no_grad():
            for length in scale_lengths:
                transition_rms[length] = {}
                for branch in BRANCH_ORDER:
                    cur = cur_tensors[length][branch]
                    prev = prev_tensors[length][branch]
                    delta = cur - prev
                    l2 = torch.linalg.norm(delta, dim=1)
                    denom = math.sqrt(max(1, int(delta.shape[1])))
                    rms = l2 / denom
                    prev_norm = torch.linalg.norm(prev, dim=1)
                    rms_np = rms.detach().cpu().numpy().astype(np.float64)
                    l2_np = l2.detach().cpu().numpy().astype(np.float64)
                    prev_norm_np = prev_norm.detach().cpu().numpy().astype(np.float64)
                    rms_history[length][branch].append(rms_np)
                    l2_sum[length][branch] += l2_np
                    prev_norm_sum[length][branch] += prev_norm_np
                    active_count[length][branch] += (l2_np > 1e-12).astype(np.float64)
                    transition_rms[length][branch] = rms_np
        if use_cuda:
            torch.cuda.synchronize(resolved_device)
        score_cuda_sec = float(time.perf_counter() - t_score)
        if use_cuda:
            peak_total = int(torch.cuda.max_memory_allocated(resolved_device))
            peak_extra = max(0, peak_total - base_alloc)
            base_mb = round(base_alloc / (1024.0 * 1024.0), 3)
            peak_total_mb = round(peak_total / (1024.0 * 1024.0), 3)
            peak_extra_mb = round(peak_extra / (1024.0 * 1024.0), 3)
        else:
            base_mb = peak_total_mb = peak_extra_mb = None

        per_round_cost.append(
            {
                "transition": f"{prev_label[0]}->{int(round_number)}",
                "round_from": int(prev_label[0]),
                "round_to": int(round_number),
                "load_sec": round(load_sec, 6),
                "extract_to_device_sec": round(extract_to_device_sec, 6),
                "score_cuda_sec": round(score_cuda_sec, 6),
                "total_sec": round(load_sec + extract_to_device_sec + score_cuda_sec, 6),
                "cuda_measured": bool(use_cuda),
                "cuda_base_mb": base_mb,
                "cuda_peak_total_mb": peak_total_mb,
                "cuda_peak_extra_mb": peak_extra_mb,
            }
        )
        prev_tensors = cur_tensors
        prev_label = (int(round_number), path)

    n_trans = max(1, len(round_checkpoints) - 1)
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_summary: Dict[str, Any] = {}
    inactive_counts: Dict[str, int] = {branch: 0 for branch in BRANCH_ORDER}
    for length in scale_lengths:
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            history = rms_history[length][branch]
            rms_arr = np.stack(history, axis=0) if history else np.zeros((1, 0))
            mean_rms = rms_arr.mean(axis=0) if rms_arr.size else np.zeros(0)
            last_k = rms_arr[-min(5, rms_arr.shape[0]):].mean(axis=0) if rms_arr.size else np.zeros(0)
            max_rms = rms_arr.max(axis=0) if rms_arr.size else np.zeros(0)
            l2_mean = l2_sum[length][branch] / float(n_trans)
            rel_mean = l2_sum[length][branch] / (prev_norm_sum[length][branch] + 1e-12)
            active_frac = active_count[length][branch] / float(n_trans)
            scores[length][branch] = mean_rms.astype(np.float64)
            aux[length][branch] = {
                "rms_mean": mean_rms.tolist(),
                "l2_mean": l2_mean.tolist(),
                "relative_update_mean": rel_mean.tolist(),
                "last5_rms_mean": last_k.tolist(),
                "rms_max": max_rms.tolist(),
                "first_transition_rms": history[0].tolist() if history else [],
                "last_transition_rms": history[-1].tolist() if history else [],
                "active_fraction": active_frac.tolist(),
                "inactive_slots": int(np.sum(active_frac <= 0.0)),
            }
            inactive_counts[branch] += int(np.sum(active_frac <= 0.0))
            arr = mean_rms
            branch_summary.setdefault(branch, []).extend(arr.tolist())
    summary = {}
    for branch, values in branch_summary.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
            "zero_update_slots": int(inactive_counts[branch]),
        }
    score_costs = [row["score_cuda_sec"] for row in per_round_cost[1:]]
    total_costs = [row["total_sec"] for row in per_round_cost[1:]]
    load_costs = [row["load_sec"] for row in per_round_cost[1:]]
    extract_costs = [row["extract_to_device_sec"] for row in per_round_cost[1:]]
    peak_extras = [
        row["cuda_peak_extra_mb"]
        for row in per_round_cost[1:]
        if row.get("cuda_peak_extra_mb") is not None
    ]
    peak_totals = [
        row["cuda_peak_total_mb"]
        for row in per_round_cost[1:]
        if row.get("cuda_peak_total_mb") is not None
    ]

    def _stats(values: Sequence[float]) -> Dict[str, Any]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return {"mean": None, "median": None, "max": None, "min": None}
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "max": float(arr.max()),
            "min": float(arr.min()),
        }

    scoring_cost = {
        "device": str(resolved_device),
        "cuda_measured": bool(use_cuda),
        "n_round_checkpoints": int(len(round_checkpoints)),
        "n_transitions": int(len(round_checkpoints) - 1),
        "per_transition": per_round_cost,
        "score_cuda_sec": _stats(score_costs),
        "extract_to_device_sec": _stats(extract_costs),
        "checkpoint_load_sec": _stats(load_costs),
        "total_per_transition_sec": _stats(total_costs),
        "cuda_peak_total_mb": _stats(peak_totals),
        "cuda_peak_extra_mb": _stats(peak_extras),
        "total_wall_sec": round(float(time.perf_counter() - t_overall), 4),
    }
    meta = {
        "method": "dynamic_activity",
        "score_source": "per_round_parameter_update_activity",
        "branch_aware": False,
        "formula": "mean_t(||theta_t - theta_{t-1}||_2 / sqrt(numel(theta_slot)))",
        "aggregation": "rms_mean_over_transitions",
        "slot_parameter_scope": "shapelet_kernel_weights" + ("+cc_bias" if include_cc_bias else ""),
        "uses_encoder_only": True,
        "n_transitions": int(n_trans),
        "rounds": [int(round_number) for round_number, _ in round_checkpoints],
        "include_cc_bias": bool(include_cc_bias),
        "score_summary_by_branch": summary,
        "active_fraction_threshold": "l2 > 1e-12",
    }
    return {
        "scores": scores,
        "aux": aux,
        "meta": meta,
        "scoring_cost": scoring_cost,
        "round_manifest": manifest,
    }


def score_payload(scores: Mapping[Any, Mapping[str, Sequence[float]]]) -> Dict[str, Any]:
    return {
        str(int(length)): {
            str(branch): [float(v) for v in values]
            for branch, values in branch_map.items()
        }
        for length, branch_map in scores.items()
    }
