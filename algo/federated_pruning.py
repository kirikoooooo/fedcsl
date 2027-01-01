"""Federated, forward-free Shapelet scoring primitives.

Clients mine compact SAX word statistics from their local time series and,
optionally, score the global Shapelet templates against local SAX motif banks.
The server only receives word counts/sums or per-slot score summaries and makes
the global pruning decision.  No full encoder forward pass is required.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from algo.shapelet_knapsack import BRANCH_ORDER
from algo.shapelet_scoring import (
    _entropy,
    _sax_word_groups,
    _unit_rows,
    _zscore_rows,
    extract_sax_windows,
    pool_shapelet_patterns,
)


def _prepare_global_labels(client_ys: Sequence[Any]) -> Tuple[List[np.ndarray], int]:
    arrays = [np.asarray(y).reshape(-1) for y in client_ys]
    if not arrays:
        raise ValueError("at least one client is required")
    all_y = np.concatenate(arrays) if arrays else np.asarray([])
    if all_y.size == 0:
        return [np.zeros(0, dtype=np.int64) for _ in arrays], 1
    try:
        numeric = all_y.astype(np.int64)
        unique = np.unique(numeric)
        mapping = {int(v): idx for idx, v in enumerate(unique)}
        mapped = [
            np.asarray([mapping[int(v)] for v in arr], dtype=np.int64)
            for arr in arrays
        ]
    except (TypeError, ValueError):
        text = all_y.astype(str)
        unique = np.unique(text)
        mapping = {str(v): idx for idx, v in enumerate(unique)}
        mapped = [
            np.asarray([mapping[str(v)] for v in arr], dtype=np.int64)
            for arr in arrays
        ]
    return mapped, int(len(np.unique(all_y)) if all_y.size else 1)


def allocate_client_window_budgets(
    n_samples: Sequence[int],
    total_max_windows: int,
    *,
    min_per_client: int = 64,
) -> List[int]:
    counts = [max(0, int(v)) for v in n_samples]
    total = int(sum(counts))
    if total <= 0:
        return [0 for _ in counts]
    target_total = max(1, int(total_max_windows))
    budgets = [
        max(int(min_per_client), int(round(target_total * float(count) / float(total))))
        if count > 0
        else 0
        for count in counts
    ]
    return budgets


def mine_client_sax_stats(
    X: np.ndarray,
    y_mapped: np.ndarray,
    scale_lengths: Sequence[int],
    *,
    client_id: int,
    n_classes: int,
    max_windows: int,
    alphabet: int = 4,
    sax_segments: int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y_mapped, dtype=np.int64).reshape(-1)
    if X_arr.ndim == 2:
        X_arr = X_arr[:, None, :]
    if X_arr.ndim != 3:
        raise ValueError(f"client {client_id}: expected X shape [N, C, T], got {X_arr.shape}")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"client {client_id}: X sample count {X_arr.shape[0]} != label count {y_arr.shape[0]}"
        )
    n_samples = int(X_arr.shape[0])
    class_counts = np.bincount(y_arr, minlength=int(n_classes)).astype(np.int64)
    scales_out: Dict[str, Any] = {}
    payload_bytes = 0
    t0 = time.perf_counter()
    if n_samples == 0:
        return {
            "client_id": int(client_id),
            "n_samples": 0,
            "class_counts": class_counts.tolist(),
            "scales": scales_out,
            "payload_bytes": 0,
            "mine_sec": 0.0,
        }
    for length in [int(v) for v in scale_lengths]:
        budget = max(
            1,
            min(
                int(max_windows),
                n_samples * int(X_arr.shape[1]) * max(1, int(X_arr.shape[2]) - length + 1),
            ),
        )
        windows, labels, wstats = extract_sax_windows(
            X_arr,
            y_arr,
            length,
            max_windows=budget,
            seed=int(seed) + int(client_id) * 1009,
        )
        _keys, groups, n_seg, sax_sec = _sax_word_groups(
            windows,
            alphabet=int(alphabet),
            n_seg=sax_segments,
        )
        word_stats: Dict[bytes, Dict[str, Any]] = {}
        for key, indices in groups.items():
            idx = np.asarray(indices, dtype=np.int64)
            cls = np.bincount(labels[idx], minlength=int(n_classes)).astype(np.int64)
            window_sum = windows[idx].astype(np.float64, copy=False).sum(axis=0)
            word_stats[bytes(key)] = {
                "count": int(idx.size),
                "class_counts": cls,
                "window_sum": window_sum,
            }
            payload_bytes += int(8 + 8 * int(n_classes) + 8 * int(length) + 8)
        word_counts = np.asarray([len(v) for v in groups.values()], dtype=np.float64)
        word_entropy = _entropy(word_counts)
        norm_entropy = (
            float(word_entropy / math.log2(max(2, int(windows.shape[0]))))
            if windows.shape[0] > 1
            else 0.0
        )
        scales_out[str(length)] = {
            "length": int(length),
            "n_windows": int(windows.shape[0]),
            "n_unique_words": int(len(groups)),
            "n_seg": int(n_seg),
            "word_stats": word_stats,
            "word_entropy": float(word_entropy),
            "normalized_word_entropy": float(norm_entropy),
            "label_coverage": int(wstats.get("label_coverage", 0)),
            "sax_transform_sec": float(sax_sec),
        }
    return {
        "client_id": int(client_id),
        "n_samples": n_samples,
        "class_counts": class_counts.tolist(),
        "scales": scales_out,
        "payload_bytes": int(payload_bytes),
        "mine_sec": float(time.perf_counter() - t0),
    }


def _select_motif_bank_from_stats(
    word_stats: Mapping[bytes, Mapping[str, Any]],
    *,
    n_windows: int,
    overall_class_counts: np.ndarray,
    method: str,
    length: int,
    n_seg: int,
    max_motifs: int,
    min_word_count: int,
    alphabet: int,
    extra_stats: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    method = str(method).lower()
    if method not in {"sax_ig", "sax_cig", "sax_mig", "sax_freq"}:
        raise ValueError(f"unsupported SAX method: {method}")
    n_classes = int(np.asarray(overall_class_counts).size)
    base_entropy = _entropy(overall_class_counts)
    min_count = max(2, int(min_word_count))
    candidates: List[Dict[str, Any]] = []
    for key, stats in word_stats.items():
        count = int(stats.get("count", 0))
        if count < min_count:
            continue
        window_sum = np.asarray(stats["window_sum"], dtype=np.float64).reshape(-1)
        if window_sum.size != int(length):
            raise ValueError(
                f"word statistic length {window_sum.size} != scale length {length}"
            )
        proto = _zscore_rows((window_sum / float(count))[None, :]).reshape(-1)
        cls_counts = np.asarray(stats["class_counts"], dtype=np.float64).reshape(-1)
        complement = np.asarray(overall_class_counts, dtype=np.float64) - cls_counts
        ig = float(
            base_entropy
            - (count / float(max(1, n_windows))) * _entropy(cls_counts)
            - ((n_windows - count) / float(max(1, n_windows))) * _entropy(complement)
        )
        cond_ig = float(base_entropy - _entropy(cls_counts))
        cond_ig_adj = cond_ig * (float(count) / float(count + min_count))
        candidates.append(
            {
                "key": bytes(key),
                "count": int(count),
                "proto": proto.astype(np.float32),
                "ig": float(ig),
                "cond_ig": float(cond_ig),
                "cond_ig_adj": float(cond_ig_adj),
            }
        )
    if not candidates:
        for key, stats in word_stats.items():
            count = int(stats.get("count", 0))
            if count <= 0:
                continue
            window_sum = np.asarray(stats["window_sum"], dtype=np.float64).reshape(-1)
            proto = _zscore_rows((window_sum / float(count))[None, :]).reshape(-1)
            candidates.append(
                {
                    "key": bytes(key),
                    "count": int(count),
                    "proto": proto.astype(np.float32),
                    "ig": 0.0,
                    "cond_ig": 0.0,
                    "cond_ig_adj": 0.0,
                    "mixed": 0.0,
                }
            )
    if not candidates:
        raise ValueError(f"scale {length}: no SAX candidate motifs were produced")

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
    selected_coverage = (
        float(sum(int(item["count"]) for item in selected)) / float(max(1, n_windows))
    )
    stats = {
        "method": method,
        "branch_aware": False,
        "n_seg": int(n_seg),
        "alphabet": int(alphabet),
        "n_windows": int(n_windows),
        "n_classes": int(n_classes),
        "n_unique_words": int(len(word_stats)),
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
    if extra_stats:
        stats.update(dict(extra_stats))
    return {
        "length": int(length),
        "prototypes": protos,
        "weights": weights_arr,
        "stats": stats,
    }


def aggregate_federated_sax_banks(
    client_stats: Sequence[Mapping[str, Any]],
    scale_lengths: Sequence[int],
    *,
    methods: Sequence[str] = ("sax_ig", "sax_freq"),
    alphabet: int = 4,
    sax_segments: int | None = None,
    max_motifs: int = 64,
    min_word_count: int = 4,
    n_classes: int = 1,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    banks_by_method: Dict[str, Dict[str, Any]] = {}
    scale_profile: Dict[str, Any] = {}
    for method in [str(m).lower() for m in methods]:
        banks_by_method[method] = {
            "schema_version": 1,
            "method": method,
            "branch_aware": False,
            "description": "Federated SAX motif bank aggregated from client word sufficient statistics.",
            "alphabet": int(alphabet),
            "max_motifs": int(max_motifs),
            "scales": OrderedDict(),
        }
    for length in [int(v) for v in scale_lengths]:
        length = int(length)
        merged: Dict[bytes, Dict[str, Any]] = {}
        overall = np.zeros(int(n_classes), dtype=np.float64)
        n_windows_total = 0
        n_clients_with_windows = 0
        client_demands: List[Tuple[int, float]] = []
        for client in client_stats:
            scale = client.get("scales", {}).get(str(length))
            if not scale:
                continue
            n_windows = int(scale.get("n_windows", 0))
            if n_windows <= 0:
                continue
            n_clients_with_windows += 1
            n_windows_total += n_windows
            client_demands.append(
                (n_windows, float(scale.get("normalized_word_entropy", 0.0)))
            )
            for key, stats in scale.get("word_stats", {}).items():
                key_b = bytes(key)
                entry = merged.get(key_b)
                cls_counts = np.asarray(stats["class_counts"], dtype=np.float64).reshape(-1)
                window_sum = np.asarray(stats["window_sum"], dtype=np.float64).reshape(-1)
                overall += cls_counts
                if entry is None:
                    merged[key_b] = {
                        "count": int(stats["count"]),
                        "class_counts": cls_counts.copy(),
                        "window_sum": window_sum.copy(),
                    }
                else:
                    entry["count"] += int(stats["count"])
                    entry["class_counts"] += cls_counts
                    entry["window_sum"] += window_sum
        if n_windows_total <= 0:
            raise ValueError(f"scale {length}: no client produced SAX windows")
        n_seg_values = [
            int(client["scales"][str(length)].get("n_seg", 0))
            for client in client_stats
            if client.get("scales", {}).get(str(length), {}).get("n_seg")
        ]
        if sax_segments is not None:
            n_seg = max(1, min(int(length), int(sax_segments)))
        elif n_seg_values:
            n_seg = int(n_seg_values[0])
        else:
            n_seg = min(16, max(1, int(length) // 2))
        demand_weight = float(sum(n * d for n, d in client_demands))
        demand_den = float(sum(n for n, _ in client_demands))
        mean_demand = demand_weight / demand_den if demand_den > 0 else 0.0
        scale_profile[str(length)] = {
            "length": int(length),
            "n_windows": int(n_windows_total),
            "n_clients_with_windows": int(n_clients_with_windows),
            "n_unique_words": int(len(merged)),
            "mean_normalized_word_entropy": float(mean_demand),
            "demand": float(mean_demand),
        }
        for method in banks_by_method:
            bank = _select_motif_bank_from_stats(
                merged,
                n_windows=n_windows_total,
                overall_class_counts=overall,
                method=method,
                length=length,
                n_seg=n_seg,
                max_motifs=max_motifs,
                min_word_count=min_word_count,
                alphabet=alphabet,
                extra_stats={
                    "federated": True,
                    "n_clients": int(len(client_stats)),
                    "n_clients_with_windows": int(n_clients_with_windows),
                    "aggregated_from": "client_word_counts_class_counts_window_sums",
                },
            )
            banks_by_method[method]["scales"][str(length)] = bank
    for method, bank in banks_by_method.items():
        bank["total_windows"] = int(sum(v["stats"]["n_windows"] for v in bank["scales"].values()))
        bank["n_scales"] = int(len(bank["scales"]))
    return banks_by_method, scale_profile


def build_client_local_banks(
    client_stats: Sequence[Mapping[str, Any]],
    scale_lengths: Sequence[int],
    *,
    methods: Sequence[str] = ("sax_ig", "sax_freq"),
    alphabet: int = 4,
    max_motifs: int = 64,
    min_word_count: int = 4,
    n_classes: int = 1,
) -> Dict[str, List[Dict[str, Any]]]:
    methods_l = [str(m).lower() for m in methods]
    result: Dict[str, List[Dict[str, Any]]] = {method: [] for method in methods_l}
    for client in client_stats:
        per_method: Dict[str, Dict[str, Any]] = {
            method: {
                "schema_version": 1,
                "method": method,
                "branch_aware": False,
                "client_id": int(client.get("client_id", -1)),
                "scales": OrderedDict(),
            }
            for method in methods_l
        }
        for length in [int(v) for v in scale_lengths]:
            scale = client.get("scales", {}).get(str(length))
            if not scale or int(scale.get("n_windows", 0)) <= 0:
                continue
            overall = np.zeros(int(n_classes), dtype=np.float64)
            for stats in scale.get("word_stats", {}).values():
                overall += np.asarray(stats["class_counts"], dtype=np.float64).reshape(-1)
            for method in methods_l:
                per_method[method]["scales"][str(length)] = _select_motif_bank_from_stats(
                    scale["word_stats"],
                    n_windows=int(scale["n_windows"]),
                    overall_class_counts=overall,
                    method=method,
                    length=int(length),
                    n_seg=int(scale.get("n_seg", min(16, max(1, int(length) // 2)))),
                    max_motifs=max_motifs,
                    min_word_count=min_word_count,
                    alphabet=alphabet,
                    extra_stats={
                        "federated_local": True,
                        "client_id": int(client.get("client_id", -1)),
                    },
                )
        for method in methods_l:
            result[method].append(per_method[method])
    return result


def build_federated_sax_bundles(
    client_Xs: Sequence[Any],
    client_ys: Sequence[Any],
    scale_lengths: Sequence[int],
    *,
    methods: Sequence[str] = ("sax_ig", "sax_freq"),
    max_windows: int = 4096,
    alphabet: int = 4,
    sax_segments: int | None = None,
    max_motifs: int = 64,
    min_word_count: int = 4,
    seed: int = 42,
    min_per_client: int = 64,
) -> Dict[str, Any]:
    mapped_ys, n_classes = _prepare_global_labels(client_ys)
    if len(client_Xs) != len(mapped_ys):
        raise ValueError("client_Xs and client_ys must have the same length")
    n_samples = [int(np.asarray(X).shape[0]) for X in client_Xs]
    budgets = allocate_client_window_budgets(
        n_samples, max_windows, min_per_client=min_per_client
    )
    t0 = time.perf_counter()
    client_stats = []
    for cid, (X, y, budget) in enumerate(zip(client_Xs, mapped_ys, budgets)):
        client_stats.append(
            mine_client_sax_stats(
                np.asarray(X),
                y,
                scale_lengths,
                client_id=cid,
                n_classes=n_classes,
                max_windows=budget,
                alphabet=alphabet,
                sax_segments=sax_segments,
                seed=seed,
            )
        )
    mine_sec = float(time.perf_counter() - t0)
    t1 = time.perf_counter()
    global_banks, scale_profile = aggregate_federated_sax_banks(
        client_stats,
        scale_lengths,
        methods=methods,
        alphabet=alphabet,
        sax_segments=sax_segments,
        max_motifs=max_motifs,
        min_word_count=min_word_count,
        n_classes=n_classes,
    )
    aggregate_sec = float(time.perf_counter() - t1)
    t2 = time.perf_counter()
    client_banks = build_client_local_banks(
        client_stats,
        scale_lengths,
        methods=methods,
        alphabet=alphabet,
        max_motifs=max_motifs,
        min_word_count=min_word_count,
        n_classes=n_classes,
    )
    local_bank_sec = float(time.perf_counter() - t2)
    upload_word_bytes = int(sum(int(c.get("payload_bytes", 0)) for c in client_stats))
    return {
        "schema_version": 1,
        "methods": [str(m).lower() for m in methods],
        "scale_lengths": [int(v) for v in scale_lengths],
        "n_classes": int(n_classes),
        "n_clients": int(len(client_stats)),
        "client_window_budgets": [int(v) for v in budgets],
        "client_stats": client_stats,
        "global_banks": global_banks,
        "client_banks": client_banks,
        "scale_profile": scale_profile,
        "timing_sec": {
            "client_mine_sec": round(mine_sec, 4),
            "server_aggregate_sec": round(aggregate_sec, 4),
            "local_bank_build_sec": round(local_bank_sec, 4),
        },
        "communication": {
            "global_bank_word_stats_upload_bytes": upload_word_bytes,
            "global_bank_word_stats_upload_mb": round(upload_word_bytes / (1024.0 * 1024.0), 4),
        },
    }


def _score_pooled_against_bank(
    pooled: Mapping[str, Any],
    bank: Mapping[str, Any],
    layout: Mapping[str, Any],
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, Any]]]:
    scales = bank.get("scales", bank)
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    for length in [int(v) for v in layout["scale_lengths"]]:
        entry = scales.get(str(length), scales.get(length))
        if entry is None:
            continue
        protos = np.asarray(entry["prototypes"], dtype=np.float64)
        weights = np.asarray(entry["weights"], dtype=np.float64).reshape(-1)
        if protos.ndim != 2 or protos.shape[0] == 0 or protos.shape[1] != length:
            continue
        protos = _unit_rows(_zscore_rows(protos))
        weights = weights / max(float(weights.sum()), 1e-12)
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            patterns = np.asarray(pooled["patterns"][length][branch], dtype=np.float64)
            patterns = _unit_rows(_zscore_rows(patterns))
            cos = np.clip(patterns @ protos.T, -1.0, 1.0)
            sim01 = 0.5 * (1.0 + cos)
            weighted_sim = sim01 * weights[None, :]
            peak = weighted_sim.max(axis=1)
            mean_sim = weighted_sim.mean(axis=1)
            score = 0.5 * peak + 0.5 * mean_sim
            motif_std = weighted_sim.std(axis=1)
            best_idx = weighted_sim.argmax(axis=1)
            best_cos = cos[np.arange(cos.shape[0]), best_idx]
            scores[length][branch] = score.astype(np.float64)
            aux[length][branch] = {
                "peak_weighted_similarity": peak.tolist(),
                "mean_weighted_similarity": mean_sim.tolist(),
                "motif_weighted_similarity_std": motif_std.tolist(),
                "best_motif_index": best_idx.tolist(),
                "best_motif_cosine": best_cos.tolist(),
                "motif_count": int(protos.shape[0]),
                "motifs_available": True,
            }
    return scores, aux


def score_shapelets_with_local_sax_aggregation(
    encoder_state: Mapping[str, Any],
    client_bank_list: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any],
    *,
    method: str,
    max_channels: int | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pooled = pool_shapelet_patterns(encoder_state, layout, max_channels=max_channels)
    client_scores: List[Dict[int, Dict[str, np.ndarray]]] = []
    client_aux: List[Dict[int, Dict[str, Any]]] = []
    for bank in client_bank_list:
        score_map, aux_map = _score_pooled_against_bank(pooled, bank, layout)
        if score_map:
            client_scores.append(score_map)
            client_aux.append(aux_map)
    if not client_scores:
        raise ValueError(f"no client has a usable {method} SAX bank")
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_summary: Dict[str, List[float]] = {}
    client_counts: Dict[int, int] = {}
    for length in [int(v) for v in layout["scale_lengths"]]:
        present = [i for i, s in enumerate(client_scores) if length in s]
        if not present:
            raise ValueError(f"no client bank available for scale {length}")
        client_counts[length] = int(len(present))
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            means = []
            stds = []
            sample_ns = []
            for idx in present:
                means.append(client_scores[idx][length][branch])
                stds.append(np.asarray(client_aux[idx][length][branch]["motif_weighted_similarity_std"], dtype=np.float64))
                sample_ns.append(int(client_aux[idx][length][branch]["motif_count"]))
            means_arr = np.stack(means, axis=0)
            stds_arr = np.stack(stds, axis=0)
            ns_arr = np.asarray(sample_ns, dtype=np.float64)[:, None]
            total_n = float(ns_arr.sum())
            global_mean = np.sum(means_arr * ns_arr, axis=0) / max(total_n, 1e-12)
            global_var = np.sum(
                ns_arr * (np.square(stds_arr) + np.square(means_arr - global_mean[None, :])),
                axis=0,
            ) / max(total_n, 1e-12)
            scores[length][branch] = global_mean.astype(np.float64)
            aux[length][branch] = {
                "client_means": means_arr.tolist(),
                "client_motif_stds": stds_arr.tolist(),
                "client_motif_counts": [int(v) for v in sample_ns],
                "global_mean": global_mean.tolist(),
                "global_std": np.sqrt(np.maximum(global_var, 0.0)).tolist(),
                "n_clients": int(len(present)),
            }
            branch_summary.setdefault(branch, []).extend(global_mean.tolist())
    elapsed = float(time.perf_counter() - t0)
    summary = {}
    for branch, values in branch_summary.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    meta = {
        "method": f"{method}_federated_local_aggregation",
        "score_source": "federated_client_local_sax_score_summary",
        "branch_aware": False,
        "aggregation": "server_merges_client_motif_weighted_similarity_moments",
        "formula": "mean_global = sum_k(n_k*mean_k)/sum_k(n_k); var_global = sum_k(n_k*(var_k+(mean_k-mean_global)^2))/sum_k(n_k)",
        "max_channels": None if max_channels is None else int(max_channels),
        "scoring_sec": round(elapsed, 4),
        "n_clients": int(len(client_scores)),
        "clients_per_scale": {str(k): int(v) for k, v in client_counts.items()},
        "score_summary_by_branch": summary,
    }
    return {"scores": scores, "aux": aux, "meta": meta, "pooled_channel_stats": pooled["stats"]}


def rank_normalize_1d(values: Sequence[float]) -> np.ndarray:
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
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / float(n - 1)


def standardize_scores_by_scale_branch(
    scores: Mapping[Any, Mapping[str, Sequence[float]]],
    layout: Mapping[str, Any],
) -> Dict[int, Dict[str, np.ndarray]]:
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for length in [int(v) for v in layout["scale_lengths"]]:
        entry = scores.get(length, scores.get(str(length)))
        if entry is None:
            raise ValueError(f"missing scale {length}")
        out[length] = {}
        for branch in BRANCH_ORDER:
            out[length][branch] = rank_normalize_1d(entry[branch])
    return out


def score_shapelets_with_param_magnitude(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    include_cc_bias: bool = True,
    standardize: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_scores: Dict[int, Dict[str, np.ndarray]] = {}
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_values: Dict[str, List[float]] = {}
    for index, length in enumerate([int(v) for v in layout["scale_lengths"]]):
        length = int(length)
        eu = encoder_state.get(f"shapelets_euclidean.blocks.{index}.shapelets")
        co = encoder_state.get(f"shapelets_cosine.blocks.{index}.shapelets")
        cc_w = encoder_state.get(f"shapelets_cross_correlation.blocks.{index}.shapelets.weight")
        if eu is None or co is None or cc_w is None:
            raise ValueError(f"missing shapelet tensors at scale index {index} (L={length})")
        tensors = {
            "eu": np.asarray(eu.detach().float().cpu().numpy(), dtype=np.float64),
            "co": np.asarray(co.detach().float().cpu().numpy(), dtype=np.float64),
            "cc": np.asarray(cc_w.detach().float().cpu().numpy(), dtype=np.float64),
        }
        raw_scores[length] = {}
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            arr = tensors[branch]
            if branch == "cc":
                if arr.ndim != 3:
                    raise ValueError(f"unexpected CC shapelet shape: {arr.shape}")
                sq = np.square(arr)
                numel = arr.size
                if include_cc_bias:
                    bias = encoder_state.get(
                        f"shapelets_cross_correlation.blocks.{index}.shapelets.bias"
                    )
                    if bias is not None:
                        bias_np = np.asarray(bias.detach().float().cpu().numpy(), dtype=np.float64).reshape(-1)
                        if bias_np.size == arr.shape[0]:
                            sq_sum = sq.reshape(arr.shape[0], -1).sum(axis=1) + np.square(bias_np)
                            rms = np.sqrt(sq_sum / float(max(1, sq.shape[1] * sq.shape[2] + 1)))
                        else:
                            rms = np.sqrt(sq.reshape(arr.shape[0], -1).mean(axis=1))
                    else:
                        rms = np.sqrt(sq.reshape(arr.shape[0], -1).mean(axis=1))
                else:
                    rms = np.sqrt(sq.reshape(arr.shape[0], -1).mean(axis=1))
            else:
                if arr.ndim != 3:
                    raise ValueError(f"unexpected {branch} shapelet shape: {arr.shape}")
                rms = np.sqrt(np.mean(np.square(arr), axis=(0, 2)))
            raw_scores[length][branch] = rms.astype(np.float64)
            norm = rank_normalize_1d(rms) if standardize else rms.astype(np.float64)
            scores[length][branch] = norm
            aux[length][branch] = {
                "raw_rms": rms.tolist(),
                "standardized_rank": norm.tolist(),
            }
            branch_values.setdefault(branch, []).extend(norm.tolist())
    elapsed = float(time.perf_counter() - t0)
    summary = {}
    for branch, values in branch_values.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    meta = {
        "method": "param_magnitude",
        "score_source": "shapelet_parameter_rms_rank_within_scale_branch",
        "branch_aware": True,
        "uses_encoder_only": True,
        "uses_data_forward": False,
        "formula": "sqrt(mean(theta_slot^2)) then rank-normalized within (scale, branch)",
        "include_cc_bias": bool(include_cc_bias),
        "standardized": bool(standardize),
        "scoring_sec": round(elapsed, 4),
        "score_summary_by_branch": summary,
    }
    return {
        "scores": scores,
        "raw_scores": raw_scores,
        "aux": aux,
        "meta": meta,
    }


def score_shapelets_with_param_structure(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    component: str = "ac",
    standardize: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    component = str(component).lower()
    if component not in {"ac", "dc"}:
        raise ValueError(f"unsupported parameter structure component: {component}")
    raw_scores: Dict[int, Dict[str, np.ndarray]] = {}
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_values: Dict[str, List[float]] = {}
    for index, length in enumerate([int(v) for v in layout["scale_lengths"]]):
        length = int(length)
        eu = encoder_state.get(f"shapelets_euclidean.blocks.{index}.shapelets")
        co = encoder_state.get(f"shapelets_cosine.blocks.{index}.shapelets")
        cc_w = encoder_state.get(
            f"shapelets_cross_correlation.blocks.{index}.shapelets.weight"
        )
        if eu is None or co is None or cc_w is None:
            raise ValueError(f"missing shapelet tensors at scale index {index} (L={length})")
        tensors = {
            "eu": np.asarray(eu.detach().float().cpu().numpy(), dtype=np.float64),
            "co": np.asarray(co.detach().float().cpu().numpy(), dtype=np.float64),
            "cc": np.asarray(cc_w.detach().float().cpu().numpy(), dtype=np.float64),
        }
        raw_scores[length] = {}
        scores[length] = {}
        aux[length] = {}
        for branch in BRANCH_ORDER:
            arr = tensors[branch]
            if branch == "cc":
                if arr.ndim != 3:
                    raise ValueError(f"unexpected CC shapelet shape: {arr.shape}")
                temporal_mean = arr.mean(axis=2)
                if component == "dc":
                    raw = np.sqrt(np.mean(np.square(temporal_mean), axis=1))
                else:
                    centered = arr - temporal_mean[:, :, None]
                    raw = np.sqrt(np.mean(np.square(centered), axis=(1, 2)))
            else:
                if arr.ndim != 3:
                    raise ValueError(f"unexpected {branch} shapelet shape: {arr.shape}")
                temporal_mean = arr.mean(axis=2)
                if component == "dc":
                    raw = np.sqrt(np.mean(np.square(temporal_mean), axis=0))
                else:
                    centered = arr - temporal_mean[:, :, None]
                    raw = np.sqrt(np.mean(np.square(centered), axis=(0, 2)))
            raw_scores[length][branch] = raw.astype(np.float64)
            norm = rank_normalize_1d(raw) if standardize else raw.astype(np.float64)
            scores[length][branch] = norm
            aux[length][branch] = {
                "raw_value": raw.tolist(),
                "standardized_rank": norm.tolist(),
            }
            branch_values.setdefault(branch, []).extend(norm.tolist())
    elapsed = float(time.perf_counter() - t0)
    summary = {}
    for branch, values in branch_values.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    meta = {
        "method": f"param_{component}_rms",
        "score_source": f"shapelet_parameter_{component}_rms_rank_within_scale_branch",
        "branch_aware": True,
        "uses_encoder_only": True,
        "uses_data_forward": False,
        "formula": (
            "sqrt(mean_t(theta - mean_t(theta))^2) over channels and time, "
            "then rank-normalized within (scale, branch)"
            if component == "ac"
            else "sqrt(mean_t(theta)^2) over channels, then rank-normalized within (scale, branch)"
        ),
        "component": component,
        "standardized": bool(standardize),
        "scoring_sec": round(elapsed, 4),
        "score_summary_by_branch": summary,
    }
    return {
        "scores": scores,
        "raw_scores": raw_scores,
        "aux": aux,
        "meta": meta,
    }


def score_shapelets_with_ln_affine(
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    mode: str = "gain",
    standardize: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mode = str(mode).lower()
    if mode not in {"gain", "delta"}:
        raise ValueError(f"unsupported LN affine mode: {mode}")
    keys = {
        "eu": ("ln1.weight", "ln1.bias"),
        "co": ("ln2.weight", "ln2.bias"),
        "cc": ("ln3.weight", "ln3.bias"),
    }
    raw_scores: Dict[int, Dict[str, np.ndarray]] = {}
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    aux: Dict[int, Dict[str, Any]] = {}
    branch_values: Dict[str, List[float]] = {}
    for length in [int(v) for v in layout["scale_lengths"]]:
        raw_scores[length] = {}
        scores[length] = {}
        aux[length] = {}
    for branch in BRANCH_ORDER:
        weight_key, bias_key = keys[branch]
        weight = encoder_state.get(weight_key)
        if weight is None:
            raise ValueError(f"missing LayerNorm weight: {weight_key}")
        gamma = np.asarray(weight.detach().float().cpu().numpy(), dtype=np.float64).reshape(-1)
        bias = encoder_state.get(bias_key)
        beta = (
            np.asarray(bias.detach().float().cpu().numpy(), dtype=np.float64).reshape(-1)
            if bias is not None
            else np.zeros_like(gamma)
        )
        if beta.size != gamma.size:
            raise ValueError(f"{bias_key} size {beta.size} != {weight_key} size {gamma.size}")
        offset = 0
        for length in [int(v) for v in layout["scale_lengths"]]:
            width = int(
                layout["mix_branch_counts"][length][BRANCH_ORDER.index(branch)]
            )
            seg_gamma = gamma[offset : offset + width]
            seg_beta = beta[offset : offset + width]
            if seg_gamma.size != width:
                raise ValueError(
                    f"scale {length} branch {branch}: LN segment size {seg_gamma.size} != {width}"
                )
            if mode == "delta":
                raw = np.sqrt(np.square(seg_gamma - 1.0) + np.square(seg_beta))
            else:
                raw = np.sqrt(np.square(seg_gamma) + np.square(seg_beta))
            norm = rank_normalize_1d(raw) if standardize else raw.astype(np.float64)
            raw_scores[length][branch] = raw.astype(np.float64)
            scores[length][branch] = norm
            aux[length][branch] = {
                "layer_norm_weight": weight_key,
                "layer_norm_bias": bias_key,
                "raw_affine": raw.tolist(),
                "standardized_rank": norm.tolist(),
            }
            branch_values.setdefault(branch, []).extend(norm.tolist())
            offset += width
        if offset != gamma.size:
            raise ValueError(
                f"branch {branch}: consumed {offset} LN slots, expected {gamma.size}"
            )
    summary = {}
    for branch, values in branch_values.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[branch] = {
            "n_slots": int(arr.size),
            "min": float(arr.min()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    meta = {
        "method": f"ln_affine_{mode}",
        "score_source": "layer_norm_affine_parameters",
        "branch_aware": True,
        "formula": "sqrt(gamma^2 + beta^2)" if mode == "gain" else "sqrt((gamma-1)^2 + beta^2)",
        "normalization": "rank_within_scale_branch" if standardize else "raw",
        "uses_data_forward": False,
        "scoring_sec": round(float(time.perf_counter() - t0), 4),
        "score_summary_by_branch": summary,
    }
    return {"scores": scores, "raw_scores": raw_scores, "aux": aux, "meta": meta}


def fuse_shapelet_score_sources(
    components: Mapping[str, Mapping[Any, Any]],
    weights: Mapping[str, float],
    layout: Mapping[str, Any],
    *,
    method: str = "fused_score",
    branch_weights: Mapping[str, Mapping[str, float]] | None = None,
) -> Dict[str, Any]:
    if branch_weights is None:
        used_names = [
            name for name, weight in weights.items() if float(weight) > 0
        ]
        missing = [name for name in used_names if name not in components]
    else:
        used_names = sorted(
            {
                name
                for branch in BRANCH_ORDER
                for name, weight in branch_weights.get(branch, {}).items()
                if float(weight) > 0
            }
        )
        missing = [name for name in used_names if name not in components]
    if missing:
        raise ValueError(f"missing fusion score components: {missing}")
    if not used_names:
        raise ValueError("fusion weights must sum to a positive value")
    total_weight = None
    if branch_weights is None:
        total_weight = float(
            sum(max(0.0, float(weights[name])) for name in used_names)
        )
        if total_weight <= 0:
            raise ValueError("fusion weights must sum to a positive value")
    normalized_components: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for name in used_names:
        raw = components[name]
        raw_scores = raw.get("scores", raw) if isinstance(raw, Mapping) else raw
        normalized_components[name] = standardize_scores_by_scale_branch(raw_scores, layout)
    branch_weight_totals: Dict[str, float] = {}
    if branch_weights is not None:
        for branch in BRANCH_ORDER:
            bw = branch_weights.get(branch, {})
            missing_branch = [
                name for name, weight in bw.items() if float(weight) > 0 and name not in components
            ]
            if missing_branch:
                raise ValueError(
                    f"missing fusion score components for branch {branch}: {missing_branch}"
                )
            total = float(sum(max(0.0, float(weight)) for weight in bw.values()))
            if total <= 0:
                raise ValueError(
                    f"fusion weights for branch {branch} must sum to a positive value"
                )
            branch_weight_totals[branch] = total
    scores: Dict[int, Dict[str, np.ndarray]] = {}
    branch_stats: Dict[str, List[float]] = {}
    for length in [int(v) for v in layout["scale_lengths"]]:
        scores[length] = {}
        for branch in BRANCH_ORDER:
            width = int(layout["mix_branch_counts"][length][BRANCH_ORDER.index(branch)])
            acc = np.zeros(width, dtype=np.float64)
            if branch_weights is None:
                effective = {
                    name: float(weights[name]) / float(total_weight)
                    for name in used_names
                }
            else:
                bw = branch_weights[branch]
                total = branch_weight_totals[branch]
                effective = {
                    name: max(0.0, float(weight)) / total
                    for name, weight in bw.items()
                    if float(weight) > 0
                }
            for name, weight in effective.items():
                acc += weight * normalized_components[name][length][branch]
            scores[length][branch] = acc
            branch_stats.setdefault(branch, []).extend(acc.tolist())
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
        "score_source": "federated_score_fusion",
        "branch_aware": True,
        "uses_data_forward": False,
        "weights": {k: float(v) for k, v in weights.items()},
        "branch_weights": (
            {
                str(branch): {name: float(weight) for name, weight in bw.items()}
                for branch, bw in branch_weights.items()
            }
            if branch_weights is not None
            else None
        ),
        "normalization": "rank_within_scale_branch",
        "score_summary_by_branch": summary,
    }
    return {"scores": scores, "meta": meta}

