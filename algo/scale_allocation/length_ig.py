"""Length-only, permutation-calibrated information-gain scale scoring.

The selector deliberately returns one score per candidate length.  Positions
are sampled only to estimate how discriminative a length is; they are never
selected, exported, or used to index a shapelet.  This matches the current
multi-scale encoder, where a scale owns a fixed collection of learnable
shapelets and only the length can be enabled or disabled.

Length bias control has two parts:

1. observed information gain is divided by the label entropy ``H(Y)``;
2. for every length, the same statistic is evaluated under shuffled labels,
   and the observed value is standardized by this length-specific null
   distribution.  The null already includes the effect of searching multiple
   windows, so longer scales do not gain from having more candidate windows.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _as_multivariate_batch(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 2:
        return arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"expected 2D/3D input, got shape={arr.shape}")
    # Existing federated clients store samples as (N, C, T).  Also accept
    # (N, T, C) when the last axis is clearly the channel axis.
    if arr.shape[1] > arr.shape[2] and arr.shape[2] <= 16:
        return np.transpose(arr, (0, 2, 1))
    return arr


def _stratified_indices(labels: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    if labels.size <= max_samples:
        return np.arange(labels.size)
    classes, counts = np.unique(labels, return_counts=True)
    quotas = np.maximum(1, np.floor(counts / counts.sum() * max_samples).astype(int))
    while quotas.sum() > max_samples:
        idx = int(np.argmax(quotas))
        if quotas[idx] > 1:
            quotas[idx] -= 1
        else:
            break
    while quotas.sum() < max_samples:
        idx = int(np.argmax(counts - quotas))
        quotas[idx] += 1
    selected: List[int] = []
    for cls, quota in zip(classes, quotas):
        cls_idx = np.flatnonzero(labels == cls)
        if cls_idx.size == 0:
            continue
        selected.extend(
            rng.choice(cls_idx, size=min(int(quota), cls_idx.size), replace=False).tolist()
        )
    if len(selected) < max_samples:
        remaining = np.setdiff1d(np.arange(labels.size), np.asarray(selected), assume_unique=False)
        if remaining.size:
            selected.extend(
                rng.choice(
                    remaining,
                    size=min(max_samples - len(selected), remaining.size),
                    replace=False,
                ).tolist()
            )
    return np.asarray(selected[:max_samples], dtype=np.int64)


def _entropy(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    denom = np.maximum(counts.sum(axis=-1, keepdims=True), 1.0)
    probs = counts / denom
    return -np.sum(
        np.where(probs > 0, probs * np.log2(np.maximum(probs, 1e-12)), 0.0),
        axis=-1,
    )


def _label_entropy(labels: np.ndarray) -> float:
    _, counts = np.unique(np.asarray(labels).ravel(), return_counts=True)
    return float(_entropy(counts[None, :])[0]) if counts.size else 0.0


def _information_gain_many(distances: np.ndarray, label_batch: np.ndarray) -> np.ndarray:
    """Information gain for many label assignments over one distance vector."""
    distances = np.asarray(distances, dtype=np.float64)
    label_batch = np.asarray(label_batch)
    if label_batch.ndim == 1:
        label_batch = label_batch[None, :]
    count = int(label_batch.shape[0])
    if distances.size < 2 or label_batch.shape[1] != distances.size:
        return np.zeros(count, dtype=np.float64)
    order = np.argsort(distances, kind="mergesort")
    sorted_labels = label_batch[:, order]
    classes, encoded = np.unique(sorted_labels, return_inverse=True)
    if classes.size < 2:
        return np.zeros(count, dtype=np.float64)
    encoded = encoded.reshape(sorted_labels.shape)
    one_hot = np.eye(classes.size, dtype=np.float64)[encoded]
    cumulative = np.cumsum(one_hot, axis=1)
    total = cumulative[:, -1, :]
    parent = _entropy(total)
    left_counts = cumulative[:, :-1, :]
    right_counts = total[:, None, :] - left_counts
    n_left = np.arange(1, distances.size, dtype=np.float64)
    n_right = distances.size - n_left
    child = (
        n_left[None, :] * _entropy(left_counts)
        + n_right[None, :] * _entropy(right_counts)
    ) / distances.size
    return np.maximum(parent - np.min(child, axis=1), 0.0)


def _batch_min_window_distances(
    sample_x: np.ndarray,
    source: np.ndarray,
    max_elements: int = 4_000_000,
) -> np.ndarray:
    """Batch minimum per-dimension RMS distance from one window to all samples."""
    samples, channels, time_steps = sample_x.shape
    length = source.shape[1]
    positions = time_steps - length + 1
    if positions <= 0:
        return np.full(samples, np.inf, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(sample_x, length, axis=2)
    chunk = max(1, int(max_elements // max(1, channels * positions * length)))
    source = np.asarray(source, dtype=np.float32)
    distances = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        diff = windows[start:stop].astype(np.float32, copy=False) - source[None, :, None, :]
        dist_sq = np.mean(np.square(diff), axis=(1, 3))
        distances[start:stop] = np.sqrt(np.maximum(np.min(dist_sq, axis=1), 0.0))
    return distances

def _top_fraction_mean(values: Sequence[float], keep: int) -> float:
    ordered = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    return float(ordered[: max(1, min(int(keep), ordered.size))].mean())


def length_ig_scores(
    values,
    labels,
    lengths: Sequence[int],
    *,
    rho: float = 0.8,
    max_samples: int = 128,
    n_windows: int = 8,
    n_null_permutations: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Score each length without selecting or returning any position.

    ``rho`` keeps the strongest ``1-rho`` fraction of sampled windows for the
    length statistic.  The identical top-fraction statistic is computed under
    shuffled labels, so the final score is a length-specific z-score rather
    than an uncorrected IG value.
    """
    series = _as_multivariate_batch(values)
    labels = np.asarray(labels).ravel()
    if series.shape[0] != labels.size:
        raise ValueError(f"X/y size mismatch: {series.shape[0]} vs {labels.size}")
    scores = np.zeros(len(lengths), dtype=np.float64)
    if series.shape[0] == 0 or not lengths:
        return scores.astype(np.float32)

    rng = np.random.default_rng(seed)
    sample_idx = _stratified_indices(labels, max_samples=max(2, int(max_samples)), rng=rng)
    sample_x = series[sample_idx]
    sample_y = labels[sample_idx]
    time_steps = sample_x.shape[2]
    parent_entropy = _label_entropy(sample_y)
    if parent_entropy <= 1e-12:
        return scores.astype(np.float32)
    rho = float(np.clip(rho, 0.0, 0.999))
    window_count = max(1, int(n_windows))
    permutation_count = max(2, int(n_null_permutations))
    keep = max(1, int(np.ceil((1.0 - rho) * window_count)))

    for scale_idx, raw_length in enumerate(lengths):
        length = int(raw_length)
        if length <= 1 or length > time_steps:
            continue
        permuted = [rng.permutation(sample_y) for _ in range(permutation_count)]
        label_batch = np.vstack([sample_y[None, :], np.asarray(permuted)])
        window_values: List[np.ndarray] = []
        for _ in range(window_count):
            start = int(rng.integers(0, time_steps - length + 1))
            row = int(rng.integers(0, sample_x.shape[0]))
            source = sample_x[row, :, start:start + length]
            distances = _batch_min_window_distances(sample_x, source)
            if not np.all(np.isfinite(distances)):
                continue
            window_values.append(_information_gain_many(distances, label_batch) / parent_entropy)
        if not window_values:
            continue

        observed = _top_fraction_mean([values[0] for values in window_values], keep)
        null_values = [
            _top_fraction_mean([values[index] for values in window_values], keep)
            for index in range(1, permutation_count + 1)
        ]
        null_mean = float(np.mean(null_values))
        null_std = float(np.std(null_values, ddof=0))
        scores[scale_idx] = float(np.clip((observed - null_mean) / max(null_std, 1e-9), -8.0, 8.0))

    valid = np.isfinite(scores)
    valid &= np.asarray([int(length) > 1 and int(length) <= time_steps for length in lengths])
    if np.any(valid):
        # Preserve calibrated z-score differences; only shift to non-negative.
        scores[valid] = np.clip(scores[valid], -8.0, 8.0) + 8.0
    return scores.astype(np.float32)


def length_ig_client_scores(
    X_fed,
    y_fed,
    lengths: Sequence[int],
    *,
    rho: float = 0.8,
    max_samples: int = 128,
    n_windows: int = 8,
    n_null_permutations: int = 16,
    seed: int = 42,
) -> List[np.ndarray]:
    return [
        length_ig_scores(
            X_client,
            y_client,
            lengths,
            rho=rho,
            max_samples=max_samples,
            n_windows=n_windows,
            n_null_permutations=n_null_permutations,
            seed=seed + client_idx,
        )
        for client_idx, (X_client, y_client) in enumerate(zip(X_fed, y_fed))
    ]
