"""Static InfoNCE-based scale scoring from an initialized encoder.

The selector is evaluated before any federated update.  For each client it
draws one local batch, creates independently augmented view pairs, and runs the
initialized shapelet encoder only on the requested scale.  The InfoNCE
surrogate is converted to the standard lower bound ``log(N) - loss``.  Each
scale is then calibrated against its own permutation null, which removes the
scale-specific baseline that otherwise gives long windows a systematic
advantage.  Only the relative ordering of the calibrated values is used.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from algo.contrastive.primitives import infonce_labels, infonce_logits


def _as_time_channel(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected [N, C, T] input, got shape={arr.shape}")
    return np.transpose(arr, (0, 2, 1))


def _augment_views(batch_tc: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    import tsaug

    time_steps = int(batch_tc.shape[1])
    crop_size = max(2, int(0.9 * time_steps))
    augmentation_names = [
        "AddNoise",
        "Crop",
        "Pool",
        "Quantize",
        "TimeWarp",
    ]
    first, second = rng.choice(len(augmentation_names), size=2, replace=False)

    def apply(index: int) -> np.ndarray:
        name = augmentation_names[int(index)]
        seed = int(rng.integers(0, 2 ** 31 - 1))
        if name == "Crop":
            augmenter = tsaug.Crop(size=crop_size, seed=seed)
        else:
            augmenter = getattr(tsaug, name)(seed=seed)
        return augmenter.augment(batch_tc.copy()).astype(np.float32, copy=False)

    return apply(first), apply(second)


def _select_batch(values, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    source = np.asarray(values, dtype=np.float32)
    if source.shape[0] <= batch_size:
        return source
    indices = rng.choice(source.shape[0], size=batch_size, replace=False)
    return source[indices]


def _normalise_relative(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    low = float(values.min())
    high = float(values.max())
    if high > low:
        return ((values - low) / (high - low)).astype(np.float32)
    return np.full(values.shape, 0.5, dtype=np.float32)


def _calibrated_scale_statistics(
    query_features: torch.Tensor,
    key_features: torch.Tensor,
    temperature: float,
    null_permutations: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float]:
    batch_size = int(query_features.shape[0])
    labels = infonce_labels(batch_size, query_features.device)
    log_batch = math.log(float(batch_size))
    observed_loss = F.cross_entropy(
        infonce_logits(query_features, key_features, float(temperature)),
        labels,
        reduction="mean",
    )
    observed_bound = log_batch - float(observed_loss.detach().cpu())
    null_bounds: List[float] = []
    identity = np.arange(batch_size)
    for _ in range(max(2, int(null_permutations))):
        permutation = rng.permutation(batch_size)
        if np.array_equal(permutation, identity):
            permutation = np.roll(permutation, 1)
        permutation_tensor = torch.from_numpy(permutation).long().to(key_features.device)
        null_loss = F.cross_entropy(
            infonce_logits(query_features, key_features[permutation_tensor], float(temperature)),
            labels,
            reduction="mean",
        )
        null_bounds.append(log_batch - float(null_loss.detach().cpu()))
    null = np.asarray(null_bounds, dtype=np.float64)
    null_mean = float(null.mean())
    null_std = float(null.std(ddof=0))
    z_score = (observed_bound - null_mean) / max(null_std, 1e-8)
    return observed_bound, null_mean, null_std, z_score


@torch.no_grad()
def mi_nsv_scale_scores(
    values,
    model,
    device,
    *,
    batch_size: int = 32,
    temperature: float = 0.1,
    augment_pairs: int = 3,
    null_permutations: int = 16,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Return permutation-calibrated MI-NSV scores and diagnostics."""
    rng = np.random.default_rng(seed)
    batch = _select_batch(values, max(2, int(batch_size)), rng)
    if batch.shape[0] < 2:
        scale_count = len(model.shapelets_size_and_len)
        zeros = np.zeros(scale_count, dtype=np.float32)
        return {
            "scores": zeros,
            "mi_lower_bound": zeros,
            "null_mean": zeros,
            "null_std": zeros,
            "z_score": zeros,
            "infonce_loss": zeros,
        }

    batch_tc = _as_time_channel(batch)
    was_training = bool(model.training)
    model.eval()
    scale_count = len(model.shapelets_size_and_len)
    pair_count = max(1, int(augment_pairs))
    observed_sum = np.zeros(scale_count, dtype=np.float64)
    null_mean_sum = np.zeros(scale_count, dtype=np.float64)
    null_std_sum = np.zeros(scale_count, dtype=np.float64)
    z_sum = np.zeros(scale_count, dtype=np.float64)
    loss_sum = np.zeros(scale_count, dtype=np.float64)
    log_batch = math.log(float(batch.shape[0]))

    for _ in range(pair_count):
        query_tc, key_tc = _augment_views(batch_tc, rng)
        query = torch.from_numpy(np.transpose(query_tc, (0, 2, 1))).float().to(device)
        key = torch.from_numpy(np.transpose(key_tc, (0, 2, 1))).float().to(device)
        for scale_idx in range(scale_count):
            query_features = model.encode_scale(query, scale_idx, masking=False)
            key_features = model.encode_scale(key, scale_idx, masking=False)
            observed, null_mean, null_std, z_score = _calibrated_scale_statistics(
                query_features,
                key_features,
                float(temperature),
                int(null_permutations),
                rng,
            )
            observed_sum[scale_idx] += observed
            null_mean_sum[scale_idx] += null_mean
            null_std_sum[scale_idx] += null_std
            z_sum[scale_idx] += z_score
            loss_sum[scale_idx] += log_batch - observed
    if was_training:
        model.train()

    observed_mean = observed_sum / pair_count
    z_mean = z_sum / pair_count
    return {
        "scores": _normalise_relative(z_mean),
        "mi_lower_bound": observed_mean.astype(np.float32),
        "null_mean": (null_mean_sum / pair_count).astype(np.float32),
        "null_std": (null_std_sum / pair_count).astype(np.float32),
        "z_score": z_mean.astype(np.float32),
        "infonce_loss": (loss_sum / pair_count).astype(np.float32),
    }


def mi_nsv_client_scores(
    X_fed: Sequence,
    model,
    device,
    *,
    batch_size: int = 32,
    temperature: float = 0.1,
    augment_pairs: int = 3,
    null_permutations: int = 16,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[dict]]:
    scores: List[np.ndarray] = []
    diagnostics: List[dict] = []
    for client_idx, values in enumerate(X_fed):
        result = mi_nsv_scale_scores(
            values,
            model,
            device,
            batch_size=batch_size,
            temperature=temperature,
            augment_pairs=augment_pairs,
            null_permutations=null_permutations,
            seed=int(seed) + client_idx,
        )
        scores.append(result["scores"])
        diagnostics.append({
            "mi_lower_bound": result["mi_lower_bound"].tolist(),
            "null_mean": result["null_mean"].tolist(),
            "null_std": result["null_std"].tolist(),
            "z_score": result["z_score"].tolist(),
            "infonce_loss": result["infonce_loss"].tolist(),
        })
    return scores, diagnostics


__all__ = ["mi_nsv_scale_scores", "mi_nsv_client_scores"]
