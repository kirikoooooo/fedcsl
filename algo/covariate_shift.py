"""Controllable client-level covariate shift for time-series FL.

The construction follows the non-IID protocol in Louizos et al., ICLR 2024,
"A Mutual Information Perspective on Federated Contrastive Learning": first
keep the label marginal fixed, then assign a client-specific nuisance factor
(rotation bins in the paper).  Here the nuisance factor is a temporal or sensor
response bin.  Test data are never transformed, so the downstream probe must
learn a representation that transfers back to the clean distribution.

Two time-series-specific families are supported:

* ``time``: client-specific global time scaling (a geometry shift analogous to
  image rotation; the current shapelet representation largely absorbs it);
* ``sensor``: client-specific channel gain/offset plus low-pass response, which
  models different sensors placed on the same population;
* ``composite``: both.

The module is intentionally env-gated.  Existing experiments are unchanged when
``FEDCSL_COVARIATE_SCHEME`` is unset.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import normalized_mutual_info_score


def _iid_partition(labels: np.ndarray, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    return [np.sort(part.astype(np.int64)) for part in np.array_split(indices, num_clients)]


def _resize_1d(values: np.ndarray, out_len: int) -> np.ndarray:
    in_len = int(values.shape[0])
    if in_len == out_len:
        return values.astype(np.float32, copy=True)
    old_x = np.linspace(0.0, 1.0, in_len)
    new_x = np.linspace(0.0, 1.0, out_len)
    return np.interp(new_x, old_x, values).astype(np.float32)


def _time_scale_trace(trace: np.ndarray, factor: float) -> np.ndarray:
    """Resample one (T,) trace without changing its final length."""
    t = int(trace.shape[0])
    stretched = max(2, int(round(t * float(factor))))
    tmp = _resize_1d(trace, stretched)
    return _resize_1d(tmp, t)


def _apply_time_scale(sample: np.ndarray, factor: float) -> np.ndarray:
    # sample: (C, T) -> (C, T)
    return np.stack([_time_scale_trace(sample[c], factor) for c in range(sample.shape[0])], axis=0)


def _sensor_profile(
    bin_id: int,
    num_bins: int,
    channels: int,
    gain_amp: float,
    offset_amp: float,
) -> Tuple[np.ndarray, np.ndarray]:
    severity = -1.0 if num_bins <= 1 else (2.0 * float(bin_id) / float(num_bins - 1) - 1.0)
    phase = np.arange(channels, dtype=np.float32) * 0.73 + 0.19
    gain = 1.0 + float(gain_amp) * severity * np.cos(phase)
    offset = float(offset_amp) * severity * np.sin(phase * 1.37)
    return gain.astype(np.float32), offset.astype(np.float32)


def _apply_sensor_response(
    sample: np.ndarray,
    bin_id: int,
    num_bins: int,
    gain_amp: float,
    offset_amp: float,
    lowpass_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    # sample: (C, T)
    gain, offset = _sensor_profile(bin_id, num_bins, sample.shape[0], gain_amp, offset_amp)
    jitter = rng.normal(1.0, 0.03, size=gain.shape).astype(np.float32)
    out = sample * (gain * jitter)[:, None] + offset[:, None]
    severity = 0.0 if num_bins <= 1 else float(bin_id) / float(num_bins - 1)
    sigma = float(lowpass_sigma) * severity
    if sigma > 1e-6:
        out = np.stack(
            [gaussian_filter1d(out[c], sigma=sigma, mode="nearest") for c in range(out.shape[0])],
            axis=0,
        )
    return out.astype(np.float32)


def _active_bins_per_client(alpha: float, num_bins: int) -> int:
    if alpha >= 10.0:
        return int(num_bins)
    if alpha >= 1.0:
        return max(1, min(num_bins, int(round(num_bins * 0.3))))
    if alpha >= 0.3:
        return max(1, min(num_bins, 2))
    return 1


def _assign_client_bins(
    num_clients: int,
    num_bins: int,
    alpha: float,
    seed: int,
    mode: str,
) -> Tuple[np.ndarray, List[int]]:
    rng = np.random.default_rng(seed + 71_003)
    if mode == "global" or alpha >= 10.0:
        weights = np.full((num_clients, num_bins), 1.0 / float(num_bins), dtype=np.float64)
        return weights, [int(num_bins)] * num_clients

    active_count = _active_bins_per_client(float(alpha), int(num_bins))
    weights = np.zeros((num_clients, num_bins), dtype=np.float64)
    for client in range(num_clients):
        draw = rng.dirichlet([float(alpha)] * int(num_bins))
        active = np.argsort(draw)[-active_count:]
        weights[client, active] = draw[active]
        weights[client] /= weights[client].sum()
    counts = [int(np.count_nonzero(weights[c] > 0.0)) for c in range(num_clients)]
    return weights, counts


def _client_nmi(client_values: Sequence[np.ndarray]) -> float:
    """NMI between client ID and a per-sample value (label or shift bin)."""
    values = np.concatenate([np.asarray(value) for value in client_values])
    client_ids = np.concatenate([
        np.full(len(value), idx, dtype=np.int64) for idx, value in enumerate(client_values)
    ])
    return float(normalized_mutual_info_score(values, client_ids))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def apply_covariate_shift_from_env(
    *,
    dataset: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    X_fed: Sequence[Any],
    y_fed: Sequence[Any],
    num_clients: int,
    seed: int,
) -> Tuple[Dict[str, Any] | None, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Apply a reproducible client-level shift to training data only.

    Returns ``(metadata, X_all, y_all, X_fed, y_fed)``.  If the env flag is unset,
    the original arrays are returned unchanged.
    """
    scheme = os.environ.get("FEDCSL_COVARIATE_SCHEME", "").strip().lower()
    meta_path = os.environ.get("FEDCSL_COVARIATE_META_PATH", "").strip()
    if not scheme:
        return None, X_all, y_all, list(X_fed), list(y_fed)
    if scheme == "none" and not meta_path and os.environ.get(
        "FEDCSL_COVARIATE_LABEL_PARTITION", "keep"
    ).strip().lower() != "iid":
        return None, X_all, y_all, list(X_fed), list(y_fed)

    label_partition = os.environ.get("FEDCSL_COVARIATE_LABEL_PARTITION", "keep").strip().lower()
    cov_alpha = float(os.environ.get("FEDCSL_COVARIATE_ALPHA", "0.1"))
    num_bins = max(2, int(os.environ.get("FEDCSL_COVARIATE_BINS", "10")))
    bin_mode = os.environ.get("FEDCSL_COVARIATE_BIN_MODE", "client").strip().lower()
    time_delta = float(os.environ.get("FEDCSL_COVARIATE_TIME_DELTA", "0.25"))
    gain_amp = float(os.environ.get("FEDCSL_COVARIATE_GAIN_AMP", "0.5"))
    offset_amp = float(os.environ.get("FEDCSL_COVARIATE_OFFSET_AMP", "0.2"))
    lowpass_sigma = float(os.environ.get("FEDCSL_COVARIATE_LOWPASS_SIGMA", "1.5"))
    shift_seed = int(os.environ.get("FEDCSL_COVARIATE_SEED", str(seed)))

    X_all_np = np.asarray(X_all, dtype=np.float32)
    y_all_np = np.asarray(y_all)
    rng = np.random.default_rng(shift_seed + 91_007)

    if label_partition == "iid":
        parts = _iid_partition(y_all_np, int(num_clients), shift_seed)
        new_X_fed = [X_all_np[part].copy() for part in parts]
        new_y_fed = [y_all_np[part].copy() for part in parts]
    else:
        new_X_fed = [np.asarray(part, dtype=np.float32).copy() for part in X_fed]
        new_y_fed = [np.asarray(part).copy() for part in y_fed]

    weights, active_counts = _assign_client_bins(
        int(num_clients), int(num_bins), float(cov_alpha), int(shift_seed), str(bin_mode)
    )

    bin_labels_per_client: List[np.ndarray] = []
    bin_counts: List[List[int]] = []
    applied_scales: List[float] = []
    for client in range(int(num_clients)):
        x_client = np.asarray(new_X_fed[client], dtype=np.float32).copy()
        if x_client.ndim != 3:
            raise RuntimeError(f"covariate shift expects (N,C,T), got {x_client.shape}")
        n = int(x_client.shape[0])
        if n == 0:
            bin_labels_per_client.append(np.zeros(0, dtype=np.int64))
            bin_counts.append([0] * int(num_bins))
            continue
        probabilities = weights[client].astype(np.float64)
        probabilities = probabilities / probabilities.sum()
        client_bins = rng.choice(int(num_bins), size=n, replace=True, p=probabilities)
        bin_labels_per_client.append(client_bins.astype(np.int64))
        bin_counts.append(np.bincount(client_bins, minlength=int(num_bins)).astype(int).tolist())
        for sample_idx, bin_id in enumerate(client_bins):
            sample = x_client[sample_idx]
            if scheme in {"time", "composite"}:
                severity = -1.0 if num_bins <= 1 else (2.0 * float(bin_id) / float(num_bins - 1) - 1.0)
                jitter = float(rng.uniform(-0.02, 0.02))
                factor = 1.0 + float(time_delta) * (severity + jitter)
                sample = _apply_time_scale(sample, factor)
                applied_scales.append(float(factor))
            if scheme in {"sensor", "composite"}:
                sample = _apply_sensor_response(
                    sample,
                    int(bin_id),
                    int(num_bins),
                    float(gain_amp),
                    float(offset_amp),
                    float(lowpass_sigma),
                    rng,
                )
            x_client[sample_idx] = sample.astype(np.float32)
        new_X_fed[client] = x_client

    # Rebuild the global training arrays from the shifted clients.  This is
    # essential: evaluating a probe on clean, unshifted training features would
    # leak information that no client actually has.
    shifted_X_all = np.concatenate(new_X_fed, axis=0).astype(np.float32)
    shifted_y_all = np.concatenate(new_y_fed, axis=0)

    label_nmi = _client_nmi(new_y_fed)
    bin_nmi = _client_nmi(bin_labels_per_client) if bin_labels_per_client else float("nan")

    meta: Dict[str, Any] = {
        "dataset": dataset,
        "scheme": scheme,
        "label_partition": label_partition,
        "covariate_alpha": float(cov_alpha),
        "num_bins": int(num_bins),
        "bin_mode": str(bin_mode),
        "time_delta": float(time_delta),
        "gain_amp": float(gain_amp),
        "offset_amp": float(offset_amp),
        "lowpass_sigma": float(lowpass_sigma),
        "seed": int(shift_seed),
        "client_bin_weights": weights.tolist(),
        "active_bins_per_client": active_counts,
        "client_bin_counts": bin_counts,
        "label_client_nmi": float(label_nmi),
        "bin_client_nmi": float(bin_nmi),
        "mean_applied_time_scale": float(np.mean(applied_scales)) if applied_scales else 1.0,
        "std_applied_time_scale": float(np.std(applied_scales)) if applied_scales else 0.0,
        "num_train_samples": int(len(shifted_y_all)),
        "num_clients": int(num_clients),
        "test_data_transformed": False,
    }
    if meta_path:
        _atomic_json(Path(meta_path), meta)
    return meta, shifted_X_all, shifted_y_all, new_X_fed, new_y_fed


__all__ = ["apply_covariate_shift_from_env"]
