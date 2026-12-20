# -*- coding: utf-8 -*-
"""Cross-scale dependency matrix regularization.

For each sample, build an ``R x R`` cross-scale dependency matrix whose
``(r, s)`` entry is the cosine similarity between the sample's features at
scales ``r`` and ``s``. The upper triangle (excluding the constant diagonal by
default) is flattened into a per-sample relation vector and normalized to the
unit sphere. The resulting vectors are regularized to be diverse across
samples / uniformly spread on the sphere.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def get_scale_dep_config(config: Optional[Mapping[str, Any]]) -> dict:
    """Parse the cross-scale dependency matrix regularizer configuration."""
    cfg_map = config or {}
    raw = cfg_map.get("scale_dep") or {}
    if not isinstance(raw, Mapping):
        raw = {}
    ablation = cfg_map.get("ablation") or {}
    if not isinstance(ablation, Mapping):
        ablation = {}
    params = (cfg_map.get("model") or {}).get("params") or {}
    if not isinstance(params, Mapping):
        params = {}

    enabled = raw.get("enabled", ablation.get("UseScaleDep", False))
    weight = raw.get("weight", params.get("loss_scale_dep_weight", 0.1))
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        weight = 0.1
    if not torch.isfinite(torch.tensor(weight)):
        weight = 0.1

    mode = str(raw.get("mode", "kernel") or "kernel").strip().lower()
    if mode not in {"kernel", "moment", "cos2"}:
        mode = "kernel"

    temperature = raw.get("temperature", 2.0)
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = 2.0
    if not torch.isfinite(torch.tensor(temperature)) or temperature <= 0.0:
        temperature = 2.0

    return {
        "enabled": _as_bool(enabled, False),
        "weight": max(0.0, float(weight)),
        "mode": mode,
        "temperature": temperature,
        "include_diagonal": _as_bool(raw.get("include_diagonal", False), False),
        "center": _as_bool(raw.get("center", False), False),
        "eps": 1e-8,
    }


def cross_scale_dependency_matrices(
    scale_features: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return per-sample cosine dependency matrices ``[B, R, R]``.

    ``scale_features[r]`` has shape ``[B, d_r]``. Each scale's features are
    L2-normalized per sample before computing cosine similarity; narrower
    scales are zero-padded to the widest scale (no padding when widths match).
    """
    if not scale_features:
        raise ValueError("cross_scale_dependency_matrices requires at least one scale")

    batch_size = int(scale_features[0].shape[0])
    max_width = max(int(feature.shape[1]) for feature in scale_features if feature.ndim == 2)
    normed = []
    for scale_idx, feature in enumerate(scale_features):
        if feature.ndim != 2:
            raise ValueError(f"scale {scale_idx} features must be 2D tensors")
        if int(feature.shape[0]) != batch_size:
            raise ValueError(f"scale {scale_idx} batch size mismatch")
        normalized = F.normalize(feature, dim=1, eps=eps)
        width = int(feature.shape[1])
        if width < max_width:
            normalized = F.pad(normalized, (0, max_width - width))
        normed.append(normalized)

    stacked = torch.stack(normed, dim=0)  # [R, B, D]
    return torch.einsum("rbd,sbd->brs", stacked, stacked)


def cross_scale_dependency_uniformity_loss(
    scale_features: Sequence[torch.Tensor],
    *,
    mode: str = "kernel",
    temperature: float = 2.0,
    include_diagonal: bool = False,
    center: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Encourage per-sample cross-scale relation vectors to be diverse / uniform.

    Modes
      kernel : hyperspherical uniformity via a Gaussian kernel
               ``log mean_{i != j} exp(-t ||u_i - u_j||^2)``
               (minimized by a uniform distribution on the unit sphere).
      moment : isotropic spherical-Gaussian moment matching
               ``||mean(u)||^2 + ||mean(u u^T) - I/D||_F^2``.
      cos2   : pairwise squared cosine repulsion
               ``mean_{i != j} (u_i^T u_j)^2`` plus a norm floor penalty.
    """
    matrix = cross_scale_dependency_matrices(scale_features, eps=eps)
    batch_size, num_scales, _ = matrix.shape
    device = matrix.device
    if num_scales < 2 or batch_size < 2:
        return torch.zeros((), device=device, dtype=matrix.dtype)

    offsets = torch.triu_indices(
        num_scales,
        num_scales,
        offset=0 if include_diagonal else 1,
        device=device,
    )
    vectors = matrix[:, offsets[0], offsets[1]]  # [B, D]
    if vectors.shape[1] == 0:
        return torch.zeros((), device=device, dtype=matrix.dtype)
    if center:
        vectors = vectors - vectors.mean(dim=1, keepdim=True)
    unit = F.normalize(vectors, dim=1, eps=eps)

    mode = str(mode or "kernel").strip().lower()
    if mode == "kernel":
        similarity = torch.matmul(unit, unit.t())
        dist2 = (2.0 - 2.0 * similarity).clamp_min(0.0)
        off_diag = ~torch.eye(batch_size, dtype=torch.bool, device=device)
        kernel = torch.exp(-float(temperature) * dist2)
        return torch.log(kernel[off_diag].mean().clamp_min(eps))

    if mode == "moment":
        dim = int(unit.shape[1])
        mean_vec = unit.mean(dim=0)
        covariance = torch.matmul(unit.t(), unit) / float(batch_size)
        target = torch.eye(dim, dtype=unit.dtype, device=device) / float(dim)
        return mean_vec.pow(2).sum() + (covariance - target).pow(2).sum()

    if mode == "cos2":
        similarity = torch.matmul(unit, unit.t())
        off_diag = ~torch.eye(batch_size, dtype=torch.bool, device=device)
        norm_penalty = (1.0 - unit.norm(dim=1)).pow(2).mean()
        return similarity[off_diag].pow(2).mean() + norm_penalty

    raise ValueError(f"unknown scale_dep mode: {mode!r}")


__all__ = [
    "get_scale_dep_config",
    "cross_scale_dependency_matrices",
    "cross_scale_dependency_uniformity_loss",
]
