# -*- coding: utf-8 -*-
"""Reusable per-scale InfoNCE transfer for federated methods.

This module migrates FedCSL's ``scale_contrastive_loss`` to arbitrary
federated algorithms.  It intentionally imports **only** the contrastive
``scale_contrastive_loss`` primitive and never any KD / distillation helper:

* methods that already have a joint loss replace it with per-scale InfoNCE;
* methods without a joint loss append per-scale InfoNCE;
* no KD terms are computed or added.

The shared inputs are full shapelet feature vectors ``[B, num_shapelets]``.
Each vector is optionally L2-normalized as a whole (matching FedCSL's
``q_g = normalize(Global_Model(x_q))`` / ``k = normalize(local(x_k))``),
sliced per scale, and scored with ``scale_contrastive_loss``.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from .scale_cl import scale_contrastive_loss


DEFAULT_SCALE_TRANSFER_WEIGHT = 0.2
DEFAULT_SCALE_TRANSFER_REDUCTION = "mean"
DEFAULT_SCALE_TRANSFER_TEMPERATURE = 0.1
DEFAULT_SCALE_TRANSFER_SYMMETRIC = False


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


def _as_float(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    return float(value)


def get_scale_transfer_config(config: Optional[Mapping[str, Any]]) -> dict:
    """Parse transfer settings from a run config (default: disabled).

    Canonical YAML shape::

        scale_transfer:
          enabled: true
          weight: 0.2
          reduction: mean        # mean | sum
          temperature: 0.1
          normalize_full: true
          scale_weights: null    # optional list, one weight per scale
          symmetric: false       # optional teacher->student + student->teacher InfoNCE
          replace_existing: true # true: disable joint/scale CL+KD when transfer is on

    ``ablation.UseScaleCLTransfer`` is also recognized for compatibility.
    """
    cfg_map = config or {}
    raw = cfg_map.get("scale_transfer") or {}
    if not isinstance(raw, Mapping):
        raw = {}
    ablation = cfg_map.get("ablation") or {}
    if not isinstance(ablation, Mapping):
        ablation = {}

    enabled = raw.get("enabled", ablation.get("UseScaleCLTransfer", False))
    weight = _as_float(raw.get("weight"), DEFAULT_SCALE_TRANSFER_WEIGHT)
    reduction = str(raw.get("reduction", DEFAULT_SCALE_TRANSFER_REDUCTION)).strip().lower()
    if reduction not in {"mean", "sum"}:
        raise ValueError(
            f"scale_transfer.reduction must be 'mean' or 'sum', got {reduction!r}"
        )
    if weight < 0.0:
        raise ValueError(f"scale_transfer.weight must be >= 0, got {weight}")

    temperature = raw.get("temperature", None)
    if temperature is not None:
        temperature = float(temperature)
        if temperature <= 0.0:
            raise ValueError(f"scale_transfer.temperature must be > 0, got {temperature}")

    raw_weights = raw.get("scale_weights", None)
    scale_weights = None
    if raw_weights is not None:
        if isinstance(raw_weights, str):
            scale_weights = [float(v.strip()) for v in raw_weights.split(",") if v.strip()]
        else:
            scale_weights = [float(v) for v in raw_weights]
        if any(w < 0.0 for w in scale_weights):
            raise ValueError("scale_transfer.scale_weights must be non-negative")

    return {
        "enabled": _as_bool(enabled, False),
        "weight": float(weight),
        "reduction": reduction,
        "temperature": temperature,
        "normalize_full": _as_bool(raw.get("normalize_full", True), True),
        "scale_weights": scale_weights,
        "symmetric": _as_bool(raw.get("symmetric", DEFAULT_SCALE_TRANSFER_SYMMETRIC), False),
        "replace_existing": (
            _as_bool(raw.get("replace_existing"), True)
            if "replace_existing" in raw
            else not _as_bool(raw.get("coexist", False), False)
        ),
    }


def is_scale_transfer_enabled(config: Optional[Mapping[str, Any]]) -> bool:
    return bool(get_scale_transfer_config(config)["enabled"])


def _resolve_scale_dims(
    feature_dim: int,
    *,
    shapelets_size_and_len: Optional[Mapping[int, int] | Sequence[int]] = None,
    scale_dims: Optional[Sequence[int]] = None,
    num_scales: Optional[int] = None,
) -> list[int]:
    dims: Optional[list[int]] = None
    if shapelets_size_and_len is not None:
        if isinstance(shapelets_size_and_len, Mapping):
            dims = [int(v) for v in shapelets_size_and_len.values()]
        else:
            dims = [int(v) for v in shapelets_size_and_len]
    elif scale_dims is not None:
        dims = [int(v) for v in scale_dims]
    elif num_scales is not None and int(num_scales) > 0:
        n = int(num_scales)
        if feature_dim % n != 0:
            raise ValueError(
                f"feature_dim={feature_dim} is not divisible by num_scales={n}"
            )
        dims = [feature_dim // n] * n

    if not dims:
        raise ValueError(
            "scale transfer needs shapelets_size_and_len, scale_dims, or num_scales"
        )
    if any(d <= 0 for d in dims):
        raise ValueError(f"invalid scale dims: {dims}")
    if sum(dims) != int(feature_dim):
        raise ValueError(
            f"sum(scale dims)={sum(dims)} does not match feature_dim={feature_dim}"
        )
    return dims


def _resolve_scale_weight_tensor(
    scale_weights: Optional[Sequence[float]],
    num_scales: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if scale_weights is None:
        return torch.ones(num_scales, device=device, dtype=dtype)
    weights = [float(w) for w in scale_weights]
    if len(weights) != num_scales:
        raise ValueError(
            f"scale_weights has {len(weights)} entries, expected {num_scales}"
        )
    if any(w < 0.0 for w in weights):
        raise ValueError("scale_weights must be non-negative")
    return torch.tensor(weights, device=device, dtype=dtype)


def scale_transfer_loss_from_slices(
    teacher_slices: Sequence[torch.Tensor],
    student_slices: Sequence[torch.Tensor],
    *,
    loss_func=None,
    temperature: float = DEFAULT_SCALE_TRANSFER_TEMPERATURE,
    weight: float = 1.0,
    reduction: str = DEFAULT_SCALE_TRANSFER_REDUCTION,
    scale_weights: Optional[Sequence[float]] = None,
    normalize_full: bool = False,
    symmetric: bool = DEFAULT_SCALE_TRANSFER_SYMMETRIC,
) -> torch.Tensor:
    """Aggregate per-scale InfoNCE over slice tensors.

    When ``normalize_full`` is true, the per-scale slices are concatenated,
    L2-normalized as one full representation, and split back before scoring
    (matching :func:`scale_transfer_loss_from_features`).
    """
    if len(teacher_slices) != len(student_slices):
        raise ValueError("teacher_slices and student_slices must have equal length")
    if not teacher_slices:
        raise ValueError("scale transfer requires at least one scale slice")

    reference = student_slices[0]
    if reference.shape[0] <= 1:
        return reference.sum() * 0.0

    loss_fn = loss_func or F.cross_entropy
    if temperature is None:
        temperature = DEFAULT_SCALE_TRANSFER_TEMPERATURE
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    reduction = str(reduction).strip().lower()
    if reduction not in {"mean", "sum"}:
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")

    teacher_parts = list(teacher_slices)
    student_parts = list(student_slices)
    for idx, (teacher_slice, student_slice) in enumerate(zip(teacher_parts, student_parts)):
        if teacher_slice.shape != student_slice.shape:
            raise ValueError(
                f"scale {idx}: teacher shape {tuple(teacher_slice.shape)} != "
                f"student shape {tuple(student_slice.shape)}"
            )
    if normalize_full:
        teacher_full = torch.cat(teacher_parts, dim=1)
        student_full = torch.cat(student_parts, dim=1)
        teacher_full = F.normalize(teacher_full, dim=1)
        student_full = F.normalize(student_full, dim=1)
        teacher_parts = []
        student_parts = []
        offset = 0
        for teacher_slice in teacher_slices:
            width = int(teacher_slice.shape[1])
            end = offset + width
            teacher_parts.append(teacher_full[:, offset:end])
            student_parts.append(student_full[:, offset:end])
            offset = end

    weights = _resolve_scale_weight_tensor(
        scale_weights,
        len(teacher_parts),
        reference.device,
        reference.dtype,
    )
    per_scale = []
    for idx, (teacher_slice, student_slice) in enumerate(zip(teacher_parts, student_parts)):
        forward = scale_contrastive_loss(
            teacher_slice,
            student_slice,
            loss_fn,
            float(temperature),
            weight=float(weights[idx].item()),
        )
        if symmetric:
            reverse = scale_contrastive_loss(
                student_slice,
                teacher_slice,
                loss_fn,
                float(temperature),
                weight=float(weights[idx].item()),
            )
            forward = 0.5 * (forward + reverse)
        per_scale.append(forward)

    stacked = torch.stack(per_scale).sum()
    if reduction == "mean":
        denom = float(weights.sum().item())
        if denom <= 0.0:
            denom = float(len(per_scale))
        stacked = stacked / denom
    return stacked * float(weight)


def scale_transfer_loss_from_features(
    teacher_features: torch.Tensor,
    student_features: torch.Tensor,
    *,
    loss_func=None,
    temperature: float = DEFAULT_SCALE_TRANSFER_TEMPERATURE,
    weight: float = 1.0,
    reduction: str = DEFAULT_SCALE_TRANSFER_REDUCTION,
    scale_weights: Optional[Sequence[float]] = None,
    shapelets_size_and_len: Optional[Mapping[int, int] | Sequence[int]] = None,
    scale_dims: Optional[Sequence[int]] = None,
    num_scales: Optional[int] = None,
    normalize_full: bool = True,
    symmetric: bool = DEFAULT_SCALE_TRANSFER_SYMMETRIC,
) -> torch.Tensor:
    """Per-scale InfoNCE between full shapelet feature vectors.

    ``teacher_features`` and ``student_features`` are shaped ``[B, D]``.
    When ``normalize_full`` is true, each full vector is L2-normalized before
    slicing, matching FedCSL's representation used by ``scale_contrastive_loss``.
    """
    if teacher_features.shape != student_features.shape:
        raise ValueError(
            f"teacher shape {tuple(teacher_features.shape)} != "
            f"student shape {tuple(student_features.shape)}"
        )
    if teacher_features.ndim != 2:
        raise ValueError(
            f"expected 2D features [B, D], got {tuple(teacher_features.shape)}"
        )

    dims = _resolve_scale_dims(
        int(teacher_features.shape[1]),
        shapelets_size_and_len=shapelets_size_and_len,
        scale_dims=scale_dims,
        num_scales=num_scales,
    )
    if teacher_features.shape[0] <= 1:
        return student_features.sum() * 0.0

    teacher_slices = []
    student_slices = []
    offset = 0
    for dim in dims:
        end = offset + dim
        teacher_slices.append(teacher_features[:, offset:end])
        student_slices.append(student_features[:, offset:end])
        offset = end
    return scale_transfer_loss_from_slices(
        teacher_slices,
        student_slices,
        loss_func=loss_func,
        temperature=temperature,
        weight=weight,
        reduction=reduction,
        scale_weights=scale_weights,
        normalize_full=normalize_full,
        symmetric=symmetric,
    )


def shapelets_size_and_len_from_model(model: torch.nn.Module) -> Optional[Any]:
    """Best-effort lookup of shapelet scale dims on wrapped/raw encoders."""
    for candidate in (
        model,
        getattr(model, "encoder", None),
        getattr(model, "target_encoder", None),
        getattr(model, "model", None),
    ):
        if candidate is not None and hasattr(candidate, "shapelets_size_and_len"):
            return getattr(candidate, "shapelets_size_and_len")
    return None


def forward_shapelet_features(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return full ``[B, D]`` shapelet features for wrappers and raw encoders."""
    if hasattr(model, "get_last_features"):
        return model.get_last_features(x)
    for attr in ("encoder", "target_encoder", "model"):
        child = getattr(model, attr, None)
        if child is not None and child is not model:
            return forward_shapelet_features(child, x)
    return model(x, optimize=None, masking=False)


def scale_transfer_loss_from_models(
    teacher_model: torch.nn.Module,
    student_model: torch.nn.Module,
    x_teacher: torch.Tensor,
    x_student: torch.Tensor,
    *,
    shapelets_size_and_len: Optional[Mapping[int, int] | Sequence[int]] = None,
    loss_func=None,
    temperature: float = DEFAULT_SCALE_TRANSFER_TEMPERATURE,
    weight: float = 1.0,
    reduction: str = DEFAULT_SCALE_TRANSFER_REDUCTION,
    scale_weights: Optional[Sequence[float]] = None,
    normalize_full: bool = True,
    symmetric: bool = DEFAULT_SCALE_TRANSFER_SYMMETRIC,
) -> torch.Tensor:
    """Per-scale InfoNCE between a frozen teacher model and student model."""
    if shapelets_size_and_len is None:
        shapelets_size_and_len = shapelets_size_and_len_from_model(student_model)
    if shapelets_size_and_len is None:
        shapelets_size_and_len = shapelets_size_and_len_from_model(teacher_model)
    if shapelets_size_and_len is None:
        raise ValueError(
            "scale transfer requires a shapelet encoder exposing "
            "shapelets_size_and_len (PatchTST/Transformer encoders are unsupported)"
        )
    with torch.no_grad():
        teacher_features = forward_shapelet_features(teacher_model, x_teacher)
    student_features = forward_shapelet_features(student_model, x_student)
    return scale_transfer_loss_from_features(
        teacher_features,
        student_features,
        loss_func=loss_func,
        temperature=temperature,
        weight=weight,
        reduction=reduction,
        scale_weights=scale_weights,
        shapelets_size_and_len=shapelets_size_and_len,
        normalize_full=normalize_full,
        symmetric=symmetric,
    )


__all__ = [
    "DEFAULT_SCALE_TRANSFER_WEIGHT",
    "DEFAULT_SCALE_TRANSFER_REDUCTION",
    "DEFAULT_SCALE_TRANSFER_TEMPERATURE",
    "DEFAULT_SCALE_TRANSFER_SYMMETRIC",
    "get_scale_transfer_config",
    "is_scale_transfer_enabled",
    "forward_shapelet_features",
    "scale_transfer_loss_from_slices",
    "scale_transfer_loss_from_features",
    "scale_transfer_loss_from_models",
    "shapelets_size_and_len_from_model",
]
