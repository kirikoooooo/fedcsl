# -*- coding: utf-8 -*-
"""多尺度对比学习 (UseScaleCL)。

对应 FedCSL 原 ``update_CL`` 中 (对每个 scale 分片调用)::

    if config["ablation"]["UseScaleCL"]:
        loss_global_CLKD_mutiscale += self.loss_func(logits_g, labels_g) * precisions[length_i]

其中 ``logits_g`` 用全局分片 ``q_g[i]`` 与本地分片 ``k[i]`` 构造。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from .primitives import infonce_labels, infonce_logits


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


def get_scale_cl_config(config: Optional[Mapping[str, Any]]) -> dict:
    """Parse optional SCALA negative-pool settings.

    ``scale_cl.cross_scale_negatives`` adds features from every other length
    scale to the per-scale InfoNCE negative pool. ``include_same_sample``
    controls whether the other-scale features of the anchor's own sample are
    also used as cross-scale negatives.
    """
    cfg_map = config or {}
    raw = cfg_map.get("scale_cl") or {}
    if not isinstance(raw, Mapping):
        raw = {}
    ablation = cfg_map.get("ablation") or {}
    if not isinstance(ablation, Mapping):
        ablation = {}
    cross_scale = raw.get(
        "cross_scale_negatives",
        ablation.get("UseCrossScaleNegatives", False),
    )
    cross_scale_pos = raw.get(
        "cross_scale_positives",
        ablation.get("UseCrossScalePositives", False),
    )
    mode = str(raw.get("cross_scale_mode", "") or "").strip().lower()
    if mode in {"negative", "negatives", "neg"}:
        cross_scale, cross_scale_pos = True, False
    elif mode in {"positive", "positives", "pos"}:
        cross_scale, cross_scale_pos = False, True
    elif mode in {"none", "off", "disabled"}:
        cross_scale, cross_scale_pos = False, False
    elif mode not in {"", "auto"}:
        raise ValueError(f"unknown scale_cl.cross_scale_mode: {mode!r}")
    neg_enabled = _as_bool(cross_scale, False)
    pos_enabled = _as_bool(cross_scale_pos, False)
    if neg_enabled and pos_enabled:
        raise ValueError(
            "scale_cl.cross_scale_negatives and scale_cl.cross_scale_positives "
            "are mutually exclusive"
        )
    return {
        "cross_scale_negatives": neg_enabled,
        "cross_scale_positives": pos_enabled,
        "include_same_sample": _as_bool(raw.get("include_same_sample", True), True),
    }


def scale_contrastive_loss(
    qi_g: torch.Tensor,
    ki: torch.Tensor,
    loss_func,
    temperature: float,
    weight: float = 1.0,
) -> torch.Tensor:
    logits = infonce_logits(qi_g, ki, temperature)
    labels = infonce_labels(qi_g.shape[0], qi_g.device)
    return loss_func(logits, labels) * float(weight)


def cross_scale_contrastive_loss(
    teacher_scale_features: Sequence[torch.Tensor],
    student_scale_features: Sequence[torch.Tensor],
    loss_func,
    temperature: float,
    weights: Optional[Sequence[float]] = None,
    include_same_sample: bool = True,
) -> torch.Tensor:
    """SCALA InfoNCE with a shared negative pool across length scales.

    ``teacher_scale_features[r]`` and ``student_scale_features[r]`` have shape
    ``[B, D_r]``. Every query at scale ``r`` uses its same-scale student as the
    positive and all other student features in the pool as negatives. The pool
    contains all samples at scale ``r`` plus all samples at every other scale
    (optionally excluding the same sample's other-scale features).
    """
    if len(teacher_scale_features) != len(student_scale_features):
        raise ValueError(
            "teacher and student must have the same number of scales, got "
            f"{len(teacher_scale_features)} and {len(student_scale_features)}"
        )
    if not teacher_scale_features:
        raise ValueError("cross_scale_contrastive_loss requires at least one scale")

    batch_size = int(teacher_scale_features[0].shape[0])
    if batch_size != int(student_scale_features[0].shape[0]):
        raise ValueError("teacher and student batch sizes differ")
    for scale_idx, (teacher, student) in enumerate(
        zip(teacher_scale_features, student_scale_features)
    ):
        if teacher.ndim != 2 or student.ndim != 2:
            raise ValueError(f"scale {scale_idx} features must be 2D tensors")
        if int(teacher.shape[0]) != batch_size or int(student.shape[0]) != batch_size:
            raise ValueError(f"scale {scale_idx} batch size mismatch")

    num_scales = len(teacher_scale_features)
    if weights is None:
        scale_weights = [1.0] * num_scales
    else:
        if len(weights) != num_scales:
            raise ValueError(
                f"expected {num_scales} scale weights, got {len(weights)}"
            )
        scale_weights = [float(weight) for weight in weights]

    max_width = max(
        max(int(feature.shape[1]) for feature in teacher_scale_features),
        max(int(feature.shape[1]) for feature in student_scale_features),
    )

    def _normalize_and_pad(features: Sequence[torch.Tensor]) -> torch.Tensor:
        padded = [
            F.pad(feature, (0, max_width - int(feature.shape[1])))
            for feature in features
        ]
        stacked = torch.stack(padded, dim=0)
        return F.normalize(stacked, dim=2)

    teacher = _normalize_and_pad(teacher_scale_features)
    student = _normalize_and_pad(student_scale_features)
    pool_size = num_scales * batch_size

    teacher_flat = teacher.reshape(pool_size, max_width)
    student_flat = student.reshape(pool_size, max_width)
    logits = torch.matmul(teacher_flat, student_flat.t()) / float(temperature)

    if not include_same_sample and num_scales > 1:
        row_ids = torch.arange(pool_size, device=logits.device)
        row_scale = row_ids // batch_size
        row_sample = row_ids % batch_size
        cross_scale_same_sample = (
            (row_scale.unsqueeze(1) != row_scale.unsqueeze(0))
            & (row_sample.unsqueeze(1) == row_sample.unsqueeze(0))
        )
        logits = logits.masked_fill(
            cross_scale_same_sample,
            torch.finfo(logits.dtype).min,
        )

    labels = torch.arange(pool_size, dtype=torch.long, device=logits.device)
    loss = logits.new_zeros(())
    for scale_idx in range(num_scales):
        start = scale_idx * batch_size
        end = start + batch_size
        loss = loss + scale_weights[scale_idx] * loss_func(
            logits[start:end],
            labels[start:end],
        )
    return loss


def cross_scale_positive_contrastive_loss(
    teacher_scale_features: Sequence[torch.Tensor],
    student_scale_features: Sequence[torch.Tensor],
    loss_func,
    temperature: float,
    weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """SCALA InfoNCE treating all scales of the same sample as positives.

    For each teacher feature ``(scale r, sample i)``, every student feature
    ``(scale s, sample i)`` is a positive and all features of other samples
    (at any scale) are negatives. This is a multi-positive InfoNCE / SupCon
    objective over a shared cross-scale feature pool.
    """
    if len(teacher_scale_features) != len(student_scale_features):
        raise ValueError(
            "teacher and student must have the same number of scales, got "
            f"{len(teacher_scale_features)} and {len(student_scale_features)}"
        )
    if not teacher_scale_features:
        raise ValueError("cross_scale_positive_contrastive_loss requires at least one scale")

    batch_size = int(teacher_scale_features[0].shape[0])
    if batch_size != int(student_scale_features[0].shape[0]):
        raise ValueError("teacher and student batch sizes differ")
    for scale_idx, (teacher, student) in enumerate(
        zip(teacher_scale_features, student_scale_features)
    ):
        if teacher.ndim != 2 or student.ndim != 2:
            raise ValueError(f"scale {scale_idx} features must be 2D tensors")
        if int(teacher.shape[0]) != batch_size or int(student.shape[0]) != batch_size:
            raise ValueError(f"scale {scale_idx} batch size mismatch")

    num_scales = len(teacher_scale_features)
    if weights is None:
        scale_weights = [1.0] * num_scales
    else:
        if len(weights) != num_scales:
            raise ValueError(
                f"expected {num_scales} scale weights, got {len(weights)}"
            )
        scale_weights = [float(weight) for weight in weights]

    max_width = max(
        max(int(feature.shape[1]) for feature in teacher_scale_features),
        max(int(feature.shape[1]) for feature in student_scale_features),
    )

    def _normalize_and_pad(features: Sequence[torch.Tensor]) -> torch.Tensor:
        padded = [
            F.pad(feature, (0, max_width - int(feature.shape[1])))
            for feature in features
        ]
        stacked = torch.stack(padded, dim=0)
        return F.normalize(stacked, dim=2)

    teacher = _normalize_and_pad(teacher_scale_features)
    student = _normalize_and_pad(student_scale_features)
    pool_size = num_scales * batch_size
    teacher_flat = teacher.reshape(pool_size, max_width)
    student_flat = student.reshape(pool_size, max_width)
    logits = torch.matmul(teacher_flat, student_flat.t()) / float(temperature)

    if num_scales == 1 and float(scale_weights[0]) == 1.0:
        labels = torch.arange(batch_size, dtype=torch.long, device=logits.device)
        return loss_func(logits, labels)

    sample_ids = torch.arange(pool_size, device=logits.device) % batch_size
    positive_mask = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
    positive_float = positive_mask.to(dtype=logits.dtype)
    positive_counts = positive_float.sum(dim=1).clamp_min(1.0)
    positive_logits = (logits * positive_float).sum(dim=1) / positive_counts
    per_row = torch.logsumexp(logits, dim=1) - positive_logits

    loss = logits.new_zeros(())
    for scale_idx in range(num_scales):
        start = scale_idx * batch_size
        end = start + batch_size
        loss = loss + scale_weights[scale_idx] * per_row[start:end].mean()
    return loss


__all__ = [
    "scale_contrastive_loss",
    "cross_scale_contrastive_loss",
    "cross_scale_positive_contrastive_loss",
    "get_scale_cl_config",
]
