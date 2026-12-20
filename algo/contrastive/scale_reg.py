# -*- coding: utf-8 -*-
"""Global feature-mean regularization for multi-scale representations."""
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


def get_scale_reg_config(config: Optional[Mapping[str, Any]]) -> dict:
    """Parse the optional global scale-direction diversity regularizer."""
    cfg_map = config or {}
    raw = cfg_map.get("scale_reg") or {}
    if not isinstance(raw, Mapping):
        raw = {}
    ablation = cfg_map.get("ablation") or {}
    if not isinstance(ablation, Mapping):
        ablation = {}
    params = (cfg_map.get("model") or {}).get("params") or {}
    if not isinstance(params, Mapping):
        params = {}
    enabled = raw.get(
        "global_direction_diversity",
        ablation.get("UseGlobalDirectionDiversity", False),
    )
    weight = raw.get("weight", params.get("loss_scale_reg_weight", 0.1))
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        weight = 0.1
    if not torch.isfinite(torch.tensor(weight)):
        weight = 0.1
    return {
        "enabled": _as_bool(enabled, False),
        "weight": max(0.0, float(weight)),
    }


def global_direction_diversity_loss(
    local_scale_features: Sequence[torch.Tensor],
    teacher_scale_features: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Penalize shared update directions across scales relative to the global model.

    For each scale ``r``, features are L2-normalized and averaged over the batch
    to obtain the local and global-teacher feature means ``mu_local[r]`` and
    ``mu_teacher[r]``. Their normalized difference

        d_r = normalize(mu_local[r] - mu_teacher[r])

    is the direction in which scale ``r`` moves relative to the global model.
    The loss is the mean squared cosine similarity over all scale pairs
    ``r < s``, so minimizing it encourages scales to learn different directions.
    """
    if len(local_scale_features) != len(teacher_scale_features):
        raise ValueError(
            "local and teacher must have the same number of scales, got "
            f"{len(local_scale_features)} and {len(teacher_scale_features)}"
        )
    num_scales = len(local_scale_features)
    if num_scales < 2:
        device = local_scale_features[0].device if local_scale_features else torch.device("cpu")
        return torch.zeros((), device=device)

    batch_size = int(local_scale_features[0].shape[0])
    if batch_size != int(teacher_scale_features[0].shape[0]):
        raise ValueError("local and teacher batch sizes differ")
    for scale_idx, (local, teacher) in enumerate(
        zip(local_scale_features, teacher_scale_features)
    ):
        if local.ndim != 2 or teacher.ndim != 2:
            raise ValueError(f"scale {scale_idx} features must be 2D tensors")
        if int(local.shape[0]) != batch_size or int(teacher.shape[0]) != batch_size:
            raise ValueError(f"scale {scale_idx} batch size mismatch")
        if int(local.shape[1]) != int(teacher.shape[1]):
            raise ValueError(
                f"scale {scale_idx} local/teacher feature widths differ: "
                f"{int(local.shape[1])} vs {int(teacher.shape[1])}"
            )

    max_width = max(int(feature.shape[1]) for feature in local_scale_features)
    local_means = []
    teacher_means = []
    for local, teacher in zip(local_scale_features, teacher_scale_features):
        width = int(local.shape[1])
        pad = max_width - width
        local_norm = F.normalize(local, dim=1, eps=eps)
        teacher_norm = F.normalize(teacher, dim=1, eps=eps)
        local_mean = local_norm.mean(dim=0)
        teacher_mean = teacher_norm.mean(dim=0)
        if pad > 0:
            local_mean = F.pad(local_mean, (0, pad))
            teacher_mean = F.pad(teacher_mean, (0, pad))
        local_means.append(local_mean)
        teacher_means.append(teacher_mean)

    local_means_t = torch.stack(local_means, dim=0)
    teacher_means_t = torch.stack(teacher_means, dim=0)
    directions = F.normalize(local_means_t - teacher_means_t, dim=1, eps=eps)
    sim = torch.matmul(directions, directions.t())
    off_diag = ~torch.eye(num_scales, dtype=torch.bool, device=sim.device)
    return sim[off_diag].square().mean()


__all__ = [
    "get_scale_reg_config",
    "global_direction_diversity_loss",
]
