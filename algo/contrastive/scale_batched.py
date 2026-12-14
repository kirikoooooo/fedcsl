# -*- coding: utf-8 -*-
"""多尺度损失批量化：把 R 次 [B,D] 小矩阵合成 [R,B,D] / bmm。

数值目标与逐尺度 ``local_infonce_loss`` / ``scale_contrastive_loss`` /
``scale_distill_loss`` 一致（允许浮点误差 ~1e-5 相对）。
不改变前向图语义：每个尺度内部仍做独立 InfoNCE / KL。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _as_scale_stack(feat: torch.Tensor, num_scales: int) -> torch.Tensor:
    """[B, R*D] -> [R, B, D] contiguous view."""
    b, dim = feat.shape
    if dim % num_scales != 0:
        raise ValueError(f"feat dim {dim} not divisible by num_scales={num_scales}")
    d = dim // num_scales
    return feat.view(b, num_scales, d).permute(1, 0, 2).contiguous()


def _weighted_ce_from_logits(
    logits: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """logits [R,B,B], weights [R] -> sum_r w_r * CE(logits[r])."""
    r, b, _ = logits.shape
    labels = torch.arange(b, device=logits.device, dtype=torch.long)
    # reduction='none' → [R*B]，再按尺度取 batch mean，与 CrossEntropyLoss(mean) 一致
    ce = F.cross_entropy(
        logits.reshape(r * b, b),
        labels.repeat(r),
        reduction="none",
    ).view(r, b).mean(dim=1)
    return (ce * weights).sum()


def batched_scale_local_infonce(
    q: torch.Tensor,
    k: torch.Tensor,
    num_scales: int,
    temperature: float,
    weights: torch.Tensor,
) -> torch.Tensor:
    """逐尺度本地 InfoNCE 的批量化；weights [R]。"""
    q_s = _as_scale_stack(q, num_scales)
    k_s = _as_scale_stack(k, num_scales)
    qn = F.normalize(q_s, dim=2)
    kn = F.normalize(k_s, dim=2)
    logits = torch.bmm(qn, kn.transpose(1, 2)) / temperature
    return _weighted_ce_from_logits(logits, weights)


def batched_scale_contrastive(
    q_g: torch.Tensor,
    k: torch.Tensor,
    num_scales: int,
    temperature: float,
    weights: torch.Tensor,
) -> torch.Tensor:
    """逐尺度 ScaleCL（教师 q_g 分片 vs 本地 k 分片）。"""
    qg_s = _as_scale_stack(q_g, num_scales)
    k_s = _as_scale_stack(k, num_scales)
    qn = F.normalize(qg_s, dim=2)
    kn = F.normalize(k_s, dim=2)
    logits = torch.bmm(qn, kn.transpose(1, 2)) / temperature
    return _weighted_ce_from_logits(logits, weights)


def _batched_direct_kl(x1: torch.Tensor, x2: torch.Tensor, t: float = 0.1) -> torch.Tensor:
    """x1/x2: [R,B,D] → per-scale KL [R]，对齐 ``direct_kl_loss`` 的 batchmean。"""
    x1n = F.normalize(x1, dim=2)
    x2n = F.normalize(x2, dim=2)
    sim1 = torch.bmm(x1n, x1n.transpose(1, 2))
    sim2 = torch.bmm(x2n, x2n.transpose(1, 2))
    log_p = F.log_softmax(sim1 / t, dim=2)
    p = F.softmax(sim2 / t, dim=2)
    # batchmean on [B,B] ≡ sum(none)/B；此处对每个尺度独立
    return F.kl_div(log_p, p, reduction="none").sum(dim=2).mean(dim=1)


def batched_scale_distill(
    q_g: torch.Tensor,
    q: torch.Tensor,
    k_g: torch.Tensor,
    k: torch.Tensor,
    num_scales: int,
    weights: torch.Tensor,
    zeta: float,
    t: float = 0.1,
) -> torch.Tensor:
    """逐尺度 ScaleKD 批量化。"""
    qg_s = _as_scale_stack(q_g, num_scales)
    q_s = _as_scale_stack(q, num_scales)
    kg_s = _as_scale_stack(k_g, num_scales)
    k_s = _as_scale_stack(k, num_scales)
    kl_q = _batched_direct_kl(qg_s, q_s, t=t)
    kl_k = _batched_direct_kl(kg_s, k_s, t=t)
    return (kl_q * weights * float(zeta) + kl_k * weights).sum()


__all__ = [
    "batched_scale_local_infonce",
    "batched_scale_contrastive",
    "batched_scale_distill",
]
