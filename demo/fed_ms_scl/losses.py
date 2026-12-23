# -*- coding: utf-8 -*-
"""Demo implementations of the five Fed-MS-SCL losses (see docs/ai给出的联邦损失方案.MD).

All losses operate on already-encoded, L2-normalized joint embeddings that are
sliced into per-scale blocks. They are intended for FedAvg (full scales) demos
and do not touch the formal SCALA / SCAP training path.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


LOSSES = ("mirc", "fpdc", "mcpc", "fcsc", "mscc")


def split_scales(z: torch.Tensor, n_scales: int, slots: int) -> list[torch.Tensor]:
    """z: (B, n_scales * slots) -> list of (B, slots)."""
    out = []
    for r in range(n_scales):
        out.append(z[:, r * slots : (r + 1) * slots])
    return out


def _cos_sim(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (a * b).sum(dim=-1).clamp(-1.0, 1.0)


def loss_mirc(
    z_q: torch.Tensor,
    z_k: torch.Tensor,
    n_scales: int,
    slots: int,
) -> torch.Tensor:
    """Multi-Scale Intra-instance Relational Contrast.

    Keep cross-scale cosine relations stable across two augmentations.
    """
    if n_scales < 2:
        return z_q.new_zeros(())
    sq = split_scales(z_q, n_scales, slots)
    sk = split_scales(z_k, n_scales, slots)
    loss = z_q.new_zeros(())
    n_pairs = 0
    for r in range(n_scales):
        for s in range(r + 1, n_scales):
            gq = _cos_sim(sq[r], sq[s])
            gk = _cos_sim(sk[r], sk[s])
            loss = loss + F.mse_loss(gq, gk)
            n_pairs += 1
    return loss / max(n_pairs, 1)


def loss_fpdc(
    z_local: torch.Tensor,
    z_global: torch.Tensor,
    prototypes: torch.Tensor,
    n_scales: int,
    slots: int,
    tau: float = 0.2,
    tau_g: float = 0.1,
) -> torch.Tensor:
    """Federated Prototype Distribution Contrast.

    prototypes: (n_scales, K, slots) — per-scale prototype bank.
    Match soft assignment of local features to that of stop-grad global features.
    """
    if prototypes is None or n_scales < 1:
        return z_local.new_zeros(())
    sl = split_scales(z_local, n_scales, slots)
    sg = split_scales(z_global.detach(), n_scales, slots)
    loss = z_local.new_zeros(())
    for r in range(n_scales):
        P = F.normalize(prototypes[r], dim=-1)  # (K, D)
        zl = F.normalize(sl[r], dim=-1)
        zg = F.normalize(sg[r], dim=-1)
        logits_l = zl @ P.t() / tau
        logits_g = zg @ P.t() / tau_g
        q_l = F.log_softmax(logits_l, dim=-1)
        q_g = F.softmax(logits_g, dim=-1)
        loss = loss + F.kl_div(q_l, q_g, reduction="batchmean")
    return loss / n_scales


@torch.no_grad()
def update_prototypes(
    prototypes: torch.Tensor,
    z: torch.Tensor,
    n_scales: int,
    slots: int,
    momentum: float = 0.9,
) -> torch.Tensor:
    """EMA-update prototypes toward batch cluster means (k-means-lite: use top-K slices)."""
    scales = split_scales(z.detach(), n_scales, slots)
    K = prototypes.shape[1]
    for r, zr in enumerate(scales):
        zr = F.normalize(zr, dim=-1)
        # Assign each sample to nearest prototype, then average
        P = F.normalize(prototypes[r], dim=-1)
        assign = (zr @ P.t()).argmax(dim=-1)  # (B,)
        for j in range(K):
            mask = assign == j
            if mask.any():
                mean = zr[mask].mean(dim=0)
                prototypes[r, j].mul_(momentum).add_(mean, alpha=1.0 - momentum)
                prototypes[r, j].copy_(F.normalize(prototypes[r, j], dim=0))
    return prototypes


def loss_mcpc(
    z: torch.Tensor,
    n_scales: int,
    slots: int,
    head: nn.Module,
    mask_ratio: float = 0.25,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Masked Cross-Scale Predictive Contrast.

    Randomly mask ~mask_ratio of scales; predict masked blocks from the mean of
    visible scales (+ scale id embedding inside ``head``).
    """
    if n_scales < 2:
        return z.new_zeros(())
    scales = split_scales(z, n_scales, slots)
    B = z.shape[0]
    device = z.device
    n_mask = max(1, int(round(n_scales * mask_ratio)))
    # same mask indices for the whole batch (simpler / stable)
    mask_idx = torch.randperm(n_scales, device=device, generator=generator)[:n_mask]
    visible = [i for i in range(n_scales) if i not in set(mask_idx.tolist())]
    if not visible:
        return z.new_zeros(())
    ctx = torch.stack([scales[i] for i in visible], dim=0).mean(dim=0)  # (B, D)
    loss = z.new_zeros(())
    for r in mask_idx.tolist():
        # head input: concat(context, one-hot scale id)
        oh = torch.zeros(B, n_scales, device=device, dtype=z.dtype)
        oh[:, r] = 1.0
        pred = head(torch.cat([ctx, oh], dim=-1))
        tgt = scales[r].detach()
        loss = loss + F.mse_loss(pred, tgt)
    return loss / len(mask_idx)


def loss_fcsc(
    z_local: torch.Tensor,
    n_scales: int,
    slots: int,
    global_cooc: torch.Tensor,
    beta: float = 5.0,
) -> torch.Tensor:
    """Federated Cross-Scale Soft Co-occurrence Contrast.

    Soft activation a=exp(-beta * (1-cos)) on scale-mean features; match batch
    co-occurrence to EMA global matrix.
    """
    if n_scales < 2 or global_cooc is None:
        return z_local.new_zeros(())
    scales = split_scales(z_local, n_scales, slots)
    # reduce each scale to a scalar activation per sample via mean abs
    acts = []
    for zr in scales:
        # use L2 norm as soft "distance response" proxy → higher = stronger
        a = torch.exp(-beta * (1.0 - zr.norm(dim=-1).clamp(0, 2) / 2.0))
        acts.append(a)
    A = torch.stack(acts, dim=1)  # (B, R)
    # batch co-occurrence (R, R)
    C = (A.t() @ A) / max(A.shape[0], 1)
    # normalize like correlation
    d = torch.sqrt(torch.diag(C).clamp_min(1e-8))
    C_hat = C / (d[:, None] * d[None, :] + 1e-8)
    G = global_cooc
    # confidence = |G|
    w = G.abs().clamp(0, 1)
    return ((w * (C_hat - G.detach()) ** 2).sum()) / (w.sum() + 1e-8)


@torch.no_grad()
def update_cooc(
    global_cooc: torch.Tensor,
    z: torch.Tensor,
    n_scales: int,
    slots: int,
    momentum: float = 0.9,
    beta: float = 5.0,
) -> torch.Tensor:
    scales = split_scales(z.detach(), n_scales, slots)
    acts = []
    for zr in scales:
        a = torch.exp(-beta * (1.0 - zr.norm(dim=-1).clamp(0, 2) / 2.0))
        acts.append(a)
    A = torch.stack(acts, dim=1)
    C = (A.t() @ A) / max(A.shape[0], 1)
    d = torch.sqrt(torch.diag(C).clamp_min(1e-8))
    C_hat = C / (d[:, None] * d[None, :] + 1e-8)
    global_cooc.mul_(momentum).add_(C_hat, alpha=1.0 - momentum)
    return global_cooc


def loss_mscc(
    z: torch.Tensor,
    n_scales: int,
    slots: int,
    rho_near: float = 0.7,
    rho_far: float = 0.3,
) -> torch.Tensor:
    """Multi-Scale Complementarity Contrast.

    Penalize pairwise scale correlations above a distance-adaptive ceiling.
    """
    if n_scales < 2:
        return z.new_zeros(())
    scales = [F.normalize(s, dim=-1) for s in split_scales(z, n_scales, slots)]
    loss = z.new_zeros(())
    n_pairs = 0
    for r in range(n_scales):
        for s in range(r + 1, n_scales):
            # sample-wise cosine then mean → proxy correlation
            corr = _cos_sim(scales[r], scales[s]).mean()
            dist = abs(r - s) / max(n_scales - 1, 1)
            rho = rho_near * (1.0 - dist) + rho_far * dist
            loss = loss + F.relu(corr - rho) ** 2
            n_pairs += 1
    return loss / max(n_pairs, 1)


def ensure_state(
    trainer,
    name: str,
    n_scales: int,
    slots: int,
    device: torch.device,
    n_proto: int = 4,
) -> None:
    """Lazy-init only the state needed by ``name`` without advancing global RNG."""
    generator = getattr(trainer, "_demo_generator", None)
    if generator is None or generator.device != device:
        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        trainer._demo_generator = generator

    if name == "fpdc" and not hasattr(trainer, "_demo_prototypes"):
        trainer._demo_prototypes = torch.randn(
            n_scales, n_proto, slots, device=device, generator=generator
        )
        trainer._demo_prototypes = F.normalize(trainer._demo_prototypes, dim=-1)

    if name == "fcsc" and not hasattr(trainer, "_demo_cooc"):
        trainer._demo_cooc = torch.eye(n_scales, device=device)

    if name == "mcpc" and not hasattr(trainer, "_demo_mcpc_head"):
        # Keep head initialization isolated from the shared training RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            head = nn.Sequential(
                nn.Linear(slots + n_scales, slots),
                nn.ReLU(inplace=True),
                nn.Linear(slots, slots),
            ).to(device)
        trainer._demo_mcpc_head = head


def _ensure_params_in_optimizer(trainer, module: nn.Module) -> None:
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is None:
        return
    existing = {id(p) for group in optimizer.param_groups for p in group["params"]}
    missing = [p for p in module.parameters() if id(p) not in existing]
    if missing:
        optimizer.add_param_group({"params": missing})


def compute_demo_loss(
    name: str,
    trainer,
    z_q: torch.Tensor,
    z_k: torch.Tensor,
    z_g: Optional[torch.Tensor],
    n_scales: int,
    slots: int,
    weight: float = 1.0,
) -> torch.Tensor:
    name = name.lower().strip()
    ensure_state(trainer, name, n_scales, slots, z_q.device)
    if name == "mirc":
        return weight * loss_mirc(z_q, z_k, n_scales, slots)
    if name == "fpdc":
        if z_g is None:
            return z_q.new_zeros(())
        update_prototypes(trainer._demo_prototypes, z_g, n_scales, slots)
        return weight * loss_fpdc(z_q, z_g, trainer._demo_prototypes, n_scales, slots)
    if name == "mcpc":
        _ensure_params_in_optimizer(trainer, trainer._demo_mcpc_head)
        return weight * loss_mcpc(
            z_q, n_scales, slots, trainer._demo_mcpc_head,
            generator=trainer._demo_generator,
        )
    if name == "fcsc":
        update_cooc(trainer._demo_cooc, z_g if z_g is not None else z_q, n_scales, slots)
        return weight * loss_fcsc(z_q, n_scales, slots, trainer._demo_cooc)
    if name == "mscc":
        return weight * loss_mscc(z_q, n_scales, slots)
    raise ValueError(f"unknown demo loss: {name}")
