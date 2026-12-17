"""Loss helpers for **paper FedSSL** baselines.

Sources (see docs/fedssl_methods_sources.md):
- EasyFL FedSSL: FedSimCLR / FedMoCo / FedSimSiam
- FedX ECCV'22: nt_xent + js relational KD (Sungwon-Han/FEDX)
- Orchestra ICML'22 SpecLoss baseline (spectral contrastive)
- FedCA FITEE'23: dictionary negatives (+ alignment to global)
- FedProtoCL (FedX paper unsupervised prototype contrastive baseline)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """FedSimCLR local contrastive loss (EasyFL FedSSL / FedX FedSimCLR)."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    reps = torch.cat([z1, z2], dim=0)
    logits = reps @ reps.T / max(temperature, 1e-8)
    n = z1.size(0)
    mask = torch.eye(2 * n, device=z1.device, dtype=torch.bool)
    logits = logits.masked_fill(mask, -1e9)
    labels = torch.cat(
        [torch.arange(n, device=z1.device) + n, torch.arange(n, device=z1.device)],
        dim=0,
    )
    return F.cross_entropy(logits, labels)


def moco_info_nce(
    q: torch.Tensor,
    k: torch.Tensor,
    queue: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """FedMoCo / FedMoCoV2 local loss (EasyFL FedSSL)."""
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)
    queue = F.normalize(queue, dim=1)
    l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
    l_neg = q @ queue.T
    logits = torch.cat([l_pos, l_neg], dim=1) / max(temperature, 1e-8)
    labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, labels)


def simsiam_loss(p1: torch.Tensor, p2: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """FedSimSiam local loss (EasyFL FedSSL)."""

    def D(p, z):
        p = F.normalize(p, dim=1)
        z = F.normalize(z.detach(), dim=1)
        return -(p * z).sum(dim=1).mean()

    return 0.5 * (D(p1, z2) + D(p2, z1))


def fedx_nt_xent(x1: torch.Tensor, x2: torch.Tensor, t: float = 0.1) -> torch.Tensor:
    """FedX official nt_xent (Sungwon-Han/FEDX/losses.py)."""
    x1 = F.normalize(x1, dim=1)
    x2 = F.normalize(x2, dim=1)
    batch_size = x1.size(0)
    out = torch.cat([x1, x2], dim=0)
    sim_matrix = torch.exp(torch.mm(out, out.t().contiguous()) / max(t, 1e-8))
    mask = (torch.ones_like(sim_matrix) - torch.eye(2 * batch_size, device=sim_matrix.device)).bool()
    sim_matrix = sim_matrix.masked_select(mask).view(2 * batch_size, -1)
    pos_sim = torch.exp(torch.sum(x1 * x2, dim=-1) / max(t, 1e-8))
    pos_sim = torch.cat([pos_sim, pos_sim], dim=0)
    return (-torch.log(pos_sim / sim_matrix.sum(dim=-1))).mean()


def fedx_js_loss(
    x1: torch.Tensor,
    x2: torch.Tensor,
    xa: torch.Tensor,
    t: float = 0.1,
    t2: float = 0.01,
) -> torch.Tensor:
    """FedX relational JS/KL loss (Sungwon-Han/FEDX/losses.py)."""
    pred_sim1 = torch.mm(F.normalize(x1, dim=1), F.normalize(xa, dim=1).t())
    inputs1 = F.log_softmax(pred_sim1 / max(t, 1e-8), dim=1)
    pred_sim2 = torch.mm(F.normalize(x2, dim=1), F.normalize(xa, dim=1).t())
    inputs2 = F.log_softmax(pred_sim2 / max(t, 1e-8), dim=1)
    target_js = (
        F.softmax(pred_sim1 / max(t2, 1e-8), dim=1)
        + F.softmax(pred_sim2 / max(t2, 1e-8), dim=1)
    ) / 2
    return 0.5 * (
        F.kl_div(inputs1, target_js, reduction="batchmean")
        + F.kl_div(inputs2, target_js, reduction="batchmean")
    )


def specloss(z1: torch.Tensor, z2: torch.Tensor, mu: float = 1.0) -> torch.Tensor:
    """Orchestra SpecLoss baseline (spectral contrastive; HaoChen/Orchestra)."""
    import math

    r = math.sqrt(max(mu, 1e-8))
    def _sphere(z):
        n = torch.norm(z, p=2, dim=1, keepdim=True)
        mask = (n < r).float()
        return mask * z + (1.0 - mask) * F.normalize(z, dim=1) * r

    z1, z2 = _sphere(z1), _sphere(z2)
    d = z1.size(1)
    n = z1.size(0)
    part1 = -2.0 * torch.mean(z1 * z2) * d
    sq = torch.matmul(z1, z2.T) ** 2
    off = torch.triu(sq, diagonal=1) + torch.tril(sq, diagonal=-1)
    part2 = torch.mean(off) * n / max(n - 1, 1)
    return (part1 + part2) / max(mu, 1e-8)


def fedca_dict_nce(
    z_i: torch.Tensor,
    z_j: torch.Tensor,
    dictionary: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """FedCA dictionary-augmented contrastive (FITEE'23 / arXiv:2010.08982)."""
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    dictionary = F.normalize(dictionary, dim=1)
    n = z_i.size(0)
    logits_batch = z_i @ z_j.T
    logits_dict = z_i @ dictionary.T
    logits = torch.cat([logits_batch, logits_dict], dim=1) / max(temperature, 1e-8)
    labels = torch.arange(n, device=z_i.device)
    return F.cross_entropy(logits, labels)


def fedca_align_loss(z_local: torch.Tensor, z_global: torch.Tensor) -> torch.Tensor:
    """FedCA alignment: match local projections to frozen global on same views."""
    return F.mse_loss(F.normalize(z_local, dim=1), F.normalize(z_global.detach(), dim=1))


def fedprotocl_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    prototypes: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """FedProtoCL-style prototype contrast (FedX ECCV'22 unsupervised baseline)."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    proto = F.normalize(prototypes, dim=1)
    p1 = F.softmax(z1 @ proto.T / max(temperature, 1e-8), dim=1)
    p2 = F.softmax(z2 @ proto.T / max(temperature, 1e-8), dim=1)
    # swapped prediction vs sharpened targets
    t1 = F.softmax(z1.detach() @ proto.T / max(temperature * 0.5, 1e-8), dim=1)
    t2 = F.softmax(z2.detach() @ proto.T / max(temperature * 0.5, 1e-8), dim=1)
    loss = (
        -torch.sum(t2 * torch.log(p1.clamp_min(1e-8)), dim=1).mean()
        - torch.sum(t1 * torch.log(p2.clamp_min(1e-8)), dim=1).mean()
    )
    return 0.5 * loss
