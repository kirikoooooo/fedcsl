# -*- coding: utf-8 -*-
"""Monkey-patch LearningShapeletsCL.update_CL for demo losses only.

Formal train.py is never edited. Activation requires env:
  FEDCSL_DEMO_MS_SCL_LOSS=mirc|fpdc|mcpc|fcsc|mscc
  or combinations: mirc+mcpc / mirc,mcpc,fpdc  (order-insensitive unique)
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import tsaug

from demo.fed_ms_scl.losses import LOSSES, compute_demo_loss


def parse_loss_names(raw: str) -> List[str]:
    raw = (raw or "").strip().lower().replace(",", "+")
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        return []
    out: List[str] = []
    for p in parts:
        if p not in LOSSES:
            raise ValueError(f"unknown demo loss {p!r}; allowed={LOSSES}")
        if p not in out:
            out.append(p)
    return out


def _env_losses() -> Optional[List[str]]:
    raw = os.environ.get("FEDCSL_DEMO_MS_SCL_LOSS", "").strip().lower()
    if not raw or raw in {"0", "none", "off", "false"}:
        return None
    names = parse_loss_names(raw)
    return names or None


def _env_weight() -> float:
    try:
        return float(os.environ.get("FEDCSL_DEMO_MS_SCL_WEIGHT", "1.0"))
    except ValueError:
        return 1.0


def install() -> Optional[str]:
    """Patch train.LearningShapeletsCL.update_CL if env asks for demo loss(es)."""
    names = _env_losses()
    if names is None:
        return None
    label = "+".join(names)
    import train as train_mod

    if getattr(train_mod.LearningShapeletsCL, "_demo_ms_scl_patched", False):
        return label

    def update_CL_demo(self, x, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k):
        """FedAvg CSL base (local InfONCE + structure) + one/more demo losses."""
        from algo.contrastive import local_infonce_loss

        config = self.config
        augmentation_list = [
            "AddNoise(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))",
            "Crop(int(0.9 * ts_l), seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))",
            "Pool(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))",
            "Quantize(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))",
            "TimeWarp(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))",
        ]
        ts_l = x.size(2)
        aug1 = np.random.choice(augmentation_list, 1, replace=False)
        x_q = x.transpose(1, 2).cpu().numpy()
        for aug in aug1:
            x_q = eval("tsaug." + aug + ".augment(x_q)")
        x_q = torch.from_numpy(x_q).float().transpose(1, 2)
        if self.to_cuda:
            x_q = x_q.to(self.device)

        aug2 = np.random.choice(augmentation_list, 1, replace=False)
        while (aug2 == aug1).all():
            aug2 = np.random.choice(augmentation_list, 1, replace=False)
        x_k = x.transpose(1, 2).cpu().numpy()
        for aug in aug2:
            x_k = eval("tsaug." + aug + ".augment(x_k)")
        x_k = torch.from_numpy(x_k).float().transpose(1, 2)
        if self.to_cuda:
            x_k = x_k.to(self.device)

        n_scales = len(self.shapelets_size_and_len)
        slots = self.num_shapelets // n_scales
        gamma = config["model"]["params"].get("gamma", 0.5)
        base_weight = self._loss_weight("loss_base_weight")

        q = self.model(x_q, optimize=None, masking=False)
        k = self.model(x_k, optimize=None, masking=False)
        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)

        loss = local_infonce_loss(q, k, self.loss_func, self.T) * gamma * base_weight
        loss_base = loss.detach()

        # Keep CSL structure term (same as FedAvg CSL path)
        q_sum = None
        q_square_sum = None
        k_sum = None
        k_square_sum = None
        loss_sdl = 0.0
        c_normalising_factor_q = self.alpha * c_normalising_factor_q + 1
        c_normalising_factor_k = self.alpha * c_normalising_factor_k + 1
        for length_i in range(n_scales):
            qi = q[:, length_i * slots : (length_i + 1) * slots]
            ki = k[:, length_i * slots : (length_i + 1) * slots]
            q_sum = qi if q_sum is None else q_sum + qi
            q_square_sum = qi * qi if q_square_sum is None else q_square_sum + qi * qi
            k_sum = ki if k_sum is None else k_sum + ki
            k_square_sum = ki * ki if k_square_sum is None else k_square_sum + ki * ki
            if qi.shape[0] > 1:
                C_mini_q = torch.matmul(qi.t(), qi) / (qi.shape[0] - 1)
                C_accu_t_q = self.alpha * C_accu_q[length_i] + C_mini_q
                C_appx_q = C_accu_t_q / c_normalising_factor_q
                loss_sdl = loss_sdl + torch.norm(
                    C_appx_q.flatten()[:-1].view(C_appx_q.shape[0] - 1, C_appx_q.shape[0] + 1)[:, 1:],
                    1,
                ).sum()
                C_accu_q[length_i] = C_accu_t_q.detach()
            if ki.shape[0] > 1:
                C_mini_k = torch.matmul(ki.t(), ki) / (ki.shape[0] - 1)
                C_accu_t_k = self.alpha * C_accu_k[length_i] + C_mini_k
                C_appx_k = C_accu_t_k / c_normalising_factor_k
                loss_sdl = loss_sdl + torch.norm(
                    C_appx_k.flatten()[:-1].view(C_appx_k.shape[0] - 1, C_appx_k.shape[0] + 1)[:, 1:],
                    1,
                ).sum()
                C_accu_k[length_i] = C_accu_t_k.detach()

        loss_cca = 0.5 * torch.sum(q_square_sum - q_sum * q_sum / n_scales) + 0.5 * torch.sum(
            k_square_sum - k_sum * k_sum / n_scales
        )
        loss_structure = self.l3 * (loss_cca + self.l4 * loss_sdl)
        loss = loss + loss_structure

        z_g = None
        need_g = any(n in ("fpdc", "fcsc") for n in names) and self.Global_Model is not None
        if need_g:
            with torch.no_grad():
                z_g = self.Global_Model(x_q, optimize=None, masking=False)
                z_g = nn.functional.normalize(z_g, dim=1)

        w = _env_weight()
        demo = q.new_zeros(())
        for n in names:
            demo = demo + compute_demo_loss(n, self, q, k, z_g, n_scales, slots, weight=w)
        loss = loss + demo

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        loss_breakdown = self._loss_record(
            loss,
            base=loss_base,
            structure=loss_structure,
            joint=torch.tensor(0.0, device=self.device),
            scale=demo.detach(),
            proximal=torch.tensor(0.0, device=self.device),
            moon=torch.tensor(0.0, device=self.device),
        )
        return loss_breakdown, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k

    train_mod.LearningShapeletsCL.update_CL = update_CL_demo
    train_mod.LearningShapeletsCL._demo_ms_scl_patched = True
    print(
        f"[demo_ms_scl] patched update_CL with losses={label} weight={_env_weight()}",
        flush=True,
    )
    return label
