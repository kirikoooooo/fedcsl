"""Federated self-supervised baselines (paper FedSSL / FURL only).

已落地（均有论文或官方联邦 SSL 开源，见 docs/fedssl_methods_sources.md）：
- BYOL / Orchestra / FedU2 / PatchTST
- EasyFL FedSSL: FedSimCLR, FedMoCo(v2), FedSimSiam
- FedU (ICCV'21 DAPU), FedEMA (ICLR'22 dynamic EMA + DAPU)

禁止把单机 SSL 自行套 FedAvg 当作新方法。

共同特点：
- 训练走 FedAvg 式联邦聚合（FedU2 除外，使用 EUA）；
- 评估仍使用全局 encoder + SVM / 线性探针协议，便于与 FedCSL 直接对比。
"""

from __future__ import annotations

import copy
import os
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from blocks import copy_scalar_mask_metadata

from .contrastive.joint_cl import joint_contrastive_loss
from .contrastive.scale_cl import scale_contrastive_loss
from .flbench_compat import AttrDict, FedAvgClient, FedAvgServer, SequentialTrainer, TensorBaseDataset
from .fedu2_utils import eua_aggregate_state_dicts, fur_uot_loss
from .patchtst_model import PatchTSTSSLModel
from .ssl_model import OrchestraShapeletModel, ShapeletSSLModel
from . import ssl_extra_losses as xloss
from .ts_aug import make_labeled_view, make_two_views
from .contrastive import (
    forward_shapelet_features,
    get_scale_transfer_config,
    scale_transfer_loss_from_features,
    shapelets_size_and_len_from_model,
)
from .shapelet_knapsack import extract_encoder_state, torch_load, unwrap_state_dict
from .shapelet_scalar_mask import (
    apply_scalar_masks_to_model,
    apply_scalar_masks_to_param_mapping,
    apply_scalar_masks_to_state_dict,
    coerce_scalar_mask,
)


def _build_data_indices(
    X_fed: List[np.ndarray], y_fed: List[np.ndarray]
) -> tuple[TensorBaseDataset, List[Dict[str, List[int]]]]:
    X_list, y_list = [], []
    data_indices: List[Dict[str, List[int]]] = []
    offset = 0
    for X_c, y_c in zip(X_fed, y_fed):
        X_c = np.asarray(X_c)
        y_c = np.asarray(y_c)
        n = int(X_c.shape[0])
        idx = list(range(offset, offset + n))
        data_indices.append({"train": idx if n > 0 else [0], "val": [], "test": []})
        X_list.append(X_c)
        y_list.append(y_c)
        offset += n
    if not X_list:
        raise ValueError("ssl_runner: empty federated dataset")
    X_cat = np.concatenate(X_list, axis=0)
    y_cat = np.concatenate(y_list, axis=0)
    return TensorBaseDataset(X_cat, y_cat), data_indices


def _build_args(
    *,
    algo: str,
    config: Dict[str, Any],
    batch_size: int,
    lr: float,
    wd: float,
    num_epoch: int,
    seed: int,
    dataset_name: str,
) -> AttrDict:
    ssl_cfg = config.get("ssl", {})
    return AttrDict({
        "common": AttrDict({
            "batch_size": int(batch_size),
            "local_epoch": int(num_epoch),
            "use_cuda": True,
            "seed": int(seed),
            "reset_optimizer_on_global_epoch": True,
            "buffers": "global",
            "join_ratio": 1.0,
            "verbose_gap": 1,
        }),
        "optimizer": AttrDict({
            "name": "sgd",
            "lr": float(lr),
            "weight_decay": float(wd),
            "momentum": float(config.get("model", {}).get("params", {}).get("momentum", 0.9)),
        }),
        "dataset": AttrDict({
            "name": dataset_name,
        }),
        "ssl": AttrDict({
            "method": str(algo).lower(),
            "temperature": float(ssl_cfg.get("temperature", 0.2)),
            "projector_hidden_dim": int(ssl_cfg.get("projector_hidden_dim", 256)),
            "projector_out_dim": int(ssl_cfg.get("projector_out_dim", 128)),
            "predictor_hidden_dim": int(ssl_cfg.get("predictor_hidden_dim", 256)),
            "ema_tau": float(ssl_cfg.get("ema_tau", 0.99)),
            "num_global_clusters": int(ssl_cfg.get("num_global_clusters", 32)),
            "num_local_clusters": int(ssl_cfg.get("num_local_clusters", 8)),
            "cluster_m_size": int(ssl_cfg.get("cluster_m_size", 128)),
            "deg_num_classes": int(ssl_cfg.get("deg_num_classes", 5)),
            "server_cluster_rounds": int(ssl_cfg.get("server_cluster_rounds", 80)),
            "fur_weight": float(ssl_cfg.get("fur_weight", 0.1)),
            "fur_tau_a": float(ssl_cfg.get("fur_tau_a", 0.8)),
            "fur_tau_b": float(ssl_cfg.get("fur_tau_b", 0.8)),
            "fur_num_steps": int(ssl_cfg.get("fur_num_steps", 5)),
            "server_lr": float(ssl_cfg.get("server_lr", 0.1)),
            "sharpen_ratio": float(ssl_cfg.get("sharpen_ratio", 0.1)),
            "update_threshold": float(ssl_cfg.get("update_threshold", 1e-8)),
            "patch_len": int(ssl_cfg.get("patch_len", 16)),
            "stride": int(ssl_cfg.get("stride", 8)),
            "d_model": int(ssl_cfg.get("d_model", 128)),
            "n_heads": int(ssl_cfg.get("n_heads", 4)),
            "n_layers": int(ssl_cfg.get("n_layers", 3)),
            "d_ff": int(ssl_cfg.get("d_ff", 256)),
            "dropout": float(ssl_cfg.get("dropout", 0.1)),
            "attn_dropout": float(ssl_cfg.get("attn_dropout", 0.0)),
            "head_dropout": float(ssl_cfg.get("head_dropout", 0.1)),
            "mask_ratio": float(ssl_cfg.get("mask_ratio", 0.4)),
            "queue_size": int(ssl_cfg.get("queue_size", 1024)),
            "num_prototypes": int(ssl_cfg.get("num_prototypes", 64)),
            "dapu_threshold": float(ssl_cfg.get("dapu_threshold", 0.7)),
            "fedema_div_target": float(ssl_cfg.get("fedema_div_target", 0.7)),
            "fedx_tt": float(ssl_cfg.get("fedx_tt", 0.1)),
            "fedx_ts": float(ssl_cfg.get("fedx_ts", 0.1)),
            "fedca_align_weight": float(ssl_cfg.get("fedca_align_weight", 0.1)),
            "specloss_mu": float(ssl_cfg.get("specloss_mu", 1.0)),
        }),
        # Pluggable SCALA / JointCL onto federated SSL (Exp2).
        "ablation": AttrDict(dict(config.get("ablation") or {})),
        "loss_weights": AttrDict({
            "scale_global": float(
                ((config.get("model") or {}).get("params") or {}).get(
                    "loss_scale_global_weight", 1.0
                )
            ),
            "joint": float(
                ((config.get("model") or {}).get("params") or {}).get(
                    "loss_joint_weight", 1.0
                )
            ),
            "scala_temperature": float(
                ((config.get("model") or {}).get("params") or {}).get("T", 0.1)
            ),
        }),
        "scale_transfer": AttrDict(get_scale_transfer_config(config)),
    })


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    reps = torch.cat([z1, z2], dim=0)
    logits = torch.matmul(reps, reps.T) / max(temperature, 1e-8)

    batch_size = z1.size(0)
    device = z1.device
    mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
    logits = logits.masked_fill(mask, -1e9)

    labels = torch.arange(batch_size, device=device)
    labels = torch.cat([labels + batch_size, labels], dim=0)
    return F.cross_entropy(logits, labels)


def negative_cosine_similarity(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()


class SSLClient(FedAvgClient):
    def __init__(self, **commons):
        super().__init__(**commons)
        self.scale_transfer_teacher = None
        agg_names = set(getattr(self.model, "aggregated_param_names", self.regular_params_name))
        self.regular_params_name = [name for name in self.regular_params_name if name in agg_names]
        self.personal_params_name = [
            name for name, _ in self.model.named_parameters() if name not in agg_names
        ]
        self._teacher_encoder = None
        self._ce = torch.nn.CrossEntropyLoss()

    def _snapshot_teacher_encoder(self) -> None:
        """Freeze round-start global encoder for pluggable SCALA/JointCL."""
        enc = getattr(self.model, "encoder", None)
        if enc is None:
            self._teacher_encoder = None
            return
        import copy as _copy

        teacher = _copy.deepcopy(enc).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        copy_scalar_mask_metadata(enc, teacher)
        self._teacher_encoder = teacher

    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        self._snapshot_teacher_encoder()

    def _scala_enabled(self) -> bool:
        ab = getattr(self.args, "ablation", None) or {}
        return bool(ab.get("UseScaleCL", False)) or bool(ab.get("UseJointCL", False))

    def _aux_scala_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Add SCALA (+ optional JointCL) vs frozen global encoder on shapelet feats."""
        if not self._scala_enabled() or self._teacher_encoder is None:
            return torch.zeros((), device=self.device)
        ab = getattr(self.args, "ablation", None) or {}
        use_scale = bool(ab.get("UseScaleCL", False))
        use_joint = bool(ab.get("UseJointCL", False))
        lw = getattr(self.args, "loss_weights", None) or AttrDict({})
        scale_w = float(getattr(lw, "scale_global", 1.0))
        joint_w = float(getattr(lw, "joint", 1.0))
        temperature = float(getattr(lw, "scala_temperature", 0.1))
        # Match shapelet-path scaling: ζ·0.1·w / γ·0.5·w with γ=0.5 → ζ=0.5.
        gamma, zeta = 0.5, 0.5

        x_q, x_k = make_two_views(x, self.device)
        q = self.model.get_last_features(x_q, detach=False)
        k = self.model.get_last_features(x_k, detach=False)
        with torch.no_grad():
            q_g = self._teacher_encoder(x_q, optimize=None, masking=False)
            k_g = self._teacher_encoder(x_k, optimize=None, masking=False)
        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)
        q_g = F.normalize(q_g, dim=1)
        k_g = F.normalize(k_g, dim=1)

        aux = torch.zeros((), device=self.device)
        if use_joint and joint_w > 1e-12:
            aux = aux + joint_contrastive_loss(q_g, k, self._ce, temperature) * (
                gamma * 0.5 * joint_w
            )
        if use_scale and scale_w > 1e-12:
            shape = getattr(self.model.encoder, "shapelets_size_and_len", None)
            if not shape:
                return aux
            num_scales = len(shape)
            dim = int(q.shape[1])
            if num_scales <= 0 or dim % num_scales != 0:
                return aux
            per = dim // num_scales
            scale_term = torch.zeros((), device=self.device)
            for i in range(num_scales):
                qi_g = q_g[:, i * per : (i + 1) * per]
                ki = k[:, i * per : (i + 1) * per]
                scale_term = scale_term + scale_contrastive_loss(
                    qi_g, ki, self._ce, temperature, weight=1.0
                )
            aux = aux + scale_term * (zeta * 0.1 * scale_w)
        return aux

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _ssl_scale_transfer_active(self) -> bool:
        return (
            bool(self.scale_transfer_cfg.get("enabled", False))
            and int(getattr(self, "current_round", 0)) > 0
            and (
                self.scale_transfer_teacher is not None
                or getattr(self.model, "target_encoder", None) is not None
            )
        )

    def _compute_ssl_scale_transfer_loss(
        self, x_teacher: torch.Tensor, x_student: torch.Tensor
    ) -> torch.Tensor | None:
        if not self._ssl_scale_transfer_active():
            return None
        shapelets = shapelets_size_and_len_from_model(self.model)
        if shapelets is None:
            raise ValueError(
                "scale_transfer requires a multi-scale shapelet encoder; "
                f"got {type(self.model).__name__}"
            )
        with torch.no_grad():
            if self.scale_transfer_teacher is not None:
                teacher_features = forward_shapelet_features(
                    self.scale_transfer_teacher, x_teacher
                )
            else:
                teacher_features = self.model.target_encoder(
                    x_teacher, optimize=None, masking=False
                )
        student_features = self.model.get_last_features(x_student, detach=False)
        cfg = self.scale_transfer_cfg
        temperature = cfg.get("temperature")
        if temperature is None:
            temperature = 0.1
        return scale_transfer_loss_from_features(
            teacher_features,
            student_features,
            loss_func=F.cross_entropy,
            temperature=float(temperature),
            weight=float(cfg.get("weight", 0.2)),
            reduction=str(cfg.get("reduction", "mean")),
            scale_weights=cfg.get("scale_weights"),
            shapelets_size_and_len=shapelets,
            normalize_full=bool(cfg.get("normalize_full", True)),
            symmetric=bool(cfg.get("symmetric", False)),
        )

    def _append_ssl_scale_transfer(
        self,
        loss: torch.Tensor,
        x_teacher: torch.Tensor,
        x_student: torch.Tensor,
    ) -> torch.Tensor:
        transfer_loss = self._compute_ssl_scale_transfer_loss(x_teacher, x_student)
        if transfer_loss is None:
            return loss
        return loss + transfer_loss

    def fit(self) -> None:
        self.model.train()
        self.dataset.train()
        losses = []
        for _ in range(self.local_epoch):
            for x, _y in self.trainloader:
                if len(x) <= 1:
                    continue
                x = x.to(self.device, non_blocking=True).float()
                loss = self._compute_loss(x) + self._aux_scala_loss(x)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if getattr(self.model, "method", "") in {
                    "byol",
                    "fedu2",
                    "fedu",
                    "fedmoco",
                    "fedmocov2",
                    "moco",
                    "fedx",
                    "ldawa",
                }:
                    self.model.update_target_network(float(self.args.ssl.ema_tau))
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        self.eval_results = {"after": {"train": AttrDict({"loss": avg_loss})}}


class BYOLClient(SSLClient):
    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        self.model.reset_target_network()

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        p1 = self.model.predictor(z1)
        p2 = self.model.predictor(z2)
        with torch.no_grad():
            t1 = self.model.target_project(x_q)
            t2 = self.model.target_project(x_k)
        loss = 0.5 * (
            (2.0 + 2.0 * negative_cosine_similarity(p1, t2)) +
            (2.0 + 2.0 * negative_cosine_similarity(p2, t1))
        )
        return self._append_ssl_scale_transfer(loss, x_q, x_k)


class PatchTSTClient(SSLClient):
    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.masked_reconstruction_loss(x)


class FedSimCLRClient(SSLClient):
    """EasyFL FedSSL / FedX paper baseline: FedSimCLR."""

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        return xloss.info_nce(z1, z2, float(self.args.ssl.temperature))


class FedMoCoClient(SSLClient):
    """EasyFL FedSSL: FedMoCo / FedMoCoV2."""

    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        self.model.reset_target_network()

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, q = self.model.online_project(x_q)
        with torch.no_grad():
            k = self.model.target_project(x_k)
        loss = xloss.moco_info_nce(
            q, k, self.model.feature_queue, float(self.args.ssl.temperature)
        )
        self.model.enqueue(k)
        return loss


class FedSimSiamClient(SSLClient):
    """EasyFL FedSSL: FedSimSiam."""

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        p1 = self.model.predictor(z1)
        p2 = self.model.predictor(z2)
        return xloss.simsiam_loss(p1, p2, z1, z2)


def _encoder_l2_div(online: nn.Module, global_enc: nn.Module) -> float:
    """Relative L2 divergence used by FedU/FedEMA DAPU (EasyFL)."""
    num = 0.0
    den = 0.0
    for p, g in zip(online.parameters(), global_enc.parameters()):
        d = (p.detach() - g.detach()).float()
        num += float(d.pow(2).sum().item())
        den += float(g.detach().float().pow(2).sum().item())
    return num / max(den, 1e-12)


class FedUClient(BYOLClient):
    """FedU (ICCV'21): BYOL local loss + DAPU predictor (divergence-aware).

    Source: Zhuang et al. ICCV'21; EasyFL FedSSL ``update_predictor`` DAPU.
    After local BYOL steps, if encoder divergence vs round-start global is large,
    revert predictor to the global predictor (skip uploading divergent predictor).
    """

    def fit(self) -> None:
        # Snapshot global predictor at round start (after set_parameters).
        pred_global = {
            k: v.detach().cpu().clone()
            for k, v in self.model.predictor.state_dict().items()
        }
        enc_global = copy.deepcopy(self.model.encoder).cpu()
        for p in enc_global.parameters():
            p.requires_grad_(False)

        super().fit()

        thr = float(getattr(self.args.ssl, "dapu_threshold", 0.7))
        div = _encoder_l2_div(self.model.encoder, enc_global.to(self.device))
        if div > thr:
            self.model.predictor.load_state_dict(pred_global, strict=True)


class FedEMAClient(BYOLClient):
    """FedEMA (ICLR'22): dynamic EMA online encoder + DAPU predictor.

    Source: Zhuang et al. ICLR'22; EasyFL ``dynamic_ema_online`` + ``dynamic_dapu``.
    EMA tau is scaled by (1 - min(1, div/target)) so high-divergence clients
    trust local online more weakly when syncing target.
    """

    def fit(self) -> None:
        pred_global = {
            k: v.detach().cpu().clone()
            for k, v in self.model.predictor.state_dict().items()
        }
        enc_global = copy.deepcopy(self.model.encoder).cpu()
        for p in enc_global.parameters():
            p.requires_grad_(False)

        base_tau = float(self.args.ssl.ema_tau)
        target = float(getattr(self.args.ssl, "fedema_div_target", 0.7))
        # One-shot estimate before local steps (round-start div ~0); update tau each batch.
        self.model.train()
        self.dataset.train()
        losses = []
        for _ in range(self.local_epoch):
            for x, _y in self.trainloader:
                if len(x) <= 1:
                    continue
                x = x.to(self.device, non_blocking=True).float()
                loss = self._compute_loss(x) + self._aux_scala_loss(x)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
                div = _encoder_l2_div(self.model.encoder, enc_global.to(self.device))
                scale = max(0.0, 1.0 - min(1.0, div / max(target, 1e-8)))
                self.model.update_target_network(base_tau + (1.0 - base_tau) * (1.0 - scale))
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        self.eval_results = {"after": {"train": AttrDict({"loss": avg_loss})}}

        thr = float(getattr(self.args.ssl, "dapu_threshold", 0.7))
        div = _encoder_l2_div(self.model.encoder, enc_global.to(self.device))
        if div > thr:
            self.model.predictor.load_state_dict(pred_global, strict=True)


class FedXClient(SSLClient):
    """FedX (ECCV'22): local/global NT-Xent + relational JS KD.

    Source: Han et al. ECCV'22; https://github.com/Sungwon-Han/FEDX
    Local net has projector+predictor; frozen global net provides proj2.
    """

    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        # Freeze round-start global projector/predictor as teacher.
        self._global_projector = copy.deepcopy(self.model.projector).eval()
        for p in self._global_projector.parameters():
            p.requires_grad_(False)
        self.model.reset_target_network()

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        # random view for relational loss (FedX random_dataloader)
        x_r, _ = make_two_views(x, self.device)
        n = x.size(0)
        all_x = torch.cat([x_q, x_k, x_r], dim=0)
        feat = self.model.get_last_features(all_x, detach=False)
        proj = self.model.projector(feat)
        pred = self.model.predictor(proj)
        with torch.no_grad():
            g_feat = self._teacher_encoder(all_x, optimize=None, masking=False) if self._teacher_encoder is not None else feat.detach()
            g_proj = self._global_projector(g_feat)

        proj_o, proj_p, proj_r = proj.split([n, n, n], dim=0)
        pred_o, pred_p, _pred_r = pred.split([n, n, n], dim=0)
        g_o, g_p, g_r = g_proj.split([n, n, n], dim=0)

        t = float(self.args.ssl.temperature)
        tt = float(self.args.ssl.fedx_tt)
        ts = float(self.args.ssl.fedx_ts)
        nt_local = xloss.fedx_nt_xent(proj_o, proj_p, t)
        nt_global = xloss.fedx_nt_xent(pred_o, g_p, t)
        js_global = xloss.fedx_js_loss(pred_o, pred_p, g_r, t, tt)
        js_local = xloss.fedx_js_loss(proj_o, proj_p, proj_r, t, ts)
        return nt_local + nt_global + js_global + js_local


class SpecLossClient(SSLClient):
    """Orchestra ICML'22 SpecLoss federated unsupervised baseline."""

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        return xloss.specloss(z1, z2, mu=float(self.args.ssl.specloss_mu))


class FedCAClient(SSLClient):
    """FedCA (FITEE'23): dictionary negatives + alignment to global.

    Source: Zhang et al. FITEE'23 / arXiv:2010.08982.
    Dictionary buffer acts as shared negatives; alignment uses frozen global encoder.
    """

    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        # Optional server-broadcast dictionary
        bank = package.get("fedca_dictionary", None)
        if bank is not None and self.model.feature_queue.numel() > 0:
            bank = bank.to(self.device)
            n = min(bank.size(0), self.model.feature_queue.size(0))
            self.model.feature_queue[:n] = F.normalize(bank[:n], dim=1)

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        dictionary = self.model.feature_queue
        if dictionary.numel() == 0:
            loss_c = xloss.info_nce(z1, z2, float(self.args.ssl.temperature))
        else:
            loss_c = 0.5 * (
                xloss.fedca_dict_nce(z1, z2, dictionary, float(self.args.ssl.temperature))
                + xloss.fedca_dict_nce(z2, z1, dictionary, float(self.args.ssl.temperature))
            )
        loss_a = torch.zeros((), device=self.device)
        if self._teacher_encoder is not None:
            with torch.no_grad():
                g1 = self._teacher_encoder(x_q, optimize=None, masking=False)
                g2 = self._teacher_encoder(x_k, optimize=None, masking=False)
            # project global feats with current projector (alignment on embedding space)
            zg1 = self.model.projector(g1)
            zg2 = self.model.projector(g2)
            loss_a = 0.5 * (
                xloss.fedca_align_loss(z1, zg1) + xloss.fedca_align_loss(z2, zg2)
            )
        self.model.enqueue(z1.detach())
        return loss_c + float(self.args.ssl.fedca_align_weight) * loss_a

    def package(self) -> Dict[str, Any]:
        pkg = super().package()
        if self.model.feature_queue.numel() > 0:
            pkg["fedca_local_bank"] = self.model.feature_queue.detach().cpu().clone()
        return pkg


class FedProtoCLClient(SSLClient):
    """FedProtoCL unsupervised prototype contrast (FedX ECCV'22 baseline)."""

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        return xloss.fedprotocl_loss(
            z1, z2, self.model.prototypes.weight, float(self.args.ssl.temperature)
        )


class LDAWAClient(BYOLClient):
    """L-DAWA (ICCV'23): BYOL local SSL; divergence-aware aggregation on server.

    Source: Rehman et al. ICCV'23; https://github.com/yasar-rehman/L-DAWA
    """

    def package(self) -> Dict[str, Any]:
        pkg = super().package()
        # Send round-start global params for layer-wise divergence (server-side).
        if hasattr(self, "_ldawa_global_snapshot"):
            pkg["ldawa_global_params"] = self._ldawa_global_snapshot
        return pkg

    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        self.model.reset_target_network()
        self._ldawa_global_snapshot = {
            k: v.detach().cpu().clone()
            for k, v in self.model.named_parameters()
            if k in set(self.model.aggregated_param_names)
        }


class FedCAServer(FedAvgServer):
    """Broadcast concatenated client projection dictionaries (FedCA)."""

    def package(self, client_id: int) -> Dict[str, Any]:
        pkg = super().package(client_id)
        bank = getattr(self, "_fedca_dictionary", None)
        if bank is not None:
            pkg["fedca_dictionary"] = bank
        return pkg

    def aggregate_client_updates(self, client_packages: "OrderedDict[int, Dict[str, Any]]") -> None:
        super().aggregate_client_updates(client_packages)
        banks = []
        for pkg in client_packages.values():
            b = pkg.get("fedca_local_bank", None)
            if b is not None:
                banks.append(b.float())
        if banks:
            cat = torch.cat(banks, dim=0)
            # Keep a fixed-size dictionary
            qsize = 1024
            if cat.size(0) > qsize:
                idx = torch.randperm(cat.size(0))[:qsize]
                cat = cat[idx]
            self._fedca_dictionary = F.normalize(cat, dim=1)


class LDAWAServer(FedAvgServer):
    """L-DAWA: layer-wise weights ∝ 1 / (1 + ||Δθ_ℓ||)."""

    @torch.no_grad()
    def aggregate_client_updates(self, client_packages: "OrderedDict[int, Dict[str, Any]]") -> None:
        if self.return_diff:
            super().aggregate_client_updates(client_packages)
            return
        names = list(self.public_model_params.keys())
        # Per-client sample weight
        sample_w = torch.tensor(
            [float(pkg["weight"]) for pkg in client_packages.values()], dtype=torch.float
        )
        sample_w = sample_w / sample_w.sum().clamp_min(1e-12)
        pkgs = list(client_packages.values())

        for name in names:
            stacked = torch.stack(
                [pkg["regular_model_params"][name] for pkg in pkgs], dim=0
            ).float()
            # Layer divergence vs client's reported global snapshot (or current public)
            divs = []
            for pkg in pkgs:
                g = pkg.get("ldawa_global_params", {}).get(name, self.public_model_params[name])
                g = g.float()
                d = (pkg["regular_model_params"][name].float() - g).pow(2).mean().sqrt()
                divs.append(float(d.item()))
            div_t = torch.tensor(divs, dtype=torch.float)
            layer_w = 1.0 / (1.0 + div_t)
            layer_w = layer_w * sample_w
            layer_w = layer_w / layer_w.sum().clamp_min(1e-12)
            # reshape for broadcast
            shape = [len(pkgs)] + [1] * (stacked.ndim - 1)
            agg = (stacked * layer_w.view(*shape)).sum(dim=0)
            self.public_model_params[name].data = agg.to(self.public_model_params[name].dtype)

        for cid, pkg in client_packages.items():
            self.client_optimizer_states[cid] = pkg.get("optimizer_state", {})
            self.client_lr_scheduler_states[cid] = pkg.get("lr_scheduler_state", {})


class FedU2Client(SSLClient):
    def set_parameters(self, package: dict[str, Any]) -> None:
        # SSLClient.set_parameters snapshots teacher before local steps.
        super().set_parameters(package)
        self.model.reset_target_network()

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_q, x_k = make_two_views(x, self.device)
        _, z1 = self.model.online_project(x_q)
        _, z2 = self.model.online_project(x_k)
        p1 = self.model.predictor(z1)
        p2 = self.model.predictor(z2)
        with torch.no_grad():
            t1 = self.model.target_project(x_q)
            t2 = self.model.target_project(x_k)
        align_loss = 0.5 * (
            (2.0 + 2.0 * negative_cosine_similarity(p1, t2)) +
            (2.0 + 2.0 * negative_cosine_similarity(p2, t1))
        )
        fur_loss = fur_uot_loss(
            z1,
            tau_a=float(self.args.ssl.fur_tau_a),
            tau_b=float(self.args.ssl.fur_tau_b),
            num_steps=int(self.args.ssl.fur_num_steps),
        ) + fur_uot_loss(
            z2,
            tau_a=float(self.args.ssl.fur_tau_a),
            tau_b=float(self.args.ssl.fur_tau_b),
            num_steps=int(self.args.ssl.fur_num_steps),
        )
        loss = align_loss + float(self.args.ssl.fur_weight) * fur_loss
        return self._append_ssl_scale_transfer(loss, x_q, x_k)


class OrchestraClient(SSLClient):
    def set_parameters(self, package: dict[str, Any]) -> None:
        super().set_parameters(package)
        self.current_round = int(package.get("current_round", 0))
        self.model.reset_target_network()

    def fit(self) -> None:
        self.model.train()
        self.dataset.train()
        losses = []

        if self.current_round == 0:
            self.model.reset_memory(self.trainloader, self.device)
            self.model.local_clustering()
            self.eval_results = {"after": {"train": AttrDict({"loss": float("nan")})}}
            return

        for _ in range(self.local_epoch):
            for x, _y in self.trainloader:
                if len(x) <= 1:
                    continue
                x = x.to(self.device, non_blocking=True).float()
                x_q, x_k = make_two_views(x, self.device)
                x_deg, y_deg = make_labeled_view(x, self.device)
                transfer_loss = self._compute_ssl_scale_transfer_loss(x_q, x_k)
                loss = self.model.orchestra_loss(x_q, x_k, x_deg, y_deg)
                if transfer_loss is not None:
                    loss = loss + transfer_loss
                loss = loss + self._aux_scala_loss(x)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
        self.model.local_clustering()
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        self.eval_results = {"after": {"train": AttrDict({"loss": avg_loss})}}

    def package(self) -> Dict[str, Any]:
        client_package = super().package()
        client_package["local_centroids"] = (
            self.model.local_centroids.weight.detach().cpu().clone()
        )
        return client_package


class FedU2Server(FedAvgServer):
    def aggregate_client_updates(self, client_packages: "OrderedDict[int, Dict[str, Any]]") -> None:
        if self.return_diff:
            super().aggregate_client_updates(client_packages)
            return

        weights = [float(pkg["weight"]) for pkg in client_packages.values()]
        client_states = [pkg["regular_model_params"] for pkg in client_packages.values()]
        aggregated = eua_aggregate_state_dicts(
            self.public_model_params,
            client_states,
            weights,
            server_lr=float(getattr(self.args.ssl, "server_lr", 0.1)),
            sharpen_ratio=float(getattr(self.args.ssl, "sharpen_ratio", 0.1)),
            update_threshold=float(getattr(self.args.ssl, "update_threshold", 1e-8)),
        )
        self.public_model_params = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in aggregated.items()
        )

        for cid, pkg in client_packages.items():
            self.client_optimizer_states[cid] = pkg.get("optimizer_state", {})
            self.client_lr_scheduler_states[cid] = pkg.get("lr_scheduler_state", {})


class OrchestraServer(FedAvgServer):
    def package(self, client_id: int) -> Dict[str, Any]:
        pkg = super().package(client_id)
        pkg["current_round"] = int(self.current_epoch)
        return pkg

    def train_one_round(self) -> "OrderedDict[int, Dict[str, Any]]":
        client_packages = self.trainer.train(self.selected_clients)
        self.aggregate_client_updates(client_packages)

        local_centroids = []
        for pkg in client_packages.values():
            lc = pkg.get("local_centroids", None)
            if lc is not None:
                local_centroids.append(lc.float())
        if local_centroids and self.model is not None:
            self.model.load_state_dict(self.public_model_params, strict=False)
            z = torch.cat(local_centroids, dim=0).to(self.device)
            self.model.global_clustering(
                z,
                total_rounds=int(getattr(self.args.ssl, "server_cluster_rounds", 80)),
            )
            agg_names = set(self.model.aggregated_param_names)
            self.public_model_params = OrderedDict(
                (k, p.detach().cpu().clone())
                for k, p in self.model.named_parameters()
                if k in agg_names
            )
        return client_packages


def _infer_seq_len(X_fed) -> int:
    for x in X_fed:
        arr = np.asarray(x)
        if arr.size == 0:
            continue
        if arr.ndim == 3:
            return int(arr.shape[-1])
        if arr.ndim == 2:
            return int(arr.shape[-1])
    raise ValueError("ssl_runner: cannot infer sequence length from X_fed")


def _save_ssl_round_checkpoint(
    *,
    server_model: nn.Module,
    round_number: int,
    round_dir: str,
    desc_safe: str,
    scalar_mask=None,
) -> str:
    os.makedirs(round_dir, exist_ok=True)
    path = os.path.join(round_dir, f"{desc_safe}_round{int(round_number)}.pt")
    encoder = getattr(server_model, "encoder", None)
    source = encoder if encoder is not None else server_model
    state_dict = {
        key: value.detach().cpu().clone()
        for key, value in source.state_dict().items()
    }
    if scalar_mask is not None:
        state_dict = apply_scalar_masks_to_state_dict(state_dict, scalar_mask)
    tmp_path = path + ".tmp"
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, path)
    return path


def _mk_patchtst_model(
    *,
    ssl_cfg,
    in_channels: int,
    seq_len: int,
    to_cuda: bool,
) -> PatchTSTSSLModel:
    return PatchTSTSSLModel(
        in_channels=int(in_channels),
        seq_len=int(seq_len),
        patch_len=int(ssl_cfg.patch_len),
        stride=int(ssl_cfg.stride),
        d_model=int(ssl_cfg.d_model),
        n_heads=int(ssl_cfg.n_heads),
        n_layers=int(ssl_cfg.n_layers),
        d_ff=int(ssl_cfg.d_ff),
        dropout=float(ssl_cfg.dropout),
        attn_dropout=float(ssl_cfg.attn_dropout),
        head_dropout=float(ssl_cfg.head_dropout),
        mask_ratio=float(ssl_cfg.mask_ratio),
        to_cuda=to_cuda,
    )


def run_ssl_baseline(
    *,
    algo: str,
    config: Dict[str, Any],
    seed: int | None,
    dataset: str,
    shapelets_size_and_len: dict,
    n_channels: int,
    num_classes: int,
    X_all,
    y_all,
    X_test,
    y_test,
    X_fed,
    y_fed,
    X_val=None,
    y_val=None,
    has_val: bool = False,
    num_rounds: int,
    num_epoch: int,
    batch_size: int,
    lr: float,
    wd: float,
    dist_measure: str,
    to_cuda: bool,
    checkpoint: bool = False,
    logTxt: str,
    formatted_date: str,
    eval_train_test_fn: Callable,
    eval_tstcc_fn: Callable,
    save_model_fn: Callable,
    round_eval_interval: int = 1,
    eval_last_n_rounds: int = 0,
    eval_skip_round0: bool = False,
    save_rounds: set[int] | None = None,
    round_checkpoint_dir: str | None = None,
    description: str | None = None,
    mix_branch_counts: dict | None = None,
    load_state: str | dict | None = None,
    shapelet_scalar_mask: str | dict | None = None,
    save_final_checkpoint: bool = False,
    final_checkpoint_path: str | None = None,
) -> None:
    algo = str(algo).lower()
    save_rounds = {int(round_number) for round_number in (save_rounds or set())}
    round_desc_safe = str(description or formatted_date or "ssl_run")
    round_desc_safe = round_desc_safe.replace("/", "_").replace("\\", "_")
    # Canonical names for paper FedSSL methods (docs/fedssl_methods_sources.md).
    aliases = {
        "fedu2-byol": "fedu2",
        "fedbyol": "byol",
        "fedpatchtst": "patchtst",
        "simclr": "fedsimclr",
        "moco": "fedmoco",
        "mocov2": "fedmocov2",
        "simsiam": "fedsimsiam",
        "orchestra_specloss": "specloss",
    }
    algo = aliases.get(algo, algo)
    scalar_mask = None
    if shapelet_scalar_mask:
        if isinstance(shapelet_scalar_mask, str) and not os.path.isfile(shapelet_scalar_mask):
            raise SystemExit(
                f"[ssl] --shapelet-scalar-mask 文件不存在: {shapelet_scalar_mask}"
            )
        scalar_mask = coerce_scalar_mask(shapelet_scalar_mask)
    allowed = {
        "byol",
        "orchestra",
        "fedu2",
        "patchtst",
        "fedsimclr",
        "fedmoco",
        "fedmocov2",
        "fedsimsiam",
        "fedu",
        "fedema",
        "fedx",
        "specloss",
        "fedca",
        "ldawa",
        "fedprotocl",
    }
    if algo not in allowed:
        raise ValueError(
            f"unsupported ssl algo: {algo}. "
            "Only paper FedSSL methods are allowed; see docs/fedssl_methods_sources.md"
        )

    transfer_cfg = get_scale_transfer_config(config)
    if transfer_cfg["enabled"] and algo == "patchtst":
        raise ValueError(
            "scale_transfer requires a multi-scale shapelet encoder; "
            "PatchTST/Transformer baselines are not supported"
        )

    device = torch.device("cuda") if (to_cuda and torch.cuda.is_available()) else torch.device("cpu")
    num_clients = len(X_fed)
    seq_len = _infer_seq_len(X_fed)
    dataset_obj, data_indices = _build_data_indices(X_fed, y_fed)
    seed_i = int(seed) if seed is not None else 42
    args = _build_args(
        algo=algo,
        config=config,
        batch_size=batch_size,
        lr=lr,
        wd=wd,
        num_epoch=num_epoch,
        seed=seed_i,
        dataset_name=dataset,
    )

    ssl_cfg = args.ssl

    def _mk_model():
        if algo == "patchtst":
            return _mk_patchtst_model(
                ssl_cfg=ssl_cfg,
                in_channels=n_channels,
                seq_len=seq_len,
                to_cuda=to_cuda,
            )
        if algo == "orchestra":
            return OrchestraShapeletModel(
                shapelets_size_and_len=shapelets_size_and_len,
                in_channels=n_channels,
                num_classes=num_classes,
                dist_measure=dist_measure,
                projector_hidden_dim=int(ssl_cfg.projector_hidden_dim),
                projector_out_dim=int(ssl_cfg.projector_out_dim),
                ema_tau=float(ssl_cfg.ema_tau),
                num_global_clusters=int(ssl_cfg.num_global_clusters),
                num_local_clusters=int(ssl_cfg.num_local_clusters),
                cluster_m_size=int(ssl_cfg.cluster_m_size),
                temperature=float(ssl_cfg.temperature),
                deg_num_classes=int(ssl_cfg.deg_num_classes),
                to_cuda=to_cuda,
                mix_branch_counts=mix_branch_counts,
            )
        # Map paper algos onto ShapeletSSLModel method heads.
        method_map = {
            "fedsimclr": "fedsimclr",
            "fedmoco": "fedmoco",
            "fedmocov2": "fedmocov2",
            "fedsimsiam": "fedsimsiam",
            "fedu": "fedu",
            "fedema": "fedema",
            "fedx": "fedx",
            "specloss": "specloss",
            "fedca": "fedca",
            "ldawa": "ldawa",
            "fedprotocl": "fedprotocl",
            "byol": "byol",
            "fedu2": "fedu2",
        }
        method = method_map.get(algo, algo)
        return ShapeletSSLModel(
            method=method,
            shapelets_size_and_len=shapelets_size_and_len,
            in_channels=n_channels,
            num_classes=num_classes,
            dist_measure=dist_measure,
            projector_hidden_dim=int(ssl_cfg.projector_hidden_dim),
            projector_out_dim=int(ssl_cfg.projector_out_dim),
            predictor_hidden_dim=int(ssl_cfg.predictor_hidden_dim),
            queue_size=int(ssl_cfg.queue_size),
            num_prototypes=int(ssl_cfg.num_prototypes),
            to_cuda=to_cuda,
            checkpoint=bool(checkpoint),
            mix_branch_counts=mix_branch_counts,
        )

    server_model = _mk_model()
    if scalar_mask is not None:
        apply_scalar_masks_to_model(server_model, scalar_mask)
    if algo == "orchestra":
        server = OrchestraServer(args)
    elif algo == "fedu2":
        server = FedU2Server(args)
    elif algo == "fedca":
        server = FedCAServer(args)
    elif algo == "ldawa":
        server = LDAWAServer(args)
    else:
        server = FedAvgServer(args)
    server.model = server_model
    server.client_num = num_clients
    server.train_clients = list(range(num_clients))
    server.val_clients = list(range(num_clients))
    server.test_clients = list(range(num_clients))
    server.client_local_epoches = [int(num_epoch)] * num_clients

    agg_names = set(server_model.aggregated_param_names)
    server.public_model_params = OrderedDict(
        (k, p.detach().cpu().clone()) for k, p in server_model.named_parameters() if k in agg_names
    )
    server.clients_personal_model_params = {i: OrderedDict() for i in range(num_clients)}
    server.client_optimizer_states = {i: {} for i in range(num_clients)}
    server.client_lr_scheduler_states = {i: {} for i in range(num_clients)}

    if load_state is not None:
        if isinstance(load_state, str):
            if not os.path.isfile(load_state):
                raise SystemExit(f"[ssl] --load-state 文件不存在: {load_state}")
            loaded_obj = torch_load(load_state)
        else:
            loaded_obj = load_state
        loaded_state = unwrap_state_dict(loaded_obj)
        encoder_state, is_wrapper = extract_encoder_state(loaded_state)
        strict_load = mix_branch_counts is not None
        if is_wrapper:
            server_model.load_state_dict(loaded_state, strict=strict_load)
            print(f"[ssl] loaded full wrapper state ← {load_state}", flush=True)
        else:
            server_model.encoder.load_state_dict(encoder_state, strict=strict_load)
            if hasattr(server_model, "reset_target_network"):
                server_model.reset_target_network()
            print(f"[ssl] loaded encoder-only state ← {load_state}", flush=True)
        if getattr(server_model, "target_encoder", None) is not None and not is_wrapper:
            server_model.reset_target_network()
        server.public_model_params = OrderedDict(
            (k, p.detach().cpu().clone())
            for k, p in server_model.named_parameters()
            if k in agg_names
        )

    if scalar_mask is not None:
        apply_scalar_masks_to_model(server_model, scalar_mask)
        server.public_model_params = OrderedDict(
            (k, p.detach().cpu().clone())
            for k, p in server_model.named_parameters()
            if k in agg_names
        )

    def _make_optimizer_cls():
        def _cls(params):
            return torch.optim.SGD(
                params,
                lr=float(lr),
                weight_decay=float(wd),
                momentum=float(args.optimizer.momentum),
            )
        return _cls

    client_cls = {
        "byol": BYOLClient,
        "orchestra": OrchestraClient,
        "fedu2": FedU2Client,
        "patchtst": PatchTSTClient,
        "fedsimclr": FedSimCLRClient,
        "fedmoco": FedMoCoClient,
        "fedmocov2": FedMoCoClient,
        "fedsimsiam": FedSimSiamClient,
        "fedu": FedUClient,
        "fedema": FedEMAClient,
        "fedx": FedXClient,
        "specloss": SpecLossClient,
        "fedca": FedCAClient,
        "ldawa": LDAWAClient,
        "fedprotocl": FedProtoCLClient,
    }[algo]
    clients = []
    for _cid in range(num_clients):
        client = client_cls(
            model=_mk_model(),
            optimizer_cls=_make_optimizer_cls(),
            lr_scheduler_cls=None,
            args=args,
            dataset=dataset_obj,
            data_indices=data_indices,
            device=device,
            return_diff=server.return_diff,
        )
        clients.append(client)
    if scalar_mask is not None:
        for client in clients:
            apply_scalar_masks_to_model(client.model, scalar_mask)

    server.trainer = SequentialTrainer(server, clients)
    best = {"acc": 0.0, "round": -1}
    y_all_np = y_all.cpu().numpy() if hasattr(y_all, "cpu") else np.asarray(y_all)
    y_test_np = y_test.cpu().numpy() if hasattr(y_test, "cpu") else np.asarray(y_test)
    y_val_np = y_val.cpu().numpy() if (has_val and y_val is not None and hasattr(y_val, "cpu")) else (
        np.asarray(y_val) if (has_val and y_val is not None) else None
    )

    from sklearn.preprocessing import RobustScaler

    original_after = server.after_round
    original_train_one_round = server.train_one_round
    # 与主路径 FedCSL_All 对齐的 per-round 计时，供 timing 消融解析。
    _round_timing = {"train": 0.0}

    def _wrapped_train_one_round():
        round_idx = int(server.current_epoch)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(server_model, scalar_mask)
            apply_scalar_masks_to_param_mapping(server.public_model_params, scalar_mask)
            for client in clients:
                apply_scalar_masks_to_model(client.model, scalar_mask)
        transfer_cfg = get_scale_transfer_config(config)
        if transfer_cfg["enabled"] and round_idx > 0:
            teacher = _mk_model().to(device).eval()
            teacher.load_state_dict(server.public_model_params, strict=False)
            if scalar_mask is not None:
                apply_scalar_masks_to_model(teacher, scalar_mask)
            for param in teacher.parameters():
                param.requires_grad_(False)
            for client in clients:
                client.scale_transfer_teacher = teacher
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        packages = original_train_one_round()
        if scalar_mask is not None:
            apply_scalar_masks_to_param_mapping(server.public_model_params, scalar_mask)
            apply_scalar_masks_to_model(server_model, scalar_mask)
            for client in clients:
                apply_scalar_masks_to_model(client.model, scalar_mask)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        _round_timing["train"] = float(train_sec)
        print(
            f"[{algo.upper()}] round {round_idx + 1}/{int(num_rounds)} "
            f"local_train done in {train_sec:.1f}s",
            flush=True,
        )
        return packages

    server.train_one_round = _wrapped_train_one_round

    def _after_round(client_packages):
        original_after(client_packages)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(server_model, scalar_mask)
            apply_scalar_masks_to_param_mapping(server.public_model_params, scalar_mask)
            for client in clients:
                apply_scalar_masks_to_model(client.model, scalar_mask)
        round_idx = int(server.current_epoch)
        round_number = round_idx + 1
        if round_number in save_rounds and round_checkpoint_dir:
            try:
                round_ckpt_path = _save_ssl_round_checkpoint(
                    server_model=server_model,
                    round_number=round_number,
                    round_dir=round_checkpoint_dir,
                    desc_safe=round_desc_safe,
                    scalar_mask=scalar_mask,
                )
                print(
                    f"[{algo.upper()}] round {round_number} saved checkpoint → {round_ckpt_path}",
                    flush=True,
                )
            except Exception as exc:  # pragma: no cover
                print(
                    f"[{algo.upper()}] round {round_number} saved checkpoint failed: {exc}",
                    flush=True,
                )
        client_losses = []
        for pkg in client_packages.values():
            er = pkg.get("eval_results", {}) or {}
            after = er.get("after", {}) if isinstance(er, dict) else {}
            tr = after.get("train", None) if isinstance(after, dict) else None
            if tr is not None and hasattr(tr, "loss"):
                client_losses.append(float(tr.loss))
        avg_loss = float(np.mean(client_losses)) if client_losses else float("nan")

        interval = max(1, int(round_eval_interval))
        last_n = max(0, int(eval_last_n_rounds or 0))
        is_final_round = round_idx + 1 >= int(num_rounds)
        if last_n == 1 and eval_skip_round0:
            # Fast downstream mode: evaluate exactly once, on the final round.
            do_eval = is_final_round
        else:
            do_eval = (
                (round_idx == 0 and not eval_skip_round0)
                or is_final_round
                or (last_n > 0 and round_idx >= int(num_rounds) - last_n)
                or (round_idx + 1) % interval == 0
            )
        train_sec = float(_round_timing.get("train", 0.0))
        if not do_eval:
            total_sec = train_sec
            timing_line = (
                f"[round {round_idx}] timing train={train_sec:.3f}s "
                f"distribution=0.000s agg=0.000s eval=0.000s total={total_sec:.3f}s"
            )
            print(timing_line, flush=True)
            print(
                f"[{algo.upper()}] round {round_idx + 1}/{int(num_rounds)} "
                f"avg_loss={avg_loss} eval_skipped (every {interval} rounds)",
                flush=True,
            )
            with open(logTxt, mode="a+", encoding="utf-8") as f:
                loss_str = str(avg_loss) if np.isfinite(avg_loss) else "nan"
                f.write(
                    f"dataset: {dataset}round:{round_idx} server aggregation  "
                    f"avg_loss:{loss_str} eval_skipped:interval={interval}\n"
                )
                f.write(timing_line + "\n")
            return

        t_eval = time.perf_counter()
        try:
            transformation = server_model.transform(
                X_all, batch_size=int(batch_size), normalize=True, result_type="numpy"
            )
            transformation_test = server_model.transform(
                X_test, batch_size=int(batch_size), normalize=True, result_type="numpy"
            )
            scaler = RobustScaler()
            transformation = scaler.fit_transform(transformation)
            transformation_test = scaler.transform(transformation_test)
            if has_val and X_val is not None and y_val_np is not None:
                transformation_val = server_model.transform(
                    X_val, batch_size=int(batch_size), normalize=True, result_type="numpy"
                )
                transformation_val = scaler.transform(transformation_val)
                train_acc, test_acc = eval_tstcc_fn(
                    transformation_train=transformation,
                    transformation_test=transformation_test,
                    transformation_val=transformation_val,
                    y_train=y_all_np,
                    y_test=y_test_np,
                    y_val=y_val_np,
                )
            else:
                train_acc, test_acc = eval_train_test_fn(
                    transformation, transformation_test, y_train=y_all_np, y_test=y_test_np
                )
        except Exception as e:
            print(f"[{algo.upper()}] round {round_idx + 1} eval failed: {type(e).__name__}: {e}", flush=True)
            train_acc, test_acc = float("nan"), float("nan")
        eval_sec = time.perf_counter() - t_eval

        if np.isfinite(test_acc) and test_acc > best["acc"]:
            best["acc"] = float(test_acc)
            best["round"] = round_idx

        total_sec = train_sec + eval_sec
        timing_line = (
            f"[round {round_idx}] timing train={train_sec:.3f}s "
            f"distribution=0.000s agg=0.000s eval={eval_sec:.3f}s total={total_sec:.3f}s"
        )
        print(timing_line, flush=True)
        print(
            f"[{algo.upper()}] round {round_idx + 1}/{int(num_rounds)} "
            f"train_acc={train_acc:.4f} test_acc={test_acc:.4f} "
            f"best={best['acc']:.4f}@r{best['round'] + 1 if best['round'] >= 0 else -1} "
            f"avg_loss={avg_loss} eval={eval_sec:.1f}s",
            flush=True,
        )
        with open(logTxt, mode="a+", encoding="utf-8") as f:
            loss_str = str(avg_loss) if np.isfinite(avg_loss) else "nan"
            f.write(
                f"dataset: {dataset}round:{round_idx} server aggregation  "
                f"testACC:{test_acc} trainACC:{train_acc} avg_loss:{loss_str}\n"
            )
            f.write(timing_line + "\n")

    server.after_round = _after_round

    t0 = time.time()
    server.train(int(num_rounds))
    dt = time.time() - t0
    print(
        f"[{algo.upper()}] training done in {dt:.1f}s, "
        f"best round={best['round'] + 1 if best['round'] >= 0 else -1} best_acc={best['acc']:.4f}",
        flush=True,
    )

    if scalar_mask is not None:
        apply_scalar_masks_to_model(server_model, scalar_mask)
        apply_scalar_masks_to_param_mapping(server.public_model_params, scalar_mask)
    final_state = {k: v.detach().cpu().clone() for k, v in server_model.state_dict().items()}
    if scalar_mask is not None:
        final_state = apply_scalar_masks_to_state_dict(final_state, scalar_mask)
    if final_checkpoint_path:
        parent = os.path.dirname(str(final_checkpoint_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(final_state, final_checkpoint_path)
        print(f"[{algo.upper()}] final checkpoint saved to {final_checkpoint_path}", flush=True)
    elif save_final_checkpoint:
        print(f"[{algo.upper()}] save_final_checkpoint requested without final_checkpoint_path", flush=True)
    save_model_fn(final_state, dataset, formatted_date)
