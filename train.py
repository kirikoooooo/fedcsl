import os
import warnings

import numpy as np
import torch

import tsaug
from torch import nn,optim

from tqdm import tqdm

from blocks import LearningShapeletsModel, LearningShapeletsModelMixDistances

import copy

from fedutil import *
from utils import *
import yaml

# 对比学习/蒸馏损失模块（见 algo/contrastive/）。每项对应一个消融开关。
from algo.contrastive import (
    get_scale_transfer_config,
    local_infonce_loss,
    joint_contrastive_loss,
    joint_distill_loss,
    moon_contrastive_loss,
    scale_contrastive_loss,
    scale_transfer_loss_from_features,
    scale_transfer_loss_from_slices,
    scale_distill_loss,
)
from algo.contrastive.scale_batched import (
    batched_scale_local_infonce,
    batched_scale_contrastive,
    batched_scale_distill,
)
from algo.contrastive.scale_cl import (
    cross_scale_contrastive_loss,
    cross_scale_positive_contrastive_loss,
    get_scale_cl_config,
)
from algo.contrastive.scale_reg import (
    get_scale_reg_config,
    global_direction_diversity_loss,
)
from algo.contrastive.scale_dep import (
    cross_scale_dependency_uniformity_loss,
    get_scale_dep_config,
)
from algo.contrastive.proto_relation import (
    client_prototype_stats,
    proto_soft_contrast_loss,
    relation_alignment_loss,
)

# 环境变量 FEDCSL_BATCHED_SCALE=1 时，多尺度 InfoNCE/KL 走 bmm 批量化（数值对齐逐尺度循环）。
_BATCHED_SCALE = os.environ.get("FEDCSL_BATCHED_SCALE", "").strip().lower() in {
    "1", "true", "yes", "on",
}


class LearningShapeletsCL:
    """
    Parameters
    ----------
    shapelets_size_and_len : dict(int:int)
        The keys are the length of the shapelets and the values the number of shapelets of
        a given length, e.g. {40: 4, 80: 4} learns 4 shapelets of length 40 and 4 shapelets of
        length 80.
    loss_func : torch.nn
        the loss function
    in_channels : int
        the number of input channels of the dataset
    num_classes : int
        the number of output classes.
    dist_measure: `euclidean`, `cross-correlation`, or `cosine`
        the distance measure to use to compute the distances between the shapelets.
      and the time series.
    verbose : bool
        monitors training loss if set to true.
    to_cuda : bool
        if true loads everything to the GPU
    """
    def __init__(self, shapelets_size_and_len,
                 loss_func, in_channels=1, num_classes=2,
                 dist_measure='euclidean', verbose=0, to_cuda=True, l3=0.0, l4=0.0, T=0.1, alpha=0.0, is_ddp=False, checkpoint=False, seed=None,
                 shapelet_weight=None,configDir=None,config=None,beta=0.4, device=None,
                 mix_branch_counts=None):
        self.is_ddp = is_ddp
        self.checkpoint = checkpoint
        self.seed = seed
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if to_cuda and torch.cuda.is_available() else "cpu"
        )
        self.to_cuda = self.device.type == "cuda"
        if dist_measure == 'mix':
            self.model = LearningShapeletsModelMixDistances(shapelets_size_and_len=shapelets_size_and_len,
                                            in_channels=in_channels, num_classes=num_classes, dist_measure=dist_measure,
                                            to_cuda=self.to_cuda, checkpoint=checkpoint, device=self.device,
                                            mix_branch_counts=mix_branch_counts)
        else:
            self.model = LearningShapeletsModel(shapelets_size_and_len=shapelets_size_and_len,
                                            in_channels=in_channels, num_classes=num_classes, dist_measure=dist_measure,
                                            to_cuda=self.to_cuda, checkpoint=checkpoint,shapelet_weight=shapelet_weight,
                                            device=self.device)

            # self.model = Attention(shapelets_size_and_len=shapelets_size_and_len,
            #                                 in_channels=in_channels, num_classes=num_classes, dist_measure=dist_measure,
            #                                 to_cuda=to_cuda, checkpoint=checkpoint)

            # self.model = MMoE(shapelets_size_and_len=shapelets_size_and_len,expert_dim=32,n_expert=8,n_task=8,
            #                   in_channels = in_channels, num_classes=num_classes)

        self.model.to(self.device)

        self.shapelets_size_and_len = shapelets_size_and_len
        self.mix_branch_counts = getattr(self.model, "mix_branch_counts", None)
        self.num_shapelets = sum(shapelets_size_and_len.values())
        self.loss_func = loss_func
        self.verbose = verbose
        self.optimizer = None
        self.scheduler = None



        self.l3 = l3
        self.l4 = l4
        self.alpha = alpha
        self.beta = beta
        self.use_regularizer = False

        self.log_vars = nn.Parameter(
            torch.zeros(sum(shapelets_size_and_len.values()), device=self.device),
            requires_grad=True,
        ) # 可学习的权重列表 len=8

        #self.mask = MaskBlock(p=0.5)

        #self.bn = nn.BatchNorm1d(num_features=self.model.num_shapelets)
        #self.relu = nn.ReLU()

        #if self.to_cuda:
        #    self.mask.cuda()
        #    self.bn.cuda()
        #    self.relu.cuda()

        self.T = T
        self.configDir = configDir
        #self.r = 64

        #self.num_clusters = [0.01, 0.02, 0.04]

        # Matrix 传递
        self.C_accu_trans = None
        self.C_accu_Server = None
        self.Q = None
        self.Global_Model = None
        self.Previous_Model = None
        self.Selected_Scales = None
        self.Cached_Scale_Scores = None
        self.Capacity_Slot_Masks = None

        self.shapelet_weight = shapelet_weight
        self.config = config

        # —— 方案二验证（docs/损失联邦化方案.md）：官方 CSL 损失 + 原型/关系扩展 ——
        _mp = (config or {}).get("model", {}).get("params", {}) or {}
        self._csl_official = bool(_mp.get("csl_official", False))
        self._proto_weight = float(_mp.get("proto_weight", 0.0))
        self._proto_temperature = float(_mp.get("proto_temperature", T))
        self._proto_num = int(_mp.get("proto_num", 8))
        self._proto_conf_mult = float(_mp.get("proto_conf_mult", 1.0))
        self._relation_weight = float(_mp.get("relation_weight", 0.0))
        # FedX 扩展（docs/fedx和csl加损失优化.md）：全局实例级参考 + 尺度级全局蒸馏
        self._fedx_enabled = bool(_mp.get("fedx_enabled", False))
        self._fedx_beta = float(_mp.get("fedx_beta", 1.0))
        self._fedx_gamma = float(_mp.get("fedx_gamma", 1.0))
        self._fedx_lambda_r = float(_mp.get("fedx_lambda_r", 0.1))
        # 服务器下发的全局知识（worker 每轮注入，见 FedCSL_All._train_client_worker）
        self.Global_Prototypes = None   # {"scales": {r: [M,d]}, "joint": [M,D]} 张量
        self.Global_Relation = None     # (A_g [R,R], valid [R,R] bool) 张量对
        self._proto_upload = None       # 本轮训练前的本地原型统计（上传给服务器）

    def set_device(self, device):
        self.device = torch.device(device)
        self.to_cuda = self.device.type == "cuda"
        self.model.to(self.device)
        self.log_vars.data = self.log_vars.data.to(self.device)
        if self.optimizer is not None:
            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if hasattr(value, "to"):
                        state[key] = value.to(self.device)
        if self.Global_Model is not None:
            self.Global_Model.to(self.device)
        if self.Previous_Model is not None:
            self.Previous_Model.to(self.device)

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def _algo_name(self):
        return str(self.config.get('algo', 'fedcsl')).lower()

    def _loss_weight(self, name):
        """Return an optional loss-group multiplier (default 1.0)."""
        params = (self.config.get('model') or {}).get('params') or {}
        return float(params.get(name, 1.0))

    def _scale_transfer_config(self):
        return get_scale_transfer_config(self.config or {})

    def _scale_cl_config(self):
        return get_scale_cl_config(self.config or {})

    def _scale_reg_config(self):
        return get_scale_reg_config(self.config or {})

    def _scale_dep_config(self):
        return get_scale_dep_config(self.config or {})

    def _scale_transfer_temperature(self, transfer_cfg):
        temperature = (transfer_cfg or {}).get("temperature")
        if temperature is None:
            return float(self.T)
        return float(temperature)

    def _model_shapelets_size_and_len(self):
        return getattr(self.model, "shapelets_size_and_len", self.shapelets_size_and_len)

    @staticmethod
    def _scale_cca_variance(scale_tensors):
        if not scale_tensors:
            return torch.tensor(0.0)
        widths = [int(t.shape[1]) for t in scale_tensors]
        max_width = max(widths)
        stacked = torch.stack(
            [
                torch.nn.functional.pad(t, (0, max_width - int(t.shape[1])))
                for t in scale_tensors
            ],
            dim=1,
        )
        active = stacked.new_zeros((len(scale_tensors), max_width))
        for idx, width in enumerate(widths):
            active[idx, :width] = 1.0
        counts = active.sum(dim=0).clamp_min(1.0).unsqueeze(0)
        square_sum = stacked.square().sum(dim=1)
        feature_sum = stacked.sum(dim=1)
        return (square_sum - feature_sum.square() / counts).sum()

    def _uses_capacity_training(self):
        """capacity_csv 槽位掩码训练模式（stitched）。"""
        cap_cfg = (self.config or {}).get("capacity", {}) or {}
        return str(cap_cfg.get("allocation_mode", "")).strip().lower() == "capacity_csv"

    @staticmethod
    def _normalize_scale_indices(scale_indices, num_shapelet_lengths):
        if scale_indices is None:
            return []
        if isinstance(scale_indices, (int, np.integer)):
            scale_indices = [int(scale_indices)]

        normalized = []
        for scale_idx in scale_indices:
            try:
                scale_idx = int(scale_idx)
            except (TypeError, ValueError):
                continue
            if 0 <= scale_idx < num_shapelet_lengths and scale_idx not in normalized:
                normalized.append(scale_idx)
        return normalized

    def _resolve_scale_scores(self, x, pscore, num_shapelet_lengths, scale_dims):
        if pscore is None or (hasattr(pscore, "__len__") and len(pscore) == 0):
            with torch.no_grad():
                _q_tmp = self.model(x, optimize=None, masking=False)
                _q_tmp = nn.functional.normalize(_q_tmp, dim=1)
                pscore = np.zeros(num_shapelet_lengths, dtype=np.float32)
                offset = 0
                for _li, _width in enumerate(scale_dims):
                    _qi = _q_tmp[:, offset: offset + int(_width)]
                    pscore[_li] = float(_qi.pow(2).sum().item())
                    offset += int(_width)
        pscore = np.asarray(pscore, dtype=np.float32).ravel()
        if pscore.size < num_shapelet_lengths:
            padded = np.zeros(num_shapelet_lengths, dtype=np.float32)
            padded[:pscore.size] = pscore
            pscore = padded
        elif pscore.size > num_shapelet_lengths:
            pscore = pscore[:num_shapelet_lengths]
        pscore = np.nan_to_num(pscore, nan=0.0, posinf=0.0, neginf=0.0)
        return pscore

    def _pick_grouped_scales(self, x, pscore, num_shapelet_lengths, scale_dims):
        pscore = self._resolve_scale_scores(x, pscore, num_shapelet_lengths, scale_dims)

    def _get_cached_scale_scores(self, x, num_shapelet_lengths, scale_dims):
        if self.Cached_Scale_Scores is not None:
            cached = np.asarray(self.Cached_Scale_Scores, dtype=np.float32).ravel()
            if cached.size:
                return self._resolve_scale_scores(
                    x, cached, num_shapelet_lengths, scale_dims
                )
        return None

    def _selected_scale_loss_weights(self, selected_scales):
        selected_scales = list(selected_scales or [])
        if not selected_scales:
            return {}

        weights = np.ones(len(selected_scales), dtype=np.float32)
        cached = self.Cached_Scale_Scores
        if cached is not None:
            cached = np.asarray(cached, dtype=np.float32).ravel()
            picked = []
            for scale_idx in selected_scales:
                if 0 <= int(scale_idx) < cached.size:
                    picked.append(float(cached[int(scale_idx)]))
                else:
                    picked.append(0.0)
            picked = np.asarray(picked, dtype=np.float32)
            picked = np.nan_to_num(picked, nan=0.0, posinf=0.0, neginf=0.0)
            if np.any(picked > 0):
                weights = picked / max(float(np.max(picked)), 1e-8)
                weights = np.maximum(weights, 1e-3)

        return {
            int(scale_idx): float(weight) * 5.0
            for scale_idx, weight in zip(selected_scales, weights)
        }

    @staticmethod
    def _loss_record(
        total,
        *,
        base=None,
        structure=None,
        joint=None,
        scale=None,
        scale_local=None,
        scale_global=None,
        scale_reg=None,
        scale_dep=None,
        cca=None,
        sdl=None,
        proximal=None,
        moon=None,
        proto=None,
        relation=None,
        fedx=None,
        primary_scale=-1,
    ):
        def _to_float(value):
            if value is None:
                return 0.0
            if isinstance(value, torch.Tensor):
                value = value.item()
            return float(value)

        return {
            "total": _to_float(total),
            "base": _to_float(base),
            "structure": _to_float(structure),
            "joint": _to_float(joint),
            "scale": _to_float(scale),
            "scale_local": _to_float(scale_local),
            "scale_global": _to_float(scale_global),
            "scale_reg": _to_float(scale_reg),
            "scale_dep": _to_float(scale_dep),
            "cca": _to_float(cca),
            "sdl": _to_float(sdl),
            "proximal": _to_float(proximal),
            "moon": _to_float(moon),
            "proto": _to_float(proto),
            "relation": _to_float(relation),
            "fedx": _to_float(fedx),
            "primary_scale": int(primary_scale) if primary_scale is not None else -1,
        }

    def _compute_selected_scale_losses(self, x_q, x_k, scale_indices, gamma, zeta, algo_name):
        if self._capacity_selected_scale_training_mode() == "stitched":
            return self._compute_stitched_selected_scale_losses(
                x_q, x_k, scale_indices, gamma, zeta, algo_name
            )

        device = x_q.device
        selected_scales = self._normalize_scale_indices(
            scale_indices, len(self.shapelets_size_and_len)
        )
        if not selected_scales:
            selected_scales = [0]
        scale_weights = self._selected_scale_loss_weights(selected_scales)

        ab = self.config.get("ablation", {}) or {}
        transfer_cfg = self._scale_transfer_config()
        transfer_enabled = bool(transfer_cfg["enabled"])
        replace_existing = transfer_enabled and bool(transfer_cfg.get("replace_existing", True))
        if replace_existing:
            use_joint_cl = False
            use_joint_kd = False
            use_scale_cl = False
            use_scale_kd = False
        else:
            use_joint_cl = bool(ab.get("UseJointCL", False))
            use_joint_kd = bool(ab.get("UseJointKD", False))
            use_scale_cl = bool(ab.get("UseScaleCL", False))
            use_scale_kd = bool(ab.get("UseScaleKD", False))
        transfer_scale_weights = transfer_cfg["scale_weights"]
        if transfer_scale_weights is not None and len(transfer_scale_weights) == len(
            self.shapelets_size_and_len
        ):
            transfer_scale_weights = [transfer_scale_weights[i] for i in selected_scales]
        transfer_teacher_slices = []
        transfer_student_slices = []
        scale_cl_cfg = self._scale_cl_config()
        scale_reg_cfg = self._scale_reg_config()
        use_cross_scale_negatives = bool(
            use_scale_cl and scale_cl_cfg["cross_scale_negatives"]
        )
        use_cross_scale_positives = bool(
            use_scale_cl and scale_cl_cfg["cross_scale_positives"]
        )
        use_cross_scale_pool = use_cross_scale_negatives or use_cross_scale_positives
        use_scale_reg = bool(scale_reg_cfg["enabled"])
        scale_dep_cfg = self._scale_dep_config()
        use_scale_dep = bool(scale_dep_cfg["enabled"])
        cross_teacher_slices = []
        cross_student_slices = []
        dep_student_slices = []

        loss = torch.tensor(0.0, device=device)
        loss_local_jointCLKD = torch.tensor(0.0, device=device)
        loss_global_CLKD_mutiscale = torch.tensor(0.0, device=device)
        loss_local_CLKD_mutiscale = torch.tensor(0.0, device=device)
        base_weight = self._loss_weight('loss_base_weight')
        joint_weight = self._loss_weight('loss_joint_weight')
        scale_local_weight = self._loss_weight('loss_scale_local_weight')
        scale_global_weight = self._loss_weight('loss_scale_global_weight')

        for scale_idx in selected_scales:
            q_raw = self.model.encode_scale(x_q, scale_idx, masking=False)
            k_raw = self.model.encode_scale(x_k, scale_idx, masking=False)
            q = nn.functional.normalize(q_raw, dim=1)
            k = nn.functional.normalize(k_raw, dim=1)
            if use_scale_dep:
                dep_student_slices.append(k_raw)

            loss += local_infonce_loss(q, k, self.loss_func, self.T) * gamma * base_weight
            scale_weight = scale_weights.get(int(scale_idx), 5.0)
            loss_local_CLKD_mutiscale += local_infonce_loss(q, k, self.loss_func, self.T) * scale_weight

            if self.Global_Model is not None:
                with torch.no_grad():
                    q_g_raw = self.Global_Model.encode_scale(x_q, scale_idx, masking=False)
                    k_g_raw = None
                    if use_joint_kd or use_scale_kd:
                        k_g_raw = self.Global_Model.encode_scale(x_k, scale_idx, masking=False)
                q_g = nn.functional.normalize(q_g_raw, dim=1)
                k_g = nn.functional.normalize(k_g_raw, dim=1) if k_g_raw is not None else None

                if use_joint_cl:
                    loss_local_jointCLKD += joint_contrastive_loss(q_g, k, self.loss_func, self.T)
                if use_joint_kd:
                    loss_local_jointCLKD += joint_distill_loss(q, q_g, k, k_g, zeta)
                if (use_scale_cl and use_cross_scale_pool) or use_scale_reg:
                    cross_teacher_slices.append(q_g_raw)
                    cross_student_slices.append(k_raw)
                if use_scale_cl and not use_cross_scale_pool:
                    loss_global_CLKD_mutiscale += scale_contrastive_loss(
                        q_g, k, self.loss_func, self.T, weight=5.0
                    )
                if use_scale_kd:
                    loss_global_CLKD_mutiscale += scale_distill_loss(
                        q_g, q, k_g, k, weight=5.0, zeta=zeta
                    )
                if transfer_enabled:
                    transfer_teacher_slices.append(q_g_raw)
                    transfer_student_slices.append(k_raw)

        if use_cross_scale_negatives and cross_teacher_slices:
            loss_global_CLKD_mutiscale += cross_scale_contrastive_loss(
                cross_teacher_slices,
                cross_student_slices,
                loss_func=self.loss_func,
                temperature=self.T,
                weights=[5.0] * len(cross_teacher_slices),
                include_same_sample=scale_cl_cfg["include_same_sample"],
            )

        if use_cross_scale_positives and cross_teacher_slices:
            loss_global_CLKD_mutiscale += cross_scale_positive_contrastive_loss(
                cross_teacher_slices,
                cross_student_slices,
                loss_func=self.loss_func,
                temperature=self.T,
                weights=[5.0] * len(cross_teacher_slices),
            )

        scale_reg_raw = torch.tensor(0.0, device=device)
        if use_scale_reg and cross_teacher_slices:
            scale_reg_raw = global_direction_diversity_loss(
                cross_student_slices,
                cross_teacher_slices,
            )
        scale_dep_raw = torch.tensor(0.0, device=device)
        if use_scale_dep and dep_student_slices:
            scale_dep_raw = cross_scale_dependency_uniformity_loss(
                dep_student_slices,
                mode=scale_dep_cfg["mode"],
                temperature=scale_dep_cfg["temperature"],
                include_diagonal=scale_dep_cfg["include_diagonal"],
                center=scale_dep_cfg["center"],
                eps=scale_dep_cfg["eps"],
            )

        num_selected = float(len(selected_scales))
        loss = loss / num_selected
        loss_local_jointCLKD = loss_local_jointCLKD / num_selected
        loss_global_CLKD_mutiscale = loss_global_CLKD_mutiscale / num_selected
        loss_local_CLKD_mutiscale = loss_local_CLKD_mutiscale / num_selected

        transfer_loss = torch.tensor(0.0, device=device)
        if transfer_enabled and transfer_teacher_slices:
            transfer_loss = scale_transfer_loss_from_slices(
                transfer_teacher_slices,
                transfer_student_slices,
                loss_func=self.loss_func,
                temperature=self._scale_transfer_temperature(transfer_cfg),
                weight=transfer_cfg["weight"],
                reduction=transfer_cfg["reduction"],
                scale_weights=transfer_scale_weights,
                normalize_full=transfer_cfg["normalize_full"],
                symmetric=transfer_cfg["symmetric"],
            )
        scaled_global = torch.tensor(0.0, device=device)
        if transfer_enabled:
            scaled_global = scaled_global + transfer_loss
        if not replace_existing:
            scaled_global = scaled_global + loss_global_CLKD_mutiscale * zeta * 0.1 * scale_global_weight
        scaled_joint = (
            torch.tensor(0.0, device=device)
            if replace_existing
            else loss_local_jointCLKD * gamma * 0.5 * joint_weight
        )
        scaled_local = loss_local_CLKD_mutiscale * gamma * 0.1 * scale_local_weight
        scaled_scale_reg = scale_reg_raw * scale_reg_cfg["weight"]
        scaled_scale_dep = scale_dep_raw * scale_dep_cfg["weight"]
        loss += scaled_global
        loss += scaled_joint
        loss += scaled_local
        loss += scaled_scale_reg
        loss += scaled_scale_dep

        zero = torch.tensor(0.0, device=device)
        breakdown = self._loss_record(
            loss,
            base=loss - scaled_global - scaled_joint - scaled_local - scaled_scale_reg - scaled_scale_dep,
            structure=zero,
            joint=scaled_joint,
            scale=scaled_global + scaled_local + scaled_scale_reg + scaled_scale_dep,
            scale_local=scaled_local,
            scale_global=scaled_global,
            scale_reg=scaled_scale_reg,
            scale_dep=scaled_scale_dep,
            cca=zero,
            sdl=zero,
            proximal=zero,
            primary_scale=int(selected_scales[0]) if selected_scales else -1,
        )
        return loss, zero, zero, breakdown

    def _capacity_selected_scale_training_mode(self):
        cap_cfg = self.config.get("capacity", {}) or {}
        if str(cap_cfg.get("allocation_mode", "")).strip().lower() != "capacity_csv":
            return "per_scale"
        mode = str(cap_cfg.get("selected_scale_training", "stitched")).strip().lower()
        aliases = {
            "concat": "stitched",
            "cat": "stitched",
            "stitched_local": "stitched",
            "local_submodel": "stitched",
            "per-scale": "per_scale",
            "scale": "per_scale",
        }
        return aliases.get(mode, mode)

    def _forward_capacity_submodel_tensors(self, model, x, selected_scales, slot_masks=None):
        """Spilter 子模型：FedCSL ``forward`` 同源管线（LN→按尺度拼 mix），仅在所选尺度上编码。

        各分支 ``forward_subset`` 后，对拼接向量做与 ``forward`` 同结构的 layer_norm，再按全局尺度边界拆行并与
        eu/co/cc 拼接；返回 stitched 与 ``per_scale_cat`` 供辅助项复用。
        slot_masks（容量模式）：全局尺度索引 -> (eu,co,cc) 活跃槽宽，掩码未分配槽位。
        """
        enc = getattr(model, "encode_mix_forward_selected_scales", None)
        if enc is None:
            raise RuntimeError("mix 模型需实现 encode_mix_forward_selected_scales")
        return enc(x, selected_scales, masking=False, slot_masks=slot_masks)

    def _encode_stitched_scales(self, model, x, selected_scales):
        # FedCSL 同源：见 encode_mix_forward_selected_scales（非旧的「每分支 LN 再拼」stitched_cat）。
        stitched, _ = self._forward_capacity_submodel_tensors(model, x, selected_scales)
        return stitched

    @staticmethod
    def _cat_slices_from_full_forward(model, feat: torch.Tensor, selected_scales) -> torch.Tensor:
        """从单次 ``forward(optimize=None)`` 输出中拼接所选尺度切片（FedCSL 同源表征）。"""
        parts = [model.slice_scale_features(feat, int(s)) for s in selected_scales]
        return torch.cat(parts, dim=1)

    def _stitched_feature_source(self):
        sp_cfg = self.config.get("capacity") or {}
        # 默认 selected_scales_only：FedCSL ``forward`` 同源 LN→reshape 语义下的子尺度编码（``encode_mix_forward_selected_scales``），
        # 不做全 8 尺度分支 forward。
        return str(sp_cfg.get("stitched_feature_source", "selected_scales_only")).strip().lower()

    def _compute_stitched_selected_scale_losses(self, x_q, x_k, scale_indices, gamma, zeta, algo_name):
        device = x_q.device
        selected_scales = self._normalize_scale_indices(
            scale_indices, len(self.shapelets_size_and_len)
        )
        if not selected_scales:
            selected_scales = [0]
        scale_weights = self._selected_scale_loss_weights(selected_scales)

        # --- 表征来源 -----------------------------------------------------------
        # ``selected_scales_only``（默认）：``encode_mix_forward_selected_scales``（FedCSL 同源管线，仅所选尺度）；辅助项复用。
        # ``forward_slices``：全尺度 ``forward(optimize=None)`` + 切片（与 FedCSL 表征完全一致的对照）。
        # ``subset_ln_forward_scale``：FedCSL 同源 stitched 编码 + 辅助项再 ``encode_scale`` 一遍（旧版复现）。
        src = self._stitched_feature_source()
        slot_masks = getattr(self, "Capacity_Slot_Masks", None)
        if slot_masks is not None and src != "selected_scales_only":
            raise RuntimeError(
                "Capacity slot masks require stitched_feature_source=selected_scales_only"
            )
        use_forward_slices = (
            src in ("forward_slices", "fedcsl", "slice", "slices")
            and hasattr(self.model, "slice_scale_features")
            and (
                self.Global_Model is None
                or hasattr(self.Global_Model, "slice_scale_features")
            )
        )
        use_legacy_duplicate_aux = src in (
            "subset_ln_forward_scale",
            "legacy_duplicate_forward",
        )
        has_mix_submodel = (
            hasattr(self.model, "shapelets_euclidean")
            and hasattr(self.model, "shapelets_cosine")
            and hasattr(self.model, "shapelets_cross_correlation")
        )
        teacher_mix_ok = (
            self.Global_Model is None
            or (
                hasattr(self.Global_Model, "shapelets_euclidean")
                and hasattr(self.Global_Model, "shapelets_cosine")
                and hasattr(self.Global_Model, "shapelets_cross_correlation")
            )
        )

        feat_q = feat_k = None
        pcs_q = pcs_k = None
        pcs_g_q = pcs_g_k = None

        if use_forward_slices:
            feat_q = self.model(x_q, optimize=None, masking=False)
            feat_k = self.model(x_k, optimize=None, masking=False)
            q = self._cat_slices_from_full_forward(self.model, feat_q, selected_scales)
            k = self._cat_slices_from_full_forward(self.model, feat_k, selected_scales)
        elif use_legacy_duplicate_aux and has_mix_submodel:
            q = self._encode_stitched_scales(self.model, x_q, selected_scales)
            k = self._encode_stitched_scales(self.model, x_k, selected_scales)
        elif has_mix_submodel and teacher_mix_ok:
            q, pcs_q = self._forward_capacity_submodel_tensors(
                self.model, x_q, selected_scales, slot_masks=slot_masks
            )
            k, pcs_k = self._forward_capacity_submodel_tensors(
                self.model, x_k, selected_scales, slot_masks=slot_masks
            )
        else:
            raise RuntimeError(
                "Spilter stitched 需要 mix-distance 模型（含 shapelets_euclidean/cosine/cross_correlation），"
                "或请将 stitched_feature_source 设为 forward_slices。"
            )

        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)

        base_weight = self._loss_weight('loss_base_weight')
        joint_weight = self._loss_weight('loss_joint_weight')
        scale_local_weight = self._loss_weight('loss_scale_local_weight')
        scale_global_weight = self._loss_weight('loss_scale_global_weight')
        loss_base = local_infonce_loss(q, k, self.loss_func, self.T) * gamma * base_weight
        loss = loss_base.clone()
        loss_local_jointCLKD = torch.tensor(0.0, device=device)
        loss_global_CLKD_mutiscale = torch.tensor(0.0, device=device)
        loss_local_CLKD_mutiscale = torch.tensor(0.0, device=device)

        ab = self.config.get("ablation", {}) or {}
        transfer_cfg = self._scale_transfer_config()
        transfer_enabled = bool(transfer_cfg["enabled"])
        replace_existing = transfer_enabled and bool(transfer_cfg.get("replace_existing", True))
        if replace_existing:
            use_joint_cl = False
            use_joint_kd = False
            use_scale_cl = False
            use_scale_kd = False
        else:
            use_joint_cl = bool(ab.get("UseJointCL", False))
            use_joint_kd = bool(ab.get("UseJointKD", False))
            use_scale_cl = bool(ab.get("UseScaleCL", False))
            use_scale_kd = bool(ab.get("UseScaleKD", False))
        transfer_scale_weights = transfer_cfg["scale_weights"]
        if transfer_scale_weights is not None and len(transfer_scale_weights) == len(
            self.shapelets_size_and_len
        ):
            transfer_scale_weights = [transfer_scale_weights[i] for i in selected_scales]
        transfer_teacher_slices = []
        transfer_student_slices = []
        scale_cl_cfg = self._scale_cl_config()
        scale_reg_cfg = self._scale_reg_config()
        use_cross_scale_negatives = bool(
            use_scale_cl and scale_cl_cfg["cross_scale_negatives"]
        )
        use_cross_scale_positives = bool(
            use_scale_cl and scale_cl_cfg["cross_scale_positives"]
        )
        use_cross_scale_pool = use_cross_scale_negatives or use_cross_scale_positives
        use_scale_reg = bool(scale_reg_cfg["enabled"])
        scale_dep_cfg = self._scale_dep_config()
        use_scale_dep = bool(scale_dep_cfg["enabled"])
        cross_teacher_slices = []
        cross_student_slices = []
        dep_student_slices = []

        if self.Global_Model is not None:
            with torch.no_grad():
                if use_forward_slices:
                    feat_g_q = self.Global_Model(x_q, optimize=None, masking=False)
                    feat_g_k = self.Global_Model(x_k, optimize=None, masking=False)
                    q_g = self._cat_slices_from_full_forward(self.Global_Model, feat_g_q, selected_scales)
                    k_g = self._cat_slices_from_full_forward(self.Global_Model, feat_g_k, selected_scales)
                elif use_legacy_duplicate_aux:
                    q_g = self._encode_stitched_scales(self.Global_Model, x_q, selected_scales)
                    k_g = self._encode_stitched_scales(self.Global_Model, x_k, selected_scales)
                else:
                    q_g, pcs_g_q = self._forward_capacity_submodel_tensors(
                        self.Global_Model, x_q, selected_scales, slot_masks=slot_masks
                    )
                    k_g, pcs_g_k = self._forward_capacity_submodel_tensors(
                        self.Global_Model, x_k, selected_scales, slot_masks=slot_masks
                    )
            q_g = nn.functional.normalize(q_g, dim=1)
            k_g = nn.functional.normalize(k_g, dim=1)

            if use_joint_cl:
                loss_local_jointCLKD += joint_contrastive_loss(q_g, k, self.loss_func, self.T)
            if use_joint_kd:
                loss_local_jointCLKD += joint_distill_loss(q, q_g, k, k_g, zeta)

        for scale_idx in selected_scales:
            si = int(scale_idx)
            if use_forward_slices:
                qi_raw = self.model.slice_scale_features(feat_q, si)
                ki_raw = self.model.slice_scale_features(feat_k, si)
            elif use_legacy_duplicate_aux:
                qi_raw = self.model.encode_scale(x_q, si, masking=False)
                ki_raw = self.model.encode_scale(x_k, si, masking=False)
            else:
                qi_raw = pcs_q[si]
                ki_raw = pcs_k[si]
            qi = nn.functional.normalize(qi_raw, dim=1)
            ki = nn.functional.normalize(ki_raw, dim=1)
            if use_scale_dep:
                dep_student_slices.append(ki_raw)
            scale_weight = scale_weights.get(si, 5.0)
            loss_local_CLKD_mutiscale += local_infonce_loss(qi, ki, self.loss_func, self.T) * scale_weight

            if self.Global_Model is not None:
                with torch.no_grad():
                    if use_forward_slices:
                        qi_g_raw = self.Global_Model.slice_scale_features(feat_g_q, si)
                        ki_g_raw = self.Global_Model.slice_scale_features(feat_g_k, si)
                    elif use_legacy_duplicate_aux:
                        qi_g_raw = self.Global_Model.encode_scale(x_q, si, masking=False)
                        ki_g_raw = self.Global_Model.encode_scale(x_k, si, masking=False)
                    else:
                        qi_g_raw = pcs_g_q[si]
                        ki_g_raw = pcs_g_k[si]
                qi_g = nn.functional.normalize(qi_g_raw, dim=1)
                ki_g = nn.functional.normalize(ki_g_raw, dim=1)
                if (use_scale_cl and use_cross_scale_pool) or use_scale_reg:
                    cross_teacher_slices.append(qi_g_raw)
                    cross_student_slices.append(ki_raw)
                elif use_scale_cl:
                    loss_global_CLKD_mutiscale += scale_contrastive_loss(
                        qi_g, ki, self.loss_func, self.T, weight=5.0
                    )
                if use_scale_kd:
                    loss_global_CLKD_mutiscale += scale_distill_loss(
                        qi_g, qi, ki_g, ki, weight=5.0, zeta=zeta
                    )
                if transfer_enabled:
                    transfer_teacher_slices.append(qi_g_raw)
                    transfer_student_slices.append(ki_raw)

        if use_cross_scale_negatives and cross_teacher_slices:
            loss_global_CLKD_mutiscale += cross_scale_contrastive_loss(
                cross_teacher_slices,
                cross_student_slices,
                loss_func=self.loss_func,
                temperature=self.T,
                weights=[5.0] * len(cross_teacher_slices),
                include_same_sample=scale_cl_cfg["include_same_sample"],
            )
        if use_cross_scale_positives and cross_teacher_slices:
            loss_global_CLKD_mutiscale += cross_scale_positive_contrastive_loss(
                cross_teacher_slices,
                cross_student_slices,
                loss_func=self.loss_func,
                temperature=self.T,
                weights=[5.0] * len(cross_teacher_slices),
            )

        scale_reg_raw = torch.tensor(0.0, device=device)
        if use_scale_reg and cross_teacher_slices:
            scale_reg_raw = global_direction_diversity_loss(
                cross_student_slices,
                cross_teacher_slices,
            )
        scale_dep_raw = torch.tensor(0.0, device=device)
        if use_scale_dep and dep_student_slices:
            scale_dep_raw = cross_scale_dependency_uniformity_loss(
                dep_student_slices,
                mode=scale_dep_cfg["mode"],
                temperature=scale_dep_cfg["temperature"],
                include_diagonal=scale_dep_cfg["include_diagonal"],
                center=scale_dep_cfg["center"],
                eps=scale_dep_cfg["eps"],
            )

        num_selected = float(len(selected_scales))
        loss_local_CLKD_mutiscale = loss_local_CLKD_mutiscale / num_selected
        loss_global_CLKD_mutiscale = loss_global_CLKD_mutiscale / num_selected

        transfer_loss = torch.tensor(0.0, device=device)
        if transfer_enabled and transfer_teacher_slices:
            transfer_loss = scale_transfer_loss_from_slices(
                transfer_teacher_slices,
                transfer_student_slices,
                loss_func=self.loss_func,
                temperature=self._scale_transfer_temperature(transfer_cfg),
                weight=transfer_cfg["weight"],
                reduction=transfer_cfg["reduction"],
                scale_weights=transfer_scale_weights,
                normalize_full=transfer_cfg["normalize_full"],
                symmetric=transfer_cfg["symmetric"],
            )
        scaled_global = torch.tensor(0.0, device=device)
        if transfer_enabled:
            scaled_global = scaled_global + transfer_loss
        if not replace_existing:
            scaled_global = scaled_global + loss_global_CLKD_mutiscale * zeta * 0.1 * scale_global_weight
        scaled_joint = (
            torch.tensor(0.0, device=device)
            if replace_existing
            else loss_local_jointCLKD * gamma * 0.5 * joint_weight
        )
        scaled_local = loss_local_CLKD_mutiscale * gamma * 0.1 * scale_local_weight
        scaled_scale_reg = scale_reg_raw * scale_reg_cfg["weight"]
        scaled_scale_dep = scale_dep_raw * scale_dep_cfg["weight"]
        loss += scaled_global
        loss += scaled_joint
        loss += scaled_local
        loss += scaled_scale_reg
        loss += scaled_scale_dep

        zero = torch.tensor(0.0, device=device)
        breakdown = self._loss_record(
            loss,
            base=loss_base,
            structure=zero,
            joint=scaled_joint,
            scale=scaled_global + scaled_local + scaled_scale_reg + scaled_scale_dep,
            scale_local=scaled_local,
            scale_global=scaled_global,
            scale_reg=scaled_scale_reg,
            scale_dep=scaled_scale_dep,
            cca=zero,
            sdl=zero,
            proximal=zero,
            moon=zero,
            primary_scale=int(selected_scales[0]) if selected_scales else -1,
        )
        return loss, zero, zero, breakdown



    def update(self, x, y):
        y_hat = self.model(x)
        loss = self.loss_func(y_hat, y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    # C_accu_q 是长度为L=8的list，每个元素是一个tensor[40,40]
    # x (Bx())
    def update_CL(self, x, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k):
        # 官方 CSL 损失路径（方案二验证专用）：coarse 1.0 + 每尺度 fine 1.0 +
        # λ(cca + λ_S·sdl)，其上扩展全局原型对比与尺度关系对齐（无 gamma/KD/ACF 机制）。
        if self._csl_official:
            return self._update_CL_official(
                x, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k
            )

        config = self.config

        augmentation_list = ['AddNoise(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Crop(int(0.9 * ts_l), seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Pool(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Quantize(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'TimeWarp(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))'
                             ]
        #augmentation_list = ['AddNoise()', 'Pool()', 'Quantize()', 'TimeWarp()']

        ts_l = x.size(2)

        aug1 = np.random.choice(augmentation_list, 1, replace=False)

        x_q = x.transpose(1,2).cpu().numpy()
        for aug in aug1:
            x_q = eval('tsaug.' + aug + '.augment(x_q)')
        x_q = torch.from_numpy(x_q).float()
        x_q = x_q.transpose(1,2)

        if self.to_cuda:
            x_q = x_q.to(self.device)


        aug2 = np.random.choice(augmentation_list, 1, replace=False)
        while (aug2 == aug1).all():
            aug2 = np.random.choice(augmentation_list, 1, replace=False)

        x_k = x.transpose(1,2).cpu().numpy()
        for aug in aug2:
            x_k = eval('tsaug.' + aug + '.augment(x_k)')
        x_k = torch.from_numpy(x_k).float()
        x_k = x_k.transpose(1,2)

        if self.to_cuda:
            x_k = x_k.to(self.device)



        #print(x_q, x_k)

        scale_dims = [int(v) for v in self._model_shapelets_size_and_len().values()]
        num_shapelet_lengths = len(scale_dims)
        #-----------------checked
        pscore = None
        if config['ablation']['UseACF']:
            pscore = self._get_cached_scale_scores(
                x, num_shapelet_lengths, scale_dims
            )
            if pscore is None:
                pscore = period_score(x, alpha=self.beta)

        selected_scale_indices = None
        algo_name = self._algo_name()
        if self._uses_capacity_training():
            selected_scale_indices = list(range(num_shapelet_lengths))

        with torch.autograd.set_detect_anomaly(False):
            gamma = config['model']['params'].get('gamma', 0.5)  # local, 默认值0.5
            zeta = 1 - gamma  # global
            base_weight = self._loss_weight('loss_base_weight')
            joint_weight = self._loss_weight('loss_joint_weight')
            scale_local_weight = self._loss_weight('loss_scale_local_weight')
            scale_global_weight = self._loss_weight('loss_scale_global_weight')
            transfer_cfg = self._scale_transfer_config()
            transfer_enabled = bool(transfer_cfg["enabled"])

            if self._uses_capacity_training():
                loss, loss_cca, loss_sdl, loss_breakdown = self._compute_selected_scale_losses(
                    x_q, x_k, selected_scale_indices, gamma, zeta, algo_name
                )
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                primary_scale = int(selected_scale_indices[0]) if selected_scale_indices else -1
                loss_breakdown["primary_scale"] = primary_scale
                return loss_breakdown, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k

            # q,k  =(8x320)
            q_raw = self.model(x_q, optimize=None, masking=False)
            k_raw = self.model(x_k, optimize=None, masking=False)

            # 归一化 (供后续 SDL / CCA 使用)
            q = nn.functional.normalize(q_raw, dim=1)
            k = nn.functional.normalize(k_raw, dim=1)

            # [基础项] 局部 InfoNCE (algo/contrastive/local_infonce.py)
            loss = local_infonce_loss(q, k, self.loss_func, self.T) * gamma * base_weight
            loss_base = loss.clone()
            loss_local_jointCLKD = torch.tensor(0.0, device=self.device)

            # 全局模型与本地模型的 Joint CL/KD
            # ScaleCL/JointCL 可插到 fedavg/fedprox 等：只要 ablation 打开且有教师。
            _cur_algo = algo_name
            _is_fedcsl_like = _cur_algo in ('fedcsl',)
            ab = config.get("ablation", {}) or {}
            replace_existing = transfer_enabled and bool(
                transfer_cfg.get("replace_existing", True)
            )
            if replace_existing:
                use_joint_cl = False
                use_joint_kd = False
                use_scale_cl = False
                use_scale_kd = False
            else:
                use_joint_cl = bool(ab.get("UseJointCL", False))
                use_joint_kd = bool(ab.get("UseJointKD", False))
                use_scale_cl = bool(ab.get("UseScaleCL", False))
                use_scale_kd = bool(ab.get("UseScaleKD", False))
            if transfer_enabled and not _is_fedcsl_like:
                # FedAvg tuning only toggles JointCL; never pull FedCSL scale
                # CL/KD or JointKD into non-FedCSL base algorithms.
                use_joint_kd = False
                use_scale_cl = False
                use_scale_kd = False
            scale_cl_cfg = self._scale_cl_config()
            scale_reg_cfg = self._scale_reg_config()
            scale_dep_cfg = self._scale_dep_config()
            use_scale_dep = bool(scale_dep_cfg["enabled"])
            use_cross_scale_negatives = bool(
                use_scale_cl and scale_cl_cfg["cross_scale_negatives"]
            )
            use_cross_scale_positives = bool(
                use_scale_cl and scale_cl_cfg["cross_scale_positives"]
            )
            use_cross_scale_pool = use_cross_scale_negatives or use_cross_scale_positives
            use_scale_reg = bool(scale_reg_cfg["enabled"])
            joint_cl_for_fedavg = (
                _cur_algo == 'fedavg'
                and not replace_existing
                and use_joint_cl
            )
            # 仅当任一依赖教师特征的损失开启时才做 Global_Model 前向，
            # 否则 disable-* 只关 loss、不关算力，计时消融会失真。
            need_teacher_feats = (
                self.Global_Model is not None
                and (
                    use_joint_cl
                    or use_joint_kd
                    or use_scale_cl
                    or use_scale_kd
                    or use_scale_reg
                )
            )
            need_scale_local = float(scale_local_weight) > 1e-12
            if transfer_enabled and not _is_fedcsl_like:
                # Non-FedCSL methods never consume the local scale group, so
                # skip its computation when transfer is active.
                need_scale_local = False
            q_g = None
            k_g = None
            teacher_q_raw = None
            if need_teacher_feats:
                with torch.no_grad():
                    teacher_q_raw = self.Global_Model(x_q, optimize=None, masking=False)
                    if use_joint_kd or use_scale_kd:
                        k_g = self.Global_Model(x_k, optimize=None, masking=False)
                q_g = nn.functional.normalize(teacher_q_raw, dim=1)
                if k_g is not None:
                    k_g = nn.functional.normalize(k_g, dim=1)

                # [UseJointCL] 全局↔本地 InfoNCE (algo/contrastive/joint_cl.py)
                if use_joint_cl:
                    loss_local_jointCLKD += joint_contrastive_loss(q_g, k, self.loss_func, self.T)

                # [UseJointKD] 全局↔本地 KL 蒸馏 (algo/contrastive/joint_kd.py)
                if use_joint_kd:
                    loss_local_jointCLKD += joint_distill_loss(q, q_g, k, k_g, zeta)

            transfer_scale_loss = torch.tensor(0.0, device=self.device)
            if transfer_enabled and self.Global_Model is not None:
                if teacher_q_raw is not None:
                    transfer_q_g = teacher_q_raw
                else:
                    with torch.no_grad():
                        transfer_q_g = self.Global_Model(x_q, optimize=None, masking=False)
                transfer_scale_loss = scale_transfer_loss_from_features(
                    transfer_q_g,
                    k_raw,
                    shapelets_size_and_len=self._model_shapelets_size_and_len(),
                    loss_func=self.loss_func,
                    temperature=self._scale_transfer_temperature(transfer_cfg),
                    weight=transfer_cfg["weight"],
                    reduction=transfer_cfg["reduction"],
                    scale_weights=transfer_cfg["scale_weights"],
                    normalize_full=transfer_cfg["normalize_full"],
                    symmetric=transfer_cfg["symmetric"],
                )


            q_scales = []
            k_scales = []

            loss_sdl = 0

            c_normalising_factor_q = self.alpha * c_normalising_factor_q + 1  # Ct
            c_normalising_factor_k = self.alpha * c_normalising_factor_k + 1
            #print(q.shape)
            #print(num_shapelet_lengths)
            precisions = []
            for i in range(num_shapelet_lengths):
                precision = torch.exp(-self.log_vars[i]) #方差倒数
                precisions.append(precision)

            # precision_tensor = torch.tensor(precisions)
            # precisions = F.softmax(precision_tensor, dim=0)


            scale_index = 0
            loss_global_CLKD_mutiscale = torch.tensor(0.0,device=self.device)
            loss_local_CLKD_mutiscale = torch.tensor(0.0,device=self.device)

            # 先填齐各尺度权重（ACF 或常数），供批量化 / 逐尺度循环共用。
            for length_i in range(num_shapelet_lengths):
                if config['ablation']['UseACF'] and pscore is not None:
                    self.shapelet_weight = pscore
                    w = float(pscore[length_i]) if length_i < len(pscore) else 1.0
                    if not np.isfinite(w):
                        w = 1.0
                    if w <= 0:
                        w = 1.0
                    precisions[length_i] = w * 5
                else:
                    precisions[length_i] = 1.0

            precision_tensor = torch.tensor(
                [float(p) for p in precisions],
                device=self.device,
                dtype=q.dtype,
            )
            use_batched_scale = (
                _BATCHED_SCALE
                and len(set(scale_dims)) == 1
                and not use_cross_scale_pool
            )

            # 多尺度 CL/KD：默认逐尺度小矩阵；FEDCSL_BATCHED_SCALE=1 时 bmm 批量化。
            if use_batched_scale and (
                need_scale_local
                or (need_teacher_feats and (use_scale_cl or use_scale_kd))
            ):
                if need_scale_local:
                    loss_local_CLKD_mutiscale = batched_scale_local_infonce(
                        q, k, num_shapelet_lengths, self.T, precision_tensor
                    )
                if need_teacher_feats and use_scale_cl and not use_cross_scale_pool:
                    loss_global_CLKD_mutiscale = loss_global_CLKD_mutiscale + batched_scale_contrastive(
                        q_g, k, num_shapelet_lengths, self.T, precision_tensor
                    )
                if need_teacher_feats and use_scale_kd:
                    loss_global_CLKD_mutiscale = loss_global_CLKD_mutiscale + batched_scale_distill(
                        q_g, q, k_g, k, num_shapelet_lengths, precision_tensor, zeta
                    )

            q_g_slices = []
            k_slices = []
            scale_reg_raw = torch.tensor(0.0, device=self.device)
            scale_dep_raw = torch.tensor(0.0, device=self.device)
            need_cross_teacher_slices = need_teacher_feats and (
                (use_scale_cl and use_cross_scale_pool) or use_scale_reg
            )
            if need_cross_teacher_slices or use_scale_dep:
                scale_offset = 0
                for scale_width in scale_dims:
                    scale_end = scale_offset + int(scale_width)
                    k_slices.append(k[:, scale_offset:scale_end])
                    if need_cross_teacher_slices:
                        q_g_slices.append(q_g[:, scale_offset:scale_end])
                    scale_offset = scale_end

            if need_teacher_feats and use_cross_scale_negatives:
                loss_global_CLKD_mutiscale = (
                    loss_global_CLKD_mutiscale
                    + cross_scale_contrastive_loss(
                        q_g_slices,
                        k_slices,
                        loss_func=self.loss_func,
                        temperature=self.T,
                        weights=[float(p) for p in precisions],
                        include_same_sample=scale_cl_cfg["include_same_sample"],
                    )
                )
            elif need_teacher_feats and use_cross_scale_positives:
                loss_global_CLKD_mutiscale = (
                    loss_global_CLKD_mutiscale
                    + cross_scale_positive_contrastive_loss(
                        q_g_slices,
                        k_slices,
                        loss_func=self.loss_func,
                        temperature=self.T,
                        weights=[float(p) for p in precisions],
                    )
                )

            if use_scale_reg and q_g_slices:
                scale_reg_raw = global_direction_diversity_loss(
                    k_slices,
                    q_g_slices,
                )
            if use_scale_dep and k_slices:
                scale_dep_raw = cross_scale_dependency_uniformity_loss(
                    k_slices,
                    mode=scale_dep_cfg["mode"],
                    temperature=scale_dep_cfg["temperature"],
                    include_diagonal=scale_dep_cfg["include_diagonal"],
                    center=scale_dep_cfg["center"],
                    eps=scale_dep_cfg["eps"],
                )

            # 多尺度本地与全局对齐 + CCA/SDL 结构项（结构项仍逐尺度，状态依赖 C_accu）。
            scale_offset = 0
            for length_i, scale_width in enumerate(scale_dims):
                scale_start = scale_offset
                scale_end = scale_offset + int(scale_width)
                scale_offset = scale_end
                # 提取对应 scale 的表征切片
                qi = q[:, scale_start:scale_end]
                ki = k[:, scale_start:scale_end]

                if not use_batched_scale:
                    # [基础项] 本地 scale 对比；权重为 0 时跳过算力
                    if need_scale_local:
                        loss_local_CLKD_mutiscale += precisions[length_i] * local_infonce_loss(
                            qi, ki, self.loss_func, self.T
                        )

                    if need_teacher_feats and (use_scale_cl or use_scale_kd):
                        qi_g = q_g[:, scale_start:scale_end]
                        ki_g = k_g[:, scale_start:scale_end] if use_scale_kd else None

                        # [UseScaleCL] 多尺度全局↔本地 InfoNCE (algo/contrastive/scale_cl.py)
                        if use_scale_cl and not use_cross_scale_pool:
                            loss_global_CLKD_mutiscale += scale_contrastive_loss(
                                qi_g, ki, self.loss_func, self.T, weight=precisions[length_i]
                            )

                        # [UseScaleKD] 多尺度全局↔本地 KL 蒸馏 (algo/contrastive/scale_kd.py)
                        if use_scale_kd:
                            loss_global_CLKD_mutiscale += scale_distill_loss(
                                qi_g, qi, ki_g, ki, weight=precisions[length_i], zeta=zeta
                            )


                q_scales.append(qi)

                # 单样本 batch 无法估计协方差（B-1=0）。直接跳过本尺度累积，
                # 避免 inf/NaN 经聚合扩散到全局模型。
                if qi.shape[0] > 1:
                    C_mini_q = torch.matmul(qi.t(), qi) / (qi.shape[0] - 1)
                    C_accu_t_q = self.alpha * C_accu_q[length_i] + C_mini_q
                    C_appx_q = C_accu_t_q / c_normalising_factor_q
                    loss_sdl += torch.norm(C_appx_q.flatten()[:-1].view(C_appx_q.shape[0] - 1, C_appx_q.shape[0] + 1)[:, 1:], 1).sum()
                    C_accu_q[length_i] = C_accu_t_q.detach()
                k_scales.append(ki)

                if ki.shape[0] > 1:
                    C_mini_k = torch.matmul(ki.t(), ki) / (ki.shape[0] - 1)
                    C_accu_t_k = self.alpha * C_accu_k[length_i] + C_mini_k
                    C_appx_k = C_accu_t_k / c_normalising_factor_k
                    loss_sdl += torch.norm(C_appx_k.flatten()[:-1].view(C_appx_k.shape[0] - 1, C_appx_k.shape[0] + 1)[:, 1:], 1).sum()
                    C_accu_k[length_i] = C_accu_t_k.detach()

                # 计算对应scale的方差不确定性权重



                scale_index += 1



            loss_cca = 0.5 * self._scale_cca_variance(q_scales) + 0.5 * self._scale_cca_variance(k_scales)
            loss_structure = torch.tensor(0.0, device=self.device)
            # 原文
            loss_structure = self.l3 * (loss_cca + self.l4 * loss_sdl)
            loss += loss_structure

            # print("loss_cca: ",loss_cca.item())
            #print("loss_sdl: ",loss_sdl.item())
            #print("loss: ",loss.item())

            scaled_global_clkd = torch.tensor(0.0, device=self.device)
            scaled_joint_clkd = torch.tensor(0.0, device=self.device)
            scaled_local_clkd = torch.tensor(0.0, device=self.device)
            scaled_scale_reg = torch.tensor(0.0, device=self.device)
            scaled_scale_dep = torch.tensor(0.0, device=self.device)
            if transfer_enabled:
                scaled_global_clkd = scaled_global_clkd + transfer_scale_loss
            if _is_fedcsl_like:
                if not replace_existing:
                    scaled_global_clkd = (
                        scaled_global_clkd
                        + loss_global_CLKD_mutiscale * zeta * 0.1 * scale_global_weight
                    )
                    scaled_joint_clkd = loss_local_jointCLKD * gamma * 0.5 * joint_weight
                scaled_local_clkd = loss_local_CLKD_mutiscale * gamma * 0.1 * scale_local_weight
            elif transfer_enabled:
                # Transfer mode keeps the local FedAvg tuning semantics:
                # only an explicitly enabled JointCL can coexist with transfer.
                if not replace_existing and joint_cl_for_fedavg:
                    scaled_joint_clkd = loss_local_jointCLKD * gamma * 0.5 * joint_weight
            else:
                # Pluggable Joint/Scale CL/KD on other shapelet-path methods.
                if use_scale_cl or use_scale_kd:
                    scaled_global_clkd = (
                        scaled_global_clkd
                        + loss_global_CLKD_mutiscale * zeta * 0.1 * scale_global_weight
                    )
                if use_joint_cl or use_joint_kd:
                    scaled_joint_clkd = loss_local_jointCLKD * gamma * 0.5 * joint_weight
                if need_scale_local:
                    scaled_local_clkd = loss_local_CLKD_mutiscale * gamma * 0.1 * scale_local_weight
            if use_scale_reg:
                scaled_scale_reg = scale_reg_raw * scale_reg_cfg["weight"]
            if use_scale_dep:
                scaled_scale_dep = scale_dep_raw * scale_dep_cfg["weight"]
            loss += scaled_global_clkd
            loss += scaled_joint_clkd
            loss += scaled_local_clkd
            loss += scaled_scale_reg
            loss += scaled_scale_dep

            loss_proximal = torch.tensor(0.0, device=self.device)

            if config.get('algo', 'fedcsl') == 'fedprox' and self.Global_Model != None:

                proximal_term = 0.0
                mu = 1e-5
                for w, w_global in zip(self.model.parameters(), self.Global_Model.parameters()):
                    proximal_term += torch.norm(w - w_global, p=2) ** 2  # L2 范数平方
                loss_proximal = (mu / 2) * proximal_term
                loss += loss_proximal
                # print("loss_csl: ",loss_csl.item())
                # print("proximal_term: ",(mu / 2) * proximal_term.item())

            loss_moon = torch.tensor(0.0, device=self.device)
            if config.get('algo', 'fedcsl') == 'moon' and self.Global_Model is not None and self.Previous_Model is not None:
                moon_cfg = config.get("moon", {}) or {}
                moon_mu = float(moon_cfg.get("mu", 1.0))
                moon_temperature = float(moon_cfg.get("temperature", self.T))
                with torch.no_grad():
                    q_g = self.Global_Model(x_q, optimize=None, masking=False)
                    q_prev = self.Previous_Model(x_q, optimize=None, masking=False)
                    q_g = nn.functional.normalize(q_g, dim=1)
                    q_prev = nn.functional.normalize(q_prev, dim=1)
                loss_moon = moon_contrastive_loss(
                    q,
                    q_g,
                    q_prev,
                    temperature=moon_temperature,
                ) * moon_mu
                loss += loss_moon


            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


        loss_breakdown = self._loss_record(
            loss,
            base=loss_base,
            structure=loss_structure,
            joint=scaled_joint_clkd,
            scale=scaled_global_clkd + scaled_local_clkd + scaled_scale_reg + scaled_scale_dep,
            scale_local=scaled_local_clkd,
            scale_global=scaled_global_clkd,
            scale_reg=scaled_scale_reg,
            scale_dep=scaled_scale_dep,
            cca=loss_cca,
            sdl=loss_sdl,
            proximal=loss_proximal,
            moon=loss_moon,
            primary_scale=0,
        )
        return loss_breakdown, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k



    def _update_CL_official(self, x, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k):
        """官方 CSL 损失（与 real2fish/CSL 的 update_CL 一致）：

            loss = InfoNCE(q,k)                # coarse, 权重 1.0
                 + Σ_r InfoNCE(qi,ki)          # fine, 每尺度权重 1.0
                 + λ(loss_cca + λ_S·loss_sdl)  # 多尺度对齐（λ=l3, λ_S=l4）

        其上按 docs/损失联邦化方案.md §2 扩展：
            + λ_P · L_Proto     （全局原型软分配对比，2.1）
            + λ_R · L_Relation  （跨客户端尺度关系对齐，2.2）
        """
        augmentation_list = ['AddNoise(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Crop(int(0.9 * ts_l), seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Pool(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'Quantize(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))',
                             'TimeWarp(seed=np.random.randint(2 ** 32 - 1,dtype = np.int64))'
                             ]

        ts_l = x.size(2)

        aug1 = np.random.choice(augmentation_list, 1, replace=False)
        x_q = x.transpose(1, 2).cpu().numpy()
        for aug in aug1:
            x_q = eval('tsaug.' + aug + '.augment(x_q)')
        x_q = torch.from_numpy(x_q).float().transpose(1, 2)
        if self.to_cuda:
            x_q = x_q.to(self.device)

        aug2 = np.random.choice(augmentation_list, 1, replace=False)
        while (aug2 == aug1).all():
            aug2 = np.random.choice(augmentation_list, 1, replace=False)
        x_k = x.transpose(1, 2).cpu().numpy()
        for aug in aug2:
            x_k = eval('tsaug.' + aug + '.augment(x_k)')
        x_k = torch.from_numpy(x_k).float().transpose(1, 2)
        if self.to_cuda:
            x_k = x_k.to(self.device)

        scale_dims = [int(v) for v in self.shapelets_size_and_len.values()]
        n_scales = len(scale_dims)

        q_raw = self.model(x_q, optimize=None, masking=False)
        k_raw = self.model(x_k, optimize=None, masking=False)

        # 归一化（与官方一致：先整体归一化，逐尺度切片后再由 local_infonce_loss 内部重归一化）
        q = nn.functional.normalize(q_raw, dim=1)
        k = nn.functional.normalize(k_raw, dim=1)

        # [coarse] 权重 1.0
        loss = local_infonce_loss(q, k, self.loss_func, self.T)
        loss_base = loss.detach()

        q_scales = []
        k_scales = []
        q_sum = None
        q_square_sum = None
        k_sum = None
        k_square_sum = None
        loss_sdl = torch.tensor(0.0, device=self.device)
        c_normalising_factor_q = self.alpha * c_normalising_factor_q + 1
        c_normalising_factor_k = self.alpha * c_normalising_factor_k + 1

        loss_fine = torch.tensor(0.0, device=self.device)
        offset = 0
        for length_i in range(n_scales):
            w = int(scale_dims[length_i])
            qi = q[:, offset:offset + w]
            ki = k[:, offset:offset + w]
            offset += w

            # [fine] 每尺度 InfoNCE，权重 1.0（循环内累加，循环后并入总损失）
            loss_fine = loss_fine + local_infonce_loss(qi, ki, self.loss_func, self.T)

            q_sum = qi if q_sum is None else q_sum + qi
            q_square_sum = qi * qi if q_square_sum is None else q_square_sum + qi * qi
            k_sum = ki if k_sum is None else k_sum + ki
            k_square_sum = ki * ki if k_square_sum is None else k_square_sum + ki * ki

            # [SDL] 软正交：EMA 协方差非对角 L1（与官方逐字一致）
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

            q_scales.append(qi)
            k_scales.append(ki)

        loss = loss + loss_fine

        # [CCA] 多尺度共识（官方）
        loss_cca = 0.5 * torch.sum(q_square_sum - q_sum * q_sum / n_scales) + 0.5 * torch.sum(
            k_square_sum - k_sum * k_sum / n_scales
        )
        # [结构项] λ(cca + λ_S·sdl)，λ=l3、λ_S=l4（官方默认 0.01 / 1.0）
        loss_structure = self.l3 * (loss_cca + self.l4 * loss_sdl)
        loss = loss + loss_structure

        # —— FedX 扩展（docs/fedx和csl加损失优化.md）——
        # (1) 实例级全局对齐 β·‖Z̄ − Z_g‖²_F：同一样本跨尺度均值 ↔ 全局模型实例表示
        # (2) 尺度级全局对比 γ·Σ_r InfoNCE(q_r, g_r)
        # (3) 尺度级全局关系 γ·λ_r·‖A_local − A_g‖²_F（尺度均值余弦矩阵）
        loss_fedx = torch.tensor(0.0, device=self.device)
        if self._fedx_enabled and self.Global_Model is not None:
            gm = self.Global_Model
            with torch.no_grad():
                z_g_q = gm(x_q, optimize=None, masking=False)
                z_g_k = gm(x_k, optimize=None, masking=False)
            z_g_q = nn.functional.normalize(z_g_q, dim=1)
            z_g_k = nn.functional.normalize(z_g_k, dim=1)
            gq_scales, gk_scales = [], []
            offset = 0
            for length_i in range(n_scales):
                w = int(scale_dims[length_i])
                gq_scales.append(z_g_q[:, offset:offset + w])
                gk_scales.append(z_g_k[:, offset:offset + w])
                offset += w
            # (1) 实例级对齐
            zbar_q = nn.functional.normalize(sum(q_scales) / n_scales, dim=1)
            zbar_k = nn.functional.normalize(sum(k_scales) / n_scales, dim=1)
            zbar_g_q = nn.functional.normalize(sum(gq_scales) / n_scales, dim=1)
            zbar_g_k = nn.functional.normalize(sum(gk_scales) / n_scales, dim=1)
            align = ((zbar_q - zbar_g_q).pow(2).sum()
                     + (zbar_k - zbar_g_k).pow(2).sum()) * self._fedx_beta / 2.0
            # (2) 尺度级全局对比
            contrast = torch.tensor(0.0, device=self.device)
            for r in range(n_scales):
                contrast = contrast + local_infonce_loss(
                    q_scales[r], gq_scales[r], self.loss_func, self.T)
                contrast = contrast + local_infonce_loss(
                    k_scales[r], gk_scales[r], self.loss_func, self.T)
            contrast = contrast / (2.0 * n_scales)
            # (3) 尺度级全局关系
            def _rel_mat(scales):
                zs = [nn.functional.normalize(s.mean(dim=0), dim=0) for s in scales]
                Z = torch.stack(zs, dim=0)
                return Z @ Z.t()
            rel = ((_rel_mat(q_scales) - _rel_mat(gq_scales)).pow(2).sum()
                   + (_rel_mat(k_scales) - _rel_mat(gk_scales)).pow(2).sum()) * self._fedx_lambda_r / 2.0
            loss_fedx = (contrast + rel) * self._fedx_gamma + align
            loss = loss + loss_fedx

        # —— 方案二 2.1：全局原型软分配对比（软目标 detach，SwAV 式；置信度过滤）——
        # 尺度数（+联合空间）平均，λ_P=1.0 时量级与 coarse 项可比
        loss_proto = torch.tensor(0.0, device=self.device)
        if self._proto_weight > 0 and self.Global_Prototypes is not None:
            P_scales = self.Global_Prototypes.get("scales") or {}
            n_terms = 0
            for r in range(n_scales):
                P = P_scales.get(int(r))
                if P is None:
                    continue
                # 原型按逐尺度 L2 归一化构建（client_prototype_stats），
                # 这里同样对切片逐尺度重归一化，保证 sims 是余弦（与官方 fine 项同口径）
                loss_proto = loss_proto + proto_soft_contrast_loss(
                    nn.functional.normalize(q_scales[r], dim=1), P.to(self.device),
                    self.T, self._proto_temperature,
                    conf_mult=self._proto_conf_mult,
                )
                n_terms += 1
            P_joint = self.Global_Prototypes.get("joint")
            if P_joint is not None:
                loss_proto = loss_proto + proto_soft_contrast_loss(
                    q, P_joint.to(self.device),
                    self.T, self._proto_temperature,
                    conf_mult=self._proto_conf_mult,
                )
                n_terms += 1
            if n_terms > 0:
                loss_proto = (loss_proto / n_terms) * self._proto_weight
            else:
                loss_proto = torch.tensor(0.0, device=self.device)
            loss = loss + loss_proto

        # —— 方案二 2.2：跨客户端尺度关系对齐（A_k = 批次尺度均值余弦 → A_g）——
        loss_relation = torch.tensor(0.0, device=self.device)
        if self._relation_weight > 0 and self.Global_Relation is not None:
            A_g, valid = self.Global_Relation
            loss_relation = relation_alignment_loss(
                [qi.mean(dim=0) for qi in q_scales],
                A_g, valid,
                weight=self._relation_weight,
            )
            loss = loss + loss_relation

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        loss_breakdown = self._loss_record(
            loss,
            base=loss_base,
            structure=loss_structure,
            scale_local=loss_fine,
            cca=loss_cca,
            sdl=loss_sdl,
            proto=loss_proto,
            relation=loss_relation,
            fedx=loss_fedx,
        )
        return loss_breakdown, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k



    def fine_tune(self, X, Y, epochs=1, batch_size=256, epoch_idx=-1):
        print("use finetune\n")
        if self.optimizer is None:
            raise ValueError("No optimizer set. Please initialize an optimizer via set_optimizer(optim)")

        # convert to pytorch tensors and data set / loader for training
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float).contiguous()

        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, dtype=torch.long).contiguous()

        # 检查数据是否为空
        if X.shape[0] == 0:
            print(f"警告：fine_tune数据集为空，返回空损失列表")
            return []

        train_ds = torch.utils.data.TensorDataset(X, Y)
        sampler = torch.utils.data.distributed.DistributedSampler(train_ds, shuffle=True) if self.is_ddp else None
        
        # 如果数据量小于batch_size，使用drop_last=False，避免所有数据被丢弃
        drop_last = X.shape[0] >= batch_size
        if not drop_last:
            print(f"警告：fine_tune数据量({X.shape[0]})小于batch_size({batch_size})，使用drop_last=False")

        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, drop_last=drop_last)

        # set model in train mode
        self.model.train()

        losses_ce = []
        progress_bar = tqdm(range(epochs), disable=False if self.verbose > 0 else True)

        for epoch in progress_bar:
            if self.is_ddp:
                sampler.set_epoch(epoch + epoch_idx * epochs)

            for (x, y) in train_dl:

                # check if training should be done with regularizer
                if self.to_cuda:
                    x = x.to(self.device)
                    y = y.to(self.device)
                    #print("Training data", idx, " on cuda ", torch.cuda.current_device())
                loss_ce = self.update(x, y)
                losses_ce.append(loss_ce)
        return losses_ce


    def train(self, X, epochs=1, batch_size=256, epoch_idx=-1,lr=0.05):

        if self.optimizer is None:
            raise ValueError("No optimizer set. Please initialize an optimizer via set_optimizer(optim)")

        # convert to pytorch tensors and data set / loader for training
        if not isinstance(X, torch.Tensor):
            #X = torch.tensor(X, dtype=torch.float).contiguous() #origin
            X = np.array(X)                    # 合并成一个 numpy 数组
            X = torch.from_numpy(X).float()    # 转换为 tensor
            X = X.contiguous()                 # 保持内存连续

        # 检查数据是否为空
        if X.shape[0] == 0:
            print(f"警告：数据集为空，返回空损失列表")
            return []

        train_ds = torch.utils.data.TensorDataset(X, torch.arange(X.shape[0]))
        sampler = torch.utils.data.distributed.DistributedSampler(train_ds, shuffle=True) if self.is_ddp else None

        # 如果数据量小于batch_size，使用drop_last=False，避免所有数据被丢弃
        drop_last = X.shape[0] >= batch_size
        if not drop_last:
            print(f"警告：数据量({X.shape[0]})小于batch_size({batch_size})，使用drop_last=False")

        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, drop_last=drop_last)

        # set model in train mode
        self.model.train()

        losses_ce = []
        losses_dist = []
        losses_sim = []
        progress_bar = tqdm(range(epochs), disable=False if self.verbose > 0 else True)
        current_loss_ce = 0
        current_loss_dist = 0
        current_loss_sim = 0



        self.model.train()

        # —— 方案二验证：训练前用当前模型计算本地无监督原型统计（每轮上传）——
        if self._csl_official and (self._proto_weight > 0 or self._relation_weight > 0):
            self._proto_upload = client_prototype_stats(
                self.model,
                X,
                [int(v) for v in self.shapelets_size_and_len.values()],
                self._proto_num,
                self.device,
                seed=42,
                # 编码 batch 跟随训练 batch：HAR(C=9, T=128) 上 batch 64 会 OOM
                batch_enc=max(8, int(batch_size)),
            )
        else:
            self._proto_upload = None

        # C_accu的清空需要放在此处，不然1个epoch就清零了。指望本地训练多个epoch
        c_normalising_factor_q = torch.tensor([0], dtype=torch.float, device=self.device)
        C_accu_q = [torch.tensor([0], dtype=torch.float, device=self.device) for _ in range(len(self.shapelets_size_and_len))]
        c_normalising_factor_k = torch.tensor([0], dtype=torch.float, device=self.device)
        C_accu_k = [torch.tensor([0], dtype=torch.float, device=self.device) for _ in range(len(self.shapelets_size_and_len))]


        for epoch in progress_bar:
            if self.is_ddp:
                sampler.set_epoch(epoch + epoch_idx * epochs)

            # if self.C_accu_Server==None: #不采用全局相似度矩阵
            #     #print("不采用全局相似度矩阵！")
            c_normalising_factor_q = torch.tensor([0], dtype=torch.float, device=self.device)
            C_accu_q = [torch.tensor([0], dtype=torch.float, device=self.device) for _ in range(len(self.shapelets_size_and_len))]
            c_normalising_factor_k = torch.tensor([0], dtype=torch.float, device=self.device)
            C_accu_k = [torch.tensor([0], dtype=torch.float, device=self.device) for _ in range(len(self.shapelets_size_and_len))]

            for (x, idx) in train_dl:

                # check if training should be done with regularizer
                if self.to_cuda:
                    x = x.to(self.device)
                    #print("Training data", idx, " on cuda ", torch.cuda.current_device())




                if not self.use_regularizer:
                    # 一个batch 训练，更新相关矩阵,loss update
                    current_loss_ce, C_accu_q, c_normalising_factor_q, C_accu_k, c_normalising_factor_k = self.update_CL(x, C_accu_q, c_normalising_factor_q, C_accu_k,
                                                                                                                         c_normalising_factor_k)

                    # C_accu_q 是一个list，存储每个尺度r下的C_accu tensor


                    losses_ce.append(current_loss_ce)
                else:
                    pass


            if not self.use_regularizer:
                loss_value = current_loss_ce["total"] if isinstance(current_loss_ce, dict) else current_loss_ce
                progress_bar.set_description(f"Loss: {loss_value}")
            else:
                if self.l1 > 0.0 and self.l2 > 0.0:
                    progress_bar.set_description(f"Loss CE: {current_loss_ce}, Loss dist: {current_loss_dist}, "
                                                 f"Loss sim: {current_loss_sim}")
                else:
                    progress_bar.set_description(f"Loss CE: {current_loss_ce}, Loss dist: {current_loss_dist}")
            if self.scheduler != None:
                self.scheduler.step()

        # 传给Server
        self.C_accu_trans = [(x + y )/2 for x,y in zip(C_accu_k,C_accu_q)]


        return losses_ce if not self.use_regularizer else (losses_ce, losses_dist, losses_sim) if self.l2 > 0.0 else (
        losses_ce, losses_dist)

    @staticmethod
    def _to_float_tensor(X):
        if isinstance(X, torch.Tensor):
            return X.float()
        if isinstance(X, np.ndarray):
            return torch.from_numpy(X.astype(np.float32, copy=False))
        return torch.from_numpy(np.asarray(X, dtype=np.float32))

    def transform(self, X, *, batch_size=512, result_type='tensor', normalize=False):
        # 先检查输入数据是否为空（在转换为tensor之前）
        if isinstance(X, (list, tuple)):
            if len(X) == 0:
                return np.array([]) if result_type == 'numpy' else torch.tensor([])
        elif isinstance(X, np.ndarray):
            if X.size == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
                return np.array([]) if result_type == 'numpy' else torch.tensor([])
        elif isinstance(X, torch.Tensor):
            if X.numel() == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
                return np.array([]) if result_type == 'numpy' else torch.tensor([])

        if not isinstance(X, torch.Tensor):
            X = self._to_float_tensor(X)

        # 再次检查转换后的tensor是否为空
        if X.numel() == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
            return np.array([]) if result_type == 'numpy' else torch.tensor([])

        self.model.eval()
        dataset = torch.utils.data.TensorDataset(X)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
        shapelet_transform = []
        for (x, ) in dataloader:
            if self.to_cuda:
                x = x.to(self.device)
            with torch.no_grad():
            #shapelet_transform = self.model.transform(X)
                cap_masks = getattr(self, "Capacity_Slot_Masks", None)
                if cap_masks is not None and hasattr(
                    self.model, "encode_mix_forward_selected_scales"
                ):
                    # 容量模式：仅用所有客户端槽位的并集编码（320 维布局不变），
                    # 避免评估未训练（掩码外）的随机槽位参数。
                    _all_scales = list(range(len(self.shapelets_size_and_len)))
                    _feat, _ = self.model.encode_mix_forward_selected_scales(
                        x, _all_scales, masking=False, slot_masks=cap_masks
                    )
                    shapelet_transform.append(_feat.cpu())
                else:
                    shapelet_transform.append(self.model(x, optimize=None).cpu())
        
        # 检查shapelet_transform是否为空
        if len(shapelet_transform) == 0:
            return np.array([]) if result_type == 'numpy' else torch.tensor([])
        
        shapelet_transform = torch.cat(shapelet_transform, 0)
        if normalize:
            shapelet_transform = nn.functional.normalize(shapelet_transform, dim=1)
        if result_type == 'tensor':
            return shapelet_transform
        return shapelet_transform.detach().numpy()

    def predict(self, X, *, batch_size=512):

        # 先检查输入数据是否为空（在转换为tensor之前）
        if isinstance(X, (list, tuple)):
            if len(X) == 0:
                return np.array([])
        elif isinstance(X, np.ndarray):
            if X.size == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
                return np.array([])
        elif isinstance(X, torch.Tensor):
            if X.numel() == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
                return np.array([])

        if not isinstance(X, torch.Tensor):
            X = self._to_float_tensor(X)

        # 再次检查转换后的tensor是否为空
        if X.numel() == 0 or (len(X.shape) > 0 and X.shape[0] == 0):
            return np.array([])

        self.model.eval()
        dataset = torch.utils.data.TensorDataset(X)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
        preds = []
        for (x, ) in dataloader:
            if self.to_cuda:
                x = x.to(self.device)
            with torch.no_grad():
            #shapelet_transform = self.model.transform(X)
                preds.append(self.model(x).cpu())
        
        # 检查preds是否为空
        if len(preds) == 0:
            return np.array([])
        
        preds = torch.cat(preds, 0)

        return preds.detach().numpy()
