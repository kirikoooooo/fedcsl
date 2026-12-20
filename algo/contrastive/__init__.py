# -*- coding: utf-8 -*-
"""FedCSL 对比/蒸馏损失组件。

FedCSL 的 ``update_CL`` 由 4 个可独立开关的 loss 项组合而成，本包把它们各自
抽成独立模块，便于消融实验与未来扩展新的对比方法：

- ``local_infonce``：局部数据增强 InfoNCE (基础项，不受消融开关控制)
- ``joint_cl``    : 全局↔本地 Joint InfoNCE (``ablation.UseJointCL``)
- ``joint_kd``    : 全局↔本地 Joint KL 蒸馏 (``ablation.UseJointKD``)
- ``moon``        : MOON model-level contrastive loss
- ``scale_cl``    : 多尺度全局↔本地 InfoNCE (``ablation.UseScaleCL``)
- ``scale_kd``    : 多尺度全局↔本地 KL 蒸馏 (``ablation.UseScaleKD``)

以及通用原语 ``primitives``（``infonce_logits``, ``infonce_labels``, ``direct_kl_loss``）。
"""
from __future__ import annotations

from .joint_cl import joint_contrastive_loss
from .joint_kd import joint_distill_loss
from .local_infonce import local_infonce_loss
from .moon import moon_contrastive_loss
from .primitives import direct_kl_loss, infonce_labels, infonce_logits
from .scale_cl import (
    cross_scale_contrastive_loss,
    cross_scale_positive_contrastive_loss,
    get_scale_cl_config,
    scale_contrastive_loss,
)
from .scale_reg import get_scale_reg_config, global_direction_diversity_loss
from .scale_dep import (
    cross_scale_dependency_matrices,
    cross_scale_dependency_uniformity_loss,
    get_scale_dep_config,
)
from .scale_transfer import (
    forward_shapelet_features,
    get_scale_transfer_config,
    is_scale_transfer_enabled,
    scale_transfer_loss_from_features,
    scale_transfer_loss_from_models,
    scale_transfer_loss_from_slices,
    shapelets_size_and_len_from_model,
)
from .scale_kd import scale_distill_loss

__all__ = [
    "local_infonce_loss",
    "joint_contrastive_loss",
    "joint_distill_loss",
    "moon_contrastive_loss",
    "scale_contrastive_loss",
    "cross_scale_contrastive_loss",
    "cross_scale_positive_contrastive_loss",
    "get_scale_cl_config",
    "get_scale_reg_config",
    "global_direction_diversity_loss",
    "get_scale_dep_config",
    "cross_scale_dependency_matrices",
    "cross_scale_dependency_uniformity_loss",
    "scale_distill_loss",
    "infonce_logits",
    "infonce_labels",
    "direct_kl_loss",
    "get_scale_transfer_config",
    "is_scale_transfer_enabled",
    "forward_shapelet_features",
    "scale_transfer_loss_from_features",
    "scale_transfer_loss_from_models",
    "scale_transfer_loss_from_slices",
    "shapelets_size_and_len_from_model",
]
