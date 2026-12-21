# -*- coding: utf-8 -*-
"""方案二（docs/损失联邦化方案.md §2.1/§2.2）验证实现：

全局原型驱动的多粒度对比 + 跨客户端多尺度关系对齐。

口径（与文档一致，无监督）：
- 客户端：用当前模型对本地数据逐尺度 + 联合空间编码，KMeans 聚类得到原型
  （中心 + 簇大小），上传给服务器。
- 服务器：对所有客户端上传的原型做加权 KMeans 重聚类（权重 = 簇大小），得到
  全局原型 P_g^(r) / P_g^(joint)；再由全局原型均值构造尺度关系矩阵 A_g。
- 客户端损失：
    proto_soft_contrast_loss —— 文档公式：软分配目标
        q_{i,m} = Softmax_m(sim(z_i, p_{g,m})/tau_p)（detach，SwAV 式软目标），
        L = -Σ_i Σ_m q_{i,m} log( exp(sim(z_i,p_{g,m})/tau) / Σ_j exp(...) )，
        并用置信度过滤（max q < conf_mult/M 的样本不计入）。
    relation_alignment_loss —— A_k(r,s)（当前 batch 各尺度均值间的余弦）对齐
        全局 A_g(r,s)（全局原型均值间的余弦），Frobenius 平方。

纯 numpy/torch + sklearn 实现，不依赖标签。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.cluster import KMeans
except ImportError:  # pragma: no cover
    KMeans = None


# ----------------------------------------------------------------------------
# 客户端统计量：本地数据 -> 逐尺度 + 联合空间聚类原型
# ----------------------------------------------------------------------------
def _encode_slices(model, X, scale_dims, device, batch_enc=64):
    """no-grad 编码：返回 (joint [N, D], scales [N, d_r] x R)。"""
    model.eval()
    slices: List[torch.Tensor] = []
    joints: List[torch.Tensor] = []
    X = X.to(device)
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_enc):
            z = model(X[i : i + batch_enc], optimize=None, masking=False)  # [b, D]
            joints.append(z)
            off = 0
            for si, w in enumerate(scale_dims):
                if si >= len(slices):
                    slices.append([])
                slices[si].append(z[:, off : off + w])
                off += int(w)
    joint = torch.cat(joints, dim=0)
    per_scale = [torch.cat(parts, dim=0) if parts else None for parts in slices]
    return joint, per_scale


def _kmeans_centers(Z: torch.Tensor, num_proto: int, seed: int):
    """对 [N, d] 行向量做 L2 归一化后 KMeans。

    返回 (centers [M, d]（单位范数）, counts [M])；样本不足时返回 None。
    """
    if KMeans is None:
        raise RuntimeError("proto_relation requires scikit-learn")
    Z = F.normalize(Z, dim=1).cpu().numpy().astype(np.float64)
    n = int(Z.shape[0])
    if n < 2:
        return None
    m = max(2, min(int(num_proto), n))
    km = KMeans(n_clusters=m, n_init=2, random_state=seed)
    km.fit(Z)
    centers = km.cluster_centers_
    counts = np.bincount(km.labels_, minlength=m).astype(np.float64)
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)
    return centers.astype(np.float32), counts


def client_prototype_stats(model, X, scale_dims, num_proto, device, seed=42, batch_enc=64):
    """客户端无监督原型统计（训练前调用，当前模型状态）。

    batch_enc: 编码 batch 大小（默认 64；重数据集如 HAR 应跟随训练 batch，
    避免统计前向峰值过高导致 OOM）。

    Returns:
        {"scales": {r: {"centers": np[M, d_r], "counts": np[M]}}（可能缺尺度）,
         "joint":  {"centers": np[M, D],  "counts": np[M]}}
    """
    was_training = model.training
    joint, per_scale = _encode_slices(model, X, scale_dims, device, batch_enc=batch_enc)
    model.train(was_training)
    stats: Dict = {"scales": {}, "joint": None}
    for r, Z in enumerate(per_scale):
        if Z is None:
            continue
        res = _kmeans_centers(Z, num_proto, seed + int(r) * 1000)
        if res is not None:
            stats["scales"][int(r)] = {"centers": res[0], "counts": res[1]}
    res = _kmeans_centers(joint, num_proto, seed + 100000)
    if res is not None:
        stats["joint"] = {"centers": res[0], "counts": res[1]}
    return stats


# ----------------------------------------------------------------------------
# 服务端聚合：加权 KMeans 重聚类 -> 全局原型 + 全局尺度关系矩阵
# ----------------------------------------------------------------------------
def aggregate_global_prototypes(
    uploads: List[Optional[Dict]],
    scale_dims: List[int],
    num_proto: int,
    seed: int = 42,
) -> Tuple[Optional[Dict], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """uploaded: 每个客户端 client_prototype_stats 的返回（或 None）。

    Returns:
        global_proto: {"scales": {r: tensor[M, d_r]}, "joint": tensor[M, D]} 或 None
        global_relation: (A_g [R,R], valid [R,R] bool) 或 None
    """
    if KMeans is None:
        raise RuntimeError("proto_relation requires scikit-learn")
    R = len(scale_dims)

    def _agg(rows):
        if not rows:
            return None
        W = np.concatenate([r for r, _ in rows], axis=0)
        S = np.concatenate([s for _, s in rows], axis=0)
        m = max(2, min(int(num_proto), int(W.shape[0])))
        km = KMeans(n_clusters=m, n_init=2, random_state=seed)
        km.fit(W, sample_weight=S)
        C = km.cluster_centers_
        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
        return torch.tensor(C.astype(np.float32))

    scale_protos: Dict[int, torch.Tensor] = {}
    for r in range(R):
        rows = []
        for up in uploads:
            if not up:
                continue
            ent = up.get("scales", {}).get(int(r))
            if ent is not None:
                rows.append((ent["centers"], ent["counts"]))
        C = _agg(rows)
        if C is not None:
            scale_protos[int(r)] = C

    joint_rows = [
        (up["joint"]["centers"], up["joint"]["counts"])
        for up in uploads
        if up and up.get("joint") is not None
    ]
    joint_proto = _agg(joint_rows)

    if not scale_protos:
        return None, None

    global_proto = {"scales": scale_protos}
    if joint_proto is not None:
        global_proto["joint"] = joint_proto

    # 全局尺度关系矩阵：A_g(r,s) = cos(mean P_g^(r), mean P_g^(s))
    means = {}
    for r, C in scale_protos.items():
        m = C.mean(dim=0)
        means[r] = m / (m.norm() + 1e-12)
    A = torch.zeros(R, R)
    valid = torch.zeros(R, R, dtype=torch.bool)
    for r in range(R):
        if r not in means:
            continue
        for s in range(R):
            if s in means:
                A[r, s] = float(torch.dot(means[r], means[s]))
                valid[r, s] = True
    return global_proto, (A, valid)


# ----------------------------------------------------------------------------
# 客户端损失
# ----------------------------------------------------------------------------
def proto_soft_contrast_loss(
    q: torch.Tensor,
    P: torch.Tensor,
    temperature: float,
    tau_soft: float,
    conf_mult: float = 1.0,
) -> torch.Tensor:
    """文档公式的软分配原型对比损失（单尺度或联合空间）。

    q: [B, d]（调用方保证已 L2 归一化）；P: [M, d]（单位范数行）。
    q_soft 为 detach 的软目标（SwAV 式，避免熵坍缩）；置信度过滤：
    max q_soft < conf_mult / M 的样本不计入。
    """
    sims = q @ P.t() / float(temperature)                       # [B, M]
    q_soft = F.softmax(sims * (float(temperature) / float(tau_soft)), dim=1).detach()
    logp = F.log_softmax(sims, dim=1)
    per_sample = -(q_soft * logp).sum(dim=1)
    conf = (q_soft.max(dim=1)[0] > float(conf_mult) / max(1, q_soft.shape[1])).float()
    n = conf.sum()
    if n.item() <= 0:
        return q.new_zeros(())
    return (per_sample * conf).sum() / n


def relation_alignment_loss(
    scale_means: List[torch.Tensor],
    A_g: torch.Tensor,
    valid: torch.Tensor,
    weight: float = 1.0,
) -> torch.Tensor:
    """跨客户端尺度关系对齐：A_k(r,s) = cos(批次尺度均值 r, 批次尺度均值 s)。

    scale_means: R 个 [d_r] 张量（当前 batch 的 q 视图逐尺度均值，可微）。
    A_g / valid: 服务端全局关系矩阵与有效掩码（detach，不传梯度）。
    """
    zs = [F.normalize(m, dim=0) for m in scale_means]
    Z = torch.stack(zs, dim=0)          # [R, D]
    A_k = Z @ Z.t()                     # [R, R] 余弦
    diff = (A_k - A_g.to(A_k.device)) * valid.to(A_k.device).float()
    # Frobenius 平方和（不除元素数）：R=8 时量级 O(1)，λ_R=0.1 与结构项可比
    return diff.pow(2).sum() * float(weight)


__all__ = [
    "client_prototype_stats",
    "aggregate_global_prototypes",
    "proto_soft_contrast_loss",
    "relation_alignment_loss",
]
