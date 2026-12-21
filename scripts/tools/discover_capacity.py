# -*- coding: utf-8 -*-
"""客户端本地 shapelet 容量规划（阶段 1 discovery，独立程序，不影响现有实验）

只做一件事：为每个联邦客户端决定「启用哪些尺度、每个尺度分配多少个 shapelet 槽位」。
训练阶段的槽位模板仍由联邦对比学习优化（本程序不训练任何模型）。

流程（对应方案文档 阶段 1）:
  Step 1  逐尺度滑动窗口抽取候选子序列 + z-normalization
  Step 2  同尺度聚类分离独立模式簇（HDBSCAN 若可用，否则 DBSCAN 自动 eps）
  Step 3  簇显著性打分：Matrix Profile 不可用（无 stumpy）→ 备选簇内紧密度
          psi = -mean_{x in cluster} d(x, c)（簇内越紧凑分数越高）
  Step 4  G_s(m) 累积增益 → p(m|s) 条件分布、p(s) 尺度边缘、p(s,m) 二维联合
  Step 5  解码容量配置（两种模式）:
          map    m* = argmax_m p(m|s)        （严格按方案；注意边际增益递减
                                              → 几乎恒为 m=1，见运行报告）
          cumthr m* = 最小 m 使 G_s(m)/G_s(全部) >= tau   （tau 默认 0.8，推荐）
  Step 5b 容量剪枝（剪枝率 rho = 总容量比，语义 A）:
          rho=0 -> 全槽（每尺度 40，共 R*40=320，与 FedCSL 全尺度同容量）
          rho=1 -> 全空；中间预算 B=ceil((1-rho)*320) 按二维分布的尺度边缘
          p(s) 逐尺度比例分配（最大余数法，上限 40；输出 capacity_budget_rho<r>.csv）
  Step 6  输出每客户端容量表 + 每客户端 p(s,m) 二维热力图 + 汇总统计

只读复用 dataset_utils 的数据加载/划分；输出全部写入 result/discovery/ 下，
不修改任何现有训练代码与数据。

用法:
  python scripts/tools/discover_capacity.py --dataset HAR
  python scripts/tools/discover_capacity.py --dataset FaceDetection --num-clients 50 --alpha 0.1
"""
import argparse
import json
import os
import sys
from collections import Counter, OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 允许从仓库根目录导入 dataset_utils / utils / fedutil（只读复用数据加载）
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import dataset_utils  # noqa: E402


# ----------------------------------------------------------------------------
# 尺度池：与 FedCSL_All.py:2628 完全一致（8 个尺度，长度 0.1T ~ 0.8T）
# ----------------------------------------------------------------------------
def build_scale_pool(T):
    lengths = [
        int(i)
        for i in np.linspace(min(128, max(3, int(0.1 * T))), int(0.8 * T), 8, dtype=int)
    ]
    return sorted(set(lengths))


def _unique_scales(scale_pool):
    return list(OrderedDict.fromkeys(scale_pool))


# ----------------------------------------------------------------------------
# Step 1: 滑窗候选 + z-norm（多通道视为独立的单通道序列；子采样上限控速）
# ----------------------------------------------------------------------------
def extract_windows(X_client, s, cap, rng):
    """X_client: list[(C, T) ndarray]，返回 (N, s) 的 z-norm 窗口矩阵。"""
    cands = []
    for x in X_client:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        for ch in range(x.shape[0]):
            series = x[ch]
            if series.shape[0] < s:
                continue
            n_win = series.shape[0] - s + 1
            # 向量化滑窗
            idx = np.arange(n_win)[:, None] + np.arange(s)[None, :]
            wins = series[idx]
            mu = wins.mean(axis=1, keepdims=True)
            sd = wins.std(axis=1, keepdims=True)
            sd[sd < 1e-8] = 1e-8
            cands.append((wins - mu) / sd)
    if not cands:
        return np.zeros((0, s), dtype=np.float64)
    W = np.concatenate(cands, axis=0)
    if W.shape[0] > cap:
        W = W[rng.choice(W.shape[0], cap, replace=False)]
    return W


# ----------------------------------------------------------------------------
# Step 2/3: 聚类 + 簇显著性打分
# ----------------------------------------------------------------------------
def _auto_eps(W, k=5, percentile=10.0):
    """DBSCAN eps 启发式：5-NN 距离分布的 percentile 分位点。

    sklearn>=1.4 要求 ``eps ∈ (0, +∞)``；窗口几乎相同时百分位可能为 0，
    因此夹到基于维度的正下限。
    """
    from sklearn.neighbors import NearestNeighbors
    dim = max(int(W.shape[1]), 1)
    floor = max(1e-6, 1e-3 * float(np.sqrt(dim)))
    if W.shape[0] <= k + 1:
        return max(float(np.sqrt(dim)) * 0.5, floor)  # 窗口太少，宽松 eps
    nn = NearestNeighbors(n_neighbors=min(k + 1, W.shape[0]), n_jobs=-1)
    nn.fit(W)
    d, _ = nn.kneighbors(W)
    eps = float(np.percentile(d[:, -1], percentile))
    if not np.isfinite(eps) or eps <= 0.0:
        # 全零距离 / 退化分布：用均值距离或维度尺度兜底
        mean_nn = float(np.mean(d[:, 1:])) if d.shape[1] > 1 else 0.0
        eps = mean_nn if mean_nn > 0.0 else float(np.sqrt(dim)) * 0.1
    return max(eps, floor)


def cluster_scale(W, min_cluster_size, eps_percentile, rng):
    """返回 (labels, n_clusters)；无有效簇时返回 (None, 0)。"""
    n = W.shape[0]
    if n < min_cluster_size:
        return None, 0
    try:
        import hdbscan  # 优先 HDBSCAN
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
        labels = clusterer.fit_predict(W)
    except ImportError:
        from sklearn.cluster import DBSCAN
        eps = _auto_eps(W, percentile=eps_percentile)
        labels = DBSCAN(eps=float(eps), min_samples=5, n_jobs=-1).fit_predict(W)
    # 过滤：噪声 + 过小簇
    counts = Counter(labels)
    keep = {c for c, cnt in counts.items() if c >= 0 and cnt >= min_cluster_size}
    labels = np.array([c if c in keep else -1 for c in labels])
    n_clusters = len(keep)
    return labels, n_clusters


def score_clusters(W, labels):
    """每个簇的原型（均值）与显著性分数。

    紧密度 t_i = mean intra-cluster distance（越小越显著）。
    方案原文 psi = -t_i 为负值，会导致 G_s(m) 单调递减、p(m|s) 与显著性
    颠倒、cumthr 解码恒取 m=1（符号 bug）。这里做单调正化：
        psi_i = (t_max - t_i) + eps,   eps = 0.05 * (t_max - t_min)
    分数为正、随显著性递减，保持方案原意的排序语义。
    """
    clusters = sorted(set(labels) - {-1})
    out = []
    for c in clusters:
        members = W[labels == c]
        proto = members.mean(axis=0)
        tight = float(np.mean(np.linalg.norm(members - proto, axis=1)))
        out.append((c, proto, tight, len(members)))
    if not out:
        return out
    ts = [t[2] for t in out]
    t_min, t_max = min(ts), max(ts)
    eps = 0.05 * max(t_max - t_min, 1e-8)
    out = [(c, proto, (t_max - tight) + eps, size) for c, proto, tight, size in out]
    # psi 降序（最显著在前）
    out.sort(key=lambda t: t[2], reverse=True)
    return out


# ----------------------------------------------------------------------------
# Step 4: 分布构造（严格按方案公式）
# ----------------------------------------------------------------------------
def build_distributions(scale_results, scale_pool, max_cap):
    """scale_results: {s: [(c, proto, psi, size), ...] psi 降序}
    返回 {s: dict(psi, gain, p_m_given_s, p_s)} 与联合矩阵 p(s,m) [R, M+1]。
    """
    R = len(scale_pool)
    joint = np.zeros((R, max_cap + 1), dtype=np.float64)
    per_scale = {}
    total_gain = 0.0
    for si, s in enumerate(scale_pool):
        clusters = scale_results.get(s, [])
        h_hat = len(clusters)
        ps = [t[2] for t in clusters[:max_cap]]
        gain = [0.0] + list(np.cumsum(ps))
        g_total = gain[-1]
        p_m = np.zeros(max_cap + 1, dtype=np.float64)
        if g_total > 0:
            for m in range(1, len(gain)):
                p_m[m] = (gain[m] - gain[m - 1]) / g_total
        per_scale[s] = dict(
            h_hat=h_hat, psi=ps, gain=gain, g_total=float(g_total), p_m_given_s=p_m.tolist()
        )
        total_gain += g_total
    for si, s in enumerate(scale_pool):
        p_s = (per_scale[s]["g_total"] / total_gain) if total_gain > 0 else 0.0
        per_scale[s]["p_s"] = float(p_s)
        joint[si] = p_s * np.asarray(per_scale[s]["p_m_given_s"])
    return per_scale, joint


# ----------------------------------------------------------------------------
# Step 5: 解码
# ----------------------------------------------------------------------------
def decode_capacity(per_scale, scale_pool, mode="map", tau=0.8):
    """返回 OrderedDict {s: m}。"""
    plan = OrderedDict()
    for s in scale_pool:
        info = per_scale[s]
        h_hat = info["h_hat"]
        if h_hat == 0:
            plan[s] = 0
            continue
        if mode == "map":
            pm = info["p_m_given_s"]
            m_star = int(np.argmax(pm[1:]) + 1)  # 严格按方案：argmax p(m|s)
        elif mode == "cumthr":
            gain = info["gain"]
            target = tau * gain[-1]
            m_star = 1
            while m_star < len(gain) - 1 and gain[m_star] < target:
                m_star += 1
        else:
            raise ValueError(mode)
        plan[s] = m_star
    return plan


# ----------------------------------------------------------------------------
# Step 5b: 容量剪枝（剪枝率 rho = 总容量比，语义 A：按 p(s) 逐尺度比例分配）
#   rho=0 -> 全槽（每尺度 max_cap，共 R*max_cap 个槽，与 FedCSL 全尺度一致）
#   rho=1 -> 全空（所有尺度 m=0）
#   中间值 -> 预算 B = ceil((1-rho)*R*max_cap)，每尺度按边缘分布 p(s) 比例分：
#       m_s = floor(B * p(s))，上限 max_cap；剩余槽按最大余数法补足
#       （余数大者优先，其次 p(s) 高者；被上限截断的尺度跳过）
#   尺度内取前 m_s 个槽（连续前缀，兼容训练侧分支掩码）。
# ----------------------------------------------------------------------------
def decode_budget_capacity(per_scale, scale_pool, max_cap, ratio):
    scales = _unique_scales(scale_pool)
    R = len(scales)
    total_slots = R * max_cap
    B = int(np.ceil((1.0 - float(ratio)) * total_slots))
    if B >= total_slots:
        return OrderedDict((s, max_cap) for s in scales), set()
    if B <= 0:
        return OrderedDict((s, 0) for s in scales), set(scales)
    p = {s: float(per_scale[s]["p_s"]) for s in scales}
    p_sum = sum(p.values())
    if p_sum <= 0:  # 无分布信息 → 均匀分配
        base, extra = divmod(B, R)
        plan = OrderedDict(
            (s, min(int(max_cap), base + (1 if i < extra else 0)))
            for i, s in enumerate(scales)
        )
        return plan, {s for s in scales if plan[s] == 0}
    q = {s: B * p[s] / p_sum for s in scales}
    m = {s: min(int(np.floor(q[s])), int(max_cap)) for s in scales}
    rem = {s: q[s] - m[s] for s in scales}
    left = B - sum(m.values())
    order = sorted(scales, key=lambda s: (-rem[s], -p[s], s))
    i = 0
    while left > 0 and i < R * (int(max_cap) + 2):
        s = order[i % R]
        if m[s] < max_cap:
            m[s] += 1
            left -= 1
        i += 1
    pruned = {s for s in scales if m[s] == 0}
    return OrderedDict((s, m[s]) for s in scales), pruned


def allocate_by_weight(weights, scale_pool, max_cap, budget):
    """按非负权重把预算 B 分到各尺度（最大余数，单尺度上限 max_cap）。

    权重全 0 时退化为均匀分配。被上限截断后分不完的预算直接丢弃，
    避免在已满的尺度上死循环。返回 (plan, pruned_scales)。
    """
    scales = _unique_scales(scale_pool)
    R = len(scales)
    cap_total = R * int(max_cap)
    B = max(0, min(int(budget), cap_total))
    if B >= cap_total:
        return OrderedDict((s, int(max_cap)) for s in scales), set()
    if B <= 0:
        return OrderedDict((s, 0) for s in scales), set(scales)
    w = {s: max(0.0, float(weights.get(s, 0.0))) for s in scales}
    w_sum = sum(w.values())
    if w_sum <= 0:
        base, extra = divmod(B, R)
        plan = OrderedDict(
            (s, min(int(max_cap), base + (1 if i < extra else 0)))
            for i, s in enumerate(scales)
        )
        return plan, {s for s in scales if plan[s] == 0}
    q = {s: B * w[s] / w_sum for s in scales}
    m = {s: min(int(np.floor(q[s])), int(max_cap)) for s in scales}
    rem = {s: q[s] - m[s] for s in scales}
    left = B - sum(m.values())
    order = sorted(scales, key=lambda s: (-rem[s], -w[s], s))
    i = 0
    while left > 0 and i < R * (int(max_cap) + 2):
        s = order[i % R]
        if m[s] < int(max_cap):
            m[s] += 1
            left -= 1
        i += 1
    plan = OrderedDict((s, int(m[s])) for s in scales)
    return plan, {s for s in scales if plan[s] == 0}


def decode_topk(per_scale, scale_pool, max_cap, k):
    """按边缘 p(s) 取 top-k 尺度，每尺度给满 max_cap，其余剪掉。

    与 ACF-STFT local_top_m 同容量（k=2 → 80 槽，k=4 → 160 槽），
    只把打分从 period_score 换成 discovery 的 p(s)。
    """
    scales = _unique_scales(scale_pool)
    k = max(1, min(int(k), len(scales)))
    ranked = sorted(
        scales,
        key=lambda s: (
            -float(per_scale[s]["p_s"]),
            -int(per_scale[s]["h_hat"]),
            -float(per_scale[s]["g_total"]),
            s,
        ),
    )
    chosen = set(ranked[:k])
    plan = OrderedDict((s, int(max_cap) if s in chosen else 0) for s in scales)
    return plan, set(scales) - chosen


def decode_joint_budget(per_scale, scale_pool, max_cap, rho, tau=0.8):
    """二维联合解码：槽位需求 = p(s) × cumthr_m(s)，再归一化到预算 B。

    cumthr_m 来自 p(m|s) 的累积增益，因此尺度内的形状（要几个 motif 才解释
    tau 的显著性）和尺度间的边缘 p(s) 同时起作用。rho 语义与 spread 相同。
    """
    raw = decode_capacity(per_scale, scale_pool, mode="cumthr", tau=tau)
    total = len(_unique_scales(scale_pool)) * int(max_cap)
    B = int(np.ceil((1.0 - float(rho)) * total))
    weights = {s: float(per_scale[s]["p_s"]) * float(raw[s]) for s in scale_pool}
    return allocate_by_weight(weights, scale_pool, max_cap, B)


def decode_mass_prune(per_scale, scale_pool, max_cap, rho, keep_mass=0.75):
    """按 p(s) 从高到低保留尺度，直到累积质量达到 keep_mass，再在保留集上分预算。

    客户端分布越尖，保留的尺度越少（向 top-k 收缩）；越平，保留得越多。
    """
    total = len(_unique_scales(scale_pool)) * int(max_cap)
    B = int(np.ceil((1.0 - float(rho)) * total))
    ranked = sorted(
        scale_pool,
        key=lambda s: (-float(per_scale[s]["p_s"]), -int(per_scale[s]["h_hat"]), s),
    )
    kept = []
    acc = 0.0
    for s in ranked:
        kept.append(s)
        acc += float(per_scale[s]["p_s"])
        if acc >= float(keep_mass):
            break
    keep = set(kept)
    weights = {s: (float(per_scale[s]["p_s"]) if s in keep else 0.0) for s in scale_pool}
    return allocate_by_weight(weights, scale_pool, max_cap, B)


# ----------------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------------
def plot_client_heatmap(joint, scale_pool, plan_map, plan_cum, title, out_path, pruned=None):
    pruned = pruned or set()
    R, M1 = joint.shape
    fig, ax = plt.subplots(figsize=(8.5, 3.2), dpi=200)
    im = ax.imshow(joint, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(0, M1, 2))
    ax.set_xticklabels([str(m) for m in range(0, M1, 2)])
    ax.set_yticks(range(R))
    ax.set_yticklabels([f"{s}{' [P]' if s in pruned else ''}" for s in scale_pool])
    ax.set_xlabel("m (shapelet slots)")
    ax.set_ylabel("scale s  ([P] = pruned by rho)")
    ax.set_title(title, fontsize=10)
    for si in range(R):
        s = scale_pool[si]
        m_map, m_cum = plan_map[s], plan_cum[s]
        if s in pruned:
            ax.text(0, si, "P", ha="center", va="center", fontsize=7,
                    color="red", fontweight="bold")
            continue
        if m_cum >= 1:
            ax.text(m_cum, si, "C", ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold")
        if m_map >= 1 and m_map != m_cum:
            ax.text(m_map, si, "M", ha="center", va="center", fontsize=7,
                    color="blue")
        # 边缘分布注释：G 占比
        p_s = joint[si].sum()
        if p_s > 0:
            ax.text(M1 - 1, si, f"  p(s)={p_s:.2f}", va="center", fontsize=6, color="#333333")
    fig.colorbar(im, ax=ax, fraction=0.03, label="p(s,m)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_overview(all_joints, scale_pool, plans_cum, dataset, K, alpha, out_path, pruned_sets=None):
    pruned_sets = pruned_sets or [set() for _ in all_joints]
    R, M1 = all_joints[0].shape
    n = len(all_joints)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 1.7 * rows), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for k in range(n):
        ax = axes[k]
        ax.imshow(all_joints[k], aspect="auto", cmap="YlOrRd", interpolation="nearest")
        for si in range(R):
            s = scale_pool[si]
            if s in pruned_sets[k]:
                ax.text(0, si, "P", ha="center", va="center", fontsize=5, color="red", fontweight="bold")
                continue
            m_c = plans_cum[k][s]
            if m_c >= 1:
                ax.text(m_c, si, "C", ha="center", va="center", fontsize=5, color="white", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks(range(R))
        ax.set_yticklabels(scale_pool, fontsize=5)
        ax.set_title(f"client {k}", fontsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{dataset}  K={K}  alpha={alpha}   p(s,m) per client (C = cumthr tau=0.8, P = pruned)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    plt.close(fig)


def plot_summary(plans_cum, scale_pool, dataset, out_path):
    K = len(plans_cum)
    R = len(scale_pool)
    totals = np.array([sum(p.values()) for p in plans_cum], dtype=int)
    usage = np.array([[1 if p[s] >= 1 else 0 for s in scale_pool] for p in plans_cum]).sum(axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), dpi=150)
    axes[0].bar(range(K), totals, color="#2B8CBE")
    axes[0].set_xlabel("client")
    axes[0].set_ylabel("total slots")
    axes[0].set_title("total shapelet slots per client")
    axes[1].bar(range(R), usage, color="#33A02C")
    axes[1].set_xticks(range(R))
    axes[1].set_xticklabels(scale_pool)
    axes[1].set_xlabel("scale s")
    axes[1].set_ylabel("# clients selecting")
    axes[1].set_title("scale usage across clients")
    rows = np.array([[p[s] for s in scale_pool] for p in plans_cum])
    im = axes[2].imshow(rows, aspect="auto", cmap="viridis", interpolation="nearest")
    axes[2].set_xticks(range(R))
    axes[2].set_xticklabels(scale_pool)
    axes[2].set_yticks(range(0, K, max(1, K // 12)))
    axes[2].set_xlabel("scale s")
    axes[2].set_ylabel("client")
    axes[2].set_title("capacity plan (cumthr)")
    fig.colorbar(im, ax=axes[2], fraction=0.03)
    fig.suptitle(dataset, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 数据加载（只读复用 dataset_utils）
# ----------------------------------------------------------------------------
def load_dataset(
    dataset,
    K,
    alpha,
    sleepedf_train_fraction=0.1,
    sleepedf_test_fraction=0.2,
    sleepedf_subset_seed=42,
):
    # Keep loaders aligned with FedCSL_All.py:
    #   Epilepsy-TSTCC -> LoadDataset_Epilepsy (T≈178)
    #   Epilepsy       -> LoadDataset_UEA     (T≈206)
    if dataset == "HAR":
        return dataset_utils.LoadDataset_HAR(K, dirchlet_alpha=alpha)
    if dataset == "Epilepsy-TSTCC":
        return dataset_utils.LoadDataset_Epilepsy(K, dirchlet_alpha=alpha)
    if dataset == "SleepEDF":
        return dataset_utils.LoadDataset_SleepEDF(
            K,
            dirchlet_alpha=alpha,
            train_fraction=float(sleepedf_train_fraction),
            test_fraction=float(sleepedf_test_fraction),
            subset_seed=int(sleepedf_subset_seed),
        )
    return dataset_utils.LoadDataset_UEA(dataset, K, dirchlet_alpha=alpha)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["HAR", "Epilepsy", "FaceDetection", "LSST"])
    ap.add_argument("--num-clients", type=int, default=50, help="联邦客户端数 K（默认 50，与论文微调协议一致）")
    ap.add_argument("--alpha", type=float, default=0.1, help="Dirichlet 非IID 强度（默认 0.1）")
    ap.add_argument("--max-capacity", type=int, default=40, help="每尺度最大 shapelet 槽位 M_s（默认 40，与现有模型一致）")
    ap.add_argument("--windows-per-scale", type=int, default=600, help="每客户端每尺度滑窗子采样上限（控速）")
    ap.add_argument("--min-cluster-size", type=int, default=8, help="最小簇大小，小于该值的簇视为噪声剔除")
    ap.add_argument("--eps-percentile", type=float, default=10.0, help="DBSCAN 自动 eps：5-NN 距离分位点(%)")
    ap.add_argument("--tau", type=float, default=0.8, help="cumthr 解码的累积增益阈值")
    ap.add_argument("--prune-ratio", type=float, default=0.0,
                    help="容量剪枝率 rho：总槽预算 = ceil((1-rho)*R*M_s)；"
                         "0=全槽（每尺度 40，共 320），1=全空；中间按 p(s) 逐尺度比例分配（最大余数法）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--outdir", default=None, help="默认 result/discovery/<dataset>_K<k>_alpha<a>/")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # 与训练侧对齐客户端分区：FedCSL_All.py 在加载数据前执行
    # np.random.seed(seed + 1)（:2421），dirichlet_split_noniid 依赖全局 np.random。
    # 必须用 --seed 与训练跑一致（默认 42），否则 CSV 的客户端行与训练分区错位。
    np.random.seed(args.seed + 1)
    X_all, y_all, X_test, y_test, X_fed, y_fed = load_dataset(args.dataset, args.num_clients, args.alpha)
    K = len(X_fed)
    T = np.asarray(X_all).shape[-1]
    scale_pool = build_scale_pool(T)
    print(f"[discover] dataset={args.dataset} K={K} alpha={args.alpha} T={T}")
    print(f"[discover] scale pool: {scale_pool}  M_s={args.max_capacity}")

    outdir = args.outdir or os.path.join(
        _REPO_ROOT, "result", "discovery", f"{args.dataset}_K{K}_alpha{args.alpha}"
    )
    if args.prune_ratio > 0:
        outdir = f"{outdir}_rho{args.prune_ratio}"
    client_dir = os.path.join(outdir, "clients")
    os.makedirs(client_dir, exist_ok=True)

    per_client = {}          # k -> (per_scale, joint)
    plans_map, plans_cum, plans_final, pruned_sets = [], [], [], []
    for k in range(K):
        Xk = X_fed[k]
        scale_results = {}
        for s in scale_pool:
            W = extract_windows(Xk, s, args.windows_per_scale, rng)
            labels, n_cl = cluster_scale(W, args.min_cluster_size, args.eps_percentile, rng)
            if labels is not None and n_cl > 0:
                scale_results[s] = score_clusters(W, labels)
        per_scale, joint = build_distributions(scale_results, scale_pool, args.max_capacity)
        plan_map = decode_capacity(per_scale, scale_pool, mode="map")
        plan_cum = decode_capacity(per_scale, scale_pool, mode="cumthr", tau=args.tau)
        plan_final, pruned = decode_budget_capacity(
            per_scale, scale_pool, args.max_capacity, args.prune_ratio
        )
        per_client[k] = dict(per_scale=per_scale, joint=joint.tolist())
        plans_map.append(plan_map)
        plans_cum.append(plan_cum)
        plans_final.append(plan_final)
        pruned_sets.append(pruned)

        sel = [(s, plan_final[s]) for s in scale_pool if plan_final[s] >= 1]
        pr = ", pruned=[" + ",".join(str(s) for s in pruned) + "]" if pruned else ""
        print(f"  client {k:2d}: final plan = " +
              ", ".join(f"{s}:{m}" for s, m in sel) +
              f"  (total {sum(plan_final.values())}){pr}")

    # ---- 输出：容量表 ----
    def write_plan(path, plans):
        with open(path, "w", encoding="utf-8") as f:
            f.write("client," + ",".join(f"s{s}" for s in scale_pool) + "\n")
            for k, p in enumerate(plans):
                f.write(f"{k}," + ",".join(str(p[s]) for s in scale_pool) + "\n")
        print(f"[discover] saved {path}")

    write_plan(os.path.join(outdir, "capacity_map.csv"), plans_map)
    write_plan(os.path.join(outdir, "capacity_cumthr_tau%.2f.csv" % args.tau), plans_cum)
    # 最终方案（新语义）：rho 为总容量比，rho=0 -> 全 40 槽
    write_plan(os.path.join(outdir, f"capacity_budget_rho{args.prune_ratio:g}.csv"), plans_final)

    with open(os.path.join(outdir, "joint_dist.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            dataset=args.dataset, K=K, alpha=args.alpha, T=T,
            scale_pool=scale_pool, max_capacity=args.max_capacity,
            clients=per_client,
        ), f, indent=1)
    print(f"[discover] saved joint_dist.json")

    # 客户端分区指纹：用于与训练侧（FedCSL_All）对齐校验（样本数 + 类别直方图）
    with open(os.path.join(outdir, "client_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            dataset=args.dataset, K=K, alpha=args.alpha, seed=args.seed,
            counts=[int(len(y_fed[k])) for k in range(K)],
            hist=[np.bincount(np.asarray(y_fed[k], dtype=int), minlength=6).tolist() for k in range(K)],
        ), f, indent=1)
    print(f"[discover] saved client_stats.json")

    # ---- 可视化 ----
    if not args.no_plots:
        joints = [np.asarray(per_client[k]["joint"]) for k in range(K)]
        for k in range(K):
            plot_client_heatmap(
                joints[k], scale_pool, plans_map[k], plans_final[k],
                f"{args.dataset} client {k}: p(s,m)  [C=cumthr tau={args.tau}, M=MAP, P=pruned]",
                os.path.join(client_dir, f"client_{k}.png"),
                pruned=pruned_sets[k],
            )
        plot_overview(joints, scale_pool, plans_final, args.dataset, K, args.alpha,
                      os.path.join(outdir, "overview_grid.png"), pruned_sets=pruned_sets)
        plot_summary(plans_final, scale_pool, args.dataset,
                     os.path.join(outdir, "summary.png"))
        print(f"[discover] figures saved under {outdir}")

    # ---- 汇总统计 ----
    print("[discover] clusters discovered (h_hat) per scale across clients:")
    for s in scale_pool:
        arr = [len(per_client[k]["per_scale"][s]["psi"]) for k in range(K)]
        print(f"    s={s:4d}: mean={np.mean(arr):5.1f}  min={min(arr)}  max={max(arr)}")
    sel_scale = Counter()
    for p in plans_final:
        for s in scale_pool:
            if p[s] >= 1:
                sel_scale[s] += 1
    print("[discover] scale usage (#clients selecting each scale, final plan):")
    for s in scale_pool:
        print(f"    s={s:4d}: {sel_scale[s]:3d}/{K} clients")
    totals = [sum(p.values()) for p in plans_final]
    print(f"[discover] total slots per client: min={min(totals)} mean={np.mean(totals):.1f} max={max(totals)}")
    if args.prune_ratio > 0:
        n_pruned = [len(ps) for ps in pruned_sets]
        print(f"[discover] pruned scales per client (rho={args.prune_ratio}): "
              f"min={min(n_pruned)} mean={np.mean(n_pruned):.1f} max={max(n_pruned)}")
    print(f"[discover] DONE -> {outdir}")


if __name__ == "__main__":
    main()
