# -*- coding: utf-8 -*-
"""Shapelet discovery 方法 benchmark：用经典方法替换现有 DBSCAN 聚类步骤。

对比方法（同一接口：输入 z-norm 滑窗矩阵 W，输出 [(proto, score, size), ...] 按分数降序）:
  dbscan       当前方案（DBSCAN + 簇内紧密度打分）
  kmeans       tslearn TimeSeriesKMeans 子序列聚类（经典 shapelet 初始化方式）
  matrix_profile  tslearn MatrixProfile motif 挖掘（每个 motif = 原型，1/MP 打分）
  sax          Fast Shapelets 简化版：SAX 离散化 + 词频挖掘高频候选 + 词簇聚合（词频打分）
  sax_ig       Fast Shapelets 原版打分：SAX 词候选 + 信息增益（类别纯度，需标签）
  random       对照：随机原型 + 1-NN 分配（无挖掘）

下游完全复用现有流水线（build_distributions -> decode_budget_capacity），
因此 benchmark 精确隔离"聚类/挖掘"这一步：对比各方法的耗时、簇统计、
以及 rho=0.5 预算方案与 dbscan 的差异。

输出: result/discovery_benchmark/<dataset>_K<k>_alpha<a>/
  summary.csv / summary.md / method_<name>.json

用法:
  python scripts/tools/benchmark_discovery_methods.py --dataset HAR
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, OrderedDict

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts", "tools"))

import discover_capacity as dc  # noqa: E402  (extract_windows / cluster_scale / score_clusters / distributions)


# ----------------------------------------------------------------------------
# 各方法的 (proto, score, size) 生成接口（labels 仅供需标签的方法使用）
# ----------------------------------------------------------------------------
def extract_windows_labels(X_client, y_client, s, cap, rng):
    """滑窗 + z-norm，并标注每窗口来源样本的类别（与 extract_windows 同一 rng 消耗序列）。"""
    wins, labs = [], []
    yc = np.asarray(y_client, dtype=int)
    for j, x in enumerate(X_client):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        for ch in range(x.shape[0]):
            series = x[ch]
            if series.shape[0] < s:
                continue
            n_win = series.shape[0] - s + 1
            idx = np.arange(n_win)[:, None] + np.arange(s)[None, :]
            w = series[idx]
            mu = w.mean(axis=1, keepdims=True)
            sd = w.std(axis=1, keepdims=True)
            sd[sd < 1e-8] = 1e-8
            wins.append((w - mu) / sd)
            labs.append(np.full(n_win, yc[j], dtype=int))
    if not wins:
        return np.zeros((0, s), dtype=np.float64), np.zeros(0, dtype=int)
    W = np.concatenate(wins, axis=0)
    L = np.concatenate(labs)
    if W.shape[0] > cap:
        keep = rng.choice(W.shape[0], cap, replace=False)
        W, L = W[keep], L[keep]
    return W, L


def _entropy(counts):
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
def method_dbscan(W, labels, min_cluster_size, eps_percentile, seed):
    rng = np.random.default_rng(seed)
    labels, n_cl = dc.cluster_scale(W, min_cluster_size, eps_percentile, rng)
    if labels is None or n_cl <= 0:
        return []
    out = dc.score_clusters(W, labels)
    return [(proto, psi, size) for _, proto, psi, size in out]


def method_kmeans(W, labels, min_cluster_size, seed, n_clusters=None):
    from tslearn.clustering import TimeSeriesKMeans
    n = W.shape[0]
    if n < min_cluster_size:
        return []
    k = n_clusters or min(40, max(1, n // min_cluster_size))
    k = max(1, min(k, n))
    km = TimeSeriesKMeans(n_clusters=k, metric="euclidean", n_init=1, max_iter=20,
                          random_state=seed, verbose=0)
    labels = km.fit_predict(W)
    out = dc.score_clusters(W, labels)  # 复用紧密度打分（原型=簇均值）
    return [(proto, psi, size) for _, proto, psi, size in out]


def method_matrix_profile(W, labels, min_cluster_size, seed, top_k=None):
    """Motif 挖掘（MP 思想）：每个窗口到其最近非自匹配的距离 = motif 分数（越小越显著），
    取 top-k motif 为原型，全部窗口 1-NN 分配到最近原型成簇；打分 1/(MP+eps)。"""
    series = W
    n = series.shape[0]
    if n < min_cluster_size:
        return []
    # 随机子采样（seed 固定）控制 O(n^2) 代价
    rng = np.random.default_rng(seed)
    if n > 400:
        series = series[rng.choice(n, 400, replace=False)]
        n = 400
    D = np.linalg.norm(series[:, None, :] - series[None, :, :], axis=-1)
    np.fill_diagonal(D, np.inf)
    mp_vals = D.min(axis=1)  # 每个窗口到其最近非自匹配的距离
    k = top_k or min(40, max(1, n // min_cluster_size))
    top_pos = np.argsort(mp_vals)[:k]
    protos = series[top_pos]
    # 所有窗口分配到最近原型（1-NN），形成簇
    D2 = np.linalg.norm(W[:, None, :] - protos[None, :, :], axis=-1)
    assign = D2.argmin(axis=1)
    out = []
    for i, pos in enumerate(top_pos):
        members = np.where(assign == i)[0]
        out.append((protos[i], 1.0 / (mp_vals[pos] + 1e-6), len(members)))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def method_sax_ig(W, labels, min_cluster_size, seed, alphabet=4, top_words=None):
    """Fast Shapelets 原版打分：SAX 词候选 + 信息增益（类别纯度）显著性。

    IG = H(整体) - |C|/n·H(词簇) - (n-|C|)/n·H(补集)；
    词频仅用于选出 top-k 候选词，显著性由 IG 决定（跨尺度可比，不受词空间指数偏差影响）。
    注意：此方法需要标签（discovery 阶段 0 的"无标签"设定被放宽）。
    """
    from tslearn.piecewise import SymbolicAggregateApproximation
    n = W.shape[0]
    if n < min_cluster_size or labels is None or len(labels) != n:
        return []
    labels = np.asarray(labels, dtype=int)
    n_classes = int(labels.max()) + 1
    overall = np.bincount(labels, minlength=n_classes)
    H_all = _entropy(overall)
    n_seg = min(16, max(1, W.shape[1] // 2))
    sax = SymbolicAggregateApproximation(n_segments=n_seg, alphabet_size_avg=alphabet)
    words = np.asarray(sax.fit_transform(W))
    wstr = [tuple(int(v) for v in row) for row in words]
    freq = Counter(wstr)
    k = top_words or min(40, max(1, n // min_cluster_size))
    out = []
    for w, _ in freq.most_common(k):
        mask = np.array([x == w for x in wstr])
        c = int(mask.sum())
        if c < 2:
            continue
        cls = np.bincount(labels[mask], minlength=n_classes)
        comp = overall - cls
        ig = H_all - (c / n) * _entropy(cls) - ((n - c) / n) * _entropy(comp)
        if ig <= 0:
            continue
        proto = W[mask].mean(axis=0)
        out.append((proto, float(ig), c))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def method_sax_ig_dist(W, labels, min_cluster_size, seed, alphabet=4, top_words=None,
                       near_fracs=(0.01, 0.03, 0.05, 0.10)):
    """Fast Shapelets 完整版：SAX 词候选 + 距离阈值分割 + 信息增益打分。

    与 sax_ig 的区别：簇不是"精确同词"，而是"到候选原型的距离小于阈值 d"的窗口集合
    （d 在 {1%,3%,5%,10%} 最近邻分位点中选 IG 最大者）——簇大小与词碰撞解耦，
    长尺度候选也能积累大 near-group，消除短尺度词频偏差。
    """
    from tslearn.piecewise import SymbolicAggregateApproximation
    n = W.shape[0]
    if n < min_cluster_size or labels is None or len(labels) != n:
        return []
    labels = np.asarray(labels, dtype=int)
    n_classes = int(labels.max()) + 1
    overall = np.bincount(labels, minlength=n_classes)
    H_all = _entropy(overall)
    n_seg = min(16, max(1, W.shape[1] // 2))
    sax = SymbolicAggregateApproximation(n_segments=n_seg, alphabet_size_avg=alphabet)
    words = np.asarray(sax.fit_transform(W))
    wstr = [tuple(int(v) for v in row) for row in words]
    freq = Counter(wstr)
    k = top_words or min(40, max(1, n // min_cluster_size))
    out = []
    for w, _ in freq.most_common(k):
        members = np.array([x == w for x in wstr])
        proto = W[members].mean(axis=0)
        if members.sum() < 2 or not np.isfinite(proto).all():
            continue
        D = np.linalg.norm(W - proto[None, :], axis=1)
        best = None
        for frac in near_fracs:
            d = float(np.quantile(D, frac))
            mask = D <= d
            c = int(mask.sum())
            if c < 2:
                continue
            cls = np.bincount(labels[mask], minlength=n_classes)
            comp = overall - cls
            ig = H_all - (c / n) * _entropy(cls) - ((n - c) / n) * _entropy(comp)
            if best is None or ig > best[0]:
                best = (ig, c, proto)
        if best is not None and best[0] > 0:
            out.append((best[2], float(best[0]), int(best[1])))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def method_sax(W, labels, min_cluster_size, seed, alphabet=4, top_words=None):
    """Fast Shapelets 简化版：SAX 词频挖掘高频候选，同词窗口为一簇。"""
    from tslearn.piecewise import SymbolicAggregateApproximation
    n = W.shape[0]
    if n < min_cluster_size:
        return []
    # 分段数自适应（短窗口如 s=12 不能切 16 段，否则出现空段 → NaN）
    n_seg = min(16, max(1, W.shape[1] // 2))
    sax = SymbolicAggregateApproximation(n_segments=n_seg, alphabet_size_avg=alphabet)
    words = np.asarray(sax.fit_transform(W))  # (n, n_seg) 整数码
    wstr = [tuple(int(v) for v in row) for row in words]
    freq = Counter(wstr)
    k = top_words or min(40, max(1, n // min_cluster_size))
    top = [w for w, _ in freq.most_common(k)]
    word_idx = {w: i for i, w in enumerate(top)}
    assign = np.array([word_idx.get(w, -1) for w in wstr])
    out = []
    for i, w in enumerate(top):
        members = np.where(assign == i)[0]
        if len(members) < 2:
            continue
        proto = W[members].mean(axis=0)
        out.append((proto, float(freq[w]), len(members)))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def method_random(W, labels, min_cluster_size, seed):
    n = W.shape[0]
    if n < min_cluster_size:
        return []
    rng = np.random.default_rng(seed)
    k = min(40, max(1, n // min_cluster_size))
    centers = W[rng.choice(n, k, replace=False)]
    D = np.linalg.norm(W[:, None, :] - centers[None, :, :], axis=-1)
    labels = D.argmin(axis=1)
    out = dc.score_clusters(W, labels)
    return [(proto, psi, size) for _, proto, psi, size in out]


METHODS = {
    "dbscan": lambda W, L, mcs, eps, seed: method_dbscan(W, L, mcs, eps, seed),
    "kmeans": lambda W, L, mcs, eps, seed: method_kmeans(W, L, mcs, seed),
    "matrix_profile": lambda W, L, mcs, eps, seed: method_matrix_profile(W, L, mcs, seed),
    "sax": lambda W, L, mcs, eps, seed: method_sax(W, L, mcs, seed),
    "sax_ig": lambda W, L, mcs, eps, seed: method_sax_ig(W, L, mcs, seed),
    "sax_ig_dist": lambda W, L, mcs, eps, seed: method_sax_ig_dist(W, L, mcs, seed),
    "random": lambda W, L, mcs, eps, seed: method_random(W, L, mcs, seed),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="HAR", choices=["HAR", "Epilepsy", "FaceDetection", "LSST"])
    ap.add_argument("--num-clients", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--windows-per-scale", type=int, default=600)
    ap.add_argument("--min-cluster-size", type=int, default=8)
    ap.add_argument("--eps-percentile", type=float, default=10.0)
    ap.add_argument("--methods", default="dbscan,kmeans,matrix_profile,sax,sax_ig,random")
    ap.add_argument("--max-capacity", type=int, default=40)
    ap.add_argument("--rho", type=float, default=0.5, help="计划一致性对比所用剪枝率")
    args = ap.parse_args()

    np.random.seed(args.seed + 1)  # 与 discover_capacity / FedCSL_All 一致
    X_all, y_all, X_test, y_test, X_fed, y_fed = dc.load_dataset(args.dataset, args.num_clients, args.alpha)
    K = len(X_fed)
    T = np.asarray(X_all).shape[-1]
    scale_pool = dc.build_scale_pool(T)
    outdir = os.path.join(_REPO_ROOT, "result", "discovery_benchmark",
                          f"{args.dataset}_K{K}_alpha{args.alpha}")
    os.makedirs(outdir, exist_ok=True)
    print(f"[bench] {args.dataset} K={K} alpha={args.alpha} T={T} scales={scale_pool}")

    rng = np.random.default_rng(args.seed)

    # 预抽取窗口 + 标签（各方法共享同一输入，隔离方法本身）
    t0 = time.perf_counter()
    windows_by = {}
    for k in range(K):
        for s in scale_pool:
            W, L = extract_windows_labels(X_fed[k], y_fed[k], s, args.windows_per_scale, rng)
            if W.shape[0] >= args.min_cluster_size:
                windows_by[(k, s)] = (W, L)
    print(f"[bench] window extraction: {time.perf_counter()-t0:.1f}s, "
          f"{len(windows_by)} (client,scale) pairs")

    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    summary = []
    for name in method_names:
        fn = METHODS[name]
        t0 = time.perf_counter()
        results = {}  # (k, s) -> [(proto, psi, size), ...]
        for (k, s), (W, L) in windows_by.items():
            res = fn(W, L, args.min_cluster_size, args.eps_percentile, args.seed)
            if res:
                results[(k, s)] = res
        elapsed = time.perf_counter() - t0
        # 复用现有分布构造 + 预算解码
        per_client = {}
        plans = []
        mean_ps = np.zeros(len(scale_pool))
        for k in range(K):
            scale_results = {}
            for s in scale_pool:
                if (k, s) in results:
                    scale_results[s] = [(i, p, sc, sz) for i, (p, sc, sz) in enumerate(results[(k, s)])]
            per_scale, joint = dc.build_distributions(scale_results, scale_pool, args.max_capacity)
            per_client[k] = per_scale
            plans.append(dc.decode_budget_capacity(
                per_scale, scale_pool, args.max_capacity, args.rho)[0])
            for i, s in enumerate(scale_pool):
                mean_ps[i] += per_scale[s]["p_s"]
        mean_ps = mean_ps / K
        # 统计
        h_hats = [len([1 for s in scale_pool if (k, s) in results and results[(k, s)]])
                  for k in range(K)]
        n_clusters = np.array([len(results[(k, s)]) if (k, s) in results else 0
                               for k in range(K) for s in scale_pool])
        sizes = np.array([sz for res in results.values() for _, _, sz in res])
        row = dict(
            method=name,
            cluster_seconds=round(elapsed, 1),
            mean_h_hat=round(float(np.mean(h_hats)), 1),
            mean_clusters_per_scale=round(float(n_clusters.mean()), 1),
            total_clusters=int(n_clusters.sum()),
            mean_cluster_size=round(float(sizes.mean()), 1),
        )
        summary.append(row)
        print(f"[bench] {name:14s}: {elapsed:7.1f}s  mean_h_hat={row['mean_h_hat']:4}  "
              f"clusters/scale={row['mean_clusters_per_scale']:4}  "
              f"mean_size={row['mean_cluster_size']:5}")
        print(f"        p(s) short->long: " +
              " ".join(f"{v:.2f}" for v in mean_ps))
        json.dump(dict(
            method=name, row=row, rho=args.rho,
            mean_p_s={str(s): float(mean_ps[i]) for i, s in enumerate(scale_pool)},
            plans={str(k): {str(s): plans[k][s] for s in scale_pool} for k in range(K)},
        ), open(os.path.join(outdir, f"method_{name}.json"), "w", encoding="utf-8"), indent=1)

    # 与 dbscan 的计划一致性（rho 下逐尺度 m 的绝对差 / 客户端的 p(s) 相关性）
    ref = None
    for m in summary:
        if m["method"] == "dbscan":
            ref = json.load(open(os.path.join(outdir, "method_dbscan.json"), encoding="utf-8"))["plans"]
    if ref is not None and "dbscan" in method_names:
        for name in method_names:
            if name == "dbscan":
                continue
            d = json.load(open(os.path.join(outdir, f"method_{name}.json"), encoding="utf-8"))["plans"]
            diffs = []
            for k in range(K):
                a = [ref[str(k)][str(s)] for s in scale_pool]
                b = [d[str(k)][str(s)] for s in scale_pool]
                diffs.append(np.mean(np.abs(np.array(a) - np.array(b))))
            agree = float(np.mean(diffs))
            for row in summary:
                if row["method"] == name:
                    row["mean_abs_m_diff_vs_dbscan"] = round(agree, 2)
            print(f"[bench] {name:14s}: mean |m - m_dbscan| @rho={args.rho} = {agree:.2f}")

    # 汇总输出
    import csv
    with open(os.path.join(outdir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# Discovery 方法 benchmark（{args.dataset}, K={K}, alpha={args.alpha}, seed={args.seed}）\n\n")
        f.write(f"尺度池: {scale_pool}；窗口子采样上限 {args.windows_per_scale}；"
                f"min_cluster_size={args.min_cluster_size}；计划一致性对比 rho={args.rho}\n\n")
        f.write("| method | 聚类耗时(s) | 平均活跃尺度数 | 平均簇数/尺度 | 总簇数 | 平均簇大小 | vs dbscan 平均\\|Δm\\| |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for row in summary:
            f.write(f"| {row['method']} | {row['cluster_seconds']} | {row['mean_h_hat']} | "
                    f"{row['mean_clusters_per_scale']} | {row['total_clusters']} | {row['mean_cluster_size']} | "
                    f"{row.get('mean_abs_m_diff_vs_dbscan', '—')} |\n")
    print(f"[bench] DONE -> {outdir}")


if __name__ == "__main__":
    main()
