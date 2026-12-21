# -*- coding: utf-8 -*-
"""为一组 Dirichlet alpha 导出 discovery 容量表。

挖掘方法与 benchmark_discovery_methods.METHODS 对齐，窗口只抽一次，
各方法共享同一批 z-norm 窗口。解码：

  spread_rXX     现有方案：预算按边缘 p(s) 比例摊开（rho = XX/100）
  topk_kK        p(s) top-k，每尺度满槽（对齐 ACF-STFT local_top_m）
  joint_rXX      p(s) * cumthr_m(s; tau=0.8) 再归一化到同一预算
  mass75_rXX     累积 p(s) 达到 0.75 的尺度才参与分预算

客户端分区种子与 FedCSL_All.py 一致：加载前 np.random.seed(seed+1)。

用法:
  python scripts/tools/export_discovery_plans.py --dataset LSST --num-clients 10 \\
      --alphas 0.05,0.1,0.3,0.5,1.0,10.0
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts", "tools"))

import discover_capacity as dc  # noqa: E402
from benchmark_discovery_methods import METHODS, extract_windows_labels  # noqa: E402
from sax_window_extract import (  # noqa: E402
    extract_windows_labels_opt,
    preset_for_dataset,
)


DECODES = (
    ("spread_r00", "spread", 0.00),
    ("spread_r25", "spread", 0.25),
    ("spread_r50", "spread", 0.50),
    ("spread_r75", "spread", 0.75),
    ("spread_r875", "spread", 0.875),
    ("topk_k1", "topk", 1),
    ("topk_k2", "topk", 2),
    ("topk_k4", "topk", 4),
    ("joint_r50", "joint", 0.50),
    ("joint_r75", "joint", 0.75),
    ("joint_r875", "joint", 0.875),
    ("mass75_r50", "mass", 0.50),
    ("mass75_r75", "mass", 0.75),
)


def _decode(kind, param, per_scale, scale_pool, max_cap):
    if kind == "spread":
        return dc.decode_budget_capacity(per_scale, scale_pool, max_cap, param)
    if kind == "topk":
        return dc.decode_topk(per_scale, scale_pool, max_cap, param)
    if kind == "joint":
        return dc.decode_joint_budget(per_scale, scale_pool, max_cap, param, tau=0.8)
    if kind == "mass":
        return dc.decode_mass_prune(per_scale, scale_pool, max_cap, param, keep_mass=0.75)
    raise ValueError(kind)


def _write_plan(path, plans, scale_pool):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("client," + ",".join(f"s{s}" for s in scale_pool) + "\n")
        for k, p in enumerate(plans):
            f.write(f"{k}," + ",".join(str(int(p[s])) for s in scale_pool) + "\n")


def _plan_stats(plans, scale_pool):
    totals = [sum(int(p[s]) for s in scale_pool) for p in plans]
    active = [sum(1 for s in scale_pool if int(p[s]) > 0) for p in plans]
    return dict(
        mean_slots=round(float(np.mean(totals)), 2),
        min_slots=int(min(totals)),
        max_slots=int(max(totals)),
        mean_active_scales=round(float(np.mean(active)), 2),
    )


def export_one(dataset, num_clients, alpha, seed, methods, windows_per_scale,
               min_cluster_size, eps_percentile, max_cap, out_root,
               window_mode="auto",
               sleepedf_train_fraction=0.1,
               sleepedf_test_fraction=0.2,
               sleepedf_subset_seed=42):
    np.random.seed(seed + 1)
    X_all, y_all, X_test, y_test, X_fed, y_fed = dc.load_dataset(
        dataset,
        num_clients,
        alpha,
        sleepedf_train_fraction=sleepedf_train_fraction,
        sleepedf_test_fraction=sleepedf_test_fraction,
        sleepedf_subset_seed=sleepedf_subset_seed,
    )
    K = len(X_fed)
    T = int(np.asarray(X_all).shape[-1])
    scale_pool = dc.build_scale_pool(T)
    print(f"[export] {dataset} K={K} alpha={alpha} T={T} scales={scale_pool}", flush=True)

    rng = np.random.default_rng(seed)
    sample = np.asarray(X_all[0])
    channels = 1 if sample.ndim == 1 else int(sample.shape[0])
    n_train = int(sum(len(x) for x in X_fed))
    use_opt = window_mode == "fast" or (
        window_mode == "auto" and (channels >= 200 or n_train * channels >= 200000)
    )
    fast_cfg = None
    if use_opt:
        fast_cfg = preset_for_dataset(dataset, channels, n_train, T)
        fast_cfg["cap"] = min(int(fast_cfg.get("cap", windows_per_scale)), int(windows_per_scale))
        print(
            f"[export] fast windows channels={channels} n_train={n_train} "
            f"preset={fast_cfg}",
            flush=True,
        )
    windows_by = {}
    t0 = time.perf_counter()
    for k in range(K):
        for s in scale_pool:
            if fast_cfg is None:
                W, L = extract_windows_labels(X_fed[k], y_fed[k], s, windows_per_scale, rng)
            else:
                W, L = extract_windows_labels_opt(
                    X_fed[k], y_fed[k], s, fast_cfg["cap"], rng,
                    overlap=fast_cfg["overlap"],
                    example_rate=fast_cfg["example_rate"],
                    max_examples=fast_cfg["max_examples"],
                    max_channels=fast_cfg["max_channels"],
                )
            if W.shape[0] >= min_cluster_size:
                windows_by[(k, s)] = (W, L)
    print(f"[export] windows {time.perf_counter() - t0:.1f}s  pairs={len(windows_by)}", flush=True)

    tag = f"{dataset}_K{K}_alpha{alpha}"
    outdir = os.path.join(out_root, tag)
    os.makedirs(outdir, exist_ok=True)
    manifest_rows = []
    for name in methods:
        fn = METHODS[name]
        t0 = time.perf_counter()
        mined = {}
        for (k, s), (W, L) in windows_by.items():
            res = fn(W, L, min_cluster_size, eps_percentile, seed)
            if not res:
                continue
            # 分数必须为正，否则 G(m) 不单调、解码退化为 m=1
            scores = np.asarray([float(t[1]) for t in res], dtype=np.float64)
            if not np.isfinite(scores).all():
                keep = [t for t in res if np.isfinite(t[1])]
                res = keep
                scores = np.asarray([float(t[1]) for t in res], dtype=np.float64)
            if scores.size == 0:
                continue
            if scores.min() <= 0:
                shift = float(-scores.min()) + 1e-6
                res = [(p, sc + shift, sz) for p, sc, sz in res]
            mined[(k, s)] = res
        elapsed = time.perf_counter() - t0
        per_client = []
        for k in range(K):
            scale_results = {}
            for s in scale_pool:
                if (k, s) in mined:
                    scale_results[s] = [
                        (i, p, sc, sz) for i, (p, sc, sz) in enumerate(mined[(k, s)])
                    ]
            per_scale, _joint = dc.build_distributions(scale_results, scale_pool, max_cap)
            per_client.append(per_scale)
        print(f"[export] {name:16s} mine {elapsed:.1f}s", flush=True)
        for dec_name, kind, param in DECODES:
            plans = []
            for per_scale in per_client:
                plan, _pruned = _decode(kind, param, per_scale, scale_pool, max_cap)
                if sum(plan.values()) <= 0:
                    # 训练侧拒绝“全空客户端”；退回每尺度 1 槽没有意义，改为均匀给满 1 个尺度
                    plan = dc.decode_topk(per_scale, scale_pool, max_cap, 1)[0]
                plans.append(plan)
            rel = os.path.join(tag, name, f"{dec_name}.csv")
            path = os.path.join(out_root, rel)
            _write_plan(path, plans, scale_pool)
            blob = open(path, "rb").read()
            stats = _plan_stats(plans, scale_pool)
            manifest_rows.append(dict(
                dataset=dataset, K=K, alpha=alpha, seed=seed,
                method=name, decode=dec_name, csv=rel.replace("\\", "/"),
                sha1=hashlib.sha1(blob).hexdigest()[:12],
                mine_seconds=round(elapsed, 2),
                **stats,
            ))
    man_path = os.path.join(outdir, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(dict(scales=scale_pool, T=T, rows=manifest_rows), f, indent=1)
    print(f"[export] wrote {man_path} ({len(manifest_rows)} plans)", flush=True)
    return manifest_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="LSST")
    ap.add_argument("--num-clients", type=int, default=10)
    ap.add_argument("--alphas", default="0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default="dbscan,kmeans,matrix_profile,sax")
    ap.add_argument("--windows-per-scale", type=int, default=600)
    ap.add_argument("--min-cluster-size", type=int, default=8)
    ap.add_argument("--eps-percentile", type=float, default=10.0)
    ap.add_argument("--max-capacity", type=int, default=40)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--window-mode", choices=["auto", "fast", "naive"], default="auto")
    ap.add_argument("--sleepedf-train-fraction", type=float, default=0.1)
    ap.add_argument("--sleepedf-test-fraction", type=float, default=0.2)
    ap.add_argument("--sleepedf-subset-seed", type=int, default=42)
    args = ap.parse_args()
    out_root = args.outdir or os.path.join(_REPO_ROOT, "result", "discovery_plans")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    all_rows = []
    for alpha in alphas:
        all_rows.extend(export_one(
            args.dataset, args.num_clients, alpha, args.seed, methods,
            args.windows_per_scale, args.min_cluster_size, args.eps_percentile,
            args.max_capacity, out_root, args.window_mode,
            args.sleepedf_train_fraction,
            args.sleepedf_test_fraction,
            args.sleepedf_subset_seed,
        ))
    # 同 alpha 下完全相同的容量表
    by_alpha = {}
    for row in all_rows:
        by_alpha.setdefault(row["alpha"], []).append(row)
    for alpha, rows in by_alpha.items():
        groups = {}
        for row in rows:
            groups.setdefault(row["sha1"], []).append(f"{row['method']}/{row['decode']}")
        dup = {h: names for h, names in groups.items() if len(names) > 1}
        print(f"[export] alpha={alpha} unique={len(groups)} duplicate_groups={len(dup)}", flush=True)
        for names in dup.values():
            print("   DUP " + " == ".join(names), flush=True)


if __name__ == "__main__":
    main()
