#!/usr/bin/env python3
"""Shapelet 冗余度分析（重复度高的 shapelet 参数）——完全离线，只用已保存权重。

对 demo 论文五个数据集（UWave/SCP1/Epilepsy/LSST/HMD）的 FedAvg / FedU2
final-round checkpoint：
  - 每尺度 × 每距离子块（eu/co/cc），槽模板展平后两两 cosine 相似度；
  - 输出指标：平均 pairwise cosine、>0.9 近似重复对占比、每槽 novelty
    （1 - 与其它槽的最大 cosine）；
  - 图：UWave 上 fedavg vs fedu2 的 cosine 热图 + 直方图。

输出：result/shapelet_redundancy_analysis/
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result" / "shapelet_redundancy_analysis"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
    "HandMovementDirection",
]
METHODS = ["fedavg", "fedu2"]
SUB = [("eu", "shapelets_euclidean"), ("co", "shapelets_cosine"),
       ("cc", "shapelets_cross_correlation")]
PAT = re.compile(r"shapelets_(euclidean|cross_correlation)\.blocks\.(\d+)\.shapelets(\.weight)?$|"
                 r"shapelets_cosine\.blocks\.(\d+)\.shapelets$")


def find_ckpt(ds: str, method: str) -> Path | None:
    folder = ROOT / "checkpoint" / ds
    if not folder.is_dir():
        return None
    cands = [p for p in folder.glob(f"*{method}*final_round.pt") if "_ft_" not in p.name]
    if not cands:
        cands = [p for p in folder.glob(f"*{method}*_model.pt") if "_ft_" not in p.name]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def load_templates(ckpt: Path) -> dict:
    """返回 {(sub, scale): (C, N, L) ndarray}。兼容多种 key 前缀/嵌套结构。"""
    st = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    # 剥掉可能的包装层（server_state / state_dict / 单键嵌套）
    while isinstance(st, dict) and len(st) == 1:
        v = next(iter(st.values()))
        if not isinstance(v, dict):
            break
        st = v
    if isinstance(st, dict) and "state_dict" in st:
        st = st["state_dict"]
    out = {}

    def norm_key(k: str) -> str:
        for prefix in ("encoder.model.", "server_model.", "model.", "encoder."):
            if k.startswith(prefix):
                return k[len(prefix):]
        return k

    for k, v in st.items():
        k = norm_key(k)
        m = re.match(r"shapelets_euclidean\.blocks\.(\d+)\.shapelets$", k)
        if m:
            out[("eu", int(m.group(1)))] = v.numpy()
            continue
        m = re.match(r"shapelets_cosine\.blocks\.(\d+)\.shapelets$", k)
        if m:
            out[("co", int(m.group(1)))] = v.numpy()
            continue
        m = re.match(r"shapelets_cross_correlation\.blocks\.(\d+)\.shapelets\.weight$", k)
        if m:
            w = v.numpy()  # (N, C, L) Conv1d
            out[("cc", int(m.group(1)))] = w.transpose(1, 0, 2)
    return out


def redundancy(templates: dict) -> dict:
    """整体与分子块的重复度统计。"""
    all_cos, sub_stats = [], {}
    for (sub, scale), W in sorted(templates.items()):
        C, N, L = W.shape
        flat = W.reshape(C, N, L).transpose(1, 0, 2).reshape(N, -1)  # (N, C*L)
        nrm = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
        cm = nrm @ nrm.T
        off = cm[~np.eye(N, dtype=bool)]
        all_cos.append(off)
        sub_stats.setdefault(sub, []).append({
            "scale": scale, "N": N, "mean_cos": float(off.mean()),
            "pct_gt09": float(np.mean(off > 0.9) * 100),
        })
    all_cos = np.concatenate(all_cos)
    novelty = []
    for (sub, scale), W in sorted(templates.items()):
        C, N, L = W.shape
        flat = W.reshape(C, N, L).transpose(1, 0, 2).reshape(N, -1)
        nrm = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
        cm = nrm @ nrm.T
        np.fill_diagonal(cm, -1)
        novelty.append(1.0 - cm.max(axis=1))
    novelty = np.concatenate(novelty)
    return {
        "mean_cos": float(all_cos.mean()),
        "pct_gt09": float(np.mean(all_cos > 0.9) * 100),
        "pct_gt08": float(np.mean(all_cos > 0.8) * 100),
        "mean_novelty": float(novelty.mean()),
        "pct_low_novelty": float(np.mean(novelty < 0.1) * 100),
        "sub_stats": sub_stats,
        "all_cos": all_cos,
        "templates": templates,
    }


def feature_redundancy(ds: str, ckpt: Path):
    """基于数据的槽特征相关：每个槽在训练样本上的 min-distance 特征列两两相关。"""
    import sys
    sys.path.insert(0, str(ROOT / "dashboard"))
    import inference
    if ds == "Epilepsy":
        feats, _ = _extract_features_uea(ds, str(ckpt.relative_to(ROOT).as_posix()))
    else:
        feats = inference.extract_features(ds, str(ckpt.relative_to(ROOT).as_posix()))
    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-12)
    corr = np.corrcoef(z, rowvar=False)  # (D, D)
    off = corr[~np.eye(corr.shape[0], dtype=bool)]
    ac = np.abs(corr).copy()
    np.fill_diagonal(ac, -1)
    novelty = 1.0 - ac.max(axis=1)  # 对每槽最大 |r|（剔除自相关）
    return {
        "mean_abs_r": float(np.abs(off).mean()),
        "pct_gt09": float(np.mean(off > 0.9) * 100),
        "pct_gt08": float(np.mean(off > 0.8) * 100),
        "mean_novelty": float(novelty.mean()),
        "pct_low_novelty": float(np.mean(novelty < 0.1) * 100),
        "corr": corr,
    }


def _extract_features_uea(ds: str, ckpt_rel: str):
    import torch
    from dataset_utils import LoadDataset_UEA
    from train import LearningShapeletsCL
    import sys
    sys.path.insert(0, str(ROOT / "dashboard"))
    import inference
    X_all, y_all, _, _, _, _ = LoadDataset_UEA(ds, 10, 0.1)
    _, n_channels, len_ts = X_all.shape
    enc = LearningShapeletsCL(
        shapelets_size_and_len=inference._shapelets_config(len_ts),
        in_channels=n_channels, num_classes=len(set(y_all)),
        loss_func=None, dist_measure="mix", to_cuda=False, verbose=0,
        device=torch.device("cpu"),
    )
    inference._load_checkpoint(enc, ckpt_rel)
    x = torch.from_numpy(X_all)
    feats = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            feats.append(enc.model(x[i : i + 256], optimize=None).numpy())
    return np.concatenate(feats, 0), y_all


def main() -> None:
    md = [
        "# Shapelet 冗余度分析（已保存权重 + 数据特征，离线）",
        "",
        "指标 1（权重级）：槽模板通道展平两两 cosine。",
        "指标 2（功能级）：槽 min-distance 特征在训练样本上的两两相关（>0.9 视为功能重复）。",
        "",
        "| Dataset | Method | 权重cos平均 | 权重>0.9% | 特征\\|r\\|平均 | 特征r>0.9% | 特征r>0.8% | 特征novelty | novelty<0.1% | ckpt |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    per_method_cos = {m: [] for m in METHODS}
    for ds in DATASETS:
        for method in METHODS:
            ckpt = find_ckpt(ds, method)
            if ckpt is None:
                md.append(f"| {ds} | {method} | — | — | — | — | — | — | — | 无 ckpt |")
                continue
            wstats = redundancy(load_templates(ckpt))
            try:
                fstats = feature_redundancy(ds, ckpt)
            except Exception as e:
                fstats = None
                print(f"[warn] feature redundancy failed {ds}/{method}: {e}")
            per_method_cos[method].append(wstats["all_cos"])
            md.append(
                f"| {ds} | {method} | {wstats['mean_cos']:.3f} | {wstats['pct_gt09']:.1f}% | "
                f"{fstats['mean_abs_r']:.3f} | {fstats['pct_gt09']:.1f}% | {fstats['pct_gt08']:.1f}% | "
                f"{fstats['mean_novelty']:.3f} | {fstats['pct_low_novelty']:.1f}% | {ckpt.name[:44]} |"
                if fstats else
                f"| {ds} | {method} | {wstats['mean_cos']:.3f} | {wstats['pct_gt09']:.1f}% | — | — | — | — | — | {ckpt.name[:44]} |"
            )
        md.append("")

    # ---- 图 1（UWave 旗舰）：功能级特征相关热图（2×8，行=方法，列=尺度） ----
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.2))
    for mi, method in enumerate(METHODS):
        ckpt = find_ckpt("UWaveGestureLibrary", method)
        fstats = feature_redundancy("UWaveGestureLibrary", ckpt) if ckpt else None
        for sc in range(8):
            ax = axes[mi, sc]
            if fstats is None:
                ax.axis("off")
                continue
            block = fstats["corr"][sc * 40:(sc + 1) * 40, sc * 40:(sc + 1) * 40]
            im = ax.imshow(block, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_title(f"{method} s{sc}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.suptitle("UWave: 槽特征（min-distance）在训练样本上的相关矩阵（每尺度 40×40 块）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "uwave_feature_corr_heatmap.png", dpi=120)
    plt.close(fig)

    # ---- 图 2：特征 |r| 分布（fedavg vs fedu2，五数据集汇总） ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in METHODS:
        vals = []
        for ds in DATASETS:
            ckpt = find_ckpt(ds, method)
            if ckpt is None:
                continue
            try:
                fs = feature_redundancy(ds, ckpt)
                off = fs["corr"][~np.eye(fs["corr"].shape[0], dtype=bool)]
                vals.append(np.abs(off))
            except Exception:
                pass
        if vals:
            allv = np.concatenate(vals)
            ax.hist(allv, bins=60, range=(0, 1), alpha=0.6, label=f"{method} (n={len(allv)})")
    ax.axvline(0.9, color="r", ls="--", lw=1, label="0.9 阈值")
    ax.set_xlabel("|r| 槽特征相关")
    ax.set_ylabel("pair count")
    ax.set_title("五数据集槽特征两两 |r| 分布（FedAvg vs FedU2）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "feature_corr_hist.png", dpi=120)
    plt.close(fig)

    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
