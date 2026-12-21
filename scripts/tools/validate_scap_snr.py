#!/usr/bin/env python3
"""验证 SCAP 理论洞察 2（极值噪声）：剪枝掉的槽位应是低 SNR 特征。

对每个数据集：
  1. 用 prune_acc 的 fedcsl_full（ρ=0）final-round ckpt 提取全部 320 维槽位特征；
  2. 每槽位算类间/类内方差比 SNR（ANOVA F）；
  3. 读各 ρ 的 SAX spread 计划（discovery_plans/<ds>_K10_alpha0.1/sax/spread_r*.csv，
     每客户端每尺度保留数 m），算每槽位的跨客户端保留率 retention；
  4. 检验三个预测：
     T1  Spearman(SNR, retention) > 0（保留率与 SNR 正相关）；
     T2  高保留槽（retention>=0.5）平均 SNR > 低保留槽；
     T3  随 ρ 增大，两组 SNR 差距扩大（剪枝顺序与 SNR 排序一致）。

纯 CPU，输出 result/scap_snr_validation/（每数据集 csv + 汇总 md）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
import inference  # noqa: E402

OUT = ROOT / "result" / "scap_snr_validation"
RHOS = ["00", "25", "50", "75", "875"]
DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
]


def extract_features_uea(ds: str, ckpt_rel: str):
    """Epilepsy 特殊路径：inference 的 LOCAL_DATASETS 把 'Epilepsy' 映射到本地
    1 通道 2 类数据（TSTCC 口径），与 prune_acc 的 UEA ckpt 几何不一致。
    这里直接按 FedCSL_All 的训练口径 LoadDataset_UEA 建 encoder 并提特征。"""
    import torch
    from dataset_utils import LoadDataset_UEA
    from train import LearningShapeletsCL

    X_all, y_all, _, _, _, _ = LoadDataset_UEA(ds, 10, 0.1)
    n_ts, n_channels, len_ts = X_all.shape
    num_classes = len(set(y_all))
    enc = LearningShapeletsCL(
        shapelets_size_and_len=inference._shapelets_config(len_ts),
        in_channels=n_channels,
        num_classes=num_classes,
        loss_func=None,
        dist_measure="mix",
        to_cuda=False,
        verbose=0,
        device=torch.device("cpu"),
    )
    inference._load_checkpoint(enc, ckpt_rel)
    x = torch.from_numpy(X_all)
    feats = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            feats.append(enc.model(x[i : i + 256], optimize=None).numpy())
    return np.concatenate(feats, 0), y_all


def find_full_ckpt(ds: str) -> str | None:
    """prune_acc fedcsl_full 的 final-round ckpt（取最新）。"""
    folder = ROOT / "checkpoint" / ds
    if not folder.is_dir():
        return None
    cands = sorted(
        folder.glob("*prune_best*fedcsl_full*final_round.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    if not cands:
        return None
    return cands[-1].relative_to(ROOT).as_posix()


def load_plan(ds: str, rho: str) -> np.ndarray | None:
    """返回 (K, 8) 每客户端每尺度保留数。"""
    p = ROOT / "result" / "discovery_plans" / f"{ds}_K10_alpha0.1" / "sax" / f"spread_r{rho}.csv"
    if not p.is_file():
        return None
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    scale_cols = [c for c in rows[0].keys() if c.startswith("s")]
    return np.array([[int(r[c]) for c in scale_cols] for r in rows], dtype=int)


def slot_snr(feats: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """每槽位 ANOVA F = 类间方差 / 类内方差（SNR 代理）。"""
    labels = np.unique(np.asarray(labels, dtype=object), return_inverse=True)[1].astype(int)
    classes = np.unique(labels)
    overall = feats.mean(axis=0)
    between = np.zeros(feats.shape[1])
    within = np.zeros(feats.shape[1])
    n = len(labels)
    for c in classes:
        m = labels == c
        nc = int(m.sum())
        cm = feats[m].mean(axis=0)
        between += nc * (cm - overall) ** 2
        within += ((feats[m] - cm) ** 2).sum(axis=0)
    between /= (len(classes) - 1)
    within /= max(n - len(classes), 1)
    return between / np.maximum(within, 1e-12)


def retention_matrix(plan: np.ndarray, slots_per_scale: int = 40) -> np.ndarray:
    """每槽位跨客户端保留率。槽位顺序 = 尺度 0..7 × 槽 0..39。"""
    K = plan.shape[0]
    ret = np.zeros(8 * slots_per_scale)
    for s in range(8):
        for j in range(slots_per_scale):
            ret[s * slots_per_scale + j] = float(np.mean(plan[:, s] > j))
    return ret


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    md = [
        "# SCAP SNR 验证（洞察 2：剪枝 = 剪低 SNR 极值噪声维度）",
        "",
        "方法：fedcsl_full(ρ=0) ckpt 全槽特征 → 每槽 ANOVA F(SNR) → 各 ρ SAX 计划的槽保留率。",
        "T1: Spearman(SNR, retention) 应显著为正；T2: 高保留槽 SNR > 低保留槽；",
        "T3: 随 ρ 增大，两组 SNR 差应扩大。",
        "",
    ]
    for ds in args.datasets:
        try:
            _run_dataset(ds, md)
        except Exception as e:
            md.append(f"## {ds}\n\n失败：{e}\n")
            print(f"[fail] {ds}: {e}", flush=True)
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


def _run_dataset(ds: str, md: list[str]) -> None:
        ckpt = find_full_ckpt(ds)
        if ckpt is None:
            md.append(f"## {ds}\n\n无 fedcsl_full final-round ckpt，跳过。\n")
            print(f"[skip] {ds}: no ckpt")
            return
        print(f"[feat] {ds} <- {ckpt}", flush=True)
        if ds == "Epilepsy":
            feats, labels = extract_features_uea(ds, ckpt)
        else:
            feats = inference.extract_features(ds, ckpt)
            _, labels = inference.load_train_data(ds)
        snr = slot_snr(feats, labels)
        n_slots = feats.shape[1]
        scales = np.repeat(np.arange(n_slots // 40), 40) if n_slots % 40 == 0 else np.arange(n_slots)
        rows_out = {"slot": list(range(n_slots)), "scale": scales.tolist(), "snr": snr.tolist()}
        md.append(f"## {ds}（N={feats.shape[0]}, slots={n_slots}, ckpt={ckpt}）")
        md.append("")
        md.append("| ρ | Spearman r | p | 高保留槽 SNR | 低保留槽 SNR | Δ |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for rho in RHOS:
            plan = load_plan(ds, rho)
            if plan is None:
                md.append(f"| {rho} | — | — | — | — | — |")
                continue
            ret = retention_matrix(plan)
            rows_out[f"ret_r{rho}"] = ret.tolist()
            r, p = stats.spearmanr(snr, ret)
            hi = snr[ret >= 0.5]
            lo = snr[ret < 0.5]
            md.append(
                f"| {rho} | {r:.3f} | {p:.1e} | {hi.mean():.2f} | {lo.mean():.2f} | "
                f"{hi.mean() - lo.mean():+.2f} |"
            )
        md.append("")
        with (OUT / f"{ds}_snr.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(rows_out.keys())
            w.writerows(zip(*rows_out.values()))
        print(f"[done] {ds}", flush=True)


if __name__ == "__main__":
    main()
