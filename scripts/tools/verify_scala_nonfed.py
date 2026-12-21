#!/usr/bin/env python3
"""非联邦对照：验证多尺度对齐损失（SCALA, ScaleCL）对本地训练的独立影响。

对 4 个数据集，各跑两个臂（20 epochs，等价 20 轮本地更新）：
  base   —— 仅局部 InfoNCE（JointCL/ScaleCL 全关）
  scala  —— 局部 InfoNCE + ScaleCL（全局拷贝为教师，w_sg=2.0，JointCL 关）
每 epoch 记录损失分量（total/base/scale），输出 loss 曲线 + 汇总。

纯 CPU 运行（不占 GPU，不碰主实验）；模型构造与 FedCSL_All 的 client 完全同源。
输出：result/scala_nonfed_verify/
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import torch
import torch.nn as nn
from dataset_utils import LoadDataset_UEA
from train import LearningShapeletsCL

OUT = ROOT / "result" / "scala_nonfed_verify"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]
EPOCHS = 20
LR = 0.01

_LOSS_KEYS = ["total", "base", "joint", "scale", "scale_local", "scale_global"]


def build_model(ds: str, X_all: np.ndarray, y_all, use_scala: bool):
    src_cfg = yaml.safe_load((ROOT / "config" / "configACF.yml").read_text(encoding="utf-8"))
    _, n_channels, len_ts = X_all.shape
    shapelets_size_and_len = {
        int(i): 40
        for i in np.linspace(min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int)
    }
    cfg = copy.deepcopy(src_cfg)
    cfg["dataset"] = ds
    cfg["algo"] = "fedcsl"
    params = cfg.setdefault("model", {}).setdefault("params", {})
    params.update({
        "lr": LR, "batch_size": 256, "wd": 0.0001, "momentum": 0.9,
        "loss_base_weight": 1.0,
        "loss_joint_weight": 1.0,
        "loss_scale_local_weight": 0.0,
        "loss_scale_global_weight": 2.0 if use_scala else 0.0,
    })
    ablation = cfg.setdefault("ablation", {})
    ablation.update({
        "UseJointCL": False,
        "UseJointKD": False,
        "UseScaleCL": bool(use_scala),
        "UseScaleKD": False,
        "UseACF": False,
        "UseProdictor": False,
    })
    cfg["scale_cl"] = {"cross_scale_mode": "none", "include_same_sample": True}
    cfg["scale_reg"] = {"global_direction_diversity": False, "weight": 0.1}
    cfg["scale_dep"] = {
        "enabled": False, "weight": 0.1, "mode": "kernel", "temperature": 2.0,
        "include_diagonal": False, "center": False, "eps": 1e-6,
    }
    model = LearningShapeletsCL(
        shapelets_size_and_len=shapelets_size_and_len,
        in_channels=n_channels,
        num_classes=len(set(y_all)),
        loss_func=nn.CrossEntropyLoss(),
        dist_measure="mix",
        verbose=0,
        to_cuda=False,
        l3=0.01, l4=1.0, T=0.1, alpha=0.5,
        is_ddp=False, checkpoint=False, seed=42,
        shapelet_weight=None,
        configDir=str(ROOT / "config" / "configACF.yml"),
        config=cfg,
        beta=0.4,
        device=torch.device("cpu"),
    )
    opt = torch.optim.SGD(
        model.model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0001
    )
    model.set_optimizer(opt)
    # 全局拷贝 = 冻结教师（非联邦下每 epoch 同步一次，模拟联邦每轮同步）
    teacher = copy.deepcopy(model.model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model.Global_Model = teacher
    return model


def run_arm(ds: str, use_scala: bool) -> dict:
    tag = "scala" if use_scala else "base"
    print(f"[run] {ds} {tag}", flush=True)
    X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_UEA(ds, 10, 0.1)
    model = build_model(ds, X_all, y_all, use_scala)
    curves = {k: [] for k in _LOSS_KEYS}
    for ep in range(1, EPOCHS + 1):
        losses = model.train(X_all, epochs=1, batch_size=256, epoch_idx=-1, lr=LR)
        if not losses:
            for k in _LOSS_KEYS:
                curves[k].append(float("nan"))
            continue
        for k in _LOSS_KEYS:
            vals = []
            for b in losses:
                if isinstance(b, dict) and b.get(k) is not None:
                    vals.append(float(b[k]))
            curves[k].append(float(np.mean(vals)) if vals else float("nan"))
        # 每 epoch 同步全局拷贝（等价联邦每轮服务器广播）
        model.Global_Model.load_state_dict(model.model.state_dict())
    # 简单上下文：全量标签线性探针（sklearn，CPU）
    feats = model.transform(X_all, result_type="numpy", normalize=True)
    try:
        from sklearn.svm import LinearSVC
        clf = LinearSVC()
        clf.fit(feats, y_all)
        ft_test = model.transform(X_test, result_type="numpy", normalize=True)
        probe = float(clf.score(ft_test, y_test))
    except Exception:
        probe = float("nan")
    return {
        "dataset": ds, "arm": tag, "use_scala": use_scala,
        "curves": curves, "final": {k: curves[k][-1] for k in _LOSS_KEYS},
        "probe_full": probe,
    }


def main() -> None:
    results = []
    for ds in DATASETS:
        for use_scala in (False, True):
            results.append(run_arm(ds, use_scala))
    with (OUT / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, ds in zip(axes.ravel(), DATASETS):
        for r in results:
            if r["dataset"] != ds:
                continue
            lab = "base (无 SCALA)" if r["arm"] == "base" else "+SCALA (w_sg=2)"
            ax.plot(range(1, EPOCHS + 1), r["curves"]["total"], marker=".",
                    label=f"{lab} · probe={r['probe_full']:.3f}")
        ax.set_title(ds)
        ax.set_xlabel("epoch")
        ax.set_ylabel("total loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("非联邦 20-epoch 对照：多尺度对齐损失（SCALA）对局部训练 loss 的影响")
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=120)
    plt.close(fig)

    lines = [
        "# SCALA 非联邦对照（20 epochs, CPU, lr=0.01, momentum=0.9, wd=1e-4）",
        "",
        "臂：base=仅局部 InfoNCE；scala=+ScaleCL（全局拷贝教师, w_sg=2.0, JointCL 关）。",
        "",
        "| Dataset | Arm | total@20 | base@20 | scale@20 | probe_full |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['dataset']} | {r['arm']} | {r['final']['total']:.4f} | "
            f"{r['final']['base']:.4f} | {r['final']['scale']:.4f} | {r['probe_full']:.4f} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
