#!/usr/bin/env python3
"""非联邦对照：验证 CSL 原文对齐损失项 + 与中心（全局原型/关系）对齐的价值。

官方 CSL 本地损失 = coarse InfoNCE + Σ_r fine InfoNCE + λ(CCA + λ_S·SDL)；
扩展臂（docs/损失联邦化方案.md §2）：
  base           —— 官方本地损失（无中心对齐）
  proto          —— +λ_P·L_Proto（与全局原型软分配对比，λ_P=1.0）
  relation       —— +λ_R·L_Relation（与全局尺度关系矩阵对齐，λ_R=0.1）
  proto_relation —— 两者都加

非联邦实现：每 epoch 用当前模型在全体数据上统计原型/关系矩阵
（client_prototype_stats + aggregate_global_prototypes 单客户端口径），
作为"中心"注入（detach），模拟联邦的服务器下发。

纯 CPU；20 epochs；模型构造与 FedCSL_All client 同源。
输出：result/csl_align_nonfed_verify/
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

import torch
import torch.nn as nn
from dataset_utils import LoadDataset_UEA
from train import LearningShapeletsCL
import train as _train_mod
import algo.contrastive.proto_relation as _pr_mod
from algo.contrastive.proto_relation import (
    client_prototype_stats,
    aggregate_global_prototypes,
)


# 兼容补丁（仅本进程）：train.py 内部调用传 batch_enc，而当前 proto_relation.py
# 的 client_prototype_stats 不接受该 kwarg（主实验与文件状态可能不同步）。
# 不动共享文件，只在本进程里把多余 kwarg 吞掉。
if "batch_enc" not in _pr_mod.client_prototype_stats.__code__.co_varnames:
    _orig_cps = _pr_mod.client_prototype_stats

    def _cps_compat(model, X, scale_dims, num_proto, device, seed=42, batch_enc=None):
        return _orig_cps(model, X, scale_dims, num_proto, device, seed=seed)

    _pr_mod.client_prototype_stats = _cps_compat
    _train_mod.client_prototype_stats = _cps_compat
    client_prototype_stats = _cps_compat

OUT = ROOT / "result" / "csl_align_nonfed_verify"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]
ARMS = {
    "base": (0.0, 0.0),
    "proto": (1.0, 0.0),
    "relation": (0.0, 0.1),
    "proto_relation": (1.0, 0.1),
}
EPOCHS = 20
LR = 0.01
KEYS = ["total", "base", "scale_local", "cca", "sdl", "proto", "relation"]


def build_model(ds: str, X_all, y_all, proto_w: float, rel_w: float):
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
        "csl_official": True,
        "proto_weight": proto_w,
        "proto_temperature": 0.1,
        "proto_num": 8,
        "proto_conf_mult": 1.0,
        "relation_weight": rel_w,
    })
    ablation = cfg.setdefault("ablation", {})
    ablation.update({
        "UseJointCL": False, "UseJointKD": False, "UseScaleCL": False,
        "UseScaleKD": False, "UseACF": False,
    })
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
    opt = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0001)
    model.set_optimizer(opt)
    return model


def update_center(model, X_all, need_center: bool):
    """每 epoch 用当前模型重算中心（非联邦口径）。"""
    if not need_center:
        model.Global_Prototypes = None
        model.Global_Relation = None
        return
    scale_dims = [int(v) for v in model.shapelets_size_and_len.values()]
    Xt = torch.from_numpy(np.asarray(X_all)).float()
    stats = client_prototype_stats(model.model, Xt, scale_dims, 8, model.device, seed=42)
    gp, gr = aggregate_global_prototypes([stats], scale_dims, 8, seed=42)
    model.Global_Prototypes = gp
    model.Global_Relation = gr


def run_arm(ds: str, arm: str, proto_w: float, rel_w: float) -> dict:
    print(f"[run] {ds} {arm}", flush=True)
    X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_UEA(ds, 10, 0.1)
    model = build_model(ds, X_all, y_all, proto_w, rel_w)
    curves = {k: [] for k in KEYS}
    for ep in range(1, EPOCHS + 1):
        update_center(model, X_all, need_center=(proto_w > 0 or rel_w > 0))
        losses = model.train(X_all, epochs=1, batch_size=256, epoch_idx=-1, lr=LR)
        if not losses:
            for k in KEYS:
                curves[k].append(float("nan"))
            continue
        for k in KEYS:
            vals = [float(b[k]) for b in losses if isinstance(b, dict) and b.get(k) is not None]
            curves[k].append(float(np.mean(vals)) if vals else float("nan"))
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
        "dataset": ds, "arm": arm, "proto_w": proto_w, "relation_w": rel_w,
        "curves": curves,
        "final": {k: curves[k][-1] for k in KEYS},
        "probe_full": probe,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--arm", default=None)
    args = ap.parse_args()

    # 断点续跑：已有结果跳过（每个组合一个进程，segfault 只丢当前组合）
    done = {}
    if (OUT / "results.json").is_file():
        for r in json.loads((OUT / "results.json").read_text(encoding="utf-8")):
            done[(r["dataset"], r["arm"])] = r
    combos = []
    for ds in DATASETS:
        for arm, (pw, rw) in ARMS.items():
            if args.dataset and ds != args.dataset:
                continue
            if args.arm and arm != args.arm:
                continue
            if (ds, arm) not in done:
                combos.append((ds, arm, pw, rw))
    results = list(done.values())
    for ds, arm, pw, rw in combos:
        rec = run_arm(ds, arm, pw, rw)
        results.append(rec)
        with (OUT / "results.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[saved] {ds}/{arm}", flush=True)
    if not combos:
        print("all combos done", flush=True)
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
            ax.plot(range(1, EPOCHS + 1), r["curves"]["total"], marker=".",
                    label=f"{r['arm']} · probe={r['probe_full']:.3f}")
        ax.set_title(ds)
        ax.set_xlabel("epoch")
        ax.set_ylabel("total loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("非联邦 20-epoch：CSL 对齐项（中心原型/关系对齐）对局部训练 loss 的影响")
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=120)
    plt.close(fig)

    lines = [
        "# CSL 对齐损失项非联邦对照（20 epochs, CPU, lr=0.01, mom=0.9, wd=1e-4）",
        "",
        "臂：base=官方 CSL 本地损失；proto=+λ_P·L_Proto(1.0)；relation=+λ_R·L_Relation(0.1)；",
        "proto_relation=两者。中心每 epoch 用当前模型在全体数据上重算（单客户端口径）。",
        "",
        "| Dataset | Arm | total@20 | base@20 | cca@20 | sdl@20 | proto@20 | relation@20 | probe_full |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['dataset']} | {r['arm']} | {r['final']['total']:.4f} | "
            f"{r['final']['base']:.4f} | {r['final']['cca']:.4f} | {r['final']['sdl']:.4f} | "
            f"{r['final']['proto']:.4f} | {r['final']['relation']:.4f} | {r['probe_full']:.4f} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
