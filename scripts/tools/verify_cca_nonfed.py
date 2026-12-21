#!/usr/bin/env python3
"""UWave 非联邦对照：CSL 协方差正交化项（λ(CCA+λ_S·SDL)）对本地训练的影响。

两臂（与联邦 cca_ablation 用同一套 config）：
  cca_on  —— config/csl_verify/UWaveGestureLibrary.yml（l=0.01, ls=1）
  cca_off —— config/csl_verify_ccaoff/UWaveGestureLibrary.yml（l=0）
20 epochs，batch=8（与联邦客户端一致），CPU。
输出：result/cca_ablation/nonfed_*.json
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from dataset_utils import LoadDataset_UEA
from train import LearningShapeletsCL

OUT = ROOT / "result" / "cca_ablation"
EPOCHS = 20
KEYS = ["total", "base", "scale_local", "cca", "sdl"]


def build_model(cfg_path: str, X_all, y_all):
    cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
    _, n_channels, len_ts = X_all.shape
    shapelets_size_and_len = {
        int(i): 40
        for i in np.linspace(min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int)
    }
    cfg = copy.deepcopy(cfg)
    model = LearningShapeletsCL(
        shapelets_size_and_len=shapelets_size_and_len,
        in_channels=n_channels,
        num_classes=len(set(y_all)),
        loss_func=nn.CrossEntropyLoss(),
        dist_measure="mix",
        verbose=0,
        to_cuda=False,
        l3=float(cfg["model"]["params"].get("l", 0.01)),
        l4=float(cfg["model"]["params"].get("ls", 1.0)),
        T=0.1, alpha=0.5,
        is_ddp=False, checkpoint=False, seed=42,
        shapelet_weight=None,
        configDir=str(ROOT / cfg_path),
        config=cfg,
        beta=0.4,
        device=torch.device("cpu"),
    )
    opt = torch.optim.SGD(model.model.parameters(), lr=0.01, momentum=0.0, weight_decay=0.0)
    model.set_optimizer(opt)
    return model


def run(cfg_path: str, arm: str) -> dict:
    print(f"[run] {arm}", flush=True)
    X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_UEA("UWaveGestureLibrary", 10, 0.1)
    model = build_model(cfg_path, X_all, y_all)
    curves = {k: [] for k in KEYS}
    for ep in range(EPOCHS):
        losses = model.train(X_all, epochs=1, batch_size=8, epoch_idx=-1, lr=0.01)
        for k in KEYS:
            vals = [float(b[k]) for b in losses if isinstance(b, dict) and b.get(k) is not None]
            curves[k].append(float(np.mean(vals)) if vals else float("nan"))
    feats = model.transform(X_all, result_type="numpy", normalize=True)
    from sklearn.svm import LinearSVC
    clf = LinearSVC()
    clf.fit(feats, y_all)
    ft_test = model.transform(X_test, result_type="numpy", normalize=True)
    probe = float(clf.score(ft_test, y_test))
    rec = {"arm": arm, "curves": curves, "final": {k: curves[k][-1] for k in KEYS},
           "probe_full": probe}
    with (OUT / f"nonfed_{arm}.json").open("w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print(f"[done] {arm} probe={probe:.4f} cca@20={curves['cca'][-1]:.2f}", flush=True)
    return rec


def main() -> None:
    for arm, cfg in [("cca_on", "config/csl_verify/UWaveGestureLibrary.yml"),
                     ("cca_off", "config/csl_verify_ccaoff/UWaveGestureLibrary.yml")]:
        run(cfg, arm)
    print("NONFED DONE", flush=True)


if __name__ == "__main__":
    main()
