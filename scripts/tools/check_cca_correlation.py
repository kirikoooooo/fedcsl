#!/usr/bin/env python3
"""验证 CCA 是否真的施加了跨尺度相关性惩罚。

对 4 个 UWave 模型（联邦/本地 × cca_on/off）在全体训练数据上计算：
  M1 cross-scale variance（与 train.py loss_cca 同口径）：
     特征按尺度切成 8 块 [N,R,40]（右补零到同宽），逐 (样本, 列) 算跨尺度方差求和/N。
     CCA 惩罚"跨尺度方差小"→ cca_on 的 M1 应显著更大。
  M2 mean |r|：8 个尺度块特征向量（N×40 展平）两两 Pearson 相关绝对值平均。
     cca_on 的 M2 应更低。

非联邦模型按 verify_cca_nonfed 同协议重建（不保存 ckpt 则现训现用，CPU ~2min/臂）。
输出：result/cca_ablation/correlation_check.md
"""
from __future__ import annotations

import copy
import glob
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import argparse
from dataset_utils import LoadDataset_UEA
from train import LearningShapeletsCL

OUT = ROOT / "result" / "cca_ablation"


def build_model(cfg_path: str, X_all, y_all):
    cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
    _, n_channels, len_ts = X_all.shape
    shapelets_size_and_len = {
        int(i): 40
        for i in np.linspace(min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int)
    }
    model = LearningShapeletsCL(
        shapelets_size_and_len=shapelets_size_and_len,
        in_channels=n_channels,
        num_classes=len(set(y_all)),
        loss_func=nn.CrossEntropyLoss(),
        dist_measure="mix", verbose=0, to_cuda=False,
        l3=float(cfg["model"]["params"].get("l", 0.01)),
        l4=float(cfg["model"]["params"].get("ls", 1.0)),
        T=0.1, alpha=0.5, is_ddp=False, checkpoint=False, seed=42,
        shapelet_weight=None, configDir=str(ROOT / cfg_path),
        config=copy.deepcopy(cfg), beta=0.4, device=torch.device("cpu"),
    )
    opt = torch.optim.SGD(model.model.parameters(), lr=0.01, momentum=0.0, weight_decay=0.0)
    model.set_optimizer(opt)
    return model


def train_nonfed(cfg_path: str, X_all, y_all) -> LearningShapeletsCL:
    model = build_model(cfg_path, X_all, y_all)
    for _ in range(20):
        model.train(X_all, epochs=1, batch_size=8, epoch_idx=-1, lr=0.01)
    return model


def extract_features(model, X_all) -> torch.Tensor:
    model.model.eval()
    with torch.no_grad():
        feats = []
        x = torch.from_numpy(np.asarray(X_all)).float()
        for i in range(0, len(x), 256):
            feats.append(model.model(x[i : i + 256], optimize=None, masking=False))
    return torch.cat(feats, 0)


def cross_scale_metrics(q: torch.Tensor) -> dict:
    """q: [N, 320] 归一化特征。返回 M1（CCA 同口径跨尺度方差）与 M2（块间 |r|）。"""
    q = torch.nn.functional.normalize(q, dim=1)
    blocks = [q[:, r * 40:(r + 1) * 40] for r in range(8)]  # 8 × [N,40]
    widths = [b.shape[1] for b in blocks]
    maxw = max(widths)
    stacked = torch.stack(
        [torch.nn.functional.pad(b, (0, maxw - b.shape[1])) for b in blocks], dim=1
    )  # [N,8,maxw]
    active = stacked.new_zeros((8, maxw))
    for i, w in enumerate(widths):
        active[i, :w] = 1.0
    counts = active.sum(dim=0).clamp_min(1.0).unsqueeze(0)
    sq = stacked.square().sum(dim=1)
    fs = stacked.sum(dim=1)
    m1 = float((sq - fs.square() / counts).sum().item() / q.shape[0])  # /N 均值
    flat = [b.numpy() for b in blocks]
    rs = []
    for i in range(8):
        for j in range(i + 1, 8):
            a = flat[i].reshape(flat[i].shape[0], -1).mean(axis=0)
            b = flat[j].reshape(flat[j].shape[0], -1).mean(axis=0)
            sa, sb = a.std(), b.std()
            if sa < 1e-12 or sb < 1e-12:
                continue
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    m2 = float(np.mean(np.abs(rs))) if rs else float("nan")
    return {"cross_scale_var": m1, "mean_abs_r_blocks": m2}


def load_fed_ckpt(arm: str, ds: str, short: str) -> dict:
    cands = sorted(
        glob.glob(f"checkpoint/{ds}/*ccaabl_{short}_{arm}*final_round.pt"),
        key=lambda p: Path(p).stat().st_mtime,
    )
    if not cands:
        return {}
    st = torch.load(cands[-1], map_location="cpu", weights_only=True)
    while isinstance(st, dict) and len(st) == 1:
        v = next(iter(st.values()))
        if not isinstance(v, dict):
            break
        st = v
    if isinstance(st, dict) and "state_dict" in st:
        st = st["state_dict"]
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='UWaveGestureLibrary')
    args = ap.parse_args()
    ds = args.dataset
    short = {'UWaveGestureLibrary': 'uwave', 'SelfRegulationSCP1': 'scp1',
             'Epilepsy': 'epilepsy', 'LSST': 'lsst'}.get(ds, ds.lower())
    X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_UEA(ds, 10, 0.1)
    rows = []
    # 联邦：加载 ckpt 到模型
    for arm in ("cca_on", "cca_off"):
        cfg = f"config/csl_verify/{ds}.yml" if arm == "cca_on" \
            else f"config/csl_verify_ccaoff/{ds}.yml"
        model = build_model(cfg, X_all, y_all)
        st = load_fed_ckpt(arm, ds, short)
        if st:
            model.model.load_state_dict(st, strict=False)
            rows.append((f"fed_{arm}", extract_features(model, X_all)))
            print(f"[fed_{arm}] ckpt loaded", flush=True)
        else:
            print(f"[fed_{arm}] no ckpt", flush=True)
    # 本地：现训（20 epochs）；特征落盘支持断点续跑
    for arm, cfg in ((f"cca_on", f"config/csl_verify/{ds}.yml"),
                     (f"cca_off", f"config/csl_verify_ccaoff/{ds}.yml")):
        feat_path = OUT / f"feat_{ds}_{arm}.pt"
        if feat_path.is_file():
            feats = torch.load(str(feat_path), map_location="cpu")
            print(f"[nonfed_{arm}] features loaded from cache", flush=True)
        else:
            model = train_nonfed(cfg, X_all, y_all)
            feats = extract_features(model, X_all)
            torch.save(feats, str(feat_path))
            print(f"[nonfed_{arm}] trained", flush=True)
        rows.append((f"nonfed_{arm}", feats))

    md = [
        f"# {ds} CCA 相关性惩罚检查（末轮联邦 / 末轮本地，同 20 个训练量级）",
        "",
        "M1 = 跨尺度逐点方差（与 train.py loss_cca 完全同口径，/N 均值）——CCA 惩罚该项小，",
        "所以 **cca_on 的 M1 应显著大于 cca_off**。",
        "M2 = 8 个尺度块特征向量两两 Pearson |r| 平均——cca_on 应更低。",
        "",
        "| Model | M1 cross-scale var | M2 mean\\|r\\| |",
        "|---|---:|---:|",
    ]
    for name, q in rows:
        m = cross_scale_metrics(q)
        md.append(f"| {name} | {m['cross_scale_var']:.3f} | {m['mean_abs_r_blocks']:.4f} |")
    (OUT / "correlation_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
