# -*- coding: utf-8 -*-
"""FedAvg + official PatchTST on SpokenArabicDigits, six Dirichlet alphas.

Backbone is the GitHub PatchTST supervised encoder
(third_party/PatchTST, weather/electricity full size: 3 layers, 16 heads,
d_model 128, d_ff 256, patch 16, stride 8). The official repo forecasts;
the head here is a linear classifier on the encoder output so the loss uses
labels. That is what can move when the label split changes.

K=10, seed=42, same Dirichlet call as FedCSL_All (np.random.seed(43) before split).
20 rounds, local epoch 1, batch 32, Adam lr 1e-4, wd 0.
Metric: global classifier test accuracy. last10 is the mean of rounds 10-19.
This is not the shapelet SVM number.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "PatchTST", "PatchTST_supervised"))

from dataset_utils import LoadDataset_UEA
from fedutil import dirichlet_split_noniid
from layers.PatchTST_backbone import PatchTST_backbone

STATUS = os.path.join(ROOT, "result", "sad_patchtst_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "SAD_patchtst_hetero.md")

K = 10
SEED = 42
ROUNDS = 20
EPOCH = 1
BATCH = 32
LR = 1e-4
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
PATCH = 16
STRIDE = 8


class OfficialPatchTSTClassifier(nn.Module):
    def __init__(self, c_in, seq_len, n_classes):
        super().__init__()
        self.bb = PatchTST_backbone(
            c_in=c_in,
            context_window=seq_len,
            target_window=n_classes,
            patch_len=PATCH,
            stride=STRIDE,
            n_layers=3,
            n_heads=16,
            d_model=128,
            d_ff=256,
            dropout=0.2,
            fc_dropout=0.2,
            head_dropout=0.0,
            attn_dropout=0.0,
            padding_patch="end",
            individual=False,
            revin=True,
            affine=True,
            subtract_last=False,
        )
        self.cls = nn.Linear(self.bb.head_nf * c_in, n_classes)

    def forward(self, x):
        z = x
        if self.bb.revin:
            z = z.permute(0, 2, 1)
            z = self.bb.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)
        if self.bb.padding_patch == "end":
            z = self.bb.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=self.bb.patch_len, step=self.bb.stride)
        z = z.permute(0, 1, 3, 2)
        z = self.bb.backbone(z)
        return self.cls(z.flatten(1))


def _encode_labels(y):
    classes = np.unique(y)
    table = {c: i for i, c in enumerate(classes.tolist())}
    idx = np.array([table[v] for v in y], dtype=np.int64)
    return idx, len(classes)


def _load():
    random.seed(SEED)
    np.random.seed(SEED + 1)
    x, y, x_test, y_test, _, _ = LoadDataset_UEA("SpokenArabicDigits", K, 1.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    x_test = np.nan_to_num(np.asarray(x_test, dtype=np.float32))
    y, n_classes = _encode_labels(y)
    y_test, _ = _encode_labels(y_test)
    t = max(int(x.shape[-1]), int(x_test.shape[-1]), PATCH)
    if x.shape[-1] < t:
        x = np.pad(x, ((0, 0), (0, 0), (0, t - x.shape[-1])))
    if x_test.shape[-1] < t:
        x_test = np.pad(x_test, ((0, 0), (0, 0), (0, t - x_test.shape[-1])))
    return x, y, x_test, y_test, n_classes


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _accuracy(model, x, y, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), 256):
            xb = torch.from_numpy(x[i:i + 256]).to(device)
            preds.append(model(xb).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return float((pred == y).mean())


def _local_epoch(model, x, y, device):
    model.train()
    if len(y) == 0:
        return
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=min(BATCH, len(y)),
        shuffle=True,
        drop_last=False,
    )
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()


def run_alpha(x, y, x_test, y_test, n_classes, alpha, device):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    idcs = dirichlet_split_noniid(y, alpha, K)
    model = OfficialPatchTSTClassifier(x.shape[1], x.shape[-1], n_classes).to(device)
    global_state = _state(model)
    curve = []
    for rnd in range(ROUNDS):
        t0 = time.perf_counter()
        states, weights = [], []
        for cid in idcs:
            local = OfficialPatchTSTClassifier(x.shape[1], x.shape[-1], n_classes).to(device)
            local.load_state_dict(global_state)
            _local_epoch(local, x[np.asarray(cid)], y[np.asarray(cid)], device)
            states.append(_state(local))
            weights.append(max(1, len(cid)))
            del local
        total = float(sum(weights))
        avg = {}
        for key in states[0]:
            acc = None
            for st, w in zip(states, weights):
                term = st[key].float() * (w / total)
                acc = term if acc is None else acc + term
            avg[key] = acc.to(states[0][key].dtype)
        global_state = avg
        model.load_state_dict(global_state)
        acc = _accuracy(model, x_test, y_test, device)
        curve.append(acc)
        print(
            f"alpha={alpha} round={rnd} testACC={acc:.4f} {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    last10 = float(np.mean(curve[-10:]))
    return last10, curve


def _write_md(rows):
    lines = [
        "# SpokenArabicDigits FedAvg + 官方 PatchTST",
        "",
        "官方仓库 `third_party/PatchTST` 的完整编码器（3 层、16 头、d_model=128）。",
        "分类头用交叉熵，所以标签划分会进入训练。K=10，seed=42，20 轮，本地 1 epoch。",
        "指标是全局分类头的测试准确率，最后 10 轮均值。不是 shapelet SVM。",
        "",
        "| alpha | last10 | 每轮 |",
        "|---:|---:|---|",
    ]
    for r in rows:
        if r.get("svm_last10") is None and r.get("last10") is None:
            lines.append(f"| {r['alpha']} | error | |")
            continue
        curve = " ".join(f"{a:.3f}" for a in r["curve"])
        lines.append(f"| {r['alpha']} | {r['last10']:.4f} | {curve} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    x, y, x_test, y_test, n_classes = _load()
    print(f"train={x.shape} test={x_test.shape} classes={n_classes}", flush=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    for alpha in ALPHAS:
        t0 = time.perf_counter()
        try:
            last10, curve = run_alpha(x, y, x_test, y_test, n_classes, alpha, device)
            rec = {
                "alpha": alpha,
                "last10": round(last10, 6),
                "curve": [round(a, 6) for a in curve],
                "minutes": round((time.perf_counter() - t0) / 60, 2),
                "returncode": 0,
            }
        except Exception as exc:
            rec = {"alpha": alpha, "error": str(exc), "returncode": 1,
                   "minutes": round((time.perf_counter() - t0) / 60, 2)}
            print(f"alpha={alpha} ERROR {exc}", flush=True)
        rows.append(rec)
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        _write_md(rows)
        print(f"===== JOBDONE alpha={alpha} last10={rec.get('last10')} {rec['minutes']}min", flush=True)
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
