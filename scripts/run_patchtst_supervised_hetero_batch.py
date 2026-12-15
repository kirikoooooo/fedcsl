# -*- coding: utf-8 -*-
"""FedAvg + official PatchTST supervised CE on the SSL hetero datasets.

Hypothesis check: SSL (masked recon + SVM) barely moves with Dirichlet alpha;
supervised CE should, because labels enter local gradients.

Protocol matches data/SAD_patchtst_hetero.md:
  K=10, seed=42, 20 rounds, local epoch 1, batch 32, Adam lr 1e-4,
  global classifier test accuracy, last10 = mean of rounds 10-19.

Datasets / alphas match data/patchtst_ssl_hetero.md for a side-by-side delta.
Patch/stride step down on short series (same rule as the SSL batch).

Waits until discover / other PatchTST GPU jobs release the device.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import traceback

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

STATUS = os.path.join(ROOT, "result", "patchtst_supervised_hetero_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "patchtst_supervised_hetero.md")
DOC = os.path.join(ROOT, "docs", "patchtst_supervised_hetero.md")

DEFAULT_DATASETS = (
    "RacketSports",
    "ArticularyWordRecognition",
    "UWaveGestureLibrary",
    "FingerMovements",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "PenDigits",
)
SMALL_DATASETS = (
    "Epilepsy",
    "StandWalkJump",
    "FingerMovements",
    "RacketSports",
)
K = 10
SEED = 42
ROUNDS = 20
EPOCH = 1
BATCH = 32
LR = 1e-4
ALPHAS = (0.05, 10.0)
DATASETS = DEFAULT_DATASETS

BLOCKING = (
    "run_discover_prune_rank_20r1p.py",
    "FedCSL_All.py",
    "run_sad_patchtst_hetero.py",
    "run_patchtst_ssl_hetero_batch.py",
    "run_sad_patchtst_ssl_hetero.py",
    "run_patchtst_ssl_ft1p.py",
    "run_sad_patchtst_ssl_ft1p.py",
)


def _python_cmdlines():
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return (proc.stdout or "") + (proc.stderr or "")


def _wait_for_gpu():
    me = os.path.basename(__file__)
    while True:
        text = _python_cmdlines()
        busy = [name for name in BLOCKING if name in text]
        # Ignore this script itself.
        if me in text:
            pass
        if not busy:
            return
        print(f"waiting for GPU jobs to finish: {busy}", flush=True)
        time.sleep(60)


def _choose_patch(seq_len):
    for patch, stride in ((16, 8), (12, 12), (8, 4), (4, 2), (2, 1)):
        if patch > seq_len:
            continue
        num = (seq_len - patch) // stride + 1
        tgt = patch + stride * (num - 1)
        if num >= 2 and tgt <= seq_len:
            return patch, stride
    return max(1, min(2, seq_len)), 1


class OfficialPatchTSTClassifier(nn.Module):
    def __init__(self, c_in, seq_len, n_classes, patch, stride):
        super().__init__()
        self.bb = PatchTST_backbone(
            c_in=c_in,
            context_window=seq_len,
            target_window=n_classes,
            patch_len=patch,
            stride=stride,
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


def _encode_labels(y_train, y_test):
    classes = np.unique(y_train)
    table = {c: i for i, c in enumerate(classes.tolist())}
    y = np.array([table[v] for v in y_train], dtype=np.int64)
    y_test = np.array([table[v] for v in y_test], dtype=np.int64)
    return y, y_test, len(classes)


def _load(dataset):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    x, y, x_test, y_test, _, _ = LoadDataset_UEA(dataset, K, 1.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    x_test = np.nan_to_num(np.asarray(x_test, dtype=np.float32))
    y, y_test, n_classes = _encode_labels(y, y_test)
    patch, stride = _choose_patch(int(x.shape[-1]))
    t = max(int(x.shape[-1]), int(x_test.shape[-1]), patch)
    if x.shape[-1] < t:
        x = np.pad(x, ((0, 0), (0, 0), (0, t - x.shape[-1])))
    if x_test.shape[-1] < t:
        x_test = np.pad(x_test, ((0, 0), (0, 0), (0, t - x_test.shape[-1])))
    return x, y, x_test, y_test, n_classes, patch, stride


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _accuracy(model, x, y, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), 256):
            xb = torch.from_numpy(x[i : i + 256]).to(device)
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
    for _ in range(EPOCH):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()


def run_alpha(x, y, x_test, y_test, n_classes, patch, stride, alpha, device):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    idcs = dirichlet_split_noniid(y, alpha, K)
    model = OfficialPatchTSTClassifier(x.shape[1], x.shape[-1], n_classes, patch, stride).to(device)
    global_state = _state(model)
    curve = []
    for rnd in range(ROUNDS):
        t0 = time.perf_counter()
        states, weights = [], []
        for cid in idcs:
            local = OfficialPatchTSTClassifier(
                x.shape[1], x.shape[-1], n_classes, patch, stride
            ).to(device)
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
            f"round={rnd} testACC={acc:.4f} {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    last10 = float(np.mean(curve[-10:]))
    return last10, curve


def _done_keys():
    if not os.path.isfile(STATUS):
        return set()
    keys = set()
    with open(STATUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("returncode", 1) == 0 and r.get("last10") is not None:
                keys.add((r["dataset"], float(r["alpha"])))
    return keys


def _load_rows():
    best = {}
    if not os.path.isfile(STATUS):
        return []
    with open(STATUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("returncode", 1) != 0 or r.get("last10") is None:
                continue
            best[(r["dataset"], float(r["alpha"]))] = r
    order = list(dict.fromkeys(list(DEFAULT_DATASETS) + list(SMALL_DATASETS) + [ds for ds, _ in best]))
    rows = []
    for ds in order:
        for a in ALPHAS:
            if (ds, float(a)) in best:
                rows.append(best[(ds, float(a))])
    return rows


def _write_md(rows):
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], {})[float(r["alpha"])] = r
    order = list(dict.fromkeys(list(DEFAULT_DATASETS) + list(SMALL_DATASETS) + [r["dataset"] for r in rows]))
    lines = [
        "# FedAvg + 官方 PatchTST 有监督异质性",
        "",
        "官方 `PatchTST_supervised` 编码器 + 线性分类头 + 交叉熵（标签进入本地训练）。",
        "K=10，seed=42，20 轮，本地 1 epoch。指标：全局分类头测试准确率，last10 = 第 10–19 轮均值。",
        "主批数据集对齐 `data/patchtst_ssl_hetero.md`；另含小数据集快测（如 Epilepsy）。",
        "SpokenArabicDigits 全 α 扫描见 `data/SAD_patchtst_hetero.md`。",
        "",
        "| dataset | patch | stride | α=0.05 | α=10 | Δ(10−0.05) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in order:
        r05 = by.get(ds, {}).get(0.05)
        r10 = by.get(ds, {}).get(10.0)
        if not r05 and not r10:
            continue
        patch = (r05 or r10).get("patch", "")
        stride = (r05 or r10).get("stride", "")
        a05 = f"{r05['last10']:.4f}" if r05 else ""
        a10 = f"{r10['last10']:.4f}" if r10 else ""
        delta = ""
        if r05 and r10:
            delta = f"{r10['last10'] - r05['last10']:+.4f}"
        lines.append(f"| {ds} | {patch} | {stride} | {a05} | {a10} | {delta} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    doc = [
        "# PatchTST 有监督 vs 自监督：异质性敏感度",
        "",
        "> 日期：2026-12-07",
        "> 目的：检验「自监督对 Dirichlet 异质性几乎不敏感」是否成立；对照同骨干有监督 CE。",
        "",
        "## 协议",
        "",
        "| 项 | 有监督（本批） | 自监督（已有） |",
        "|---|---|---|",
        "| 骨干 | 官方 PatchTST 3L/16H/d=128 | 同（self_supervised 仓库） |",
        "| 本地损失 | 交叉熵（标签进入） | 掩码 patch 重建（标签不进） |",
        "| 下游指标 | 全局分类头测试准确率 last10 | 冻结表征 + SVM（5 轮均值） |",
        "| 轮次 | 20 | 5 |",
        "| K / seed / α | 10 / 42 / {0.05, 10} | 同 |",
        "",
        "结果表：`data/patchtst_supervised_hetero.md`；自监督对照：`data/patchtst_ssl_hetero.md`；",
        "SAD 有监督全扫：`data/SAD_patchtst_hetero.md`。",
        "",
        "驱动：`scripts/run_patchtst_supervised_hetero_batch.py`",
        "",
    ]
    with open(DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(doc))


def _parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--datasets",
        default="default",
        help="comma list, or 'default' / 'small'",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--no-wait", action="store_true", help="do not wait for other GPU jobs")
    p.add_argument("--status", default=STATUS)
    p.add_argument("--out", default=OUT_MD)
    return p.parse_args()


def main():
    global STATUS, OUT_MD, DATASETS
    args = _parse_args()
    STATUS = os.path.abspath(args.status)
    OUT_MD = os.path.abspath(args.out)
    if args.datasets.strip().lower() == "default":
        DATASETS = DEFAULT_DATASETS
    elif args.datasets.strip().lower() == "small":
        DATASETS = SMALL_DATASETS
    else:
        DATASETS = tuple(x.strip() for x in args.datasets.split(",") if x.strip())

    if not args.no_wait and args.device != "cpu":
        _wait_for_gpu()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} datasets={DATASETS}", flush=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    done = _done_keys()
    rows = _load_rows()
    _write_md(rows)

    jobs = [(ds, a) for ds in DATASETS for a in ALPHAS]
    pending = [(ds, a) for ds, a in jobs if (ds, float(a)) not in done]
    print(f"pending={len(pending)}/{len(jobs)} done={len(done)}", flush=True)

    cache = {}
    for ds, alpha in pending:
        if ds not in cache:
            cache[ds] = _load(ds)
        x, y, x_test, y_test, n_classes, patch, stride = cache[ds]
        print(
            f"===== RUN {ds} a={alpha} shape={x.shape} classes={n_classes} "
            f"patch={patch}/{stride}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            last10, curve = run_alpha(
                x, y, x_test, y_test, n_classes, patch, stride, alpha, device
            )
            rec = {
                "dataset": ds,
                "alpha": float(alpha),
                "patch": patch,
                "stride": stride,
                "device": str(device),
                "last10": round(last10, 6),
                "curve": [round(a, 6) for a in curve],
                "minutes": round((time.perf_counter() - t0) / 60, 2),
                "returncode": 0,
            }
        except Exception as exc:
            traceback.print_exc()
            rec = {
                "dataset": ds,
                "alpha": float(alpha),
                "device": str(device),
                "error": str(exc),
                "minutes": round((time.perf_counter() - t0) / 60, 2),
                "returncode": 1,
            }
            print(f"===== FAIL {ds} a={alpha} {exc}", flush=True)
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec.get("returncode", 1) == 0:
            rows = [r for r in rows if not (r["dataset"] == ds and float(r["alpha"]) == float(alpha))]
            rows.append(rec)
            all_ds = list(dict.fromkeys(list(DEFAULT_DATASETS) + list(SMALL_DATASETS) + list(DATASETS)))
            order = {(d, float(a)): i for i, (d, a) in enumerate((ds_, a_) for ds_ in all_ds for a_ in ALPHAS)}
            rows.sort(key=lambda r: order.get((r["dataset"], float(r["alpha"])), 10**9))
            _write_md(rows)
        print(
            f"===== DONE {ds} a={alpha} last10={rec.get('last10')} {rec['minutes']}min",
            flush=True,
        )
    _write_md(_load_rows())
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
