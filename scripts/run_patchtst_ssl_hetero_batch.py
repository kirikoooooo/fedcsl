# -*- coding: utf-8 -*-
"""FedAvg + official PatchTST SSL on the datasets from the 1% table.

Same protocol as SpokenArabicDigits: K=10, seed 42, alpha 0.05 and 10,
5 rounds, local epoch 1, masked patch reconstruction, SVM each round.
Patch length stays at the official 12/12 when the series is long enough
for at least two patches. Shorter series step down so the official
patch window still fits.
"""
import json
import os
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSL_ROOT = os.path.join(ROOT, "third_party", "PatchTST", "PatchTST_self_supervised")
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, SSL_ROOT)

from dataset_utils import LoadDataset_UEA
from fedutil import dirichlet_split_noniid
from src.models.patchTST import PatchTST
from src.models.layers.revin import RevIN
from src.callback.patch_mask import create_patch, random_masking

STATUS = os.path.join(ROOT, "result", "patchtst_ssl_hetero_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "patchtst_ssl_hetero.md")
DATASETS = (
    "RacketSports",
    "ArticularyWordRecognition",
    "UWaveGestureLibrary",
    "FingerMovements",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "PenDigits",
)
K = 10
SEED = 42
ROUNDS = 5
BATCH = 32
LR = 1e-4
ALPHAS = (0.05, 10.0)
MASK_RATIO = 0.4
SVM_C_GRID = [10 ** i for i in range(-4, 5)]


def _wait_for_sad():
    while True:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"],
            capture_output=True, text=True, errors="replace",
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        if "run_sad_patchtst_ssl_hetero.py" not in text:
            return
        print("waiting for SpokenArabicDigits PatchTST SSL to release the GPU", flush=True)
        time.sleep(60)


def _choose_patch(seq_len):
    for patch, stride in ((12, 12), (8, 4), (4, 2), (2, 1)):
        if patch > seq_len:
            continue
        num = (seq_len - patch) // stride + 1
        tgt = patch + stride * (num - 1)
        if num >= 2 and tgt <= seq_len:
            return patch, stride, num
    return 2, 1, max(1, seq_len - 1)


def _eval_svm(train_x, test_x, y_train, y_test):
    best_acc, c_best = -1.0, SVM_C_GRID[0]
    for c in SVM_C_GRID:
        clf = SVC(C=float(c), random_state=42)
        clf.fit(train_x, y_train)
        acc = accuracy_score(clf.predict(train_x), y_train)
        if acc > best_acc:
            best_acc, c_best = acc, float(c)
    clf = SVC(C=c_best, random_state=42)
    clf.fit(train_x, y_train)
    return float(accuracy_score(clf.predict(test_x), y_test))


def _build(c_in, seq_len, patch, stride, num_patch):
    return PatchTST(
        c_in=c_in,
        target_dim=0,
        patch_len=patch,
        stride=stride,
        num_patch=num_patch,
        n_layers=3,
        n_heads=16,
        d_model=128,
        shared_embedding=True,
        d_ff=512,
        dropout=0.2,
        head_dropout=0.2,
        act="relu",
        head_type="pretrain",
        res_attention=False,
    )


def _encode_labels(y_train, y_test):
    classes = np.unique(y_train)
    table = {c: i for i, c in enumerate(classes.tolist())}
    y = np.array([table[v] for v in y_train], dtype=np.int64)
    y_test = np.array([table[v] for v in y_test], dtype=np.int64)
    return y, y_test


def _load(dataset):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    x, y, x_test, y_test, _, _ = LoadDataset_UEA(dataset, K, 1.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    x_test = np.nan_to_num(np.asarray(x_test, dtype=np.float32))
    x = np.transpose(x, (0, 2, 1))
    x_test = np.transpose(x_test, (0, 2, 1))
    t = max(x.shape[1], x_test.shape[1])
    if x.shape[1] < t:
        x = np.pad(x, ((0, 0), (0, t - x.shape[1]), (0, 0)))
    if x_test.shape[1] < t:
        x_test = np.pad(x_test, ((0, 0), (0, t - x_test.shape[1]), (0, 0)))
    y, y_test = _encode_labels(np.asarray(y), np.asarray(y_test))
    return x, y, x_test, y_test


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _masked_loss(model, revin, xb, patch, stride):
    z = revin(xb, "norm")
    patches, _ = create_patch(z, patch, stride)
    masked, _, mask, _ = random_masking(patches, MASK_RATIO)
    pred = model(masked)
    loss = (pred - patches) ** 2
    loss = loss.mean(dim=-1)
    mask = mask.bool()
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def _local_epoch(model, revin, x, device, patch, stride):
    model.train()
    revin.train()
    if len(x) < 2:
        return
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(x))),
        batch_size=min(BATCH, len(x)),
        shuffle=True,
        drop_last=False,
    )
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for (xb,) in loader:
        if xb.size(0) < 2:
            continue
        xb = xb.to(device)
        opt.zero_grad()
        _masked_loss(model, revin, xb, patch, stride).backward()
        opt.step()


@torch.no_grad()
def _embed(model, revin, x, device, patch, stride):
    model.eval()
    revin.eval()
    outs = []
    for i in range(0, len(x), 256):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 256])).to(device)
        z = revin(xb, "norm")
        patches, _ = create_patch(z, patch, stride)
        h = model.backbone(patches)
        h = h.mean(dim=-1).flatten(1)
        outs.append(h.cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_alpha(x, y, x_test, y_test, alpha, device, patch, stride, num_patch):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    idcs = dirichlet_split_noniid(y, alpha, K)
    c_in = x.shape[-1]
    seq_len = x.shape[1]
    model = _build(c_in, seq_len, patch, stride, num_patch).to(device)
    revin = RevIN(c_in, affine=False).to(device)
    global_state = _state(model)
    curve = []
    for rnd in range(ROUNDS):
        t0 = time.perf_counter()
        states, weights = [], []
        for cid in idcs:
            local = _build(c_in, seq_len, patch, stride, num_patch).to(device)
            local.load_state_dict(global_state)
            _local_epoch(local, revin, x[np.asarray(cid)], device, patch, stride)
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
        train_repr = _embed(model, revin, x, device, patch, stride)
        test_repr = _embed(model, revin, x_test, device, patch, stride)
        test_acc = _eval_svm(train_repr, test_repr, y, y_test)
        curve.append(test_acc)
        print(
            f"alpha={alpha} round={rnd} testACC={test_acc:.4f} {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return float(np.mean(curve)), curve


def _write_md(rows):
    lines = [
        "# FedAvg + 官方 PatchTST 自监督",
        "",
        "掩码 patch 重建，标签不进入本地损失。下游是 patch 均值池化后的 SVM。",
        "K=10，seed=42，5 轮，本地 1 epoch。表中是这 5 轮测试 SVM 的均值。",
        "序列长度不够放下两个长度为 12 的 patch 时，patch 和 stride 会缩短。",
        "",
        "| dataset | patch | stride | α=0.05 | α=10 |",
        "|---|---:|---:|---:|---:|",
    ]
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)
    for dataset, items in by_ds.items():
        acc = {it["alpha"]: it.get("mean5") for it in items}
        patch = items[0].get("patch", "")
        stride = items[0].get("stride", "")
        a0, a10 = acc.get(0.05), acc.get(10.0)
        def cell(v):
            return "" if v is None else f"{v:.4f}"
        lines.append(f"| {dataset} | {patch} | {stride} | {cell(a0)} | {cell(a10)} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    _wait_for_sad()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    if os.path.isfile(STATUS):
        with open(STATUS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    done = {(r["dataset"], r["alpha"]) for r in rows if r.get("mean5") is not None}
    for dataset in DATASETS:
        if all((dataset, alpha) in done for alpha in ALPHAS):
            print(f"skip {dataset}", flush=True)
            continue
        x, y, x_test, y_test = _load(dataset)
        patch, stride, num_patch = _choose_patch(x.shape[1])
        print(
            f"dataset={dataset} train={x.shape} test={x_test.shape} "
            f"patch={patch} stride={stride} patches={num_patch}",
            flush=True,
        )
        for alpha in ALPHAS:
            if (dataset, alpha) in done:
                continue
            t0 = time.perf_counter()
            try:
                mean5, curve = run_alpha(
                    x, y, x_test, y_test, alpha, device, patch, stride, num_patch,
                )
                rec = {
                    "dataset": dataset,
                    "alpha": alpha,
                    "patch": patch,
                    "stride": stride,
                    "mean5": round(mean5, 6),
                    "curve": [round(a, 6) for a in curve],
                    "minutes": round((time.perf_counter() - t0) / 60, 2),
                }
            except Exception as exc:
                traceback.print_exc()
                rec = {
                    "dataset": dataset,
                    "alpha": alpha,
                    "patch": patch,
                    "stride": stride,
                    "mean5": None,
                    "error": repr(exc),
                    "minutes": round((time.perf_counter() - t0) / 60, 2),
                }
                print(f"===== JOBFAIL {dataset} alpha={alpha} {exc!r}", flush=True)
            rows.append(rec)
            with open(STATUS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            _write_md(rows)
            print(
                f"===== JOBDONE {dataset} alpha={alpha} mean5={rec.get('mean5')} {rec['minutes']}min",
                flush=True,
            )
            if rec.get("mean5") is None:
                raise SystemExit(1)
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
