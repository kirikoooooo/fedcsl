# -*- coding: utf-8 -*-
"""1% linear probe on the FedAvg + official PatchTST SSL models.

The heterogeneity run only kept SVM scores, not weights. This script
retrains the same 5 rounds (K=10, seed 42, alpha 0.05 and 10) without the
SVM, saves the global model after round 5, then runs protocol A: frozen
encoder, RobustScaler, linear head on a stratified 1% of the full training
labels, 3 subset seeds, full test set.
"""
import copy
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
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_patchtst_ssl_hetero_batch as batch
from fedutil import dirichlet_split_noniid

CKPT_DIR = os.path.join(ROOT, "checkpoint", "patchtst_ssl")
STATUS = os.path.join(ROOT, "result", "patchtst_ssl_ft1p_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "patchtst_ssl_ft1p.md")
RATIO = 0.01
FT_SEEDS = 3
VAL_SPLIT = 0.2
MIN_VAL = 50


def _wait_for_batch():
    while True:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"],
            capture_output=True, text=True, errors="replace",
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        if "run_patchtst_ssl_hetero_batch.py" not in text:
            return
        print("waiting for the PatchTST SSL batch to release the GPU", flush=True)
        time.sleep(30)


def _ckpt_path(dataset, alpha):
    return os.path.join(CKPT_DIR, f"{dataset}_a{alpha}_final.pt")


def _train_final(x, y, alpha, device, patch, stride, num_patch):
    random.seed(batch.SEED)
    np.random.seed(batch.SEED + 1)
    torch.manual_seed(batch.SEED)
    idcs = dirichlet_split_noniid(y, alpha, batch.K)
    c_in = x.shape[-1]
    seq_len = x.shape[1]
    model = batch._build(c_in, seq_len, patch, stride, num_patch).to(device)
    revin = batch.RevIN(c_in, affine=False).to(device)
    global_state = batch._state(model)
    for rnd in range(batch.ROUNDS):
        t0 = time.perf_counter()
        states, weights = [], []
        for cid in idcs:
            local = batch._build(c_in, seq_len, patch, stride, num_patch).to(device)
            local.load_state_dict(global_state)
            batch._local_epoch(local, revin, x[np.asarray(cid)], device, patch, stride)
            states.append(batch._state(local))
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
        print(f"alpha={alpha} round={rnd} trained {time.perf_counter() - t0:.1f}s", flush=True)
    payload = {
        "state": global_state,
        "c_in": c_in,
        "seq_len": seq_len,
        "patch": patch,
        "stride": stride,
        "num_patch": num_patch,
        "dataset": None,
        "alpha": alpha,
    }
    return model, revin, payload


def _stratified_subset_indices(y_np, ratio, rng, min_per_class=1):
    idx_parts = []
    for c in np.unique(y_np):
        c_idx = np.flatnonzero(y_np == c)
        k = max(min_per_class, int(round(len(c_idx) * ratio)))
        k = min(k, len(c_idx))
        idx_parts.append(rng.choice(c_idx, size=k, replace=False))
    idx = np.sort(np.concatenate(idx_parts))
    if len(idx) == 0:
        idx = np.asarray([rng.choice(len(y_np))], dtype=np.int64)
    return idx


def _train_linear_head(x_train, y_train, x_test, y_test, x_val, y_val, num_classes):
    lr, wd, batch_size, max_epoch, seed = 1e-3, 1e-4, 256, 200, 42
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = torch.as_tensor(np.asarray(x_train), dtype=torch.float32)
    x_test = torch.as_tensor(np.asarray(x_test), dtype=torch.float32)
    y_train = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    y_test = torch.as_tensor(np.asarray(y_test), dtype=torch.long)
    has_val = x_val is not None
    if has_val:
        x_val = torch.as_tensor(np.asarray(x_val), dtype=torch.float32)
        y_val = torch.as_tensor(np.asarray(y_val), dtype=torch.long)
    probe = nn.Linear(x_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(10, max_epoch // 10), min_lr=1e-4,
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=max(4, min(batch_size, int(x_train.shape[0]))),
        shuffle=True,
        drop_last=False,
    )
    best_metric = -1.0
    best_state = copy.deepcopy(probe.state_dict())

    def _accuracy(x_tensor, y_tensor):
        probe.eval()
        preds, labels = [], []
        eval_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_tensor, y_tensor),
            batch_size=max(4, min(batch_size, int(x_tensor.shape[0]))),
            shuffle=False,
            drop_last=False,
        )
        with torch.no_grad():
            for xb, yb in eval_loader:
                logits = probe(xb.to(device))
                preds.append(torch.argmax(logits, dim=1).cpu())
                labels.append(yb.cpu())
        return accuracy_score(torch.cat(labels).numpy(), torch.cat(preds).numpy())

    for epoch in range(max_epoch):
        probe.train()
        losses = []
        for xb, yb in loader:
            logits = probe(xb.to(device))
            loss = criterion(logits, yb.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step(float(np.mean(losses)) if losses else 0.0)
        metric = _accuracy(x_val, y_val) if has_val else _accuracy(x_train, y_train)
        if metric >= best_metric:
            best_metric = float(metric)
            best_state = copy.deepcopy(probe.state_dict())
    probe.load_state_dict(best_state)
    return float(_accuracy(x_test, y_test))


def _ft1p(train_repr, test_repr, y, y_test):
    scaler = RobustScaler()
    train_repr = scaler.fit_transform(train_repr)
    test_repr = scaler.transform(test_repr)
    classes = np.unique(y)
    num_classes = len(classes)
    accs = []
    for seed in range(FT_SEEDS):
        rng = np.random.default_rng(seed)
        idx = _stratified_subset_indices(y, RATIO, rng)
        x_sub = train_repr[idx]
        y_sub = y[idx]
        x_val = y_val = None
        if len(idx) >= MIN_VAL and 0.0 < VAL_SPLIT < 1.0:
            val_idx = _stratified_subset_indices(y[idx], VAL_SPLIT, rng)
            rest_idx = np.setdiff1d(np.arange(len(idx)), val_idx, assume_unique=True)
            x_val = x_sub[val_idx]
            y_val = y_sub[val_idx]
            x_sub = x_sub[rest_idx]
            y_sub = y_sub[rest_idx]
        accs.append(_train_linear_head(x_sub, y_sub, test_repr, y_test, x_val, y_val, num_classes))
    return accs


def _write_md(rows):
    lines = [
        "# PatchTST 联邦自监督，1% 线性头",
        "",
        "权重是同一套种子重训 5 轮后的最后一轮全局模型。编码器冻结。",
        "标注是完整训练集上分层抽取的 1%，3 个采样种子。测试集不裁剪。",
        "子集不少于 50 条时，子集内再按 8:2 划验证集早停；否则在训练子集上取 best。",
        "数字是 3 个种子的均值 ± 标准差。",
        "",
        "| dataset | patch | stride | α=0.05 | α=10 |",
        "|---|---:|---:|---:|---:|",
    ]
    by_ds = {}
    for r in rows:
        if r.get("mean") is None:
            continue
        by_ds.setdefault(r["dataset"], []).append(r)
    order = {name: i for i, name in enumerate(batch.DATASETS)}
    for dataset in sorted(by_ds, key=lambda name: order.get(name, 99)):
        items = by_ds[dataset]
        acc = {it["alpha"]: it for it in items}
        patch = items[0].get("patch", "")
        stride = items[0].get("stride", "")

        def cell(it):
            if it is None:
                return ""
            return f"{it['mean']:.4f}±{it['std']:.4f}"

        lines.append(
            f"| {dataset} | {patch} | {stride} | {cell(acc.get(0.05))} | {cell(acc.get(10.0))} |"
        )
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    _wait_for_batch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    if os.path.isfile(STATUS):
        with open(STATUS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    done = {(r["dataset"], r["alpha"]) for r in rows if r.get("mean") is not None}
    for dataset in batch.DATASETS:
        if all((dataset, alpha) in done for alpha in batch.ALPHAS):
            print(f"skip {dataset}", flush=True)
            continue
        x, y, x_test, y_test = batch._load(dataset)
        patch, stride, num_patch = batch._choose_patch(x.shape[1])
        print(
            f"dataset={dataset} train={x.shape} test={x_test.shape} "
            f"patch={patch} stride={stride} patches={num_patch}",
            flush=True,
        )
        for alpha in batch.ALPHAS:
            if (dataset, alpha) in done:
                continue
            t0 = time.perf_counter()
            ckpt = _ckpt_path(dataset, alpha)
            try:
                if os.path.isfile(ckpt):
                    payload = torch.load(ckpt, map_location=device)
                    model = batch._build(
                        payload["c_in"], payload["seq_len"],
                        payload["patch"], payload["stride"], payload["num_patch"],
                    ).to(device)
                    model.load_state_dict(payload["state"])
                    revin = batch.RevIN(payload["c_in"], affine=False).to(device)
                    patch_i, stride_i = payload["patch"], payload["stride"]
                else:
                    model, revin, payload = _train_final(
                        x, y, alpha, device, patch, stride, num_patch,
                    )
                    payload["dataset"] = dataset
                    patch_i, stride_i = patch, stride
                    torch.save(payload, ckpt)
                train_repr = batch._embed(model, revin, x, device, patch_i, stride_i)
                test_repr = batch._embed(model, revin, x_test, device, patch_i, stride_i)
                accs = _ft1p(train_repr, test_repr, y, y_test)
                rec = {
                    "dataset": dataset,
                    "alpha": alpha,
                    "patch": patch_i,
                    "stride": stride_i,
                    "seeds": [round(a, 6) for a in accs],
                    "mean": round(float(np.mean(accs)), 6),
                    "std": round(float(np.std(accs)), 6),
                    "minutes": round((time.perf_counter() - t0) / 60, 2),
                    "ckpt": ckpt,
                }
            except Exception as exc:
                traceback.print_exc()
                rec = {
                    "dataset": dataset,
                    "alpha": alpha,
                    "patch": patch,
                    "stride": stride,
                    "mean": None,
                    "error": repr(exc),
                    "minutes": round((time.perf_counter() - t0) / 60, 2),
                }
                print(f"===== JOBFAIL {dataset} alpha={alpha} {exc!r}", flush=True)
            rows.append(rec)
            with open(STATUS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            _write_md(rows)
            print(
                f"===== JOBDONE {dataset} alpha={alpha} "
                f"mean={rec.get('mean')} std={rec.get('std')} {rec['minutes']}min",
                flush=True,
            )
            if rec.get("mean") is None:
                raise SystemExit(1)
            del model, revin
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
