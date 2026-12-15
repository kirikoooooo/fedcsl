# -*- coding: utf-8 -*-
"""FedAvg + official PatchTST self-supervised pretraining on SpokenArabicDigits.

Backbone and loss are the official code in
third_party/PatchTST/PatchTST_self_supervised:
  PatchTST(head_type='pretrain'), RevIN (affine off, no denorm),
  random patch masking, MSE only on masked patches.
Defaults match patchtst_pretrain.py: patch 12, stride 12, 3 layers,
16 heads, d_model 128, d_ff 512, dropout 0.2, mask ratio 0.4, Adam 1e-4.

Labels are not in the local loss. After each round the global backbone
is mean-pooled over patches and scored with the same train-accuracy
C-grid SVM as FedCSL_All.

K=10, seed=42, same Dirichlet call as FedCSL_All. 5 rounds, local 1 epoch.
The reported number is the mean of these 5 test SVM accuracies.
"""
import json
import os
import random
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

STATUS = os.path.join(ROOT, "result", "sad_patchtst_ssl_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "SAD_patchtst_ssl_hetero.md")

K = 10
SEED = 42
ROUNDS = 5
BATCH = 32
LR = 1e-4
ALPHAS = (0.05, 10.0)
PATCH = 12
STRIDE = 12
MASK_RATIO = 0.4
SVM_C_GRID = [10 ** i for i in range(-4, 5)]


def _eval_svm_train_test(transformation, transformation_test, y_train, y_test):
    best_acc, c_best = -1.0, SVM_C_GRID[0]
    for c in SVM_C_GRID:
        clf = SVC(C=float(c), random_state=42)
        clf.fit(transformation, y_train)
        acc = accuracy_score(clf.predict(transformation), y_train)
        if acc > best_acc:
            best_acc, c_best = acc, float(c)
    clf = SVC(C=c_best, random_state=42)
    clf.fit(transformation, y_train)
    test_acc = accuracy_score(clf.predict(transformation_test), y_test)
    return best_acc, test_acc


def _num_patch(seq_len):
    return (max(seq_len, PATCH) - PATCH) // STRIDE + 1


def _build(c_in, seq_len):
    return PatchTST(
        c_in=c_in,
        target_dim=0,
        patch_len=PATCH,
        stride=STRIDE,
        num_patch=_num_patch(seq_len),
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


def _load():
    random.seed(SEED)
    np.random.seed(SEED + 1)
    x, y, x_test, y_test, _, _ = LoadDataset_UEA("SpokenArabicDigits", K, 1.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    x_test = np.nan_to_num(np.asarray(x_test, dtype=np.float32))
    # official pretrain expects (N, T, C). Pad to one length so num_patch matches.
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


def _masked_loss(model, revin, xb):
    # official order: RevIN on the series, then patch and mask. denorm is off.
    z = revin(xb, "norm")
    patches, _ = create_patch(z, PATCH, STRIDE)
    masked, _, mask, _ = random_masking(patches, MASK_RATIO)
    pred = model(masked)
    loss = (pred - patches) ** 2
    loss = loss.mean(dim=-1)
    mask = mask.bool()
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def _local_epoch(model, revin, x, device):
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
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    for (xb,) in loader:
        if xb.size(0) < 2:
            continue
        xb = xb.to(device)
        opt.zero_grad()
        _masked_loss(model, revin, xb).backward()
        opt.step()


@torch.no_grad()
def _embed(model, revin, x, device):
    model.eval()
    revin.eval()
    outs = []
    for i in range(0, len(x), 256):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 256])).to(device)
        z = revin(xb, "norm")
        patches, _ = create_patch(z, PATCH, STRIDE)
        h = model.backbone(patches)
        h = h.mean(dim=-1).flatten(1)
        outs.append(h.cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_alpha(x, y, x_test, y_test, alpha, device):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    idcs = dirichlet_split_noniid(y, alpha, K)
    c_in = x.shape[-1]
    seq_len = x.shape[1]
    model = _build(c_in, seq_len).to(device)
    revin = RevIN(c_in, affine=False).to(device)
    global_state = _state(model)
    curve = []
    for rnd in range(ROUNDS):
        t0 = time.perf_counter()
        states, weights = [], []
        for cid in idcs:
            local = _build(c_in, seq_len).to(device)
            local.load_state_dict(global_state)
            _local_epoch(local, revin, x[np.asarray(cid)], device)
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
        train_repr = _embed(model, revin, x, device)
        test_repr = _embed(model, revin, x_test, device)
        _train_acc, test_acc = _eval_svm_train_test(train_repr, test_repr, y, y_test)
        curve.append(float(test_acc))
        print(
            f"alpha={alpha} round={rnd} testACC={test_acc:.4f} {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    last10 = float(np.mean(curve[-10:]))
    return last10, curve


def _write_md(rows):
    lines = [
        "# SpokenArabicDigits FedAvg + 官方 PatchTST 自监督",
        "",
        "代码是 `third_party/PatchTST/PatchTST_self_supervised`。",
        "预训练是 RevIN 后的掩码 patch 重建，标签不进入本地损失。",
        "下游是全局骨干按 patch 均值池化后的 SVM，C 网格和 FedCSL 相同。",
        "K=10，seed=42，5 轮，本地 1 epoch。表中数值是这 5 轮测试 SVM 的均值。",
        "",
        "| alpha | 5轮均值 | 每轮 |",
        "|---:|---:|---|",
    ]
    for r in rows:
        if r.get("last10") is None:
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
    x, y, x_test, y_test = _load()
    print(f"train={x.shape} test={x_test.shape} patches={_num_patch(x.shape[1])}", flush=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    for alpha in ALPHAS:
        t0 = time.perf_counter()
        try:
            last10, curve = run_alpha(x, y, x_test, y_test, alpha, device)
            rec = {
                "alpha": alpha,
                "last10": round(last10, 6),
                "curve": [round(a, 6) for a in curve],
                "minutes": round((time.perf_counter() - t0) / 60, 2),
            }
        except Exception as exc:
            rec = {"alpha": alpha, "last10": None, "error": repr(exc),
                   "minutes": round((time.perf_counter() - t0) / 60, 2)}
            traceback.print_exc()
            print(f"===== JOBFAIL alpha={alpha} {exc!r}", flush=True)
        rows.append(rec)
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        _write_md(rows)
        print(f"===== JOBDONE alpha={alpha} last10={rec.get('last10')} {rec['minutes']}min", flush=True)
        if rec.get("last10") is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
