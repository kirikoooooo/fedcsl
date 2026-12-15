# -*- coding: utf-8 -*-
"""UEA 30 个数据集的 non-IID 敏感性筛选。

不是论文主表口径。主表是无监督联邦预训练后的全局 SVM，对 Dirichlet 标签倾斜几乎不动。
这里用带标签的线性 FedAvg。输入是每个通道的均值、标准差、最小值、最大值、
前半段均值、后半段均值。宽通道上的小卷积会把 8GB 显存占满，所以不用卷积。

协议（30 个数据集完全一致）:
  K=10, seed=42, 划分用 fedutil.dirichlet_split_noniid（与 FedCSL_All 一样先 np.random.seed(43)）
  alpha = 0.05 与 10.0
  10 通信轮, 本地 1 epoch, batch 32, Adam lr=1e-3, wd=1e-4
  全部客户端参与, 按样本量加权平均
  时间维均匀抽样到至多 128 点（显存上限会再缩短），每通道 z-norm
  另有同结构、同样 10 epoch 的集中式训练，作为这个小模型的上限
  指标: 聚合模型在完整测试集上的分类准确率
  gap = acc(alpha=10) - acc(alpha=0.05)，正值表示强异质性更差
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
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from fedutil import dirichlet_split_noniid

DATA = os.path.join(ROOT, "Multivariate_ts")
OUT_JSONL = os.path.join(ROOT, "result", "uea_noniid_screen.jsonl")
OUT_MD = os.path.join(ROOT, "data", "UEA_noniid_screen.md")

K = 10
SEED = 42
ROUNDS = 10
LR = 1e-3
WD = 1e-4
BATCH = 32
ALPHAS = (0.05, 10.0)
T_CAP = 128
BYTE_CAP = 500 * 1024 * 1024


def featurize(x):
    """x: (N, C, T) -> (N, 6C)。通道统计量，线性头够用，也不吃显存。"""
    half = max(1, x.shape[-1] // 2)
    parts = (
        x.mean(axis=-1),
        x.std(axis=-1),
        x.min(axis=-1),
        x.max(axis=-1),
        x[..., :half].mean(axis=-1),
        x[..., half:].mean(axis=-1),
    )
    feat = np.concatenate(parts, axis=1).astype(np.float32)
    np.nan_to_num(feat, copy=False)
    return feat


class Probe(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.fc = nn.Linear(n_features, n_classes)

    def forward(self, x):
        return self.fc(x)


def _header(path):
    meta = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("@data"):
                break
            if line.startswith("@"):
                parts = line.strip().split()
                meta[parts[0]] = parts[1:]
    labels = meta.get("@classLabel", [])[1:]
    label_dict = {lab: i for i, lab in enumerate(labels)}
    dims = int(meta["@dimensions"][0])
    sl = meta.get("@seriesLength", ["?"])[0]
    t_header = int(sl) if sl.isdigit() else None
    equal = meta.get("@equalLength", ["false"])[0].lower() == "true" and t_header is not None
    return label_dict, dims, t_header, equal


def _t_keep(n, c, t_header):
    max_t = int(BYTE_CAP / (4 * max(n, 1) * max(c, 1)))
    max_t = max(16, min(T_CAP, max_t))
    if t_header:
        return min(max_t, t_header)
    return max_t


def _resample(channel, t_keep):
    t = channel.shape[0]
    if t == t_keep:
        return channel
    if t == 0:
        return np.zeros(t_keep, dtype=np.float32)
    idx = np.linspace(0, t - 1, t_keep).astype(np.int64)
    return channel[idx]


def _finish(series, t_keep):
    series = np.nan_to_num(series, nan=0.0)
    if series.shape[1] == t_keep:
        return np.ascontiguousarray(series)
    idx = np.linspace(0, series.shape[1] - 1, t_keep).astype(np.int64)
    return np.ascontiguousarray(series[:, idx])


def _parse_series(body, c, t_keep, equal):
    # UEA 的 unequalLength 是序列之间长度不同，同一条序列的各通道长度仍然相同。
    # 因此整行一次 fromstring 再 reshape，避免 InsectWingbeat 这种 200 通道数据逐通道解析。
    dirty = ("?" in body) or ("nan" in body.lower())
    flat = body.replace("?", "nan").replace(":", ",") if dirty else body.replace(":", ",")
    if dirty:
        vals = np.array(flat.split(","), dtype=np.float32)
    else:
        vals = np.fromstring(flat, sep=",", dtype=np.float32)
    if c > 0 and vals.size % c == 0 and vals.size // c >= 1:
        return _finish(vals.reshape(c, -1), t_keep)
    if equal:
        raise ValueError(f"cannot reshape values {vals.size} into {c} channels")
    parts = body.split(":")
    out = np.zeros((c, t_keep), dtype=np.float32)
    for i, part in enumerate(parts[:c]):
        if "?" in part or "nan" in part.lower():
            ch = np.array(part.replace("?", "nan").split(","), dtype=np.float32)
        else:
            ch = np.fromstring(part, sep=",", dtype=np.float32)
        out[i] = _resample(np.nan_to_num(ch, nan=0.0), t_keep)
    return out


def load_split(name):
    train_path = os.path.join(DATA, name, name + "_TRAIN.ts")
    test_path = os.path.join(DATA, name, name + "_TEST.ts")
    label_dict, c, t_header, equal = _header(train_path)

    def count_rows(path):
        n = 0
        with open(path, encoding="utf-8", errors="ignore") as f:
            started = False
            for line in f:
                if not started:
                    if "@data" in line:
                        started = True
                    continue
                if line.strip():
                    n += 1
        return n

    n_train = count_rows(train_path)
    t_keep = _t_keep(n_train, c, t_header)

    def read(path):
        xs = []
        ys = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            started = False
            for line in f:
                if not started:
                    if "@data" in line:
                        started = True
                    continue
                line = line.strip()
                if not line:
                    continue
                body, lab = line.rsplit(":", 1)
                xs.append(_parse_series(body, c, t_keep, equal))
                ys.append(label_dict[lab])
        x = np.stack(xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.int64)
        return x, y

    x_train, y_train = read(train_path)
    x_test, y_test = read(test_path)
    # 与 dataset_utils.z_normalize 一致：按每条序列、每个通道
    mean = x_train.mean(axis=-1, keepdims=True)
    std = x_train.std(axis=-1, keepdims=True)
    x_train = (x_train - mean) / (std + 1e-7)
    mean = x_test.mean(axis=-1, keepdims=True)
    std = x_test.std(axis=-1, keepdims=True)
    x_test = (x_test - mean) / (std + 1e-7)
    np.nan_to_num(x_train, copy=False)
    np.nan_to_num(x_test, copy=False)
    return x_train, y_train, x_test, y_test, t_keep


def _accuracy(model, x, y, device):
    model.eval()
    preds = []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(y), bs):
            xb = torch.from_numpy(x[i:i + bs]).to(device)
            pred = model(xb).argmax(dim=1).cpu().numpy()
            preds.append(pred)
    pred = np.concatenate(preds)
    return float((pred == y).mean())


def _local_epoch(model, x, y, device):
    model.train()
    if len(y) == 0:
        return
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    bs = min(BATCH, len(y))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _load(model, state):
    model.load_state_dict(state)


def _avg(states, weights):
    total = float(sum(weights))
    out = {}
    for k in states[0]:
        acc = None
        for st, w in zip(states, weights):
            term = st[k].float() * (w / total)
            acc = term if acc is None else acc + term
        out[k] = acc.to(states[0][k].dtype)
    return out


def run_federated(x, y, x_test, y_test, alpha, device):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    idcs = dirichlet_split_noniid(y, alpha, K)
    n_classes = int(y.max()) + 1
    model = Probe(x.shape[1], n_classes).to(device)
    global_state = _state(model)
    for _ in range(ROUNDS):
        states = []
        weights = []
        for cid in idcs:
            local = Probe(x.shape[1], n_classes).to(device)
            _load(local, global_state)
            _local_epoch(local, x[cid], y[cid], device)
            states.append(_state(local))
            weights.append(max(1, len(cid)))
            del local
        global_state = _avg(states, weights)
    _load(model, global_state)
    return _accuracy(model, x_test, y_test, device)


def run_central(x, y, x_test, y_test, device):
    random.seed(SEED)
    np.random.seed(SEED + 1)
    torch.manual_seed(SEED)
    n_classes = int(y.max()) + 1
    model = Probe(x.shape[1], n_classes).to(device)
    for _ in range(ROUNDS):
        _local_epoch(model, x, y, device)
    return _accuracy(model, x_test, y_test, device)


def write_md(rows):
    lines = [
        "# UEA non-IID 敏感性筛选",
        "",
        "筛选口径，不是论文主表。带标签的线性 FedAvg，输入为每通道 6 个统计量。K=10，seed=42，10 轮，本地 1 epoch。",
        "时间维抽样到至多 128 点。gap = acc(α=10) − acc(α=0.05)。",
        "central 是同一个小模型在全部训练数据上训练 10 epoch 的测试准确率，用来判断这个探针有没有学到东西。",
        "这些数字不能和主表的 200 轮 SVM 比较。",
        "",
        "| dataset | classes | train | T_used | acc α=0.05 | acc α=10 | gap | central |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(rows, key=lambda r: -(r.get("gap") or -999))
    for r in ordered:
        if r.get("error"):
            lines.append(f"| {r['dataset']} | | | | | | | error |")
            continue
        lines.append(
            f"| {r['dataset']} | {r['n_classes']} | {r['n_train']} | {r['t_keep']} | "
            f"{r['acc_005']:.4f} | {r['acc_10']:.4f} | {r['gap']:+.4f} | {r['central']:.4f} |"
        )
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    device = torch.device("cpu")
    names = []
    for name in os.listdir(DATA):
        train = os.path.join(DATA, name, name + "_TRAIN.ts")
        if os.path.isfile(train):
            names.append((os.path.getsize(train), name))
    names.sort()
    os.makedirs(os.path.dirname(OUT_JSONL), exist_ok=True)
    done = set()
    rows = []
    if os.path.isfile(OUT_JSONL):
        with open(OUT_JSONL, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("acc_10") is not None and not rec.get("error"):
                    done.add(rec["dataset"])
                    rows.append(rec)
    print(f"device={device} datasets={len(names)} skip={len(done)}", flush=True)
    for _, name in names:
        if name in done:
            continue
        print(f"START {name}", flush=True)
        t0 = time.perf_counter()
        rec = {"dataset": name}
        try:
            x, y, x_test, y_test, t_keep = load_split(name)
            x = featurize(x)
            x_test = featurize(x_test)
            accs = {}
            for alpha in ALPHAS:
                accs[alpha] = run_federated(x, y, x_test, y_test, alpha, device)
            central = run_central(x, y, x_test, y_test, device)
            rec.update(
                n_train=int(len(y)),
                n_test=int(len(y_test)),
                n_classes=int(y.max()) + 1,
                channels=int(x.shape[1]),
                t_keep=int(t_keep),
                acc_005=accs[0.05],
                acc_10=accs[10.0],
                gap=accs[10.0] - accs[0.05],
                central=central,
                minutes=round((time.perf_counter() - t0) / 60, 2),
            )
            print(
                f"{name} gap={rec['gap']:+.3f} a005={rec['acc_005']:.3f} "
                f"a10={rec['acc_10']:.3f} central={rec['central']:.3f} "
                f"T={t_keep} n={len(y)} {rec['minutes']}min",
                flush=True,
            )
        except Exception as exc:
            rec["error"] = str(exc)
            rec["minutes"] = round((time.perf_counter() - t0) / 60, 2)
            print(f"{name} ERROR {exc}", flush=True)
        rows.append(rec)
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_md(rows)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
