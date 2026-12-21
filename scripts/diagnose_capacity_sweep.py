#!/usr/bin/env python3
"""Capacity-controlled diagnosis of heterogeneity in federated classification.

The production benchmark uses 320 random-initialised shapelet features and a
centralised SVM.  This script removes representation learning and downstream
re-fitting from the question: it extracts random shapelet features at several
capacities, jointly standardises them once, and trains only a linear head with
sample-weighted FedAvg.  The same pooled features are also used for a
centralised-head upper bound.

If label heterogeneity is harmful, the aggregated federated head should degrade
at small alpha relative to alpha=10.  A capacity where this effect appears, but
the production 320-feature model is flat, is direct evidence of benchmark
saturation rather than a broken Dirichlet partition.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baseline_model import ShapeletClassifier  # noqa: E402
from fedutil import dirichlet_split_noniid  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_n_capacity_sweep"
torch.set_num_threads(1)


@dataclass(frozen=True)
class Capacity:
    name: str
    scales: int
    per_scale: int

    @property
    def features(self) -> int:
        return self.scales * self.per_scale


CAPACITIES = (
    Capacity("d6_s1k6", 1, 6),
    Capacity("d12_s2k6", 2, 6),
    Capacity("d24_s2k12", 2, 12),
    Capacity("d48_s4k12", 4, 12),
    Capacity("d96_s8k12", 8, 12),
    Capacity("d320_s8k40", 8, 40),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    x_train, y_train, x_test, y_test = TSC_multivariate_data_loader(
        str(ROOT / "Multivariate_ts"), dataset
    )
    x_train = z_normalize(x_train).astype(np.float32)
    x_test = z_normalize(x_test).astype(np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    return x_train, y_train, x_test, y_test, num_classes


def make_random_features(
    x_train: np.ndarray,
    x_test: np.ndarray,
    num_classes: int,
    capacity: Capacity,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    set_seed(seed)
    length_axis = int(x_train.shape[2])
    low = min(128, max(3, int(0.1 * length_axis)))
    high = int(0.8 * length_axis)
    if high <= low:
        lengths = np.full(capacity.scales, low, dtype=int)
    else:
        lengths = np.linspace(low, high, capacity.scales, dtype=int)
    width: Dict[int, int] = {}
    for length in lengths.tolist():
        width[int(length)] = width.get(int(length), 0) + int(capacity.per_scale)
    model = ShapeletClassifier(
        shapelets_size_and_len=width,
        in_channels=int(x_train.shape[1]),
        num_classes=int(num_classes),
        dist_measure="mix",
        to_cuda=False,
    )
    model.eval()
    train_features = model.transform(
        torch.as_tensor(x_train, dtype=torch.float32),
        normalize=True,
        result_type="numpy",
        batch_size=64,
    )
    test_features = model.transform(
        torch.as_tensor(x_test, dtype=torch.float32),
        normalize=True,
        result_type="numpy",
        batch_size=64,
    )
    scaler = RobustScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    actual = int(train_features.shape[1])
    if actual != capacity.features:
        raise RuntimeError(f"feature dimension {actual} != expected {capacity.features}")
    return (
        np.asarray(train_features, dtype=np.float32),
        np.asarray(test_features, dtype=np.float32),
        width,
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def train_local(
    state: Dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
    seed: int,
    num_classes: int,
) -> Dict[str, torch.Tensor]:
    head = nn.Linear(int(x.shape[1]), int(num_classes))
    head.load_state_dict(copy.deepcopy(state))
    optimizer = optim.SGD(head.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=max(2, min(batch_size, int(x.shape[0]))),
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    head.train()
    for _ in range(local_epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
    return {key: value.detach().clone() for key, value in head.state_dict().items()}


def aggregate_states(
    states: Sequence[Dict[str, torch.Tensor]], weights: Sequence[int]
) -> Dict[str, torch.Tensor]:
    total = float(sum(weights)) or 1.0
    out: Dict[str, torch.Tensor] = {}
    for key in states[0]:
        acc = torch.zeros_like(states[0][key], dtype=torch.float64)
        for state, weight in zip(states, weights):
            acc += state[key].double() * (float(weight) / total)
        out[key] = acc.to(states[0][key].dtype)
    return out


def evaluate_head(
    state: Dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor, num_classes: int
) -> Dict[str, float]:
    head = nn.Linear(int(x.shape[1]), int(num_classes))
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        pred = head(x).argmax(dim=1).cpu().numpy()
    return metrics(y.cpu().numpy(), pred)


def federated_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    client_indices: Sequence[np.ndarray],
    *,
    num_classes: int,
    alphas: Sequence[float],
    rounds: Sequence[int],
    seed: int,
    join_ratio: float,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    global_head = nn.Linear(int(x_train.shape[1]), int(num_classes))
    global_state = {key: value.detach().clone() for key, value in global_head.state_dict().items()}
    xtr = torch.as_tensor(x_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    xte = torch.as_tensor(x_test, dtype=torch.float32)
    yte = torch.as_tensor(y_test, dtype=torch.long)
    client_x = [xtr[np.asarray(idx, dtype=np.int64)] for idx in client_indices]
    client_y = [ytr[np.asarray(idx, dtype=np.int64)] for idx in client_indices]
    max_round = int(max(rounds))
    checkpoints = set(int(value) for value in rounds)
    rows: List[Dict[str, Any]] = []
    k = len(client_indices)
    selected_size = k if join_ratio >= 1.0 - 1e-9 else max(1, int(round(k * join_ratio)))
    for round_idx in range(max_round):
        if selected_size >= k:
            selected = list(range(k))
        else:
            rng = np.random.default_rng(seed + round_idx)
            selected = sorted(int(i) for i in rng.choice(k, size=selected_size, replace=False))
        states = []
        weights = []
        for client_id in selected:
            states.append(
                train_local(
                    global_state,
                    client_x[client_id],
                    client_y[client_id],
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    wd=wd,
                    momentum=momentum,
                    seed=seed + 1009 * round_idx + client_id,
                    num_classes=num_classes,
                )
            )
            weights.append(int(client_x[client_id].shape[0]))
        global_state = aggregate_states(states, weights)
        if round_idx + 1 in checkpoints:
            rows.append(
                {
                    "seed": int(seed),
                    "join_ratio": float(join_ratio),
                    "round": int(round_idx + 1),
                    "selected_clients": selected,
                    "test_metrics": evaluate_head(global_state, xte, yte, num_classes),
                    "train_metrics": evaluate_head(global_state, xtr, ytr, num_classes),
                }
            )
    return rows


def centralized_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    num_classes: int,
    epochs: Sequence[int],
    seed: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    head = nn.Linear(int(x_train.shape[1]), int(num_classes))
    optimizer = optim.SGD(head.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    criterion = nn.CrossEntropyLoss()
    xtr = torch.as_tensor(x_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    xte = torch.as_tensor(x_test, dtype=torch.float32)
    yte = torch.as_tensor(y_test, dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xtr, ytr),
        batch_size=max(2, min(batch_size, len(y_train))),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    checkpoint_set = set(int(value) for value in epochs)
    rows: List[Dict[str, Any]] = []
    head.train()
    for epoch in range(max(epochs)):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
        if epoch + 1 in checkpoint_set:
            head.eval()
            with torch.no_grad():
                pred = head(xte).argmax(dim=1).cpu().numpy()
                train_pred = head(xtr).argmax(dim=1).cpu().numpy()
            rows.append(
                {
                    "seed": int(seed),
                    "epochs": int(epoch + 1),
                    "test_metrics": metrics(y_test, pred),
                    "train_metrics": metrics(y_train, train_pred),
                }
            )
            head.train()
    return rows


def write_summary(rows: List[Dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": now(), "rows": rows}
    atomic_json(OUT_DIR / "summary.json", payload)
    lines = [
        "# Capacity-controlled heterogeneity diagnosis",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Random shapelet features, one joint RobustScaler, then head-only training.",
        "`fed` keeps the aggregated FedAvg head; `central` is the pooled upper bound.",
        "Reported values are mean ± std over available seeds at the stated round/epoch.",
        "",
        "| Dataset | Capacity | Features | Participation | Head | Alpha | Round/Epoch | Seeds | Test acc | Macro-F1 | Balanced acc |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["dataset"],
            row["capacity"],
            int(row["features"]),
            row["participation"],
            row["head"],
            float(row["alpha"]),
            int(row["progress"]),
        )
        groups.setdefault(key, []).append(row)
    for key in sorted(groups, key=lambda item: (item[0], item[2], item[3], item[4], item[5], item[6])):
        dataset, capacity, features, participation, head, alpha, progress = key
        items = groups[key]
        values = [item["test_metrics"] for item in items]
        lines.append(
            f"| {dataset} | {capacity} | {features} | {participation} | {head} | {alpha:g} | {progress} | "
            f"{len(values)} | {np.mean([v['accuracy'] for v in values]):.4f} ± "
            f"{np.std([v['accuracy'] for v in values]):.4f} | "
            f"{np.mean([v['macro_f1'] for v in values]):.4f} ± "
            f"{np.std([v['macro_f1'] for v in values]):.4f} | "
            f"{np.mean([v['balanced_accuracy'] for v in values]):.4f} ± "
            f"{np.std([v['balanced_accuracy'] for v in values]):.4f} |"
        )
    lines.extend([
        "",
        "Read alpha=0.05 minus alpha=10 within a fixed capacity and head. Large negative",
        "gaps show label heterogeneity; near-zero gaps at 320 features indicate saturation.",
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.3, 1.0, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--capacities", nargs="+", default=[item.name for item in CAPACITIES])
    parser.add_argument("--rounds", nargs="+", type=int, default=[20, 100])
    parser.add_argument("--participation", nargs="+", type=float, default=[1.0, 0.3])
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.out_dir is not None:
        OUT_DIR = args.out_dir
    capacities = [item for item in CAPACITIES if item.name in set(args.capacities)]
    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        x_train, y_train, x_test, y_test, num_classes = load_data(dataset)
        for capacity in capacities:
            for feature_seed in args.seeds:
                xf, xtf, width = make_random_features(
                    x_train, x_test, num_classes, capacity, feature_seed
                )
                for alpha in args.alphas:
                    split_seed = feature_seed + 1
                    np.random.seed(split_seed)
                    client_indices = dirichlet_split_noniid(
                        y_train, alpha=float(alpha), n_clients=int(args.num_clients)
                    )
                    for participation in args.participation:
                        fed_rows = federated_head(
                            xf,
                            y_train,
                            xtf,
                            y_test,
                            client_indices,
                            num_classes=num_classes,
                            alphas=[alpha],
                            rounds=args.rounds,
                            seed=feature_seed,
                            join_ratio=float(participation),
                            local_epochs=int(args.local_epochs),
                            batch_size=int(args.batch_size),
                            lr=float(args.lr),
                            wd=float(args.wd),
                            momentum=float(args.momentum),
                        )
                        for item in fed_rows:
                            rows.append({
                                "dataset": dataset,
                                "capacity": capacity.name,
                                "features": capacity.features,
                                "shapelets": width,
                                "alpha": float(alpha),
                                "participation": f"join{int(round(participation * 100))}",
                                "head": "fed",
                                "progress": int(item["round"]),
                                "seed": int(item["seed"]),
                                "selected_clients": item["selected_clients"],
                                "test_metrics": item["test_metrics"],
                                "train_metrics": item["train_metrics"],
                            })
                    central_rows = centralized_head(
                        xf,
                        y_train,
                        xtf,
                        y_test,
                        num_classes=num_classes,
                        epochs=[value * int(args.local_epochs) for value in args.rounds],
                        seed=feature_seed,
                        batch_size=int(args.batch_size),
                        lr=float(args.lr),
                        wd=float(args.wd),
                        momentum=float(args.momentum),
                    )
                    for item in central_rows:
                        rows.append({
                            "dataset": dataset,
                            "capacity": capacity.name,
                            "features": capacity.features,
                            "shapelets": width,
                            "alpha": float(alpha),
                            "participation": "central",
                            "head": "central",
                            "progress": int(item["epochs"]),
                            "seed": int(item["seed"]),
                            "test_metrics": item["test_metrics"],
                            "train_metrics": item["train_metrics"],
                        })
                write_summary(rows)
                print(
                    f"[capacity] {dataset} {capacity.name} features={capacity.features} "
                    f"seed={feature_seed} done",
                    flush=True,
                )
    write_summary(rows)
    print(f"[capacity] wrote {OUT_DIR / 'summary.md'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
