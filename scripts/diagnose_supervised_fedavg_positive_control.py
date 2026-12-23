#!/usr/bin/env python3
"""Positive control for the flat-heterogeneity diagnosis.

The production UEA experiments use frozen shapelet features and a downstream
RBF-SVM.  This script deliberately removes both components: it trains a small
supervised MLP end to end with sample-weighted FedAvg on the raw Epilepsy
series, then evaluates the aggregated network directly.  The goal is not to
replace the main benchmark; it is to verify that the splitter and the FedAvg
data path can reproduce the familiar label-skew degradation when the model and
evaluation are not saturated.

Outputs:
  task_logs/heterogeneity_diagnosis/runs/phase_v_supervised_mlp_positive_control/
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import random
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_v_supervised_mlp_positive_control"


class MLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "run.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # The loaders print every label vector; keep the console readable.
    from dataset_utils import LoadDataset_Epilepsy, LoadDataset_HAR

    name = name.lower()
    if name == "epilepsy":
        loader = lambda: LoadDataset_Epilepsy(10, 10.0)
    elif name == "har":
        loader = lambda: LoadDataset_HAR(10, 10.0)
    else:
        raise ValueError(f"unsupported dataset: {name!r} (choose epilepsy or har)")
    with contextlib.redirect_stdout(io.StringIO()):
        X, y, X_test, y_test, _, _ = loader()
    X = np.asarray(X, dtype=np.float32).reshape(len(X), -1)
    X_test = np.asarray(X_test, dtype=np.float32).reshape(len(X_test), -1)
    encoder = LabelEncoder().fit(np.concatenate([np.asarray(y), np.asarray(y_test)]))
    return X, encoder.transform(np.asarray(y)), X_test, encoder.transform(np.asarray(y_test))


def iid_partition(labels: np.ndarray, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    return [np.sort(part) for part in np.array_split(indices, num_clients)]


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    from fedutil import dirichlet_split_noniid

    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        parts = dirichlet_split_noniid(labels, alpha, num_clients)
    parts = [np.sort(np.asarray(part, dtype=np.int64)) for part in parts]
    flat = np.concatenate(parts)
    if len(flat) != len(labels) or len(np.unique(flat)) != len(labels):
        raise RuntimeError(
            f"partition audit failed: got {len(flat)} indices, {len(np.unique(flat))} unique, "
            f"expected {len(labels)}"
        )
    return parts


def label_nmi(labels: np.ndarray, parts: Sequence[np.ndarray]) -> float:
    client_ids = np.concatenate([np.full(len(part), idx, dtype=np.int64) for idx, part in enumerate(parts)])
    sample_ids = np.concatenate(parts)
    order = np.argsort(sample_ids)
    return float(normalized_mutual_info_score(labels[sample_ids[order]], client_ids[order]))


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def make_optimizer(model: nn.Module, lr: float, wd: float, momentum: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        pred = logits.argmax(dim=1).cpu().numpy()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def train_local(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
    rng: np.random.Generator,
) -> None:
    model.train()
    optimizer = make_optimizer(model, lr, wd, momentum)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) <= 1:
                continue
            xb = torch.from_numpy(x[idx])
            yb = torch.from_numpy(y[idx]).long()
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def aggregate(global_model: nn.Module, local_states: Sequence[Dict[str, torch.Tensor]], weights: Sequence[int]) -> None:
    total = float(sum(weights))
    with torch.no_grad():
        for name, param in global_model.state_dict().items():
            if not param.is_floating_point():
                continue
            acc = torch.zeros_like(param, dtype=torch.float32)
            for state, weight in zip(local_states, weights):
                acc += state[name].float() * (float(weight) / total)
            param.copy_(acc.to(param.dtype))


def run_federated(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    parts: Sequence[np.ndarray],
    seed: int,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
    join_ratio: float,
    hidden: int,
) -> Dict[str, object]:
    set_seed(seed + 100_003)
    model = MLP(x_train.shape[1], int(y_train.max()) + 1, hidden=hidden)
    client_rngs = [np.random.default_rng(seed * 1000 + idx + 17) for idx in range(len(parts))]
    selected_history: List[List[int]] = []

    for round_idx in range(rounds):
        rng = np.random.default_rng(seed * 10_000 + round_idx + 7919)
        if join_ratio >= 1.0:
            selected = list(range(len(parts)))
        else:
            count = max(1, int(round(len(parts) * join_ratio)))
            selected = sorted(int(v) for v in rng.choice(len(parts), size=count, replace=False))
        selected_history.append(selected)
        global_state = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
        local_states: List[Dict[str, torch.Tensor]] = []
        weights: List[int] = []
        for cid in selected:
            local_model = copy.deepcopy(model)
            local_model.load_state_dict(global_state)
            train_local(
                local_model,
                x_train[parts[cid]], y_train[parts[cid]],
                epochs=local_epochs, batch_size=batch_size, lr=lr, wd=wd,
                momentum=momentum, rng=client_rngs[cid],
            )
            local_states.append({k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()})
            weights.append(int(len(parts[cid])))
        aggregate(model, local_states, weights)
        if (round_idx + 1) % 10 == 0 or round_idx + 1 == rounds:
            metrics = evaluate(model, x_test, y_test)
            log(
                f"seed={seed} rounds={round_idx + 1}/{rounds} "
                f"join={join_ratio:g} test_acc={metrics['accuracy']:.4f}"
            )

    metrics = evaluate(model, x_test, y_test)
    # Keep the last-round client models to measure local-only drift.
    local_metrics: List[Dict[str, float]] = []
    local_sizes: List[int] = []
    global_state = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    for cid in selected_history[-1]:
        local_model = copy.deepcopy(model)
        local_model.load_state_dict(global_state)
        train_local(
            local_model,
            x_train[parts[cid]], y_train[parts[cid]],
            epochs=local_epochs, batch_size=batch_size, lr=lr, wd=wd,
            momentum=momentum, rng=client_rngs[cid],
        )
        local_metrics.append(evaluate(local_model, x_test, y_test))
        local_sizes.append(int(len(parts[cid])))
    weighted_local = float(
        np.average([m["accuracy"] for m in local_metrics], weights=local_sizes)
    ) if local_metrics else float("nan")
    return {
        **metrics,
        "local_weighted_accuracy": weighted_local,
        "local_mean_accuracy": float(np.mean([m["accuracy"] for m in local_metrics])) if local_metrics else float("nan"),
        "local_worst_accuracy": float(np.min([m["accuracy"] for m in local_metrics])) if local_metrics else float("nan"),
        "client_sizes": [int(len(part)) for part in parts],
        "selected_history": selected_history,
    }


def train_centralized(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    total_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
    hidden: int,
) -> Dict[str, float]:
    set_seed(seed + 200_003)
    model = MLP(x_train.shape[1], int(y_train.max()) + 1, hidden=hidden)
    rng = np.random.default_rng(seed + 31_337)
    train_local(
        model, x_train, y_train, epochs=total_epochs, batch_size=batch_size,
        lr=lr, wd=wd, momentum=momentum, rng=rng,
    )
    return evaluate(model, x_test, y_test)


def build_summary(results: List[Dict[str, object]], dataset_name: str) -> str:
    lines = [
        f"# Supervised MLP FedAvg positive control ({dataset_name})",
        "",
        f"Updated: {now()}",
        "",
        f"Protocol: raw {dataset_name} series, flattened; supervised CE; 2-layer MLP;",
        "sample-weighted FedAvg; final-round direct test evaluation (no SVM / no retrained head).",
        "Within a seed, `iid` and all Dirichlet rows use the same training data; the seed controls",
        "both partition and model initialization. `local_*` evaluates selected client-only models at the final round.",
        "",
        "| Seed | Partition | NMI | Global acc | Macro-F1 | Local weighted | Local worst |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        if row.get("kind") != "federated":
            continue
        lines.append(
            f"| {row['seed']} | {row['partition']} | {row['label_nmi']:.4f} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['local_weighted_accuracy']:.4f} | {row['local_worst_accuracy']:.4f} |"
        )
    lines.extend([
        "",
        "## Seed-averaged gaps",
        "",
        "`iid - dirichlet` is positive when heterogeneity hurts. Only rows with all three",
        "seeds are included; use the per-seed table for variance.",
        "",
        "| Partition | Mean global acc | iid - partition |",
        "|---|---:|---:|",
    ])
    by_partition: Dict[str, List[float]] = {}
    for row in results:
        if row.get("kind") == "federated":
            by_partition.setdefault(str(row["partition"]), []).append(float(row["accuracy"]))
    iid_mean = float(np.mean(by_partition.get("iid", [float("nan")])))
    for partition in ["iid", "alpha=0.05", "alpha=0.1", "alpha=0.3", "alpha=1.0", "alpha=10.0"]:
        values = by_partition.get(partition, [])
        if not values:
            continue
        mean = float(np.mean(values))
        lines.append(f"| {partition} | {mean:.4f} | {iid_mean - mean:+.4f} |")
    central = [float(row["accuracy"]) for row in results if row.get("kind") == "centralized"]
    if central:
        lines.extend(["", f"Centralized upper-bound accuracy: {np.mean(central):.4f} (n={len(central)})."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["epilepsy", "har"], default="epilepsy")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--join-ratio", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.3, 1.0, 10.0])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"starting: {vars(args)}")
    x_train, y_train, x_test, y_test = load_dataset(args.dataset)
    x_train, x_test = standardize(x_train, x_test)
    results_path = OUT_DIR / (
        f"results_{args.dataset}_rounds{args.rounds}_e{args.local_epochs}_join{args.join_ratio:g}"
        f"_b{args.batch_size}_h{args.hidden}.json"
    )
    existing: List[Dict[str, object]] = []
    if results_path.is_file():
        existing = json.loads(results_path.read_text(encoding="utf-8")).get("runs", [])
    completed = {(row.get("kind"), row.get("seed"), row.get("partition")) for row in existing}

    def persist() -> None:
        atomic_json(results_path, {"protocol": vars(args), "runs": existing})
        (OUT_DIR / f"summary_{args.dataset}_rounds{args.rounds}_e{args.local_epochs}_join{args.join_ratio:g}.md").write_text(
            build_summary(existing, args.dataset), encoding="utf-8"
        )

    if ("centralized", None, "centralized") not in completed:
        t0 = time.time()
        metrics = train_centralized(
            x_train, y_train, x_test, y_test,
            seed=42, total_epochs=args.rounds * args.local_epochs,
            batch_size=args.batch_size, lr=args.lr, wd=args.wd,
            momentum=args.momentum, hidden=args.hidden,
        )
        existing.append({"kind": "centralized", "seed": 42, "partition": "centralized", **metrics,
                         "wall_seconds": round(time.time() - t0, 2)})
        persist()
        log(f"centralized done: {metrics}")

    for seed in args.seeds:
        partitions = [("iid", iid_partition(y_train, 10, seed))]
        partitions.extend(
            (f"alpha={alpha:g}", dirichlet_partition(y_train, 10, alpha, seed))
            for alpha in args.alphas
        )
        for partition_name, parts in partitions:
            key = ("federated", seed, partition_name)
            if key in completed:
                continue
            t0 = time.time()
            row = run_federated(
                x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test,
                parts=parts, seed=seed, rounds=args.rounds,
                local_epochs=args.local_epochs, batch_size=args.batch_size,
                lr=args.lr, wd=args.wd, momentum=args.momentum,
                join_ratio=args.join_ratio, hidden=args.hidden,
            )
            existing.append({
                "kind": "federated", "seed": seed, "partition": partition_name,
                "label_nmi": label_nmi(y_train, parts), **row,
                "wall_seconds": round(time.time() - t0, 2),
            })
            persist()
            log(f"done seed={seed} partition={partition_name} acc={row['accuracy']:.4f}")

    persist()
    log(f"finished: {results_path}")


if __name__ == "__main__":
    main()
