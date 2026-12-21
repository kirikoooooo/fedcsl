#!/usr/bin/env python3
"""Federated linear-classifier control for the Dirichlet sensitivity diagnosis."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedutil import dirichlet_split_noniid  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402
from evaluate_checkpoint_protocols import extract_features, make_model  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_m_linear_control"
CONFIGS = (
    ("full_e1", 1, 1.0),
    ("full_e5", 5, 1.0),
    ("partial30_e5", 5, 0.3),
    ("full_e20", 20, 1.0),
    ("partial30_e20", 20, 0.3),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_features(dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = OUT_DIR / f"features_{dataset}_seed44.npz"
    if cache.is_file():
        payload = np.load(cache)
        return payload["x_train"], payload["y_train"], payload["x_test"], payload["y_test"]
    x_train, y_train, x_test, y_test = TSC_multivariate_data_loader(
        str(ROOT / "Multivariate_ts"), dataset
    )
    x_train = z_normalize(np.asarray(x_train, dtype=np.float32))
    x_test = z_normalize(np.asarray(x_test, dtype=np.float32))
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    config = yaml.safe_load((ROOT / "config/configUEA30FedAvg.yml").read_text(encoding="utf-8"))
    torch.manual_seed(44)
    np.random.seed(44)
    model, _ = make_model(dataset, x_train, num_classes, config)
    model.model.eval()
    x_train = extract_features(model, x_train, batch_size=32)
    x_test = extract_features(model, x_test, batch_size=32)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test
    )
    return x_train, y_train, x_test, y_test


def local_fit(
    global_state: Dict[str, torch.Tensor],
    x: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, torch.Tensor]:
    model = nn.Linear(x.shape[1], num_classes)
    model.load_state_dict(copy.deepcopy(global_state))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_t, y_t),
        batch_size=max(2, min(batch_size, len(y))),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def aggregate(states: List[Dict[str, torch.Tensor]], weights: List[int]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    return {
        key: sum(state[key].float() * (weight / total) for state, weight in zip(states, weights))
        for key in states[0]
    }


def evaluate(
    state: Dict[str, torch.Tensor], x: np.ndarray, y: np.ndarray, num_classes: int
) -> Dict[str, float]:
    model = nn.Linear(x.shape[1], num_classes)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(x, dtype=torch.float32)).argmax(1).numpy()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def run_federated(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    client_indices: List[np.ndarray],
    *,
    rounds: int,
    epochs: int,
    join_ratio: float,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    model = nn.Linear(x_train.shape[1], num_classes)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    rng = np.random.default_rng(seed + 1000)
    num_clients = len(client_indices)
    selected_count = max(1, int(round(num_clients * join_ratio)))
    for round_idx in range(rounds):
        selected = (
            list(range(num_clients))
            if selected_count == num_clients
            else sorted(int(i) for i in rng.choice(num_clients, size=selected_count, replace=False))
        )
        states, weights = [], []
        for client_id in selected:
            indices = client_indices[client_id]
            if len(indices) == 0:
                continue
            local_state = local_fit(
                state,
                x_train[indices],
                y_train[indices],
                num_classes=num_classes,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed + round_idx * num_clients + client_id,
            )
            states.append(local_state)
            weights.append(len(indices))
        state = aggregate(states, weights)
    return evaluate(state, x_test, y_test, num_classes)


def write_summary(rows: List[Dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged: Dict[tuple, Dict[str, Any]] = {}
    summary_path = OUT_DIR / "summary.json"
    if summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8")).get("rows", [])
        except (OSError, json.JSONDecodeError):
            existing = []
        for row in existing:
            merged[(row["dataset"], row["config"], row["alpha"], row["seed"])] = row
    for row in rows:
        merged[(row["dataset"], row["config"], row["alpha"], row["seed"])] = row
    rows = sorted(merged.values(), key=lambda row: (row["dataset"], row["config"], row["alpha"], row["seed"]))
    tmp = OUT_DIR / "summary.json.tmp"
    tmp.write_text(json.dumps({"updated_at": now(), "rows": rows}, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_DIR / "summary.json")
    lines = [
        "# Federated linear control",
        "",
        f"Updated: {now()}",
        "",
        "Random shapelet features -> standardization -> multinomial linear head.",
        "The splitter and sample-weighted FedAvg aggregation match the main diagnosis.",
        "",
        "| Dataset | Config | alpha | seed | Accuracy | Macro-F1 | Balanced acc. | Clients | NMI |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['config']} | {row['alpha']:g} | {row['seed']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | {row['balanced_accuracy']:.4f} | "
            f"{','.join(str(v) for v in row['client_sizes'])} | {row['nmi']:.4f} |"
        )
    lines.append("")
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy", "Heartbeat", "RacketSports"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--configs", nargs="+", default=None)
    args = parser.parse_args()
    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        x_train, y_train, x_test, y_test = load_features(dataset)
        for seed in args.seeds:
            for alpha in args.alphas:
                np.random.seed(seed + 1)
                client_indices = dirichlet_split_noniid(
                    y_train, alpha=alpha, n_clients=args.num_clients
                )
                client_sizes = [len(indices) for indices in client_indices]
                client_labels = np.concatenate(
                    [np.full(len(indices), client_id) for client_id, indices in enumerate(client_indices)]
                )
                sample_labels = np.concatenate([y_train[indices] for indices in client_indices])
                from sklearn.metrics import normalized_mutual_info_score

                nmi = float(normalized_mutual_info_score(sample_labels, client_labels))
                for config_name, epochs, join_ratio in CONFIGS:
                    if args.configs and config_name not in args.configs:
                        continue
                    result = run_federated(
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        client_indices,
                        rounds=args.rounds,
                        epochs=epochs,
                        join_ratio=join_ratio,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        seed=seed,
                    )
                    row = {
                        "dataset": dataset,
                        "config": config_name,
                        "alpha": float(alpha),
                        "seed": int(seed),
                        "client_sizes": client_sizes,
                        "nmi": nmi,
                        **result,
                    }
                    rows.append(row)
                    print(
                        f"[linear] {dataset} {config_name} a={alpha:g} "
                        f"acc={result['accuracy']:.4f} f1={result['macro_f1']:.4f}",
                        flush=True,
                    )
                    write_summary(rows)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
