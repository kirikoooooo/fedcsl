#!/usr/bin/env python3
"""Compare local-only, FedAvg, and pooled heads under the same Dirichlet split.

If label heterogeneity is real but FedAvg is robust, the local-only weighted
accuracy should fall at small alpha while the pooled upper bound stays fixed.
If local-only is also flat, the split or dataset is not producing a meaningful
client-specific label shift.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_capacity_sweep import (  # noqa: E402
    Capacity,
    aggregate_states,
    centralized_head,
    evaluate_head,
    federated_head,
    load_data,
    make_random_features,
    set_seed,
    train_local,
)
from fedutil import dirichlet_split_noniid  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_q_local_vs_fed"
CAPACITIES = {
    "d12": Capacity("d12_s2k6", 2, 6),
    "d24": Capacity("d24_s2k12", 2, 12),
}
torch.set_num_threads(1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def local_only_metrics(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    client_indices: List[np.ndarray],
    *,
    num_classes: int,
    seed: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    momentum: float,
) -> Dict[str, float]:
    set_seed(seed)
    initial = torch.nn.Linear(int(x_train.shape[1]), int(num_classes))
    init_state = {key: value.detach().clone() for key, value in initial.state_dict().items()}
    xtr = torch.as_tensor(x_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    xte = torch.as_tensor(x_test, dtype=torch.float32)
    yte = torch.as_tensor(y_test, dtype=torch.long)
    accuracies: List[float] = []
    sizes: List[int] = []
    for client_id, indices in enumerate(client_indices):
        idx = np.asarray(indices, dtype=np.int64)
        state = train_local(
            init_state,
            xtr[idx],
            ytr[idx],
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            wd=wd,
            momentum=momentum,
            seed=seed + client_id,
            num_classes=num_classes,
        )
        accuracies.append(evaluate_head(state, xte, yte, num_classes)["accuracy"])
        sizes.append(int(len(idx)))
    weights = np.asarray(sizes, dtype=np.float64)
    return {
        "mean_client_accuracy": float(np.mean(accuracies)),
        "weighted_client_accuracy": float(np.average(accuracies, weights=weights)),
        "min_client_accuracy": float(np.min(accuracies)),
        "max_client_accuracy": float(np.max(accuracies)),
    }


def write_summary(rows: List[Dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT_DIR / "summary.json", {"updated_at": now(), "rows": rows})
    lines = [
        "# Local-only vs FedAvg vs pooled head",
        "",
        f"Updated: {now()}",
        "",
        "Same random shapelet features and Dirichlet partition for all heads.",
        "Local-only uses 100 local epochs (20 rounds x E=5); FedAvg uses 20 rounds x E=5;",
        "pooled uses 100 centralized epochs. Weighted client accuracy uses train-set sizes.",
        "",
        "| Dataset | Features | alpha | NMI | Local weighted acc | Local mean acc | FedAvg acc | Pooled acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: (item["dataset"], item["features"], item["alpha"], item["seed"])):
        lines.append(
            f"| {row['dataset']} | {row['features']} | {row['alpha']:g} | {row['nmi']:.4f} | "
            f"{row['local']['weighted_client_accuracy']:.4f} | {row['local']['mean_client_accuracy']:.4f} | "
            f"{row['fed']['test_metrics']['accuracy']:.4f} | {row['pooled']['test_metrics']['accuracy']:.4f} |"
        )
    lines.extend([
        "",
        "A low-alpha local-only drop with a flat pooled row shows that the partition is effective;",
        "FedAvg recovering that drop is evidence of aggregation robustness, not partition failure.",
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy", "RacketSports"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    args = parser.parse_args()
    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        x_train, y_train, x_test, y_test, num_classes = load_data(dataset)
        for cap_name, capacity in CAPACITIES.items():
            for seed in args.seeds:
                features_train, features_test, _ = make_random_features(
                    x_train, x_test, num_classes, capacity, seed
                )
                for alpha in args.alphas:
                    np.random.seed(seed + 1)
                    client_indices = dirichlet_split_noniid(
                        y_train, alpha=float(alpha), n_clients=args.num_clients
                    )
                    client_labels = np.concatenate([
                        np.full(len(indices), client_id)
                        for client_id, indices in enumerate(client_indices)
                    ])
                    sample_labels = np.concatenate([y_train[indices] for indices in client_indices])
                    nmi = float(normalized_mutual_info_score(sample_labels, client_labels))
                    local = local_only_metrics(
                        features_train,
                        y_train,
                        features_test,
                        y_test,
                        client_indices,
                        num_classes=num_classes,
                        seed=seed,
                        local_epochs=args.rounds * args.local_epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        wd=args.wd,
                        momentum=args.momentum,
                    )
                    fed_rows = federated_head(
                        features_train,
                        y_train,
                        features_test,
                        y_test,
                        client_indices,
                        num_classes=num_classes,
                        alphas=[float(alpha)],
                        rounds=[args.rounds],
                        seed=seed,
                        join_ratio=1.0,
                        local_epochs=args.local_epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        wd=args.wd,
                        momentum=args.momentum,
                    )
                    pooled_rows = centralized_head(
                        features_train,
                        y_train,
                        features_test,
                        y_test,
                        num_classes=num_classes,
                        epochs=[args.rounds * args.local_epochs],
                        seed=seed,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        wd=args.wd,
                        momentum=args.momentum,
                    )
                    row = {
                        "dataset": dataset,
                        "capacity": cap_name,
                        "features": int(capacity.features),
                        "alpha": float(alpha),
                        "seed": int(seed),
                        "nmi": nmi,
                        "client_sizes": [int(len(indices)) for indices in client_indices],
                        "local": local,
                        "fed": fed_rows[-1],
                        "pooled": pooled_rows[-1],
                    }
                    rows.append(row)
                    write_summary(rows)
                    print(
                        f"[local-vs-fed] {dataset} f={capacity.features} a={alpha:g} s={seed} "
                        f"local={local['weighted_client_accuracy']:.4f} "
                        f"fed={fed_rows[-1]['test_metrics']['accuracy']:.4f} "
                        f"pooled={pooled_rows[-1]['test_metrics']['accuracy']:.4f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
