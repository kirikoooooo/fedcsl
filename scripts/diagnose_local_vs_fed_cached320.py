#!/usr/bin/env python3
"""Same local/FedAvg/pooled comparison on the cached production 320-d features."""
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

from diagnose_capacity_sweep import centralized_head, federated_head  # noqa: E402
from diagnose_local_vs_fed_heterogeneity import local_only_metrics  # noqa: E402
from fedutil import dirichlet_split_noniid  # noqa: E402


FEATURE_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_m_linear_control"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_q_local_vs_fed_320"
torch.set_num_threads(1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_cached(dataset: str):
    path = FEATURE_DIR / f"features_{dataset}_seed44.npz"
    payload = np.load(path)
    return (
        payload["x_train"].astype(np.float32),
        payload["y_train"].astype(np.int64),
        payload["x_test"].astype(np.float32),
        payload["y_test"].astype(np.int64),
    )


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
            key = (row["dataset"], int(row.get("num_clients", 10)), float(row["alpha"]), int(row["seed"]))
            merged[key] = row
    for row in rows:
        key = (row["dataset"], int(row.get("num_clients", 10)), float(row["alpha"]), int(row["seed"]))
        merged[key] = row
    rows = list(merged.values())
    tmp = OUT_DIR / "summary.json.tmp"
    tmp.write_text(json.dumps({"updated_at": now(), "rows": rows}, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_DIR / "summary.json")
    lines = [
        "# Local-only vs FedAvg vs pooled head (cached production 320-d features)",
        "",
        f"Updated: {now()}",
        "",
        "Features are the fixed seed-44 random shapelets cached by the Phase-M control.",
        "Local-only uses 100 local epochs; FedAvg 20 rounds x E=5; pooled 100 epochs.",
        "",
        "| Dataset | K | alpha | NMI | Local weighted acc | Local mean acc | FedAvg acc | Pooled acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: (item["dataset"], int(item.get("num_clients", 10)), item["alpha"], item["seed"])):
        lines.append(
            f"| {row['dataset']} | {int(row.get('num_clients', 10))} | {row['alpha']:g} | {row['nmi']:.4f} | "
            f"{row['local']['weighted_client_accuracy']:.4f} | {row['local']['mean_client_accuracy']:.4f} | "
            f"{row['fed']['test_metrics']['accuracy']:.4f} | {row['pooled']['test_metrics']['accuracy']:.4f} |"
        )
    lines.extend([
        "",
        "At near-IID alpha=10 every client sees all classes, so local-only should approach pooled.",
        "A much lower local-only score at alpha=0.05, with a near-constant pooled score, proves",
        "that the partition is effective even when the aggregated FedAvg score is flat.",
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy", "RacketSports", "Heartbeat"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--num-client-list", nargs="+", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    args = parser.parse_args()
    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        x_train, y_train, x_test, y_test = load_cached(dataset)
        num_classes = int(max(y_train.max(), y_test.max())) + 1
        client_counts = args.num_client_list or [args.num_clients]
        for num_clients in client_counts:
            for seed in args.seeds:
                for alpha in args.alphas:
                    np.random.seed(seed + 1)
                    client_indices = dirichlet_split_noniid(
                        y_train, alpha=float(alpha), n_clients=int(num_clients)
                    )
                    client_labels = np.concatenate([
                        np.full(len(indices), client_id)
                        for client_id, indices in enumerate(client_indices)
                    ])
                    sample_labels = np.concatenate([y_train[indices] for indices in client_indices])
                    nmi = float(normalized_mutual_info_score(sample_labels, client_labels))
                    local = local_only_metrics(
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        client_indices,
                        num_classes=num_classes,
                        seed=seed,
                        local_epochs=args.rounds * args.local_epochs,
                        batch_size=32,
                        lr=0.05,
                        wd=1e-4,
                        momentum=0.9,
                    )
                    fed_rows = federated_head(
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        client_indices,
                        num_classes=num_classes,
                        alphas=[float(alpha)],
                        rounds=[args.rounds],
                        seed=seed,
                        join_ratio=1.0,
                        local_epochs=args.local_epochs,
                        batch_size=32,
                        lr=0.05,
                        wd=1e-4,
                        momentum=0.9,
                    )
                    pooled_rows = centralized_head(
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        num_classes=num_classes,
                        epochs=[args.rounds * args.local_epochs],
                        seed=seed,
                        batch_size=32,
                        lr=0.05,
                        wd=1e-4,
                        momentum=0.9,
                    )
                    row = {
                        "dataset": dataset,
                        "features": int(x_train.shape[1]),
                        "num_clients": int(num_clients),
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
                        f"[cached320] {dataset} K={num_clients} a={alpha:g} s={seed} "
                        f"local={local['weighted_client_accuracy']:.4f} "
                        f"fed={fed_rows[-1]['test_metrics']['accuracy']:.4f} "
                        f"pooled={pooled_rows[-1]['test_metrics']['accuracy']:.4f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
