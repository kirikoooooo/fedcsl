#!/usr/bin/env python3
"""Test whether sample-weighted aggregation masks label-heterogeneity damage.

Dirichlet partitions also create client-size skew.  Standard sample-weighted
FedAvg can therefore be dominated by a few large clients.  This control compares
the production sample weighting with uniform client weighting on the same cached
features, client indices, and local training.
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnose_capacity_sweep import (  # noqa: E402
    aggregate_states,
    evaluate_head,
    set_seed,
    train_local,
)
from diagnose_local_vs_fed_cached320 import load_cached  # noqa: E402
from fedutil import dirichlet_split_noniid  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_t_aggregation_weighting"
torch.set_num_threads(1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_fedavg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    client_indices: List[np.ndarray],
    *,
    num_classes: int,
    seed: int,
    rounds: int,
    local_epochs: int,
    aggregation: str,
) -> Dict[str, Any]:
    import torch.nn as nn

    set_seed(seed)
    head = nn.Linear(int(x_train.shape[1]), int(num_classes))
    state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    xtr = torch.as_tensor(x_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    xte = torch.as_tensor(x_test, dtype=torch.float32)
    yte = torch.as_tensor(y_test, dtype=torch.long)
    client_x = [xtr[np.asarray(idx, dtype=np.int64)] for idx in client_indices]
    client_y = [ytr[np.asarray(idx, dtype=np.int64)] for idx in client_indices]
    client_sizes = [int(value.shape[0]) for value in client_x]
    for round_idx in range(int(rounds)):
        states = []
        for client_id in range(len(client_indices)):
            states.append(
                train_local(
                    state,
                    client_x[client_id],
                    client_y[client_id],
                    local_epochs=int(local_epochs),
                    batch_size=32,
                    lr=0.05,
                    wd=1e-4,
                    momentum=0.9,
                    seed=seed + 1009 * round_idx + client_id,
                    num_classes=num_classes,
                )
            )
        weights = client_sizes if aggregation == "sample" else [1] * len(states)
        state = aggregate_states(states, weights)
    metrics = evaluate_head(state, xte, yte, num_classes)
    return {
        "aggregation": aggregation,
        "test_metrics": metrics,
        "client_sizes": client_sizes,
        "effective_clients": 1.0
        / sum((size / float(sum(client_sizes))) ** 2 for size in client_sizes),
        "max_client_weight": max(client_sizes) / float(sum(client_sizes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Epilepsy", "RacketSports", "Heartbeat"],
    )
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        x_train, y_train, x_test, y_test = load_cached(dataset)
        num_classes = int(max(y_train.max(), y_test.max())) + 1
        for seed in args.seeds:
            for alpha in args.alphas:
                np.random.seed(seed + 1)
                client_indices = dirichlet_split_noniid(
                    y_train, alpha=float(alpha), n_clients=10
                )
                for aggregation in ("sample", "uniform"):
                    result = run_fedavg(
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        client_indices,
                        num_classes=num_classes,
                        seed=seed,
                        rounds=args.rounds,
                        local_epochs=args.local_epochs,
                        aggregation=aggregation,
                    )
                    row = {
                        "dataset": dataset,
                        "alpha": float(alpha),
                        "seed": int(seed),
                        **result,
                    }
                    rows.append(row)
                    print(
                        f"[agg] {dataset} a={alpha:g} s={seed} "
                        f"{aggregation}={result['test_metrics']['accuracy']:.4f}",
                        flush=True,
                    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": now(), "rows": rows}
    (OUT_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    lines = [
        "# Aggregation-weighting control",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Cached 320-d random shapelet features, 20 rounds x 5 local epochs, 3 seeds.",
        "`sample` is production sample-weighted FedAvg; `uniform` gives every client",
        "the same aggregation weight.",
        "",
        "| Dataset | alpha | Sample-weighted acc | Uniform acc | Effective clients | Max weight |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["alpha"]), []).append(row)
    for (dataset, alpha), items in sorted(grouped.items()):
        sample = [
            item["test_metrics"]["accuracy"]
            for item in items
            if item["aggregation"] == "sample"
        ]
        uniform = [
            item["test_metrics"]["accuracy"]
            for item in items
            if item["aggregation"] == "uniform"
        ]
        lines.append(
            f"| {dataset} | {alpha:g} | {np.mean(sample):.4f} ± {np.std(sample):.4f} | "
            f"{np.mean(uniform):.4f} ± {np.std(uniform):.4f} | "
            f"{np.mean([item['effective_clients'] for item in items]):.2f} | "
            f"{np.mean([item['max_client_weight'] for item in items]):.3f} |"
        )
    lines.extend(
        [
            "",
            "If uniform aggregation were the explanation, it should show a larger",
            "low-alpha degradation than sample weighting. A similar flat endpoint",
            "means the recovery comes from global head training, not only large clients.",
            "",
        ]
    )
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_DIR / 'summary.md'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
