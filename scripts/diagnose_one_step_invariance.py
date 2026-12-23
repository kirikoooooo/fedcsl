#!/usr/bin/env python3
"""Show that one full-batch local step makes FedAvg partition-invariant.

With full client participation, one local full-batch gradient step per client,
and sample-weighted aggregation, the global update is algebraically equal to one
pooled full-batch step.  Therefore changing Dirichlet alpha cannot change the
federated trajectory in this protocol.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnose_capacity_sweep import federated_head  # noqa: E402
from diagnose_local_vs_fed_cached320 import load_cached  # noqa: E402
from fedutil import dirichlet_split_noniid  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_u_one_step_invariance"


def main() -> None:
    datasets = ["Epilepsy", "RacketSports", "Heartbeat"]
    alphas = [0.05, 0.1, 10.0]
    seeds = [42, 1, 2]
    rows: List[Dict[str, Any]] = []
    for dataset in datasets:
        x_train, y_train, x_test, y_test = load_cached(dataset)
        num_classes = int(max(y_train.max(), y_test.max())) + 1
        for seed in seeds:
            values = []
            for alpha in alphas:
                np.random.seed(seed + 1)
                client_indices = dirichlet_split_noniid(
                    y_train, alpha=float(alpha), n_clients=10
                )
                result = federated_head(
                    x_train,
                    y_train,
                    x_test,
                    y_test,
                    client_indices,
                    num_classes=num_classes,
                    alphas=[float(alpha)],
                    rounds=[20],
                    seed=seed,
                    join_ratio=1.0,
                    local_epochs=1,
                    batch_size=1_000_000,
                    lr=0.05,
                    wd=1e-4,
                    momentum=0.9,
                )[-1]
                acc = float(result["test_metrics"]["accuracy"])
                values.append(acc)
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "alpha": float(alpha),
                        "accuracy": acc,
                        "macro_f1": float(result["test_metrics"]["macro_f1"]),
                        "client_sizes": [int(len(idx)) for idx in client_indices],
                    }
                )
            print(
                f"[one-step] {dataset} s={seed} "
                + " ".join(f"a{a:g}={v:.6f}" for a, v in zip(alphas, values)),
                flush=True,
            )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "local_epochs": 1,
            "batch_size": 1000000,
            "rounds": 20,
            "join_ratio": 1.0,
            "aggregation": "sample-weighted",
        },
        "rows": rows,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    lines = [
        "# One-step FedAvg partition invariance",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Full participation, one full-batch local epoch, sample-weighted aggregation.",
        "Under these conditions the aggregated update is algebraically the pooled",
        "full-batch gradient, so the result should not depend on Dirichlet alpha.",
        "",
        "| Dataset | seed | 0.05 | 0.1 | 10.0 | max alpha spread |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    grouped: Dict[tuple, Dict[float, float]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["seed"]), {})[
            row["alpha"]
        ] = row["accuracy"]
    for (dataset, seed), values in sorted(grouped.items()):
        spread = max(values.values()) - min(values.values())
        lines.append(
            f"| {dataset} | {seed} | {values[0.05]:.6f} | {values[0.1]:.6f} | "
            f"{values[10.0]:.6f} | {spread:.2e} |"
        )
    lines.extend(
        [
            "",
            "A zero spread confirms that the production E=1 protocol cannot measure",
            "label-heterogeneity damage, even for a supervised FedAvg objective.",
            "",
        ]
    )
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_DIR / 'summary.md'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
