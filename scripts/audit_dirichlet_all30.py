#!/usr/bin/env python3
"""Audit production Dirichlet partitions on every available UEA dataset."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedutil import dirichlet_split_noniid  # noqa: E402
from utils import TSC_multivariate_data_loader  # noqa: E402


DATA_DIR = ROOT / "Multivariate_ts"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_s_partition_all30"


def main() -> None:
    datasets = sorted(
        path.name for path in DATA_DIR.iterdir() if path.is_dir()
    )
    rows = []
    for index, dataset in enumerate(datasets, 1):
        _, y_train, _, _ = TSC_multivariate_data_loader(str(DATA_DIR), dataset)
        y_train = np.asarray(y_train, dtype=np.int64)
        for alpha in (0.1, 10.0):
            np.random.seed(43)  # production seed=42 in train() uses seed + 1
            client_indices = dirichlet_split_noniid(
                y_train, alpha=alpha, n_clients=10
            )
            flat = np.concatenate(client_indices)
            duplicates = int(len(flat) - len(np.unique(flat)))
            missing = int(len(y_train) - len(np.unique(flat)))
            sample_labels = np.concatenate(
                [y_train[indices] for indices in client_indices]
            )
            client_labels = np.concatenate(
                [
                    np.full(len(indices), client_id, dtype=np.int64)
                    for client_id, indices in enumerate(client_indices)
                ]
            )
            nmi = float(normalized_mutual_info_score(sample_labels, client_labels))
            sizes = [int(len(indices)) for indices in client_indices]
            rows.append(
                {
                    "dataset": dataset,
                    "n_train": int(len(y_train)),
                    "n_classes": int(y_train.max()) + 1,
                    "alpha": float(alpha),
                    "sizes": sizes,
                    "min_client_size": min(sizes),
                    "max_client_size": max(sizes),
                    "clients_below_batch32": sum(size < 32 for size in sizes),
                    "duplicates": duplicates,
                    "missing": missing,
                    "nmi": nmi,
                }
            )
        print(f"[partition-audit] {index}/{len(datasets)} {dataset}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": 43,
        "num_clients": 10,
        "rows": rows,
    }
    (OUT_DIR / "audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    lines = [
        "# Full UEA30 Dirichlet partition audit",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "K=10, production splitter, `np.random.seed(43)` for seed=42.",
        "`dup` is duplicate sample indices across clients; `missing` is omitted train rows.",
        "",
        "| Dataset | n_train | classes | alpha=0.1 NMI | alpha=10 NMI | dup | missing |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], {})[row["alpha"]] = row
    for dataset in datasets:
        low = by_dataset[dataset][0.1]
        high = by_dataset[dataset][10.0]
        lines.append(
            f"| {dataset} | {low['n_train']} | {low['n_classes']} | "
            f"{low['nmi']:.4f} | {high['nmi']:.4f} | "
            f"{low['duplicates'] + high['duplicates']} | "
            f"{low['missing'] + high['missing']} |"
        )
    lines.extend(
        [
            "",
            "All NMI contrasts should be non-negative and large except for degenerate",
            "datasets whose train split is too small for K=10 to express label skew.",
            "",
        ]
    )
    (OUT_DIR / "audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[partition-audit] wrote {OUT_DIR / 'audit.md'}", flush=True)


if __name__ == "__main__":
    main()
