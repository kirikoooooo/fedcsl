#!/usr/bin/env python3
"""Audit the exact Dirichlet client partition used by FedCSL/FedAvg runs.

The audit is intentionally independent of model training: it reads only the
class labels from each UEA ``*_TRAIN.ts`` file, replays the project RNG seed,
and calls the production ``fedutil.dirichlet_split_noniid`` implementation.

Outputs:
  task_logs/heterogeneity_diagnosis/runs/phase_a_audit/audit.json
  task_logs/heterogeneity_diagnosis/runs/phase_a_audit/audit.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import normalized_mutual_info_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_a_audit"
DEFAULT_DATASETS = (
    "Epilepsy",
    "Heartbeat",
    "BasicMotions",
    "StandWalkJump",
    "RacketSports",
)
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_ts_labels(path: Path) -> np.ndarray:
    """Read labels without materialising the time-series payload."""
    label_map: Dict[str, int] = {}
    labels: List[int] = []
    in_data = False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not in_data:
                if "@classLabel" in line:
                    parts = line.split()
                    label_map = {name: idx for idx, name in enumerate(parts[2:])}
                elif line.strip().lower().startswith("@data"):
                    in_data = True
                continue
            if not line.strip():
                continue
            token = line.rsplit(":", 1)[-1].strip()
            if token not in label_map:
                raise ValueError(f"unknown label {token!r} in {path}")
            labels.append(label_map[token])
    if not labels:
        raise ValueError(f"no labels parsed from {path}")
    return np.asarray(labels, dtype=np.int64)


def entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-(probs * np.log(probs)).sum())


def summarise_partition(labels: np.ndarray, client_idcs: List[np.ndarray], num_classes: int, batch_size: int) -> Dict[str, Any]:
    sizes = [int(len(idcs)) for idcs in client_idcs]
    flat = np.concatenate([np.asarray(idcs, dtype=np.int64) for idcs in client_idcs])
    unique = np.unique(flat)
    owner_count = Counter(int(idx) for idx in flat.tolist())
    duplicate_indices = sorted(idx for idx, count in owner_count.items() if count > 1)
    missing_indices = sorted(set(range(len(labels))) - set(unique.tolist()))

    client_labels: List[int] = []
    client_rows: List[Dict[str, Any]] = []
    class_counts = np.zeros((len(client_idcs), num_classes), dtype=np.int64)
    for cid, idcs in enumerate(client_idcs):
        idcs = np.asarray(idcs, dtype=np.int64)
        counts = np.bincount(labels[idcs], minlength=num_classes) if len(idcs) else np.zeros(num_classes, dtype=np.int64)
        class_counts[cid] = counts
        covered = int((counts > 0).sum())
        dominant = float(counts.max() / max(1, counts.sum()))
        client_rows.append({
            "client": cid,
            "size": int(len(idcs)),
            "covered_classes": covered,
            "dominant_class_fraction": dominant,
            "label_entropy": entropy(counts),
            "class_counts": counts.tolist(),
            "below_batch_size": bool(len(idcs) < batch_size),
        })
        client_labels.extend([cid] * len(idcs))

    sample_client_labels = np.asarray(client_labels, dtype=np.int64)
    sample_labels = labels[flat]
    max_dom = float(np.mean([row["dominant_class_fraction"] for row in client_rows]))
    total_assigned = int(len(flat))
    unique_assigned = int(len(unique))
    return {
        "n_samples": int(len(labels)),
        "n_classes": int(num_classes),
        "n_clients": int(len(client_idcs)),
        "client_sizes": sizes,
        "min_client_size": int(min(sizes)),
        "max_client_size": int(max(sizes)),
        "size_cv": float(np.std(sizes) / np.mean(sizes)) if np.mean(sizes) else None,
        "singleton_clients": int(sum(size == 1 for size in sizes)),
        "below_batch_size_clients": int(sum(size < batch_size for size in sizes)),
        "total_assigned": total_assigned,
        "unique_assigned": unique_assigned,
        "missing_sample_count": int(len(missing_indices)),
        "cross_client_duplicate_sample_count": int(len(duplicate_indices)),
        "cross_client_extra_assignments": int(total_assigned - unique_assigned),
        "missing_sample_indices_preview": missing_indices[:30],
        "duplicate_sample_indices_preview": duplicate_indices[:30],
        "mean_covered_classes": float(np.mean([row["covered_classes"] for row in client_rows])),
        "mean_dominant_class_fraction": max_dom,
        "client_label_nmi": float(normalized_mutual_info_score(sample_labels, sample_client_labels)),
        "clients": client_rows,
    }


def audit(dataset: str, alphas, seed: int, num_clients: int, batch_size: int) -> Dict[str, Any]:
    # Import lazily so importing this script is cheap for orchestration/inspection.
    from fedutil import dirichlet_split_noniid

    train_path = ROOT / "Multivariate_ts" / dataset / f"{dataset}_TRAIN.ts"
    labels = read_ts_labels(train_path)
    num_classes = int(labels.max()) + 1
    result: Dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "rng_seed": seed + 1,
        "num_clients": num_clients,
        "batch_size": batch_size,
        "num_classes": num_classes,
        "train_samples": int(len(labels)),
        "alphas": {},
    }
    for alpha in alphas:
        # FedCSL_All.train() seeds NumPy with seed+1 before the loader/split.
        np.random.seed(seed + 1)
        idcs = dirichlet_split_noniid(labels, alpha=alpha, n_clients=num_clients)
        result["alphas"][str(alpha)] = summarise_partition(labels, idcs, num_classes, batch_size)
    return result


def write_markdown(payload: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Dirichlet partition audit",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "The production splitter was replayed with `np.random.seed(seed+1)`, matching `FedCSL_All.train()`.",
        "`duplicate sample` means the same training row is present on two or more clients; this is possible in the production minimum-size repair path.",
        "",
        "| Dataset | alpha | n | sizes | min | <batch | duplicates | missing | mean dom. frac. | NMI |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset_result in payload["datasets"]:
        for alpha in payload["alphas"]:
            item = dataset_result["alphas"][str(alpha)]
            sizes = ",".join(str(v) for v in item["client_sizes"])
            lines.append(
                f"| {dataset_result['dataset']} | {float(alpha):g} | {item['n_samples']} | {sizes} | "
                f"{item['min_client_size']} | {item['below_batch_size_clients']} | "
                f"{item['cross_client_duplicate_sample_count']} | {item['missing_sample_count']} | "
                f"{item['mean_dominant_class_fraction']:.4f} | {item['client_label_nmi']:.4f} |"
            )
    lines.extend([
        "",
        "## Interpretation checklist",
        "",
        "- Non-zero `missing` or `duplicates` means the partition is not a clean disjoint partition.",
        "- NMI should decline as alpha rises; near-IID alpha=10 should have the lowest NMI.",
        "- Many clients below batch size indicate that InfoNCE batch composition is changing with alpha, even when labels are ignored by the objective.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "updated_at": now(),
        "seed": args.seed,
        "alphas": [str(a) for a in args.alphas],
        "datasets": [],
    }
    for dataset in args.datasets:
        print(f"[audit] {dataset}", flush=True)
        payload["datasets"].append(
            audit(dataset, args.alphas, args.seed, args.num_clients, args.batch_size)
        )

    json_path = args.out_dir / "audit.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, json_path)
    write_markdown(payload, args.out_dir / "audit.md")
    print(f"[audit] wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
