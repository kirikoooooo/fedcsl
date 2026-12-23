#!/usr/bin/env python3
"""Evaluate the aggregated classifier of supervised FedAvg directly.

The official protocol discards the federated classifier and refits an SVM /
linear head on the full centralized training set.  This script keeps the
aggregated classifier, which is the standard FedAvg evaluation and is much
more sensitive to client-label heterogeneity.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from algo.baseline_model import ShapeletClassifier  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_e_global_head"
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def find_checkpoint(dataset: str, method: str, epochs: int, alpha: float, seed: int) -> Path | None:
    pattern = (
        f"*diag_{method}__{dataset}__e{epochs}__a{alpha:g}__s{seed}_"
        f"{dataset}_model.pt"
    )
    paths = sorted((ROOT / "checkpoint" / dataset).glob(pattern), key=lambda p: p.stat().st_mtime_ns)
    return paths[-1] if paths else None


def load_int_labels(dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train, y_train, X_test, y_test = TSC_multivariate_data_loader(
        str(ROOT / "Multivariate_ts"), dataset
    )
    return (
        z_normalize(X_train).astype(np.float32),
        np.asarray(y_train, dtype=np.int64),
        z_normalize(X_test).astype(np.float32),
        np.asarray(y_test, dtype=np.int64),
    )


def accuracy(model, X: np.ndarray, y: np.ndarray) -> float:
    x = torch.as_tensor(X, dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for chunk in torch.split(x, 128):
            preds.append(model(chunk).argmax(dim=1).cpu())
    return float((torch.cat(preds).numpy() == y).mean())


def evaluate(dataset: str, method: str, epochs: int, alpha: float, seed: int) -> Dict[str, Any] | None:
    checkpoint = find_checkpoint(dataset, method, epochs, alpha, seed)
    if checkpoint is None:
        return None
    X_train, y_train, X_test, y_test = load_int_labels(dataset)
    n_channels = int(X_train.shape[1])
    len_ts = int(X_train.shape[2])
    num_classes = int(np.unique(y_train).size)
    shapelets_size_and_len = {
        int(i): 40
        for i in np.linspace(
            min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int
        )
    }
    model = ShapeletClassifier(
        shapelets_size_and_len=shapelets_size_and_len,
        in_channels=n_channels,
        num_classes=num_classes,
        dist_measure="mix",
        to_cuda=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return {
        "dataset": dataset,
        "method": method,
        "local_epochs": epochs,
        "alpha": alpha,
        "seed": seed,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "train_acc": accuracy(model, X_train, y_train),
        "test_acc": accuracy(model, X_test, y_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Epilepsy")
    parser.add_argument("--methods", nargs="+", default=["fedavg_sup_e1", "fedavg_sup_e5", "fedavg_sup_e20"])
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for method in args.methods:
        epochs = int(method.rsplit("_e", 1)[-1])
        for alpha in args.alphas:
            item = evaluate(args.dataset, method, epochs, alpha, args.seed)
            if item is not None:
                rows.append(item)
                print(f"[global-head] {method} a={alpha:g}: {item['test_acc']:.4f}", flush=True)
    payload = {"updated_at": now(), "rows": rows}
    json_path = args.out_dir / "summary.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, json_path)

    lines = [
        "# Supervised FedAvg: aggregated classifier evaluation",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Unlike the official SVM/linear-probe protocol, this keeps the classifier learned during federated training.",
        "",
        "| Method | local epochs | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_pair = {(r["method"], float(r["alpha"])): r["test_acc"] for r in rows}
    for method in args.methods:
        epochs = int(method.rsplit("_e", 1)[-1])
        cells = [f"{by_pair[(method, a)]:.4f}" if (method, a) in by_pair else "-" for a in ALPHAS]
        lines.append(f"| {method} | {epochs} | " + " | ".join(cells) + " |")
    lines.append("")
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[global-head] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
