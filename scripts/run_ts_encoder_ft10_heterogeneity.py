#!/usr/bin/env python3
"""Evaluate the federated SSL encoders with only 10% downstream labels.

Only self-supervised checkpoints are used: supervised PatchTST is intentionally
skipped. The encoder is frozen and a standardized logistic-regression head is
trained on a class-stratified 10% subset of the federated training split. Each
checkpoint is evaluated with three independent label subsets.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_federated_supervised_ts_heterogeneity import load_dataset  # noqa: E402
from scripts.run_federated_ts_encoder_heterogeneity import build_model  # noqa: E402


DEFAULT_BASE = (
    ROOT
    / "task_logs/heterogeneity_diagnosis/runs/phase_x_ts_encoder_heterogeneity"
)
DEFAULT_METHODS = ("patchtst_ssl", "ts2vec_ssl")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def extract_features(encoder: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    encoder.eval()
    with torch.no_grad():
        return np.asarray(
            encoder.transform(x, normalize=False, result_type="numpy"), dtype=np.float32
        )


def stratified_fraction(
    labels: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        count = max(1, int(round(fraction * len(indices))))
        selected.extend(int(value) for value in rng.choice(indices, count, replace=False))
    return np.asarray(sorted(selected), dtype=np.int64)


def train_and_evaluate(
    train_features: np.ndarray,
    test_features: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    fraction: float,
    label_seed: int,
) -> Dict[str, Any]:
    indices = stratified_fraction(y_train, fraction, label_seed)
    scaler = StandardScaler()
    selected_features = scaler.fit_transform(train_features[indices])
    selected_test = scaler.transform(test_features)
    classifier = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        multi_class="auto",
        random_state=label_seed,
    )
    with contextlib.redirect_stderr(io.StringIO()):
        classifier.fit(selected_features, y_train[indices])
    prediction = classifier.predict(selected_test)
    return {
        "label_seed": int(label_seed),
        "fraction": float(fraction),
        "num_labeled_samples": int(len(indices)),
        "train_accuracy": float(accuracy_score(y_train[indices], classifier.predict(selected_features))),
        "test_accuracy": float(accuracy_score(y_test, prediction)),
        "test_macro_f1": float(f1_score(y_test, prediction, average="macro", zero_division=0)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
    }


def checkpoint_files(checkpoint_dir: Path, methods: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for method in methods:
        files.extend(sorted(checkpoint_dir.glob(f"*/{method}/join*/r*/**/*.pt")))
    return sorted(files)


def summarize(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    atomic_json(out_dir / "summary.json", rows)
    fields = [
        "dataset",
        "method",
        "partition",
        "alpha",
        "checkpoint_seed",
        "label_seed",
        "label_fraction",
        "num_labeled_samples",
        "test_accuracy",
        "test_macro_f1",
        "test_balanced_accuracy",
        "full_label_probe_accuracy",
        "full_minus_ft10",
        "checkpoint",
    ]
    atomic_csv(out_dir / "summary.csv", rows, fields)

    partitions = ["iid", "alpha=0.05", "alpha=0.1", "alpha=0.3", "alpha=1", "alpha=10"]
    grouped: Dict[tuple, Dict[str, List[Dict[str, Any]]]] = {}
    for row in rows:
        key = (row["dataset"], row["method"])
        grouped.setdefault(key, {}).setdefault(row["partition"], []).append(row)
    wide_rows: List[Dict[str, Any]] = []
    for (dataset, method), by_partition in sorted(grouped.items()):
        wide: Dict[str, Any] = {"dataset": dataset, "method": method}
        for partition in partitions:
            values = [item["test_accuracy"] for item in by_partition.get(partition, [])]
            wide[partition] = float(np.mean(values)) if values else float("nan")
            wide[f"{partition}_std"] = float(np.std(values)) if values else float("nan")
        wide_rows.append(wide)
    wide_fields = ["dataset", "method"]
    for partition in partitions:
        wide_fields.extend([partition, f"{partition}_std"])
    atomic_csv(out_dir / "summary_wide.csv", wide_rows, wide_fields)

    lines = [
        "# 10% downstream-label evaluation of federated SSL encoders",
        "",
        "The encoder is frozen. A standardized logistic-regression head is trained",
        "on a class-stratified 10% subset of the federated training split and tested",
        "on the clean test split. Each checkpoint has three independent label subsets.",
        "Supervised PatchTST is intentionally excluded.",
        "",
        "## Mean accuracy over 3 checkpoints x 3 label subsets",
        "",
        "| Dataset | Method | " + " | ".join(partitions) + " |",
        "|---|---|" + "---:|" * len(partitions),
    ]
    for row in wide_rows:
        values = " | ".join(f"{row[partition]:.4f}" for partition in partitions)
        lines.append(f"| {row['dataset']} | {row['method']} | {values} |")

    lines.extend(
        [
            "",
            "## Full-label frozen probe minus 10% probe",
            "",
            "Positive values indicate the label-efficiency cost at 10% labels.",
            "",
            "| Dataset | Method | IID | a=0.05 | a=0.1 | a=0.3 | a=1 | a=10 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in wide_rows:
        gains = []
        for partition in partitions:
            values = [
                item["full_minus_ft10"]
                for item in grouped[(row["dataset"], row["method"])].get(partition, [])
                if item["full_minus_ft10"] is not None
            ]
            gains.append(float(np.mean(values)) if values else float("nan"))
        lines.append(
            f"| {row['dataset']} | {row['method']} | "
            + " | ".join(f"{value:+.4f}" if np.isfinite(value) else "NA" for value in gains)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Per-run results",
            "",
            "| Dataset | Method | Partition | Checkpoint seed | Label seed | Labeled n | Accuracy | Macro-F1 | Full-label acc |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda item: (item["dataset"], item["method"], item["partition"], item["checkpoint_seed"], item["label_seed"])):
        full = row["full_label_probe_accuracy"]
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['partition']} | "
            f"{row['checkpoint_seed']} | {row['label_seed']} | {row['num_labeled_samples']} | "
            f"{row['test_accuracy']:.4f} | {row['test_macro_f1']:.4f} | "
            f"{full:.4f} |" if full is not None else
            f"| {row['dataset']} | {row['method']} | {row['partition']} | "
            f"{row['checkpoint_seed']} | {row['label_seed']} | {row['num_labeled_samples']} | "
            f"{row['test_accuracy']:.4f} | {row['test_macro_f1']:.4f} | NA |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--label-seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    checkpoint_dir = (args.checkpoint_dir or args.base_dir / "checkpoints").resolve()
    out_dir = (args.out_dir or args.base_dir / "ft10").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = checkpoint_files(checkpoint_dir, args.methods)
    if not files:
        raise FileNotFoundError(f"no checkpoints under {checkpoint_dir}")

    data_cache: Dict[str, tuple] = {}
    rows: List[Dict[str, Any]] = []
    for index, path in enumerate(files, 1):
        payload = torch.load(path, map_location="cpu")
        dataset = str(payload["dataset"])
        method = str(payload["method"])
        if method not in args.methods:
            continue
        if dataset not in data_cache:
            data_cache[dataset] = load_dataset(dataset)
        x_train, y_train, x_test, y_test = data_cache[dataset]
        encoder = build_model(
            method,
            channels=x_train.shape[1],
            seq_len=x_train.shape[2],
            classes=int(y_train.max()) + 1,
        )
        encoder.load_state_dict(payload["encoder_state_dict"])
        encoder.eval()
        train_features = extract_features(encoder, x_train)
        test_features = extract_features(encoder, x_test)

        full_probe = None
        result_path = path.with_suffix(".json").parent.parent.parent.parent / (
            f"{'iid' if payload['partition'] == 'iid' else 'a' + format(float(payload['alpha']), 'g')}_s{payload['seed']}.json"
        )
        result_path = (
            args.base_dir.resolve()
            / "runs"
            / dataset
            / method
            / f"join{float(payload['join_ratio']):g}"
            / f"r{int(payload['rounds'])}_e{int(payload['local_epochs'])}"
            / f"{'iid' if payload['partition'] == 'iid' else 'a' + format(float(payload['alpha']), 'g')}_s{payload['seed']}.json"
        )
        if result_path.is_file():
            try:
                full_probe = float(json.loads(result_path.read_text())["probe_accuracy"])
            except Exception:
                full_probe = None
        for label_seed in args.label_seeds:
            metrics = train_and_evaluate(
                train_features,
                test_features,
                y_train,
                y_test,
                fraction=args.fraction,
                label_seed=label_seed,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "partition": payload["partition"],
                    "alpha": payload["alpha"],
                    "checkpoint_seed": int(payload["seed"]),
                    **metrics,
                    "full_label_probe_accuracy": full_probe,
                    "full_minus_ft10": (
                        full_probe - metrics["test_accuracy"]
                        if full_probe is not None
                        else None
                    ),
                    "checkpoint": str(path.relative_to(ROOT)),
                }
            )
        summarize(rows, out_dir)
        print(
            f"[{index}/{len(files)}] {dataset}/{method}/{payload['partition']}/"
            f"s{payload['seed']} ft10_mean="
            f"{np.mean([item['test_accuracy'] for item in rows[-len(args.label_seeds):]]):.4f}",
            flush=True,
        )
    summarize(rows, out_dir)
    print(f"finished: {len(rows)} rows -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
