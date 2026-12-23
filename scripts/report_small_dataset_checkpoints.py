#!/usr/bin/env python3
"""Report native-head and central-probe metrics for diagnostic checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml
import numpy as np
import torch
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_checkpoint_protocols import extract_features, load_dataset, make_model  # noqa: E402
from evaluate_downstream_robustness import evaluate_protocols, metrics  # noqa: E402
from algo.baseline_model import ShapeletClassifier  # noqa: E402
from utils import get_label_dict  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_l_small_datasets"
METHOD_RE = re.compile(r"(fedavg_sup_e5_join30|fedavg_sup_e20_join30|fedavg_sup_e5|fedavg_sup_e20|fedavg_ssl_e5)__([A-Za-z0-9_-]+)__e([0-9]+)__a([0-9.]+)__(?:b[0-9]+__)?s([0-9]+)_")
PROTOCOLS = ("native_federated_head", "svm_train_acc_c", "linear_svm_cv")
torch.set_num_threads(1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_checkpoint(path: Path, dataset: str) -> Dict[str, Any] | None:
    match = METHOD_RE.search(path.name)
    if not match or match.group(2) != dataset:
        return None
    method, _, epochs, alpha, seed = match.groups()
    return {
        "checkpoint": path,
        "method": method,
        "dataset": dataset,
        "local_epochs": int(epochs),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def evaluate_loaded(
    dataset: str,
    path: Path,
    config: Dict[str, Any],
    loaded: tuple,
) -> Dict[str, Any]:
    x_train, y_train, x_test, y_test, num_classes = loaded
    torch.manual_seed(42)
    np.random.seed(42)
    model, _ = make_model(dataset, x_train, num_classes, config)
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder_state = state
    if any(key.startswith("encoder.") for key in state):
        encoder_state = {
            key[len("encoder."):]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
    model.model.load_state_dict(encoder_state, strict=True)
    model.model.eval()
    train_features = extract_features(model, x_train, batch_size=32)
    test_features = extract_features(model, x_test, batch_size=32)
    scaler = RobustScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    result = {"protocols": evaluate_protocols(train_features, y_train, test_features, y_test)}
    if any(key.startswith("classifier.") for key in state):
        native = ShapeletClassifier(
            shapelets_size_and_len={
                int(i): 40
                for i in np.linspace(
                    min(128, max(3, int(0.1 * x_train.shape[2]))),
                    int(0.8 * x_train.shape[2]),
                    8,
                    dtype=int,
                )
            },
            in_channels=int(x_train.shape[1]),
            num_classes=int(num_classes),
            dist_measure=config["model"]["params"].get("dist_measure", "mix"),
            to_cuda=False,
        )
        native.load_state_dict(state, strict=True)
        native.eval()
        with torch.no_grad():
            predictions = native(torch.as_tensor(x_test, dtype=torch.float32)).argmax(1).numpy()
        label_map = get_label_dict(
            str(ROOT / "Multivariate_ts" / dataset / f"{dataset}_TRAIN.ts")
        )
        label_map = {str(key).lower(): int(value) for key, value in label_map.items()}
        y_test_enc = np.asarray([int(label_map[str(value).lower()]) for value in y_test])
        result["protocols"]["native_federated_head"] = {
            "params": {},
            **metrics(y_test_enc, predictions),
        }
    return result


def write_outputs(rows: List[Dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged: Dict[tuple, Dict[str, Any]] = {}
    json_path = OUT_DIR / "checkpoint_metrics.json"
    if json_path.is_file():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8")).get("results", [])
        except (OSError, json.JSONDecodeError):
            existing = []
        for row in existing:
            merged[(row["dataset"], row["method"], row["alpha"], row["seed"])] = row
    for row in rows:
        merged[(row["dataset"], row["method"], row["alpha"], row["seed"])] = row
    rows = sorted(merged.values(), key=lambda item: (item["dataset"], item["method"], item["alpha"], item["seed"]))
    (OUT_DIR / "checkpoint_metrics.json").write_text(
        json.dumps({"updated_at": now(), "results": rows}, indent=2), encoding="utf-8"
    )
    lines = [
        "# Small-dataset checkpoint metrics",
        "",
        f"Updated: {now()}",
        "",
        "All rows use the same final checkpoint. `native` is the federated classifier head;",
        "`svm` is the production full-label probe; `linear` is a CV-selected linear SVM.",
        "",
        "| Dataset | Method | alpha | seed | native acc | native macro-F1 | native bal. acc | svm acc | linear-SVM acc | logreg acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        native = row.get("native", {})
        svm = row.get("svm", {})
        linear = row.get("linear", {})
        logreg = row.get("logreg", {})

        def acc(value: Dict[str, Any]) -> str:
            return f"{float(value['accuracy']):.4f}" if value else "-"

        def metric(value: Dict[str, Any], key: str) -> str:
            return f"{float(value[key]):.4f}" if value else "-"

        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['alpha']:g} | {row['seed']} | "
            f"{acc(native)} | {metric(native, 'macro_f1')} | {metric(native, 'balanced_accuracy')} | "
            f"{acc(svm)} | {acc(linear)} | {acc(logreg)} |"
        )
    lines.extend([
        "",
        "## Seed aggregate",
        "",
        "| Dataset | Method | alpha | n | native acc | native macro-F1 | svm acc | linear-SVM acc | logreg acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["method"], row["alpha"]), []).append(row)
    for (dataset, method, alpha), items in sorted(groups.items()):
        def mean_std(key: str, field: str = "accuracy") -> str:
            values = [float(item[key][field]) for item in items if item.get(key)]
            if not values:
                return "-"
            return f"{np.mean(values):.4f} ± {np.std(values):.4f}"

        lines.append(
            f"| {dataset} | {method} | {alpha:g} | {len(items)} | "
            f"{mean_std('native')} | {mean_std('native', 'macro_f1')} | "
            f"{mean_std('svm')} | {mean_std('linear')} | {mean_std('logreg')} |"
        )
    lines.append("")
    (OUT_DIR / "checkpoint_metrics.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Heartbeat", "RacketSports"])
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--alphas", nargs="+", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config/diagnosis_fedavg_sup_e5.yml").read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        loaded = load_dataset(dataset)
        candidates = []
        for path in (ROOT / "checkpoint" / dataset).glob(f"*_{dataset}_model.pt"):
            parsed = parse_checkpoint(path, dataset)
            if parsed is None:
                continue
            if args.methods and parsed["method"] not in args.methods:
                continue
            if args.alphas and not any(abs(parsed["alpha"] - alpha) < 1e-9 for alpha in args.alphas):
                continue
            if args.seeds and parsed["seed"] not in args.seeds:
                continue
            candidates.append(parsed)
        latest: Dict[tuple, Dict[str, Any]] = {}
        for item in candidates:
            key = (item["method"], item["alpha"], item["seed"])
            if key not in latest or item["checkpoint"].stat().st_mtime_ns > latest[key]["checkpoint"].stat().st_mtime_ns:
                latest[key] = item
        for key in sorted(latest):
            item = latest[key]
            print(f"[checkpoint] {dataset} {item['method']} alpha={item['alpha']:g} seed={item['seed']}", flush=True)
            result = evaluate_loaded(dataset, item["checkpoint"], config, loaded)
            protocols = result["protocols"]
            row = {
                "dataset": dataset,
                "method": item["method"],
                "local_epochs": item["local_epochs"],
                "alpha": item["alpha"],
                "seed": item["seed"],
                "checkpoint": str(item["checkpoint"].relative_to(ROOT)),
                "native": protocols.get("native_federated_head"),
                "svm": protocols.get("svm_train_acc_c"),
                "linear": protocols.get("linear_svm_cv"),
                "logreg": protocols.get("logreg_cv"),
            }
            rows.append(row)
            write_outputs(rows)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
