#!/usr/bin/env python3
"""Measure the downstream accuracy of an untrained shapelet encoder.

If a random encoder is already as good as a federated-trained encoder, the
reported alpha curve cannot be used as evidence about representation quality:
the random shapelet feature map plus downstream classifier is saturating the
small benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_checkpoint_protocols import (  # noqa: E402
    CONFIG_PATH,
    extract_features,
    find_checkpoints,
    linear_probe_ratio,
    load_dataset,
    make_model,
    sha256,
    svm_full,
)


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_d_random_encoder"
DEFAULT_DATASETS = (
    "Epilepsy",
    "Heartbeat",
    "BasicMotions",
    "StandWalkJump",
    "RacketSports",
    "NATOPS",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def evaluate_encoder(dataset: str, config: Dict[str, Any], checkpoint: Path | None, seed: int, seed_count: int) -> Dict[str, Any]:
    X, y, X_test, y_test, num_classes = load_dataset(dataset)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, _ = make_model(dataset, X, num_classes, config)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {key[len("encoder."):]: value for key, value in state.items() if key.startswith("encoder.")}
        model.model.load_state_dict(state, strict=False)
    model.model.eval()
    train_features = extract_features(model, X, batch_size=32)
    test_features = extract_features(model, X_test, batch_size=32)
    scaler = RobustScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    return {
        "seed": seed,
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": None if checkpoint is None else sha256(checkpoint),
        "svm_full": svm_full(train_features, y, test_features, y_test),
        "linear_1pct": linear_probe_ratio(train_features, test_features, y, y_test, ratio=0.01, seeds=seed_count),
        "linear_100pct": linear_probe_ratio(train_features, test_features, y, y_test, ratio=1.0, seeds=min(3, seed_count)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--random-seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--probe-seeds", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload: Dict[str, Any] = {"updated_at": now(), "results": []}
    for dataset in args.datasets:
        print(f"[random-baseline] {dataset}", flush=True)
        checkpoints = find_checkpoints(dataset, 0.1)
        trained_path = checkpoints.get("best") or checkpoints.get("final")
        item = {"dataset": dataset, "random": [], "trained": None}
        for seed in args.random_seeds:
            item["random"].append(evaluate_encoder(dataset, config, None, seed, args.probe_seeds))
        if trained_path is not None:
            item["trained"] = evaluate_encoder(dataset, config, trained_path, 42, args.probe_seeds)
        payload["results"].append(item)
        json_path = args.out_dir / "summary.json"
        tmp = json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, json_path)

    lines = [
        "# Random-encoder downstream baseline",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "The random encoder has the exact production shapelet architecture but no federated training.",
        "It is compared with the saved alpha=0.1 FedAvg checkpoint under identical downstream heads.",
        "",
        "| Dataset | Encoder | SVM-full | linear-1% | linear-100% |",
        "|---|---|---:|---:|---:|",
    ]
    for item in payload["results"]:
        rand_svm = float(np.mean([r["svm_full"]["test_acc"] for r in item["random"]]))
        rand_lin1 = float(np.mean([r["linear_1pct"]["mean"] for r in item["random"]]))
        rand_lin100 = float(np.mean([r["linear_100pct"]["mean"] for r in item["random"]]))
        lines.append(f"| {item['dataset']} | random (3 seeds) | {rand_svm:.4f} | {rand_lin1:.4f} | {rand_lin100:.4f} |")
        trained = item["trained"]
        if trained:
            lines.append(
                f"| {item['dataset']} | FedAvg a=0.1 | {trained['svm_full']['test_acc']:.4f} | "
                f"{trained['linear_1pct']['mean']:.4f} | {trained['linear_100pct']['mean']:.4f} |"
            )
    lines.extend([
        "",
        "A random score near or above the trained score means the reported curve is dominated by the random feature map plus the downstream classifier, not by federated representation learning.",
        "",
    ])
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[random-baseline] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
