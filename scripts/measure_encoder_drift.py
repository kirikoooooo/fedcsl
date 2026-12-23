#!/usr/bin/env python3
"""Measure how far federated training moves the shapelet encoder from init.

For each checkpoint we report the relative parameter L2 change and linear CKA
between initial and trained features.  A CKA near one means the downstream
classifier sees almost the same representation as the random encoder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_checkpoint_protocols import CONFIG_PATH, extract_features, load_dataset, make_model  # noqa: E402
from evaluate_downstream_robustness import find_diagnostic_checkpoint  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_j_encoder_drift"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xy = np.linalg.norm(x.T @ y, ord="fro") ** 2
    xx = np.linalg.norm(x.T @ x, ord="fro")
    yy = np.linalg.norm(y.T @ y, ord="fro")
    return float(xy / max(xx * yy, 1e-12))


def encoder_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(key.startswith("encoder.") for key in state):
        return {
            key[len("encoder."):]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
    return state


def relative_delta(base: Dict[str, torch.Tensor], state: Dict[str, torch.Tensor]) -> float:
    keys = [key for key in base if key in state]
    numerator = sum(float((state[key].float() - base[key].float()).pow(2).sum()) for key in keys)
    denominator = sum(float(base[key].float().pow(2).sum()) for key in keys)
    return float(np.sqrt(numerator / max(denominator, 1e-12)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Epilepsy")
    parser.add_argument("--methods", nargs="+", default=["fedavg_sup_e1", "fedavg_sup_e5", "fedavg_sup_e20"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.3, 0.5, 1.0, 10.0])
    parser.add_argument("--init-seed", type=int, default=44)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    x_train, _, _, _, num_classes = load_dataset(args.dataset)
    torch.manual_seed(args.init_seed)
    np.random.seed(args.init_seed)
    initial, _ = make_model(args.dataset, x_train, num_classes, config)
    initial.model.eval()
    initial_features = extract_features(initial, x_train, batch_size=32)
    initial_state = initial.model.state_dict()

    rows: List[Dict[str, Any]] = []
    for method in args.methods:
        for alpha in args.alphas:
            path = find_diagnostic_checkpoint(args.dataset, method, alpha)
            if path is None:
                continue
            raw_state = torch.load(path, map_location="cpu", weights_only=True)
            state = encoder_state(raw_state)
            model, _ = make_model(args.dataset, x_train, num_classes, config)
            model.model.load_state_dict(state, strict=False)
            model.model.eval()
            features = extract_features(model, x_train, batch_size=32)
            row = {
                "dataset": args.dataset,
                "method": method,
                "alpha": float(alpha),
                "checkpoint": str(path.relative_to(ROOT)),
                "relative_parameter_delta": relative_delta(initial_state, state),
                "linear_cka_vs_init": linear_cka(initial_features, features),
            }
            rows.append(row)
            print(
                f"[drift] {method} a={alpha:g} rel={row['relative_parameter_delta']:.5f} "
                f"cka={row['linear_cka_vs_init']:.5f}",
                flush=True,
            )

    payload = {"updated_at": now(), "init_seed": args.init_seed, "rows": rows}
    json_path = args.out_dir / "summary.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, json_path)
    lines = [
        "# Encoder drift from random initialization",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "`rel. param delta` is the Frobenius norm of encoder parameter change divided by the initial norm.",
        "`CKA` is linear CKA between initial and trained training-set features.",
        "",
        "| Dataset | Method | alpha | Rel. param delta | CKA vs init |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['alpha']:g} | "
            f"{row['relative_parameter_delta']:.5f} | {row['linear_cka_vs_init']:.5f} |"
        )
    lines.extend([
        "",
        "A tiny parameter delta together with CKA near one means the downstream classifier is mostly operating on the random shapelet feature map.",
        "",
    ])
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[drift] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
