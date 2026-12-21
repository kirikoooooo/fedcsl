#!/usr/bin/env python3
"""End-to-end supervised FedAvg with a reduced shapelet capacity.

The capacity sweep freezes random shapelet features and trains only a head.
This queue reduces the encoder itself to 24 features (2 scales x 12) so we can
verify that the heterogeneity signal survives when the full encoder and
classifier are trained federatedly.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_p_low_capacity_e2e"
FINAL_RE = re.compile(r"training done in ([0-9.]+)s, best round=(-?\d+) best_acc=([0-9.]+)")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def parse_log(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"complete": False}
    final = FINAL_RE.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not final:
        return {"complete": False}
    elapsed, best_round, best_acc = final[-1]
    return {
        "complete": True,
        "elapsed_seconds": float(elapsed),
        "best_round": int(best_round),
        "test_acc": float(best_acc),
    }


def run_job(
    dataset: str,
    alpha: float,
    seed: int,
    *,
    scales: int,
    per_scale: int,
    rounds: int,
    local_epochs: int,
) -> Dict[str, Any]:
    feature_dim = scales * per_scale
    stem = f"{dataset}_f{feature_dim}_e{local_epochs}_a{alpha:g}_s{seed}"
    log_path = OUT_DIR / "logs" / f"{stem}.log"
    result_path = OUT_DIR / "results" / f"{stem}.json"
    cached = parse_log(log_path)
    if cached.get("complete"):
        cached.update({
            "dataset": dataset,
            "features": feature_dim,
            "local_epochs": int(local_epochs),
            "alpha": alpha,
            "seed": seed,
        })
        return cached

    log_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    description = f"lowcap_e2e_{dataset}_f{feature_dim}_e{local_epochs}_a{alpha:g}_s{seed}"
    cmd = [
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(ROOT / "config/diagnosis_fedavg_sup_e5.yml"),
        "--algo", "fedavg_sup",
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--num-epoch", str(local_epochs),
        "--dirichlet-alpha", f"{alpha:g}",
        "--seed", str(seed),
        "--batch-size", "32",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "1",
        "--shapelet-scales", str(scales),
        "--shapelets-per-scale", str(per_scale),
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", description,
    ]
    print(f"[lowcap] start {stem}", flush=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LC_ALL": "C", "PYTHONUNBUFFERED": "1"},
        )
    result = parse_log(log_path)
    result.update({
        "dataset": dataset,
        "features": feature_dim,
        "local_epochs": int(local_epochs),
        "alpha": float(alpha),
        "seed": int(seed),
        "return_code": int(proc.returncode),
        "wall_seconds": round(time.time() - t0, 1),
        "log": str(log_path.relative_to(ROOT)),
    })
    atomic_json(result_path, result)
    print(f"[lowcap] end {stem} complete={result.get('complete')} acc={result.get('test_acc')}", flush=True)
    return result


def write_summary() -> None:
    rows: List[Dict[str, Any]] = []
    for path in sorted((OUT_DIR / "results").glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("complete") and row.get("test_acc") is not None:
            rows.append(row)
    groups: Dict[tuple, List[float]] = {}
    for row in rows:
        groups.setdefault(
            (row["dataset"], row["features"], int(row.get("local_epochs", 5)), row["alpha"]),
            [],
        ).append(float(row["test_acc"]))
    lines = [
        "# End-to-end supervised FedAvg with reduced shapelet capacity",
        "",
        f"Updated: {now()}",
        "",
        "FedAvg-CE, 20 rounds, K=10, reduced shapelet capacity (12 or 24 features), final-round full-label RBF-SVM.",
        "",
        "| Dataset | Features | E | alpha | Test acc (mean ± std) | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (dataset, features, local_epochs, alpha), values in sorted(groups.items()):
        mean = sum(values) / len(values)
        std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        lines.append(
            f"| {dataset} | {features} | {local_epochs} | {alpha:g} | "
            f"{mean:.4f} ± {std:.4f} | {len(values)} |"
        )
    lines.extend([
        "",
        "Gaps are alpha=0.05 minus alpha=10 within a dataset/capacity. Negative means heterogeneity hurts.",
        "",
    ])
    (OUT_DIR / "summary.md").parent.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(OUT_DIR / "summary.json", {"updated_at": now(), "rows": rows})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["Epilepsy", "RacketSports"])
    parser.add_argument("--scales", type=int, default=2)
    parser.add_argument("--per-scale", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    args = parser.parse_args()
    datasets = args.datasets or ["Epilepsy", "RacketSports"]
    for dataset in datasets:
        for seed in (42, 1, 2):
            for alpha in (0.05, 0.1, 10.0):
                run_job(
                    dataset,
                    alpha,
                    seed,
                    scales=args.scales,
                    per_scale=args.per_scale,
                    rounds=args.rounds,
                    local_epochs=args.local_epochs,
                )
                write_summary()
    write_summary()


if __name__ == "__main__":
    main()
