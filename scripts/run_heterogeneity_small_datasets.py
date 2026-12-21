#!/usr/bin/env python3
"""Small-dataset replication for the flat-heterogeneity-curve diagnosis.

This queue runs independently of the original Epilepsy Phase-C queue.  It is
resumable: a job whose log already contains a terminal accuracy line is skipped.

The design isolates four hypotheses:
  1. supervised CE FedAvg vs label-agnostic local InfoNCE FedAvg;
  2. full participation vs 30% client participation;
  3. batch size 32 vs 8 on clients that are smaller than a batch;
  4. two additional small UEA datasets besides Epilepsy (Heartbeat,
     RacketSports, BasicMotions).

Outputs:
  task_logs/heterogeneity_diagnosis/runs/phase_l_small_datasets/
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_l_small_datasets"
LOG_PATH = OUT_DIR / "orchestrator.log"

FINAL_RE = re.compile(r"training done in ([0-9.]+)s, best round=(-?\d+) best_acc=([0-9.]+)")
LEGACY_FINAL_RE = re.compile(r"best round is (-?\d+), acc is ([0-9.]+)")
TRAIN_ROUND_RE = re.compile(r"train_acc=([0-9.]+) test_acc=([0-9.]+)")
LEGACY_ROUND_RE = re.compile(r"Classification: train=([0-9.]+) test=([0-9.]+) round=(-?\d+)")


@dataclass(frozen=True)
class Job:
    dataset: str
    method: str
    algo: str
    config_name: str
    local_epochs: int
    alpha: float
    seed: int = 42
    batch_size: int = 32

    @property
    def key(self) -> str:
        return (
            f"{self.method}__{self.dataset}__e{self.local_epochs}"
            f"__a{self.alpha:g}__b{self.batch_size}__s{self.seed}"
        )

    @property
    def log_path(self) -> Path:
        return OUT_DIR / self.dataset / self.method / f"a{self.alpha:g}_s{self.seed}.log"

    @property
    def result_path(self) -> Path:
        return OUT_DIR / self.dataset / self.method / f"a{self.alpha:g}_s{self.seed}.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def parse_log(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"complete": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    final = FINAL_RE.findall(text)
    legacy_final = LEGACY_FINAL_RE.findall(text)
    rounds = TRAIN_ROUND_RE.findall(text)
    legacy_rounds = LEGACY_ROUND_RE.findall(text)
    if final:
        elapsed, best_round, best_acc = final[-1]
    elif legacy_final:
        best_round, best_acc = legacy_final[-1]
        elapsed = None
    else:
        return {"complete": False, "tail": "\n".join(text.splitlines()[-8:])}
    if rounds:
        train_acc, test_acc = rounds[-1]
    elif legacy_rounds:
        train_acc, test_acc, _ = legacy_rounds[-1]
    else:
        train_acc = test_acc = None
    return {
        "complete": True,
        "elapsed_seconds": float(elapsed) if elapsed is not None else None,
        "best_round": int(best_round),
        "best_acc": float(best_acc),
        "train_acc": float(train_acc) if train_acc is not None else None,
        "test_acc": float(test_acc) if test_acc is not None else None,
    }


def build_jobs() -> List[Job]:
    jobs: List[Job] = []
    datasets = (
        "Heartbeat",
        "RacketSports",
        "EthanolConcentration",
        "FingerMovements",
        "BasicMotions",
    )
    endpoints = (0.05, 10.0)
    short_alphas = (0.05, 10.0, 0.1)
    late_alphas = (0.1, 1.0)

    # Stage 1: supervised endpoint contrast across all datasets.  This avoids
    # spending hours on one dataset before knowing whether its random-feature
    # score is saturated.
    for dataset in datasets:
        for alpha in endpoints:
            jobs.append(Job(dataset, "fedavg_sup_e5", "fedavg_sup", "diagnosis_fedavg_sup_e5.yml", 5, alpha))
            jobs.append(Job(dataset, "fedavg_sup_e5_join30", "fedavg_sup", "diagnosis_fedavg_sup_e5_join30.yml", 5, alpha))

    # Seed replication for the native-head collapse seen with strong label
    # skew and 30% participation on Heartbeat.
    for seed in (1, 2):
        for alpha in endpoints:
            jobs.append(Job(
                "Heartbeat", "fedavg_sup_e5_join30", "fedavg_sup",
                "diagnosis_fedavg_sup_e5_join30.yml", 5, alpha, seed=seed,
            ))

    # Stage 2: label-agnostic local InfoNCE endpoints.
    for dataset in datasets:
        for alpha in short_alphas:
            jobs.append(Job(dataset, "fedavg_ssl_e5", "fedavg", "diagnosis_fedavg_ssl_e5.yml", 5, alpha))

    # Stage 3: stronger local drift + partial participation.
    for dataset in datasets:
        for alpha in endpoints:
            jobs.append(Job(dataset, "fedavg_sup_e20", "fedavg_sup", "diagnosis_fedavg_sup_e20.yml", 20, alpha))
            jobs.append(Job(dataset, "fedavg_sup_e20_join30", "fedavg_sup", "diagnosis_fedavg_sup_e20_join30.yml", 20, alpha, batch_size=8))

    # Stage 4: fill intermediate alphas.
    for dataset in datasets:
        for alpha in late_alphas:
            jobs.append(Job(dataset, "fedavg_sup_e5", "fedavg_sup", "diagnosis_fedavg_sup_e5.yml", 5, alpha))
            jobs.append(Job(dataset, "fedavg_sup_e5_join30", "fedavg_sup", "diagnosis_fedavg_sup_e5_join30.yml", 5, alpha))

    # Batch-composition control: every low-alpha client is below batch 32.
    for dataset in ("Heartbeat", "RacketSports"):
        for alpha in endpoints:
            jobs.append(Job(dataset, "fedavg_sup_e5_b8", "fedavg_sup", "diagnosis_fedavg_sup_e5.yml", 5, alpha, batch_size=8))

    # Additional federated SSL baselines on one representative small dataset.
    for method, algo, config in (
        ("byol_e1", "byol", "diagnosis_byol_e1.yml"),
        ("fedu2_e1", "fedu2", "diagnosis_fedu2_e1.yml"),
    ):
        for alpha in short_alphas:
            jobs.append(Job("Heartbeat", method, algo, config, 1, alpha))
    return jobs


def run_job(job: Job, timeout: int, retries: int = 1) -> Dict[str, Any]:
    cached = parse_log(job.log_path)
    if cached.get("complete"):
        log(f"skip complete {job.key}")
        cached.update({
            "job": job.key,
            "dataset": job.dataset,
            "method": job.method,
            "algo": job.algo,
            "local_epochs": job.local_epochs,
            "alpha": job.alpha,
            "seed": job.seed,
            "batch_size": job.batch_size,
            "log": str(job.log_path.relative_to(ROOT)),
        })
        atomic_json(job.result_path, cached)
        return cached

    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    config = ROOT / "config" / job.config_name
    cmd = [
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", job.dataset,
        "--config", str(config),
        "--algo", job.algo,
        "--num-client", "10",
        "--num-rounds", "20",
        "--dirichlet-alpha", f"{job.alpha:g}",
        "--seed", str(job.seed),
        "--batch-size", str(job.batch_size),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "1",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", job.key,
    ]
    log(f"start {job.key}")
    t0 = time.time()
    return_code = None
    for attempt in range(retries + 1):
        with job.log_path.open("a", encoding="utf-8") as handle:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    env={**os.environ, "LC_ALL": "C", "PYTHONUNBUFFERED": "1"},
                    check=False,
                )
                return_code = int(proc.returncode)
            except subprocess.TimeoutExpired:
                return_code = 124
            parsed = parse_log(job.log_path)
            if parsed.get("complete") or return_code == 0:
                break
            if attempt < retries:
                log(f"retry {job.key} rc={return_code}")
    parsed = parse_log(job.log_path)
    parsed.update({
        "job": job.key,
        "dataset": job.dataset,
        "method": job.method,
        "algo": job.algo,
        "local_epochs": job.local_epochs,
        "alpha": job.alpha,
        "seed": job.seed,
        "batch_size": job.batch_size,
        "return_code": return_code,
        "wall_seconds": round(time.time() - t0, 1),
        "log": str(job.log_path.relative_to(ROOT)),
    })
    atomic_json(job.result_path, parsed)
    log(
        f"end {job.key} rc={return_code} complete={parsed.get('complete')} "
        f"acc={parsed.get('test_acc')}"
    )
    return parsed


def collect() -> List[Dict[str, Any]]:
    rows = []
    for path in OUT_DIR.glob("*/*/*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if item.get("complete") and item.get("test_acc") is not None:
            rows.append(item)
    return rows


def write_summary() -> None:
    rows = collect()
    methods = sorted({str(row["method"]) for row in rows})
    datasets = sorted({str(row["dataset"]) for row in rows})
    lines = [
        "# Small-dataset heterogeneity replication",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: UEA, 20 rounds, K=10, final-round full-label RBF-SVM.",
        "`join30` uses 30% client participation per round; `b8` uses batch size 8.",
        "Cells are mean over available seeds; seed 42 rows have n=1.",
        "",
        "| Dataset | Method | 0.05 | 0.1 | 1.0 | 10.0 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        for method in methods:
            vals = {}
            for row in rows:
                if row["dataset"] == dataset and row["method"] == method:
                    vals.setdefault(float(row["alpha"]), []).append(float(row["test_acc"]))
            if not vals:
                continue
            cells = [
                f"{np.mean(vals[a]):.4f} ± {np.std(vals[a]):.4f} (n={len(vals[a])})"
                if a in vals else "-"
                for a in (0.05, 0.1, 1.0, 10.0)
            ]
            lines.append(f"| {dataset} | {method} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "Interpretation: a larger `alpha=0.05` minus `alpha=10.0` gap indicates",
        "sensitivity to label heterogeneity. Compare full participation, partial",
        "participation, supervised CE, and label-agnostic InfoNCE within a dataset.",
        "",
    ])
    payload = {"updated_at": now(), "rows": rows}
    atomic_json(OUT_DIR / "summary.json", payload)
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    log(f"starting {len(jobs)} small-dataset diagnostic jobs")
    for idx, job in enumerate(jobs, 1):
        log(f"job {idx}/{len(jobs)}")
        run_job(job, timeout=2400)
        write_summary()
    log("small-dataset queue finished")


if __name__ == "__main__":
    main()
