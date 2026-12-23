#!/usr/bin/env python3
"""Orchestrate exploratory experiments for the flat heterogeneity curve.

The driver is resumable: a completed log is identified by the final
``training done in ... best_acc=...`` line and is not rerun.

Phases currently covered:
  A. exact Dirichlet partition audit (separate script)
  B. best/final checkpoint + SVM/linear-head protocol audit (separate script)
  C. objective x local-epochs comparison on Epilepsy

All outputs live under ``task_logs/heterogeneity_diagnosis``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis"
RUN_DIR = OUT_DIR / "runs/phase_c_objectives"
SUMMARY_JSON = OUT_DIR / "summary.json"
SUMMARY_MD = OUT_DIR / "summary.md"
REPORT_MD = OUT_DIR / "report.md"
LOG_PATH = OUT_DIR / "orchestrator.log"

FINAL_RE = re.compile(r"training done in ([0-9.]+)s, best round=(-?\d+) best_acc=([0-9.]+)")
ROUND_RE = re.compile(r"(?:done\s+)?train_acc=([0-9.]+) test_acc=([0-9.]+)")
LEGACY_FINAL_RE = re.compile(r"best round is (-?\d+), acc is ([0-9.]+)")
LEGACY_ROUND_RE = re.compile(r"Classification: train=([0-9.]+) test=([0-9.]+) round=(-?\d+)")


@dataclass(frozen=True)
class Job:
    method: str
    local_epochs: int
    dataset: str
    alpha: float
    seed: int
    config: Path
    algo: str

    @property
    def key(self) -> str:
        return f"{self.method}__{self.dataset}__e{self.local_epochs}__a{self.alpha:g}__s{self.seed}"

    @property
    def log_path(self) -> Path:
        return RUN_DIR / self.dataset / self.method / f"a{self.alpha:g}_s{self.seed}.log"

    @property
    def result_path(self) -> Path:
        return RUN_DIR / self.dataset / self.method / f"a{self.alpha:g}_s{self.seed}.json"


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


def build_jobs(dataset: str) -> List[Job]:
    base = ROOT / "config/configUEA30FedAvg.yml"
    sup5 = ROOT / "config/diagnosis_fedavg_sup_e5.yml"
    ssl5 = ROOT / "config/diagnosis_fedavg_ssl_e5.yml"
    sup20 = ROOT / "config/diagnosis_fedavg_sup_e20.yml"
    ssl20 = ROOT / "config/diagnosis_fedavg_ssl_e20.yml"
    alphas = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
    jobs: List[Job] = []
    for alpha in alphas:
        jobs.append(Job("fedavg_sup_e1", 1, dataset, alpha, 42, base, "fedavg_sup"))
        jobs.append(Job("fedavg_ssl_e1", 1, dataset, alpha, 42, base, "fedavg"))
    for alpha in (0.05, 0.1, 10.0):
        jobs.append(Job("fedavg_sup_e5", 5, dataset, alpha, 42, sup5, "fedavg_sup"))
        jobs.append(Job("fedavg_ssl_e5", 5, dataset, alpha, 42, ssl5, "fedavg"))
        jobs.append(Job("fedavg_sup_e20", 20, dataset, alpha, 42, sup20, "fedavg_sup"))
        jobs.append(Job("fedavg_ssl_e20", 20, dataset, alpha, 42, ssl20, "fedavg"))
    return jobs


def parse_log(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"complete": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    finals = FINAL_RE.findall(text)
    legacy_finals = LEGACY_FINAL_RE.findall(text)
    rounds = ROUND_RE.findall(text)
    legacy_rounds = LEGACY_ROUND_RE.findall(text)
    if finals:
        elapsed, best_round, best_acc = finals[-1]
        elapsed = float(elapsed)
    elif legacy_finals:
        best_round, best_acc = legacy_finals[-1]
        elapsed = None
    else:
        return {"complete": False, "tail": "\n".join(text.splitlines()[-8:])}
    train_acc = test_acc = None
    if rounds:
        train_acc, test_acc = rounds[-1]
    elif legacy_rounds:
        train_acc, test_acc, _ = legacy_rounds[-1]
    return {
        "complete": True,
        "elapsed_seconds": elapsed,
        "best_round": int(best_round),
        "best_acc": float(best_acc),
        "train_acc": float(train_acc) if train_acc is not None else None,
        "test_acc": float(test_acc) if test_acc is not None else None,
    }


def run_job(job: Job, timeout: int) -> Dict[str, Any]:
    cached = parse_log(job.log_path)
    if cached.get("complete"):
        log(f"skip complete {job.key}")
        return cached
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", job.dataset,
        "--config", str(job.config),
        "--algo", job.algo,
        "--num-client", "10",
        "--num-rounds", "20",
        "--dirichlet-alpha", f"{job.alpha:g}",
        "--seed", str(job.seed),
        "--batch-size", "32",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "1",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", f"diag_{job.key}",
    ]
    env = os.environ.copy()
    env.update({"LC_ALL": "C", "PYTHONUNBUFFERED": "1"})
    t0 = time.time()
    with job.log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# command: {' '.join(cmd)}\n# started: {now()}\n\n")
        handle.flush()
        try:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            return_code = proc.returncode
        except subprocess.TimeoutExpired:
            return_code = 124
    parsed = parse_log(job.log_path)
    parsed.update({
        "return_code": return_code,
        "wall_seconds": round(time.time() - t0, 1),
        "command": cmd,
    })
    atomic_json(job.result_path, parsed)
    log(f"end {job.key} rc={return_code} complete={parsed.get('complete')} acc={parsed.get('test_acc')}")
    return parsed


def build_summary(dataset: str, jobs: List[Job]) -> Dict[str, Any]:
    rows = []
    for job in jobs:
        parsed = parse_log(job.log_path)
        if not parsed.get("complete"):
            continue
        rows.append({
            "method": job.method,
            "dataset": job.dataset,
            "local_epochs": job.local_epochs,
            "alpha": job.alpha,
            "seed": job.seed,
            "test_acc": parsed.get("test_acc"),
            "train_acc": parsed.get("train_acc"),
            "best_round": parsed.get("best_round"),
            "elapsed_seconds": parsed.get("elapsed_seconds"),
            "log": str(job.log_path.relative_to(ROOT)),
        })
    return {"updated_at": now(), "dataset": dataset, "rows": rows}


def write_summary(payload: Dict[str, Any]) -> None:
    rows = payload["rows"]
    atomic_json(SUMMARY_JSON, payload)
    methods = sorted({row["method"] for row in rows})
    alphas = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
    lines = [
        "# Heterogeneity diagnosis: objective x local epochs",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Protocol: Epilepsy, 20 federated rounds, K=10, seed=42, frozen encoder + full-label RBF-SVM.",
        "`fedavg_ssl` is the existing local-InfoNCE FedAvg; `fedavg_sup` is a true supervised CE FedAvg added for this diagnosis.",
        "",
        "| Method | local epochs | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_key: Dict[tuple, float] = {}
    for row in rows:
        if row.get("seed") == 42 and row.get("test_acc") is not None:
            by_key[(row["method"], int(row["local_epochs"]), float(row["alpha"]))] = float(row["test_acc"])
    for method in methods:
        epochs = max(int(r["local_epochs"]) for r in rows if r["method"] == method)
        cells = []
        for alpha in alphas:
            value = by_key.get((method, epochs, alpha))
            cells.append("-" if value is None else f"{value:.4f}")
        lines.append(f"| {method} | {epochs} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## Notes",
        "",
        "- With one local epoch and full client participation, sample-weighted FedAvg tracks the global empirical objective closely; Dirichlet partitioning mainly changes local optimization paths.",
        "- If `fedavg_ssl` stays flat while `fedavg_sup` drops at larger local epochs, the primary cause is the label-agnostic local InfoNCE objective, not a broken Dirichlet partition.",
        "- If both stay flat even at 20 local epochs, the model/downstream protocol itself is masking representational damage and needs a harder dataset/protocol.",
        "",
    ])
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Epilepsy")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.dataset)
    if not args.summary_only:
        log(f"starting {len(jobs)} Phase-C jobs on {args.dataset}")
        for index, job in enumerate(jobs, 1):
            log(f"start {index}/{len(jobs)} {job.key}")
            try:
                run_job(job, timeout=args.timeout)
            except Exception as exc:
                log(f"error {job.key}: {type(exc).__name__}: {exc}")
            write_summary(build_summary(args.dataset, jobs))
        log("Phase-C driver finished")
    write_summary(build_summary(args.dataset, jobs))


if __name__ == "__main__":
    main()
