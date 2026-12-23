#!/usr/bin/env python3
"""Queue follow-up experiments for the flat heterogeneity-curve diagnosis.

The queue waits for the active Phase-C driver, then runs:
  * FedAvg-InfoNCE E=1 with the same full-label SVM protocol as the other jobs;
  * supervised FedAvg with partial client participation;
  * FedBYOL and FedU2 under the same data/model/evaluation protocol;
  * seed replications for the strongest E=5 controls;
  * downstream classifier robustness checks on every available checkpoint.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis"
FOLLOWUP_DIR = OUT_DIR / "runs/followup"
LOG_PATH = OUT_DIR / "followup_orchestrator.log"
SUMMARY_JSON = FOLLOWUP_DIR / "summary.json"
SUMMARY_MD = FOLLOWUP_DIR / "summary.md"
PHASE_C_SCRIPT = "scripts/run_heterogeneity_diagnosis.py"

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from run_heterogeneity_diagnosis import parse_log  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    FOLLOWUP_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def process_matches(fragment: str) -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == str(os.getpid()):
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", "replace"
            )
        except OSError:
            continue
        if fragment in cmdline:
            return True
    return False


def wait_for_phase_c() -> None:
    if not process_matches(PHASE_C_SCRIPT):
        return
    log("waiting for the active Phase-C driver")
    while process_matches(PHASE_C_SCRIPT):
        time.sleep(30)
    log("Phase-C driver finished; starting follow-up queue")


def run_cell(
    *,
    phase: str,
    method: str,
    algo: str,
    config: Path,
    dataset: str,
    alpha: float,
    local_epochs: int,
    seed: int = 42,
    num_rounds: int = 20,
    num_clients: int = 10,
    timeout: int = 3600,
) -> Dict[str, Any]:
    stem = f"a{alpha:g}_s{seed}"
    directory = FOLLOWUP_DIR / phase / dataset / method
    log_path = directory / f"{stem}.log"
    result_path = directory / f"{stem}.json"
    cached = parse_log(log_path)
    if cached.get("complete") and cached.get("test_acc") is not None:
        log(f"skip complete {phase}/{dataset}/{method}/{stem}")
        return cached

    directory.mkdir(parents=True, exist_ok=True)
    description = f"diag_{phase}_{method}__{dataset}__e{local_epochs}__a{alpha:g}__s{seed}"
    cmd = [
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(config),
        "--algo", algo,
        "--num-client", str(num_clients),
        "--num-rounds", str(num_rounds),
        "--dirichlet-alpha", f"{alpha:g}",
        "--seed", str(seed),
        "--batch-size", "32",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "1",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", description,
    ]
    log(f"start {phase}/{dataset}/{method}/{stem}")
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env={**os.environ, "LC_ALL": "C", "PYTHONUNBUFFERED": "1"},
            )
            return_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            return_code = 124
    parsed = parse_log(log_path)
    parsed.update({
        "phase": phase,
        "method": method,
        "dataset": dataset,
        "algo": algo,
        "local_epochs": int(local_epochs),
        "alpha": float(alpha),
        "seed": int(seed),
        "num_clients": int(num_clients),
        "return_code": return_code,
        "wall_seconds": round(time.time() - t0, 1),
        "log": str(log_path.relative_to(ROOT)),
    })
    atomic_json(result_path, parsed)
    log(
        f"end {phase}/{dataset}/{method}/{stem} rc={return_code} "
        f"complete={parsed.get('complete')} acc={parsed.get('test_acc')}"
    )
    return parsed


def run_phase_c_e1() -> None:
    cmd = [
        PYTHON, "-u", PHASE_C_SCRIPT,
        "--dataset", "Epilepsy",
        "--timeout", "1800",
    ]
    log("completing same-protocol FedAvg-InfoNCE E=1 cells")
    subprocess.run(
        cmd,
        cwd=str(ROOT),
        check=False,
        env={**os.environ, "LC_ALL": "C", "PYTHONUNBUFFERED": "1"},
    )


def collect_results() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in FOLLOWUP_DIR.glob("phase_*/*/*/*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if item.get("complete") and item.get("test_acc") is not None:
            rows.append(item)
    return rows


def write_summary() -> None:
    rows = collect_results()
    alphas = (0.05, 0.1, 10.0)
    methods = sorted({(row["phase"], row["method"]) for row in rows})
    lines = [
        "# Heterogeneity diagnosis follow-up queue",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: Epilepsy, 20 rounds, K=10, seed 42 unless noted, full-label RBF-SVM.",
        "Rows with `seed_rep` average seeds 42/1/2 when all are available.",
        "",
        "| Phase | Method | 0.05 | 0.1 | 10.0 |",
        "|---|---|---:|---:|---:|",
    ]
    for phase, method in methods:
        cells = []
        for alpha in alphas:
            vals = [
                float(row["test_acc"])
                for row in rows
                if row["phase"] == phase
                and row["method"] == method
                and abs(float(row["alpha"]) - alpha) < 1e-9
            ]
            cells.append("-" if not vals else f"{sum(vals) / len(vals):.4f}")
        lines.append(f"| {phase} | {method} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "The upstream objective/local-epoch table is in `../summary.md`.",
        "Downstream protocol comparisons are in `phase_f_downstream_robustness/summary.md`.",
        "",
    ])
    atomic_json(SUMMARY_JSON, {"updated_at": now(), "rows": rows})
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def repair_only() -> None:
    for log_path in FOLLOWUP_DIR.glob("phase_*/*/*/*.log"):
        parsed = parse_log(log_path)
        if not parsed.get("complete"):
            continue
        result_path = log_path.with_suffix(".json")
        existing: Dict[str, Any] = {}
        if result_path.is_file():
            try:
                existing = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
        existing.update(parsed)
        atomic_json(result_path, existing)
    write_summary()
    log("repaired follow-up result JSONs from logs")


def main() -> None:
    FOLLOWUP_DIR.mkdir(parents=True, exist_ok=True)
    if "--repair-only" in sys.argv:
        repair_only()
        return
    wait_for_phase_c()
    run_phase_c_e1()

    partial_cfg = ROOT / "config/diagnosis_fedavg_sup_e5_join30.yml"
    for alpha in (0.05, 0.1, 10.0):
        run_cell(
            phase="phase_g_partial",
            method="fedavg_sup_e5_join30",
            algo="fedavg_sup",
            config=partial_cfg,
            dataset="Epilepsy",
            alpha=alpha,
            local_epochs=5,
        )
        write_summary()

    for method, algo, config in (
        ("byol_e1", "byol", ROOT / "config/diagnosis_byol_e1.yml"),
        ("fedu2_e1", "fedu2", ROOT / "config/diagnosis_fedu2_e1.yml"),
    ):
        for alpha in (0.05, 0.1, 10.0):
            run_cell(
                phase="phase_h_ssl_baselines",
                method=method,
                algo=algo,
                config=config,
                dataset="Epilepsy",
                alpha=alpha,
                local_epochs=1,
            )
            write_summary()

    for seed in (1, 2):
        for alpha in (0.05, 10.0):
            run_cell(
                phase="phase_i_seed_replication",
                method="fedavg_sup_e5",
                algo="fedavg_sup",
                config=ROOT / "config/diagnosis_fedavg_sup_e5.yml",
                dataset="Epilepsy",
                alpha=alpha,
                local_epochs=5,
                seed=seed,
            )
            run_cell(
                phase="phase_i_seed_replication",
                method="fedavg_ssl_e5",
                algo="fedavg",
                config=ROOT / "config/diagnosis_fedavg_ssl_e5.yml",
                dataset="Epilepsy",
                alpha=alpha,
                local_epochs=5,
                seed=seed,
            )
            write_summary()

    downstream_cmd = [
        PYTHON, "-u", "scripts/evaluate_downstream_robustness.py",
        "--datasets", "Epilepsy",
        "--methods", "fedavg_sup_e1", "fedavg_ssl_e1", "fedavg_sup_e5", "fedavg_ssl_e5",
        "fedavg_sup_e20", "fedavg_ssl_e20",
        "--alphas", "0.05", "0.1", "0.3", "0.5", "1", "10",
    ]
    log("running downstream classifier robustness audit")
    subprocess.run(
        downstream_cmd,
        cwd=str(ROOT),
        check=False,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C", "PYTHONUNBUFFERED": "1"},
    )
    write_summary()
    log("follow-up queue finished")


if __name__ == "__main__":
    main()
