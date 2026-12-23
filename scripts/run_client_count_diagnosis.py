#!/usr/bin/env python3
"""Run a small K sweep after the main follow-up queue finishes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_heterogeneity_followup import FOLLOWUP_DIR, process_matches, run_cell  # noqa: E402


OUT_DIR = FOLLOWUP_DIR / "phase_l_client_count"
LOG_PATH = FOLLOWUP_DIR / "client_count_orchestrator.log"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def wait_for_followup() -> None:
    if not process_matches("scripts/run_heterogeneity_followup.py"):
        return
    log("waiting for the heterogeneity follow-up queue")
    while process_matches("scripts/run_heterogeneity_followup.py"):
        time.sleep(30)
    log("follow-up queue finished; starting K sweep")


def write_summary() -> None:
    rows: List[Dict[str, Any]] = []
    for path in OUT_DIR.glob("Epilepsy/fedavg_sup_e5_k*/*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if item.get("complete") and item.get("test_acc") is not None:
            rows.append(item)
    alphas = (0.05, 0.1, 10.0)
    ks = (2, 5, 10, 20)
    lines = [
        "# Epilepsy supervised FedAvg client-count sweep",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: E=5, 20 rounds, seed=42, full-label RBF-SVM. K=10 rows reuse the main Phase-C cells.",
        "",
        "| K | 0.05 | 0.1 | 10.0 |",
        "|---:|---:|---:|---:|",
    ]
    for k in ks:
        cells = []
        for alpha in alphas:
            if k == 10:
                path = ROOT / f"task_logs/heterogeneity_diagnosis/runs/phase_c_objectives/Epilepsy/fedavg_sup_e5/a{alpha:g}_s42.json"
                value = None
                if path.is_file():
                    try:
                        value = json.loads(path.read_text(encoding="utf-8")).get("test_acc")
                    except (OSError, json.JSONDecodeError):
                        value = None
            else:
                matches = [
                    row for row in rows
                    if int(row.get("num_clients", -1)) == k
                    and abs(float(row["alpha"]) - alpha) < 1e-9
                ]
                value = float(matches[-1]["test_acc"]) if matches else None
            cells.append("-" if value is None else f"{float(value):.4f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    (OUT_DIR / "summary.md").parent.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps({"updated_at": now(), "rows": rows}, indent=2), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wait_for_followup()
    config = ROOT / "config/diagnosis_fedavg_sup_e5.yml"
    for num_clients in (2, 5, 20):
        for alpha in (0.05, 0.1, 10.0):
            run_cell(
                phase="phase_l_client_count",
                method=f"fedavg_sup_e5_k{num_clients}",
                algo="fedavg_sup",
                config=config,
                dataset="Epilepsy",
                alpha=alpha,
                local_epochs=5,
                num_clients=num_clients,
            )
            write_summary()
    write_summary()
    log("K sweep finished")


if __name__ == "__main__":
    main()
