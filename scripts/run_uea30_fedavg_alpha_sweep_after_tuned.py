#!/usr/bin/env python3
"""Run FedAvg on the remaining alpha grid after the tuned FedCSL sweep.

Waits for the tuned FedCSL alpha sweep, then evaluates FedAvg at alpha
{0.05, 0.3, 0.5, 1.0} on the same top-10 datasets. Existing FedAvg alpha=0.1
and alpha=10.0 results are reused. A combined FedAvg/FedCSL/delta table is
rewritten after every completed cell.
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))
from run_uea30_fedcsl_tuning_after_fedavg import (  # noqa: E402
    DATASET_SETTINGS,
    FT_RE,
    fmt_alpha,
    now,
    safe_name,
)

PYTHON = "/opt/conda/envs/fedcsl/bin/python"
FEDAVG_CONFIG = ROOT / "config/configUEA30FedAvg.yml"
TUNING_DIR = ROOT / "task_logs/uea30_tuning"
TUNING_BEST = TUNING_DIR / "best_params.json"
TUNING_RESULTS = TUNING_DIR / "dataset_results"
CSL_SWEEP_DIR = ROOT / "task_logs/uea30_tuned_alpha_sweep"
CSL_SWEEP_SUMMARY = CSL_SWEEP_DIR / "summary.json"
CSL_SWEEP_RUNS = CSL_SWEEP_DIR / "runs"
FEDAVG_SUMMARY = ROOT / "task_logs/uea30_ft1pct/summary_fedavg.json"
OUT_DIR = ROOT / "task_logs/uea30_fedavg_alpha_sweep"
RUN_DIR = OUT_DIR / "runs"
COMBINED_DIR = ROOT / "task_logs/uea30_alpha_table"
NEW_ALPHAS = (0.05, 0.3, 0.5, 1.0)
ALL_ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def ensure_dirs() -> None:
    for path in (OUT_DIR, RUN_DIR, COMBINED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def process_matches(fragment: str) -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", "replace"
            )
        except OSError:
            continue
        if fragment in cmdline and str(os.getpid()) != proc.name:
            return True
    return False


def csl_sweep_complete() -> bool:
    payload = load_json(CSL_SWEEP_SUMMARY, {})
    rows = payload.get("datasets", []) if isinstance(payload, dict) else []
    return len(rows) >= 10 and all(row.get("status") == "complete" for row in rows[:10])


def wait_for_csl_sweep(poll_sec: int) -> None:
    log("waiting for tuned FedCSL alpha sweep to finish")
    last_note = 0.0
    inactive_since: Optional[float] = None
    while True:
        if csl_sweep_complete():
            log("tuned FedCSL alpha sweep is complete")
            return
        active = process_matches("run_uea30_tuned_alpha_sweep_after_tuning.py")
        if active:
            inactive_since = None
        else:
            if inactive_since is None:
                inactive_since = time.time()
            if time.time() - inactive_since >= 1800:
                log("FedCSL alpha sweep process absent for 30m; continuing FedAvg sweep")
                return
        if time.time() - last_note >= 1800:
            result_count = len(list(CSL_SWEEP_RUNS.glob("*/*.json"))) if CSL_SWEEP_RUNS.is_dir() else 0
            log(f"FedCSL alpha sweep still active ({result_count}/40 new cells complete)")
            last_note = time.time()
        time.sleep(poll_sec)


def tuning_results() -> List[Dict[str, Any]]:
    payload = load_json(TUNING_BEST, {})
    rows = payload.get("results", []) if isinstance(payload, dict) else []
    valid = [row for row in rows if isinstance(row, dict) and row.get("dataset")]
    valid.sort(key=lambda row: row.get("sensitivity_rank", 10**9))
    return valid[:10]


def selected_datasets() -> List[Dict[str, Any]]:
    selected = []
    for row in tuning_results():
        dataset = row["dataset"]
        config = ROOT / "config/uea30_fedcsl_tuned" / f"{safe_name(dataset)}.yml"
        selected.append({**row, "dataset": dataset, "tuned_config": str(config)})
    return selected


def parse_ft_result(log_path: Path) -> Optional[Dict[str, Any]]:
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = list(FT_RE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    accs = [float(v) for v in re.findall(r"[-+0-9.eE]+", match.group("accs")) if v.strip()]
    return {
        "mean": float(match.group("mean")),
        "std": float(match.group("std")),
        "per_seed": accs,
    }


def run_alpha(dataset: str, alpha: float) -> Optional[Dict[str, Any]]:
    dataset_dir = RUN_DIR / safe_name(dataset)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    stem = f"a{fmt_alpha(alpha)}"
    result_path = dataset_dir / f"{stem}.json"
    cached = load_json(result_path, None)
    if isinstance(cached, dict) and cached.get("status") == "ok":
        return cached

    settings = DATASET_SETTINGS.get(
        dataset,
        {"batch": 32, "workers": 1, "extra": [], "timeout": 21600},
    )
    log_path = dataset_dir / f"{stem}.log"
    description = f"uea30fedavgalpha_{dataset}_a{fmt_alpha(alpha)}"
    command = [
        "timeout", "--signal=TERM", "--kill-after=60", str(settings["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(FEDAVG_CONFIG),
        "--algo", "fedavg",
        "--num-client", "10",
        "--num-rounds", "20",
        "--dirichlet-alpha", fmt_alpha(alpha),
        "--seed", "42",
        "--batch-size", str(settings["batch"]),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(settings["workers"]),
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", "0.01",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
        "--description", description,
        *settings["extra"],
    ]
    env = os.environ.copy()
    env.update({
        "LC_ALL": "C",
        "FEDCSL_SVM_WORKERS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    log(f"START FedAvg {dataset} alpha={fmt_alpha(alpha)}")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            command, cwd=ROOT, env=env, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    elapsed = time.time() - started
    parsed = parse_ft_result(log_path) if proc.returncode == 0 else None
    record: Dict[str, Any] = {
        "dataset": dataset,
        "method": "fedavg",
        "alpha": float(alpha),
        "status": "ok" if parsed is not None else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 3),
        "started": now(),
        "log_path": str(log_path),
        "command": command,
    }
    if parsed is not None:
        record.update(parsed)
    else:
        record["error_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    result_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"END FedAvg {dataset} alpha={fmt_alpha(alpha)} status={record['status']} elapsed={elapsed/60:.1f}m")
    return record if parsed is not None else None


def fedavg_points(dataset: str) -> Dict[float, Optional[float]]:
    summary_rows = load_json(FEDAVG_SUMMARY, [])
    summary = {row["dataset"]: row for row in summary_rows if isinstance(row, dict) and "dataset" in row}
    points: Dict[float, Optional[float]] = {alpha: None for alpha in ALL_ALPHAS}
    if dataset in summary:
        points[0.1] = float(summary[dataset]["alpha_0.1_mean"])
        points[10.0] = float(summary[dataset]["alpha_10.0_mean"])
    for alpha in NEW_ALPHAS:
        record = load_json(RUN_DIR / safe_name(dataset) / f"a{fmt_alpha(alpha)}.json", None)
        if isinstance(record, dict) and record.get("status") == "ok":
            points[float(alpha)] = float(record["mean"])
    return points


def fedcsl_points(dataset: str) -> Dict[float, Optional[float]]:
    points: Dict[float, Optional[float]] = {alpha: None for alpha in ALL_ALPHAS}
    tuned = load_json(TUNING_RESULTS / f"{safe_name(dataset)}.json", None)
    if isinstance(tuned, dict):
        points[0.1] = float(tuned["tuned_alpha_0.1"])
        points[10.0] = float(tuned["tuned_alpha_10.0"])
    for alpha in NEW_ALPHAS:
        record = load_json(CSL_SWEEP_RUNS / safe_name(dataset) / f"a{fmt_alpha(alpha)}.json", None)
        if isinstance(record, dict) and record.get("status") == "ok":
            points[float(alpha)] = float(record["mean"])
    return points


def write_combined(selected: List[Dict[str, Any]]) -> None:
    def cell(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "-"

    header = "| Rank | Dataset | " + " | ".join(fmt_alpha(a) for a in ALL_ALPHAS) + " |"
    divider = "|---:|---|" + "|".join("---:" for _ in ALL_ALPHAS) + "|"
    tables = {}
    payload = {"updated_at": now(), "alphas": list(ALL_ALPHAS), "datasets": []}
    for method, collector in (("FedAvg", fedavg_points), ("FedCSL", fedcsl_points)):
        lines = [header, divider]
        for row in selected:
            points = collector(row["dataset"])
            lines.append(
                f"| {row['sensitivity_rank']} | {row['dataset']} | "
                + " | ".join(cell(points[a]) for a in ALL_ALPHAS) + " |"
            )
        tables[method] = lines
    delta_lines = [header, divider]
    for row in selected:
        avg = fedavg_points(row["dataset"])
        csl = fedcsl_points(row["dataset"])
        vals = []
        for alpha in ALL_ALPHAS:
            vals.append(f"{(csl[alpha] - avg[alpha]):+.4f}"
                        if csl[alpha] is not None and avg[alpha] is not None else "-")
        delta_lines.append(
            f"| {row['sensitivity_rank']} | {row['dataset']} | " + " | ".join(vals) + " |"
        )
    tables["Delta (FedCSL - FedAvg)"] = delta_lines

    for row in selected:
        payload["datasets"].append({
            "sensitivity_rank": row["sensitivity_rank"],
            "dataset": row["dataset"],
            "fedavg": {fmt_alpha(a): fedavg_points(row["dataset"])[a] for a in ALL_ALPHAS},
            "fedcsl": {fmt_alpha(a): fedcsl_points(row["dataset"])[a] for a in ALL_ALPHAS},
        })

    lines = [
        "# UEA30 complete heterogeneity alpha table",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "FedAvg and tuned FedCSL use the same top-10 datasets, K=10, 20 rounds, seed=42, "
        "and the 1% frozen-encoder linear-head protocol. Alpha=0.1 and 10.0 reuse existing "
        "main-screen results; 0.05, 0.3, 0.5, and 1.0 are newly run.",
        "",
    ]
    for title in ("FedAvg", "FedCSL", "Delta (FedCSL - FedAvg)"):
        lines += [f"## {title}", ""] + tables[title] + [""]
    (COMBINED_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (COMBINED_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fedavg_lines = ["# UEA30 FedAvg heterogeneity alpha sweep", "", f"Updated: {payload['updated_at']}", ""]
    fedavg_lines += tables["FedAvg"]
    (OUT_DIR / "summary.md").write_text("\n".join(fedavg_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--poll-sec", type=int, default=120)
    args = parser.parse_args()
    ensure_dirs()
    log("FedAvg alpha-sweep orchestrator starting")
    selected = selected_datasets()
    if not selected:
        raise RuntimeError("no tuned top-10 dataset results available")
    if args.summary_only:
        write_combined(selected)
        return 0
    if not args.no_wait:
        wait_for_csl_sweep(args.poll_sec)
    write_combined(selected)

    for row in selected:
        dataset = row["dataset"]
        log(f"===== FedAvg alpha sweep {row['sensitivity_rank']}/10: {dataset} =====")
        for alpha in NEW_ALPHAS:
            try:
                run_alpha(dataset, alpha)
            except Exception as exc:
                log(f"FAILED FedAvg {dataset} alpha={fmt_alpha(alpha)}: {exc}")
            write_combined(selected)
    write_combined(selected)
    log("FedAvg alpha-sweep orchestrator finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
