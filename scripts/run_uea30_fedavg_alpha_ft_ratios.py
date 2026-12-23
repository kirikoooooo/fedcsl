#!/usr/bin/env python3
"""Add non-1% downstream label ratios to the FedAvg UEA30 alpha sweep.

Each of the 30 datasets is evaluated at six Dirichlet alphas. Existing 1%
results are reused; the frozen encoder representation is extracted once per
checkpoint and linear heads are trained for 5%, 10%, 20%, 50%, and 100%.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/opt/conda/envs/fedcsl/bin/python")
CONFIG = ROOT / "config/configUEA30FedAvg.yml"
BASE_DIR = ROOT / "task_logs/uea30_fedavg_alpha_all30"
OUT_DIR = BASE_DIR / "ft_ratios"
RUN_DIR = OUT_DIR / "runs"
LOG_DIR = OUT_DIR / "logs"
TABLE_DIR = OUT_DIR / "tables"
SUMMARY_MD = OUT_DIR / "summary.md"
SUMMARY_JSON = OUT_DIR / "summary.json"
DRIVER_LOG = OUT_DIR / "orchestrator.log"
EXISTING_SUMMARY = BASE_DIR / "summary.json"

RATIOS = (0.05, 0.10, 0.20, 0.50, 1.00)
ALL_RATIOS = (0.01,) + RATIOS
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
ALPHAS = (0.05, 0.10, 0.30, 0.50, 1.00, 10.00)
ALPHA_TOKEN = {
    0.05: "0.05",
    0.10: "0.1",
    0.30: "0.3",
    0.50: "0.5",
    1.00: "1.0",
    10.00: "10.0",
}

DATASETS = (
    "ArticularyWordRecognition",
    "AtrialFibrillation",
    "BasicMotions",
    "CharacterTrajectories",
    "Cricket",
    "DuckDuckGeese",
    "EigenWorms",
    "Epilepsy",
    "EthanolConcentration",
    "ERing",
    "FaceDetection",
    "FingerMovements",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "InsectWingbeat",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "MotorImagery",
    "NATOPS",
    "PEMS-SF",
    "PenDigits",
    "PhonemeSpectra",
    "RacketSports",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "StandWalkJump",
    "UWaveGestureLibrary",
)

DATASET_SETTINGS: Dict[str, Dict[str, Any]] = {
    "EigenWorms": {"batch_size": 1, "workers": 2, "checkpoint": True, "timeout": 7200},
    "MotorImagery": {"batch_size": 4, "workers": 1, "checkpoint": True, "timeout": 7200},
    "DuckDuckGeese": {"batch_size": 16, "workers": 1, "checkpoint": True, "timeout": 7200},
    "PEMS-SF": {"batch_size": 32, "workers": 1, "checkpoint": True, "timeout": 7200},
    "InsectWingbeat": {"batch_size": 32, "workers": 10, "checkpoint": False, "timeout": 7200},
    "FaceDetection": {"batch_size": 32, "workers": 1, "checkpoint": False, "timeout": 7200},
}

RATIO_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)%\s*\|\s*([0-9eE+\-. ,]+?)\s*\|\s*"
    r"([0-9.]+)\s*[±+-]\s*([0-9.]+)\s*$"
)
ELAPSED_RE = re.compile(r"\[ft-ablation\] done in ([0-9.]+)s")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DRIVER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def ratio_key(ratio: float) -> str:
    return f"{ratio:.2f}"


def ratio_label(ratio: float) -> str:
    return f"{ratio * 100:g}%"


def ratio_slug(ratio: float) -> str:
    return f"{int(round(ratio * 100))}pct"


def ratio_path(ratio: float) -> Path:
    return TABLE_DIR / f"ratio_{ratio_slug(ratio)}.md"


def result_path(dataset: str, alpha: float) -> Path:
    return RUN_DIR / dataset / f"a{ALPHA_TOKEN[alpha]}.json"


def log_path(dataset: str, alpha: float) -> Path:
    return LOG_DIR / dataset / f"a{ALPHA_TOKEN[alpha]}.log"


def file_signature(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def pick_checkpoint(dataset: str, alpha: float) -> Path:
    prefix = "uea30fedavg1" if alpha in (0.10, 10.00) else "uea30fedavgalpha"
    token = ALPHA_TOKEN[alpha]
    pattern = f"*{prefix}_{dataset}_a{token}_{dataset}_model.pt"
    candidates = sorted(
        (ROOT / "checkpoint" / dataset).glob(pattern),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected exactly one checkpoint for {dataset} alpha={token}, found {len(candidates)}"
        )
    return candidates[0]


def is_complete(record: Dict[str, Any], checkpoint: Path) -> bool:
    if record.get("status") != "complete":
        return False
    if record.get("checkpoint") != file_signature(checkpoint):
        return False
    ratios = record.get("ratios") or {}
    for ratio in RATIOS:
        seeds = ((ratios.get(ratio_key(ratio)) or {}).get("seeds") or {})
        if sorted(str(seed) for seed in seeds) != [str(seed) for seed in range(FT_SEEDS)]:
            return False
    return True


def parse_results(log_file: Path) -> Dict[str, Dict[str, Any]]:
    parsed: Dict[str, Dict[str, Any]] = {}
    for raw_line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RATIO_RE.match(raw_line)
        if not match:
            continue
        label = float(match.group(1)) / 100.0
        key = ratio_key(label)
        if key not in {ratio_key(ratio) for ratio in RATIOS}:
            continue
        seed_values = [float(value) for value in re.findall(r"[0-9.]+", match.group(2))]
        parsed[key] = {
            "ratio": label,
            "seeds": {str(index): value for index, value in enumerate(seed_values)},
            "mean": float(match.group(3)),
            "std": float(match.group(4)),
        }
    return parsed


def command_for(dataset: str, alpha: float, checkpoint: Path) -> Tuple[List[str], Dict[str, Any]]:
    settings = DATASET_SETTINGS.get(dataset, {})
    batch_size = int(settings.get("batch_size", 32))
    workers = int(settings.get("workers", 1))
    checkpointing = bool(settings.get("checkpoint", False))
    token = ALPHA_TOKEN[alpha]
    ratio_arg = ",".join(f"{ratio:g}" for ratio in RATIOS)
    cmd = [
        str(PYTHON), "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(CONFIG),
        "--algo", "fedavg",
        "--num-client", "10",
        "--num-rounds", "0",
        "--dirichlet-alpha", token,
        "--seed", "42",
        "--batch-size", str(batch_size),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(workers),
        "--load-state", str(checkpoint),
        "--ft-ratios", ratio_arg,
        "--ft-seeds", str(FT_SEEDS),
        "--ft-val-split", str(FT_VAL_SPLIT),
        "--ft-min-samples", str(FT_MIN_SAMPLES),
        "--description", f"uea30fedavgftratios_{dataset}_a{token}",
    ]
    if checkpointing:
        cmd.extend(["-c", "True"])
    return cmd, {
        "batch_size": batch_size,
        "workers": workers,
        "gradient_checkpointing": checkpointing,
    }


def terminate_process(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_cell(dataset: str, alpha: float, timeout_sec: int) -> Dict[str, Any]:
    checkpoint = pick_checkpoint(dataset, alpha)
    cmd, settings = command_for(dataset, alpha, checkpoint)
    cell_log = log_path(dataset, alpha)
    cell_log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "LC_ALL": "C",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_SVM_WORKERS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    started_at = now()
    started = time.monotonic()
    timed_out = False
    with cell_log.open("w", encoding="utf-8") as handle:
        handle.write(f"# command: {' '.join(cmd)}\n")
        handle.write(f"# started: {started_at}\n\n")
        handle.flush()
        process = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process(process)
            return_code = 124
    wall_seconds = time.monotonic() - started
    ratios = parse_results(cell_log)
    complete = return_code == 0 and all(
        ratio_key(ratio) in ratios and len(ratios[ratio_key(ratio)]["seeds"]) == FT_SEEDS
        for ratio in RATIOS
    )
    matches = ELAPSED_RE.findall(cell_log.read_text(encoding="utf-8", errors="replace"))
    return {
        "dataset": dataset,
        "method": "fedavg",
        "alpha": alpha,
        "status": "complete" if complete else "failed",
        "started_at": started_at,
        "finished_at": now(),
        "return_code": return_code,
        "timed_out": timed_out,
        "wall_seconds": round(wall_seconds, 1),
        "ft_elapsed_seconds": float(matches[-1]) if matches else None,
        "checkpoint": file_signature(checkpoint),
        "command": cmd,
        "settings": settings,
        "ratios": ratios,
        "log": str(cell_log.relative_to(ROOT)),
    }


def existing_one_percent() -> Dict[str, Dict[str, Optional[float]]]:
    payload = load_json(EXISTING_SUMMARY, {})
    result: Dict[str, Dict[str, Optional[float]]] = {}
    for row in payload.get("datasets", []):
        if not isinstance(row, dict) or not row.get("dataset"):
            continue
        result[str(row["dataset"])] = {
            str(alpha): row.get("alphas", {}).get(str(alpha))
            for alpha in ALPHAS
        }
    return result


def ordered_datasets() -> List[Dict[str, Any]]:
    payload = load_json(EXISTING_SUMMARY, {})
    rows = [row for row in payload.get("datasets", []) if isinstance(row, dict) and row.get("dataset")]
    rows.sort(key=lambda row: (row.get("sensitivity_rank") is None,
                               row.get("sensitivity_rank") or 0,
                               row["dataset"]))
    return rows


def cell_value(dataset: str, alpha: float, ratio: float,
               one_pct: Dict[str, Dict[str, Optional[float]]]) -> Optional[Dict[str, Any]]:
    if ratio == 0.01:
        value = (one_pct.get(dataset) or {}).get(str(alpha))
        if value is None:
            return None
        return {"mean": float(value), "std": None, "seeds": {}}
    record = load_json(result_path(dataset, alpha), {})
    if not isinstance(record, dict):
        return None
    return (record.get("ratios") or {}).get(ratio_key(ratio))


def write_tables() -> None:
    rows = ordered_datasets()
    one_pct = existing_one_percent()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for ratio in ALL_RATIOS:
        lines = [
            f"# FedAvg UEA30 alpha sweep: {ratio_label(ratio)} downstream labels",
            "",
            "Protocol: frozen 20-round FedAvg encoder + linear head; full test set; "
            "3 class-stratified subset seeds; K=10; seed=42.",
            "",
            "| Dataset | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 | Complete |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in rows:
            dataset = row["dataset"]
            cells = []
            complete = 0
            for alpha in ALPHAS:
                item = cell_value(dataset, alpha, ratio, one_pct)
                if item and item.get("mean") is not None:
                    if item.get("std") is None:
                        cells.append(f"{item['mean']:.4f}")
                    else:
                        cells.append(f"{item['mean']:.4f} ± {item['std']:.4f}")
                    complete += 1
                else:
                    cells.append("-")
            lines.append(
                f"| {dataset} | " + " | ".join(cells) + f" | {complete}/{len(ALPHAS)} |"
            )
        lines.extend([
            "",
            "- `1%` values are reused from `task_logs/uea30_fedavg_alpha_all30/summary.json`.",
            f"- New ratios use {FT_SEEDS} stratified subset seeds and a "
            f"{FT_VAL_SPLIT:g} validation split when the subset has at least "
            f"{FT_MIN_SAMPLES} samples.",
        ])
        atomic_write(ratio_path(ratio), "\n".join(lines) + "\n")

    total_ratio_cells = len(rows) * len(ALPHAS) * len(ALL_RATIOS)
    completed_new = 0
    completed_1pct = 0
    for row in rows:
        dataset = row["dataset"]
        completed_1pct += sum(
            (one_pct.get(dataset) or {}).get(str(alpha)) is not None for alpha in ALPHAS
        )
        for alpha in ALPHAS:
            record = load_json(result_path(dataset, alpha), {})
            if isinstance(record, dict) and record.get("status") == "complete":
                completed_new += len(RATIOS)
    completed_cells = completed_1pct + completed_new
    completed_datasets = sum(
        all(cell_value(row["dataset"], alpha, ratio, one_pct) is not None
            for alpha in ALPHAS for ratio in ALL_RATIOS)
        for row in rows
    )
    lines = [
        "# FedAvg UEA30 heterogeneity × downstream label ratio",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: reuse 20-round FedAvg checkpoints, freeze the encoder, extract "
        "features once per checkpoint, train a linear head for each labeled fraction, "
        "and evaluate the full test set (3 class-stratified subset seeds).",
        "",
        f"- Completed ratio cells: {completed_cells}/{total_ratio_cells}",
        f"- Completed datasets: {completed_datasets}/{len(rows)}",
        "- `1%` cells reuse the existing sweep and are not rerun.",
        "- Raw results: `ft_ratios/runs/<dataset>/a<alpha>.json`",
        "- Full logs: `ft_ratios/logs/<dataset>/a<alpha>.log`",
        "",
        "## Tables by label ratio",
        "",
    ]
    for ratio in ALL_RATIOS:
        lines.append(f"- [{ratio_label(ratio)}](tables/ratio_{ratio_slug(ratio)}.md)")
    atomic_write(SUMMARY_MD, "\n".join(lines) + "\n")

    payload = {
        "updated_at": now(),
        "protocol": {
            "federated_rounds": 20,
            "k": 10,
            "seed": 42,
            "alphas": list(ALPHAS),
            "ratios": list(ALL_RATIOS),
            "new_ratios": list(RATIOS),
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "ft_min_samples": FT_MIN_SAMPLES,
            "encoder": "frozen",
            "classifier": "linear_head",
        },
        "completed_cells": completed_cells,
        "expected_cells": total_ratio_cells,
        "completed_datasets": completed_datasets,
        "dataset_count": len(rows),
        "datasets": [],
    }
    for row in rows:
        dataset = row["dataset"]
        alpha_payload = {}
        for alpha in ALPHAS:
            ratios = {"0.01": (one_pct.get(dataset) or {}).get(str(alpha))}
            record = load_json(result_path(dataset, alpha), {})
            for ratio in RATIOS:
                item = (record.get("ratios") or {}).get(ratio_key(ratio))
                ratios[ratio_key(ratio)] = item
            alpha_payload[str(alpha)] = {
                "status": record.get("status", "pending") if ratio == 0.01 else record.get("status", "pending"),
                "ratios": ratios,
            }
        payload["datasets"].append({
            "dataset": dataset,
            "sensitivity_rank": row.get("sensitivity_rank"),
            "alphas": alpha_payload,
        })
    atomic_write(SUMMARY_JSON, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def pending_cells() -> List[Tuple[str, float]]:
    pending = []
    for dataset in DATASETS:
        for alpha in ALPHAS:
            checkpoint = pick_checkpoint(dataset, alpha)
            record = load_json(result_path(dataset, alpha), {})
            if not isinstance(record, dict) or not is_complete(record, checkpoint):
                pending.append((dataset, alpha))
    return pending


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--alphas", nargs="*", type=float, default=list(ALPHAS))
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    unknown = [dataset for dataset in args.datasets if dataset not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {', '.join(unknown)}")
    bad_alphas = [alpha for alpha in args.alphas if alpha not in ALPHAS]
    if bad_alphas:
        raise SystemExit(f"unsupported alpha value(s): {bad_alphas}")

    for path in (OUT_DIR, RUN_DIR, LOG_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)
    write_tables()
    if args.summary_only:
        return 0

    cells = [(dataset, alpha) for dataset in args.datasets for alpha in args.alphas]
    log(f"starting {len(cells)} FedAvg checkpoint cells; new ratios={list(RATIOS)}")
    failures = 0
    for index, (dataset, alpha) in enumerate(cells, start=1):
        checkpoint = pick_checkpoint(dataset, alpha)
        existing = load_json(result_path(dataset, alpha), {})
        if not args.force and isinstance(existing, dict) and is_complete(existing, checkpoint):
            log(f"[{index}/{len(cells)}] SKIP {dataset} alpha={ALPHA_TOKEN[alpha]}: cached")
            continue
        settings = DATASET_SETTINGS.get(dataset, {})
        timeout_sec = args.timeout or int(settings.get("timeout", 7200))
        record: Dict[str, Any] = {}
        for attempt in range(1, args.retries + 2):
            log(f"[{index}/{len(cells)}] START {dataset} alpha={ALPHA_TOKEN[alpha]} "
                f"attempt={attempt} batch={settings.get('batch_size', 32)}")
            record = run_cell(dataset, alpha, timeout_sec)
            record["attempt"] = attempt
            atomic_write(
                result_path(dataset, alpha),
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            )
            write_tables()
            if record["status"] == "complete":
                log(f"[{index}/{len(cells)}] END {dataset} alpha={ALPHA_TOKEN[alpha]} "
                    f"complete wall={record['wall_seconds']}s")
                break
            log(f"[{index}/{len(cells)}] FAILED {dataset} alpha={ALPHA_TOKEN[alpha]} "
                f"attempt={attempt} rc={record['return_code']} "
                f"timeout={record['timed_out']} see {record['log']}")
        if record.get("status") != "complete":
            failures += 1

    write_tables()
    remaining = len(pending_cells())
    log(f"queue finished: {len(cells) - failures}/{len(cells)} cells complete in this run; "
        f"{remaining} cells remain across the full grid")
    return 0 if failures == 0 and remaining == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
