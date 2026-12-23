#!/usr/bin/env python3
"""Evaluate downstream label ratios for all 30 UEA datasets.

Protocol: load an existing FedCSL checkpoint, skip federated training, extract
the frozen encoder representation once, and train a linear head for every
label ratio and stratified sampling seed. Results are cached per dataset and
six ratio-specific Markdown tables are rewritten after every completed cell.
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
CONFIG = ROOT / "config/configUEA30Hetero.yml"
OUT_DIR = ROOT / "task_logs/uea30_ft_ratios"
RUN_DIR = OUT_DIR / "runs"
LOG_DIR = OUT_DIR / "logs"
TABLE_DIR = OUT_DIR / "tables"
SUMMARY_MD = OUT_DIR / "summary.md"
SUMMARY_JSON = OUT_DIR / "summary.json"
DRIVER_LOG = OUT_DIR / "orchestrator.log"

RATIOS = (0.01, 0.05, 0.10, 0.20, 0.50, 1.00)
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
ALPHA = 0.1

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

# Values follow the dataset-specific settings used by the 20-round screen.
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


def ratio_key(ratio: float) -> str:
    return f"{ratio:.2f}"


def ratio_label(ratio: float) -> str:
    return f"{ratio * 100:g}%"


def ratio_slug(ratio: float) -> str:
    return f"{int(round(ratio * 100))}pct"


def ratio_path(ratio: float) -> Path:
    return TABLE_DIR / f"ratio_{ratio_slug(ratio)}.md"


def result_path(dataset: str) -> Path:
    return RUN_DIR / f"{dataset}.json"


def log_path(dataset: str) -> Path:
    return LOG_DIR / f"{dataset}.log"


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def file_signature(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def pick_checkpoint(dataset: str) -> Path:
    pattern = f"*ueahetero_{dataset}_a{ALPHA:g}_{dataset}_model.pt"
    candidates = sorted(
        (ROOT / "checkpoint" / dataset).glob(pattern),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"missing checkpoint: checkpoint/{dataset}/{pattern}")
    return candidates[0]


def is_complete(record: Dict[str, Any], checkpoint: Path) -> bool:
    if record.get("status") != "complete":
        return False
    if record.get("checkpoint") != file_signature(checkpoint):
        return False
    ratios = record.get("ratios") or {}
    for ratio in RATIOS:
        item = ratios.get(ratio_key(ratio)) or {}
        seeds = item.get("seeds") or {}
        if sorted(str(seed) for seed in seeds) != [str(seed) for seed in range(FT_SEEDS)]:
            return False
    return True


def parse_results(log_file: Path) -> Dict[str, Dict[str, Any]]:
    parsed: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for raw_line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RATIO_RE.match(raw_line)
        if not match:
            continue
        label = float(match.group(1)) / 100.0
        seed_values = [float(value) for value in re.findall(r"[0-9.]+", match.group(2))]
        key = ratio_key(label)
        parsed[(key, "last")] = {
            "ratio": label,
            "seeds": {str(index): value for index, value in enumerate(seed_values)},
            "mean": float(match.group(3)),
            "std": float(match.group(4)),
        }
    return {key: value for (key, _), value in parsed.items()}


def command_for(dataset: str, checkpoint: Path) -> Tuple[List[str], Dict[str, Any]]:
    settings = DATASET_SETTINGS.get(dataset, {})
    batch_size = int(settings.get("batch_size", 32))
    workers = int(settings.get("workers", 1))
    checkpointing = bool(settings.get("checkpoint", False))
    ratio_arg = ",".join(f"{ratio:g}" for ratio in RATIOS)
    cmd = [
        str(PYTHON), "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(CONFIG),
        "--num-client", "10",
        "--num-rounds", "0",
        "--dirichlet-alpha", f"{ALPHA:g}",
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
        "--description", f"uea30ftratios_{dataset}_a{ALPHA:g}",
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


def run_dataset(dataset: str, timeout_sec: int) -> Dict[str, Any]:
    checkpoint = pick_checkpoint(dataset)
    cmd, settings = command_for(dataset, checkpoint)
    log_file = log_path(dataset)
    log_file.parent.mkdir(parents=True, exist_ok=True)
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
    with log_file.open("w", encoding="utf-8") as handle:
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
    ratios = parse_results(log_file)
    complete = return_code == 0 and all(
        ratio_key(ratio) in ratios and len(ratios[ratio_key(ratio)]["seeds"]) == FT_SEEDS
        for ratio in RATIOS
    )
    elapsed_match = ELAPSED_RE.findall(log_file.read_text(encoding="utf-8", errors="replace"))
    return {
        "dataset": dataset,
        "status": "complete" if complete else "failed",
        "started_at": started_at,
        "finished_at": now(),
        "return_code": return_code,
        "timed_out": timed_out,
        "wall_seconds": round(wall_seconds, 1),
        "ft_elapsed_seconds": float(elapsed_match[-1]) if elapsed_match else None,
        "checkpoint": file_signature(checkpoint),
        "command": cmd,
        "settings": settings,
        "protocol": {
            "federated_rounds": 20,
            "k": 10,
            "alpha": ALPHA,
            "seed": 42,
            "ft_ratios": list(RATIOS),
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "ft_min_samples": FT_MIN_SAMPLES,
            "encoder": "frozen",
            "classifier": "linear_head",
        },
        "ratios": ratios,
        "log": str(log_file.relative_to(ROOT)),
    }


def all_records(selected: Tuple[str, ...]) -> List[Dict[str, Any]]:
    records = []
    for dataset in selected:
        record = load_json(result_path(dataset), {})
        if not isinstance(record, dict):
            record = {}
        records.append(record)
    return records


def completed_count(record: Dict[str, Any]) -> int:
    ratios = record.get("ratios") or {}
    return sum(
        len((ratios.get(ratio_key(ratio)) or {}).get("seeds") or {}) == FT_SEEDS
        for ratio in RATIOS
    )


def write_tables(selected: Tuple[str, ...]) -> None:
    records = all_records(selected)
    by_dataset = {record.get("dataset"): record for record in records if record.get("dataset")}
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for ratio in RATIOS:
        lines = [
            f"# UEA30 downstream label ratio: {ratio_label(ratio)}",
            "",
            "Protocol: frozen FedCSL encoder + linear head; full test set; "
            "20-round `alpha=0.1` checkpoint.",
            "",
            "| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |",
            "|---|---:|---|---:|---|",
        ]
        for dataset in selected:
            record = by_dataset.get(dataset) or {}
            item = (record.get("ratios") or {}).get(ratio_key(ratio)) or {}
            seeds = item.get("seeds") or {}
            if len(seeds) == FT_SEEDS:
                accuracy = f"{item['mean']:.4f} ± {item['std']:.4f}"
                seed_text = ", ".join(f"{seeds[str(index)]:.4f}" for index in range(FT_SEEDS))
                status = "complete"
            else:
                accuracy = "-"
                seed_text = "-"
                status = record.get("status", "pending")
            runtime = record.get("wall_seconds", "-")
            lines.append(f"| {dataset} | {accuracy} | {seed_text} | {runtime} | {status} |")
        lines.extend([
            "",
            f"- Seeds: {FT_SEEDS} class-stratified subset draws per ratio.",
            f"- Validation split: {FT_VAL_SPLIT:g} when the labeled subset has at least "
            f"{FT_MIN_SAMPLES} samples; otherwise best-on-train.",
        ])
        atomic_write(ratio_path(ratio), "\n".join(lines) + "\n")

    total_cells = len(selected) * len(RATIOS)
    done_cells = sum(completed_count(record) for record in records)
    done_datasets = sum(completed_count(record) == len(RATIOS) for record in records)
    lines = [
        "# UEA30 downstream label-ratio evaluation",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: reuse 20-round `alpha=0.1` FedCSL checkpoints; freeze the encoder, "
        "extract features once, then train a linear head on each label ratio; evaluate "
        f"on the full test set with {FT_SEEDS} class-stratified subset seeds.",
        "",
        f"- Completed cells: {done_cells}/{total_cells}",
        f"- Completed datasets: {done_datasets}/{len(selected)}",
        "- Raw per-seed results: `task_logs/uea30_ft_ratios/runs/<dataset>.json`",
        "- Full logs: `task_logs/uea30_ft_ratios/logs/<dataset>.log`",
        "",
        "## Tables by ratio",
        "",
    ]
    for ratio in RATIOS:
        lines.append(f"- [{ratio_label(ratio)}](tables/ratio_{ratio_slug(ratio)}.md)")
    lines.extend([
        "",
        "## Label-efficiency matrix (mean accuracy)",
        "",
        "| Dataset | " + " | ".join(ratio_label(ratio) for ratio in RATIOS) + " |",
        "|---|" + "|".join("---:" for _ in RATIOS) + "|",
    ])
    for dataset in selected:
        record = by_dataset.get(dataset) or {}
        cells = []
        for ratio in RATIOS:
            item = (record.get("ratios") or {}).get(ratio_key(ratio)) or {}
            cells.append(f"{item['mean']:.4f}" if "mean" in item else "-")
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    atomic_write(SUMMARY_MD, "\n".join(lines) + "\n")

    payload = {
        "updated_at": now(),
        "dataset_count": len(selected),
        "completed_datasets": done_datasets,
        "completed_cells": done_cells,
        "expected_cells": total_cells,
        "ratios": list(RATIOS),
        "protocol": {
            "checkpoint": "20-round alpha=0.1 FedCSL best-round checkpoint",
            "k": 10,
            "seed": 42,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "ft_min_samples": FT_MIN_SAMPLES,
        },
        "datasets": records,
    }
    atomic_write(SUMMARY_JSON, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--timeout", type=int, default=None,
                        help="per-attempt timeout in seconds; dataset default is 7200")
    parser.add_argument("--retries", type=int, default=1,
                        help="retries after the first failed attempt")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    unknown = [dataset for dataset in args.datasets if dataset not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {', '.join(unknown)}")
    selected = tuple(args.datasets)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    write_tables(selected)
    if args.summary_only:
        return 0

    failures = 0
    log(f"starting {len(selected)} datasets, ratios={list(RATIOS)}, seeds={FT_SEEDS}")
    for index, dataset in enumerate(selected, start=1):
        checkpoint = pick_checkpoint(dataset)
        existing = load_json(result_path(dataset), {})
        if not args.force and isinstance(existing, dict) and is_complete(existing, checkpoint):
            log(f"[{index}/{len(selected)}] SKIP {dataset}: cached complete")
            continue
        settings = DATASET_SETTINGS.get(dataset, {})
        timeout_sec = args.timeout or int(settings.get("timeout", 7200))
        record: Dict[str, Any] = {}
        for attempt in range(1, args.retries + 2):
            log(f"[{index}/{len(selected)}] START {dataset} attempt={attempt} "
                f"batch={settings.get('batch_size', 32)} ckpt={checkpoint}")
            record = run_dataset(dataset, timeout_sec)
            record["attempt"] = attempt
            atomic_write(result_path(dataset), json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            write_tables(selected)
            if record["status"] == "complete":
                log(f"[{index}/{len(selected)}] END {dataset} complete "
                    f"wall={record['wall_seconds']}s")
                break
            log(f"[{index}/{len(selected)}] FAILED {dataset} attempt={attempt} "
                f"rc={record['return_code']} timeout={record['timed_out']} "
                f"see {record['log']}")
        if record.get("status") != "complete":
            failures += 1

    write_tables(selected)
    remaining = sum(
        completed_count(load_json(result_path(dataset), {})) < len(RATIOS)
        for dataset in selected
    )
    log(f"queue finished: {len(selected) - remaining}/{len(selected)} datasets complete; "
        f"{remaining} remaining")
    return 0 if failures == 0 and remaining == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
