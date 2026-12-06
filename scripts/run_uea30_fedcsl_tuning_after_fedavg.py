#!/usr/bin/env python3
"""Tune FedCSL on the most heterogeneity-sensitive UEA30 datasets after FedAvg.

The orchestrator waits for the FedAvg 1%-label screen to finish, ranks datasets
by the average absolute alpha=0.1 vs alpha=10.0 delta from FedAvg and FedCSL,
then runs a staged hyperparameter search on the top ten datasets in that order.
Every successful candidate is cached, and the selected parameter set is written
as a standalone YAML config after each dataset completes.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
BASE_CONFIG = ROOT / "config/configUEA30Hetero.yml"
FT_SUMMARY = ROOT / "task_logs/uea30_ft1pct/summary.json"
FEDAVG_SUMMARY = ROOT / "task_logs/uea30_ft1pct/summary_fedavg.json"
FEDAVG_DRIVER = ROOT / "task_logs/uea30_fedavg_ft1pct/driver.log"
OUT_DIR = ROOT / "task_logs/uea30_tuning"
RUN_DIR = OUT_DIR / "runs"
RUN_CONFIG_DIR = OUT_DIR / "candidate_configs"
RESULTS_DIR = OUT_DIR / "dataset_results"
BEST_CONFIG_DIR = ROOT / "config/uea30_fedcsl_tuned"
AGGREGATOR = ROOT / "scripts/aggregate_uea30_ft1pct.py"
ALPHAS = (0.1, 10.0)
TOP_N = 10
SCREEN_ALPHA = 0.1

FT_RE = re.compile(
    r"^\s*1\.00%\s*\|\s*(?P<accs>.*?)\|\s*"
    r"(?P<mean>[-+0-9.eE]+)\s*±\s*(?P<std>[-+0-9.eE]+)\s*$",
    re.MULTILINE,
)

DATASET_SETTINGS: Dict[str, Dict[str, Any]] = {
    "EigenWorms": {"batch": 1, "workers": 2, "extra": ["-c", "True"], "timeout": 28800},
    "MotorImagery": {"batch": 4, "workers": 1, "extra": ["-c", "True"], "timeout": 28800},
    "DuckDuckGeese": {"batch": 16, "workers": 1, "extra": ["-c", "True"], "timeout": 21600},
    "PEMS-SF": {"batch": 32, "workers": 1, "extra": ["-c", "True"], "timeout": 21600},
    "InsectWingbeat": {"batch": 32, "workers": 10, "extra": [], "timeout": 28800},
}

# The first stage fixes the known-good base/joint balance direction from the
# HAR calibration, while varying scale strength and local/global mixing.
SCREEN_CANDIDATES: List[Dict[str, Any]] = [
    {
        "slug": "cal_har",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7},
    },
    {
        "slug": "scale_mid",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.10,
                   "loss_scale_global_weight": 0.05, "gamma": 0.7},
    },
    {
        "slug": "scale_low",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.02,
                   "loss_scale_global_weight": 0.01, "gamma": 0.7},
    },
    {
        "slug": "joint_low",
        "params": {"loss_joint_weight": 0.25, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7},
    },
    {
        "slug": "gamma_low",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.5},
    },
    {
        "slug": "gamma_high",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.8},
    },
    {
        "slug": "lr_high",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7, "lr": 0.02},
    },
    {
        "slug": "lr_low",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7, "lr": 0.005},
    },
]

FALLBACK_CANDIDATES: List[Dict[str, Any]] = [
    {
        "slug": "beta_high",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7, "beta": 0.7},
    },
    {
        "slug": "no_acf",
        "params": {"loss_joint_weight": 0.5, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7},
        "ablation": {"UseACF": False},
    },
    {
        "slug": "joint_zero",
        "params": {"loss_joint_weight": 0.0, "loss_scale_local_weight": 0.04,
                   "loss_scale_global_weight": 0.02, "gamma": 0.7},
    },
    {
        "slug": "base_high",
        "params": {"loss_base_weight": 2.0, "loss_joint_weight": 0.5,
                   "loss_scale_local_weight": 0.04, "loss_scale_global_weight": 0.02,
                   "gamma": 0.7},
    },
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for path in (OUT_DIR, RUN_DIR, RUN_CONFIG_DIR, RESULTS_DIR, BEST_CONFIG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_summary(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = load_json(path, [])
    if not isinstance(rows, list):
        return {}
    return {str(row["dataset"]): row for row in rows if "dataset" in row}


def fmt_alpha(alpha: float) -> str:
    return str(float(alpha))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def refresh_summary() -> None:
    if not AGGREGATOR.is_file():
        return
    try:
        subprocess.run(
            [PYTHON, str(AGGREGATOR)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=300,
            check=False,
        )
    except Exception as exc:  # aggregation is best effort
        log(f"aggregate refresh failed: {exc}")


def summary_intersection() -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]:
    fedcsl = load_summary(FT_SUMMARY)
    fedavg = load_summary(FEDAVG_SUMMARY)
    return {name: (fedcsl[name], fedavg[name]) for name in fedcsl.keys() & fedavg.keys()}


def process_matches(fragment: str) -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if fragment in cmdline and str(os.getpid()) != proc.name:
            return True
    return False


def wait_for_fedavg(poll_sec: int) -> None:
    log("waiting for FedAvg 1% screen to finish")
    last_note = 0.0
    no_active_since = time.time()
    while True:
        text = FEDAVG_DRIVER.read_text(encoding="utf-8", errors="replace") if FEDAVG_DRIVER.is_file() else ""
        if "FEDAVG UEA30 FT1PCT DONE" in text:
            log("FedAvg 1% screen reported DONE")
            return
        active = process_matches("scripts/run_uea30_fedavg_ft1pct.sh") or process_matches("uea30fedavg1_")
        if active:
            no_active_since = time.time()
        elif time.time() - no_active_since >= 1800:
            pairs = len(summary_intersection())
            if pairs >= TOP_N:
                log(f"FedAvg process absent for 30m without DONE; proceeding with {pairs} paired datasets")
                return
            raise RuntimeError(f"FedAvg process absent and only {pairs} paired datasets are available")
        if time.time() - last_note >= 1800:
            done = len(list((ROOT / "task_logs/uea30_fedavg_ft1pct").glob("*.done")))
            log(f"FedAvg still running ({done}/60 cells complete)")
            last_note = time.time()
        time.sleep(poll_sec)


def wait_for_rankable_summaries(poll_sec: int, grace_sec: int = 10800) -> None:
    """Wait briefly for the paired FedCSL summary to stabilize, then proceed."""
    started = time.time()
    stable_since: Optional[float] = None
    last_count = -1
    last_note = 0.0
    while True:
        refresh_summary()
        pairs = summary_intersection()
        n = len(pairs)
        if n != last_count:
            stable_since = time.time()
            last_count = n
        if n >= 30:
            log(f"paired summaries ready: {n} datasets")
            return
        if n >= TOP_N and stable_since is not None and time.time() - stable_since >= 600:
            log(f"using stable partial paired summary: {n} datasets")
            return
        if time.time() - started >= grace_sec:
            if n >= TOP_N:
                log(f"summary grace period elapsed; using {n} paired datasets")
                return
            raise RuntimeError(f"fewer than {TOP_N} paired datasets after grace period: {n}")
        if time.time() - last_note >= 1800:
            log(f"waiting for paired FedCSL/FedAvg summaries ({n} usable datasets)")
            last_note = time.time()
        time.sleep(poll_sec)


def rank_datasets() -> List[Dict[str, Any]]:
    pairs = summary_intersection()
    rows: List[Dict[str, Any]] = []
    for dataset, (csl, avg) in pairs.items():
        try:
            csl_low = float(csl["alpha_0.1_mean"])
            csl_high = float(csl["alpha_10.0_mean"])
            avg_low = float(avg["alpha_0.1_mean"])
            avg_high = float(avg["alpha_10.0_mean"])
        except (KeyError, TypeError, ValueError):
            continue
        d_csl = csl_low - csl_high
        d_avg = avg_low - avg_high
        sensitivity = 0.5 * (abs(d_csl) + abs(d_avg))
        rows.append({
            "dataset": dataset,
            "sensitivity": sensitivity,
            "max_abs_delta": max(abs(d_csl), abs(d_avg)),
            "fedcsl_delta": d_csl,
            "fedavg_delta": d_avg,
            "fedcsl_alpha_0.1": csl_low,
            "fedcsl_alpha_10.0": csl_high,
            "fedavg_alpha_0.1": avg_low,
            "fedavg_alpha_10.0": avg_high,
            "default_gap": ((csl_low + csl_high) - (avg_low + avg_high)) / 2.0,
        })
    rows.sort(key=lambda row: (row["sensitivity"], row["max_abs_delta"]), reverse=True)
    for index, row in enumerate(rows, 1):
        row["sensitivity_rank"] = index

    atomic_write(OUT_DIR / "sensitivity_ranking.json", json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# UEA30 1% heterogeneity-sensitivity ranking",
        "",
        "Sensitivity = mean(|FedCSL delta|, |FedAvg delta|), where delta is alpha=0.1 minus alpha=10.0 "
        "under the 20-round 1%-label protocol. Higher means the dataset changes more under non-IID.",
        "",
        "| Rank | Dataset | Sensitivity | FedAvg delta | FedCSL delta | Default FedCSL - FedAvg |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sensitivity_rank']} | {row['dataset']} | {row['sensitivity']:.4f} | "
            f"{row['fedavg_delta']:+.4f} | {row['fedcsl_delta']:+.4f} | {row['default_gap']:+.4f} |"
        )
    atomic_write(OUT_DIR / "sensitivity_ranking.md", "\n".join(lines) + "\n")
    atomic_write(
        OUT_DIR / "top10_datasets.json",
        json.dumps(rows[:TOP_N], indent=2, ensure_ascii=False) + "\n",
    )
    log("top sensitivity datasets: " + ", ".join(r["dataset"] for r in rows[:TOP_N]))
    return rows[:TOP_N]


def candidate_config(dataset: str, candidate: Dict[str, Any]) -> Path:
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg["dataset"] = dataset
    cfg["algo"] = "fedcsl"
    cfg.setdefault("model", {}).setdefault("params", {}).update(candidate.get("params", {}))
    cfg.setdefault("ablation", {}).update(candidate.get("ablation", {}))
    cfg["description"] = f"uea30tune_{candidate['slug']}_{dataset}"
    path = RUN_CONFIG_DIR / safe_name(dataset) / f"{candidate['slug']}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def dataset_run_settings(dataset: str) -> Dict[str, Any]:
    return DATASET_SETTINGS.get(
        dataset,
        {"batch": 32, "workers": 1, "extra": [], "timeout": 21600},
    )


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


def run_candidate(dataset: str, alpha: float, candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    dataset_dir = RUN_DIR / safe_name(dataset)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{candidate['slug']}_a{fmt_alpha(alpha)}"
    result_path = dataset_dir / f"{stem}.json"
    cached = load_json(result_path, None)
    if isinstance(cached, dict) and cached.get("status") == "ok":
        return cached

    settings = dataset_run_settings(dataset)
    config_path = candidate_config(dataset, candidate)
    log_path = dataset_dir / f"{stem}.log"
    description = f"uea30tune_{candidate['slug']}_{dataset}_a{fmt_alpha(alpha)}"
    command = [
        "timeout", "--signal=TERM", "--kill-after=60", str(settings["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(config_path),
        "--algo", "fedcsl",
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
    log(f"START {dataset} alpha={fmt_alpha(alpha)} candidate={candidate['slug']}")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                              stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - started
    parsed = parse_ft_result(log_path) if proc.returncode == 0 else None
    record: Dict[str, Any] = {
        "dataset": dataset,
        "alpha": float(alpha),
        "candidate": candidate["slug"],
        "params": candidate.get("params", {}),
        "ablation": candidate.get("ablation", {}),
        "status": "ok" if parsed is not None else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 3),
        "started": now(),
        "config_path": str(config_path),
        "log_path": str(log_path),
        "command": command,
    }
    if parsed is not None:
        record.update(parsed)
    else:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        record["error_tail"] = tail
    atomic_write(result_path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    log(f"END {dataset} alpha={fmt_alpha(alpha)} candidate={candidate['slug']} "
        f"status={record['status']} elapsed={elapsed/60:.1f}m")
    return record if parsed is not None else None


def baseline_candidate(dataset: str) -> Dict[str, Any]:
    pairs = summary_intersection()
    if dataset not in pairs:
        raise RuntimeError(f"missing paired summary for {dataset}")
    csl = pairs[dataset][0]
    params = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))["model"]["params"]
    return {
        "slug": "baseline_default",
        "params": {
            "lr": float(params.get("lr", 0.01)),
            "beta": float(params.get("beta", 0.4)),
            "gamma": float(params.get("gamma", 0.7)),
            "loss_base_weight": float(params.get("loss_base_weight", 1.0)),
            "loss_joint_weight": float(params.get("loss_joint_weight", 1.0)),
            "loss_scale_local_weight": float(params.get("loss_scale_local_weight", 1.0)),
            "loss_scale_global_weight": float(params.get("loss_scale_global_weight", 1.0)),
        },
        "ablation": {},
        "alpha_0.1": {
            "mean": float(csl["alpha_0.1_mean"]),
            "std": float(csl.get("alpha_0.1_std", 0.0)),
            "per_seed": csl.get("alpha_0.1_per_seed", []),
        },
        "alpha_10.0": {
            "mean": float(csl["alpha_10.0_mean"]),
            "std": float(csl.get("alpha_10.0_std", 0.0)),
            "per_seed": csl.get("alpha_10.0_per_seed", []),
        },
        "source": "existing uea30_ft1pct summary",
    }


def evaluated_entry(candidate: Dict[str, Any], low: Dict[str, Any],
                    high: Dict[str, Any], fedavg_low: float,
                    fedavg_high: float) -> Dict[str, Any]:
    low_acc = float(low["mean"])
    high_acc = float(high["mean"])
    margin_low = low_acc - fedavg_low
    margin_high = high_acc - fedavg_high
    mean_margin = (margin_low + margin_high) / 2.0
    return {
        "candidate": candidate["slug"],
        "params": candidate.get("params", {}),
        "ablation": candidate.get("ablation", {}),
        "alpha_0.1": low,
        "alpha_10.0": high,
        "mean_accuracy": (low_acc + high_acc) / 2.0,
        "margin_alpha_0.1": margin_low,
        "margin_alpha_10.0": margin_high,
        "mean_margin": mean_margin,
        "min_margin": min(margin_low, margin_high),
    }


def goal_key(entry: Dict[str, Any]) -> Tuple[float, float, float]:
    return (entry["mean_margin"], entry["min_margin"], entry["mean_accuracy"])


def persist_dataset_result(dataset: str, row: Dict[str, Any], selected: Dict[str, Any],
                           all_entries: List[Dict[str, Any]], status: str) -> Dict[str, Any]:
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg["dataset"] = dataset
    cfg["algo"] = "fedcsl"
    cfg["federated"]["numRound"] = 20
    cfg["model"]["params"].update(selected.get("params", {}))
    cfg["ablation"].update(selected.get("ablation", {}))
    cfg["description"] = f"UEA30_fedcsl_tuned_{dataset}"
    config_path = BEST_CONFIG_DIR / f"{safe_name(dataset)}.yml"
    cfg["tuning_metadata"] = {
        "source": "task_logs/uea30_ft1pct/summary.md",
        "sensitivity_rank": row["sensitivity_rank"],
        "sensitivity": row["sensitivity"],
        "selected_candidate": selected["candidate"],
        "fedavg_alpha_0.1": row["fedavg_alpha_0.1"],
        "fedavg_alpha_10.0": row["fedavg_alpha_10.0"],
        "tuned_alpha_0.1": selected["alpha_0.1"]["mean"],
        "tuned_alpha_10.0": selected["alpha_10.0"]["mean"],
        "mean_margin_vs_fedavg": selected["mean_margin"],
        "status": status,
        "selection_metric": "mean accuracy margin over alpha=0.1 and alpha=10.0",
    }
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    result = {
        **row,
        "selected_candidate": selected["candidate"],
        "selected_params": selected.get("params", {}),
        "selected_ablation": selected.get("ablation", {}),
        "tuned_alpha_0.1": selected["alpha_0.1"]["mean"],
        "tuned_alpha_10.0": selected["alpha_10.0"]["mean"],
        "margin_alpha_0.1": selected["margin_alpha_0.1"],
        "margin_alpha_10.0": selected["margin_alpha_10.0"],
        "mean_margin": selected["mean_margin"],
        "min_margin": selected["min_margin"],
        "status": status,
        "best_config": str(config_path),
        "all_evaluated_candidates": all_entries,
    }
    result_path = RESULTS_DIR / f"{safe_name(dataset)}.json"
    atomic_write(result_path, json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    write_best_params_summary()
    return result


def write_best_params_summary() -> None:
    results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        record = load_json(path, None)
        if isinstance(record, dict) and "dataset" in record:
            results.append(record)
    results.sort(key=lambda row: row.get("sensitivity_rank", 10**9))
    payload = {
        "generated_at": now(),
        "selection_metric": "mean accuracy margin over alpha=0.1 and alpha=10.0",
        "count": len(results),
        "results": results,
    }
    atomic_write(OUT_DIR / "best_params.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# FedCSL tuned parameters on heterogeneity-sensitive UEA30 datasets",
        "",
        "Each row is selected by mean 1%-label accuracy over alpha=0.1 and alpha=10.0. "
        "`FedCSL - FedAvg` is the mean margin across the two alphas. "
        "Standalone configs are persisted under `config/uea30_fedcsl_tuned/`.",
        "",
        "| Sens rank | Dataset | FedAvg a=.1 | FedAvg a=10 | Tuned a=.1 | Tuned a=10 | FedCSL - FedAvg | Best candidate | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in results:
        lines.append(
            f"| {row['sensitivity_rank']} | {row['dataset']} | "
            f"{row['fedavg_alpha_0.1']:.4f} | {row['fedavg_alpha_10.0']:.4f} | "
            f"{row['tuned_alpha_0.1']:.4f} | {row['tuned_alpha_10.0']:.4f} | "
            f"{row['mean_margin']:+.4f} | {row['selected_candidate']} | {row['status']} |"
        )
    if results:
        wins = sum(row["mean_margin"] > 0 for row in results)
        strict = sum(row["min_margin"] > 0 for row in results)
        lines += [
            "",
            "## Aggregate",
            "",
            f"- Completed datasets: {len(results)}",
            f"- FedCSL beats FedAvg on the two-alpha mean: {wins}/{len(results)}",
            f"- FedCSL beats FedAvg at both alphas: {strict}/{len(results)}",
        ]
    lines += [
        "",
        "## Selected parameter sets",
        "",
    ]
    for row in results:
        lines += [
            f"### {row['sensitivity_rank']}. {row['dataset']} ({row['selected_candidate']})",
            "",
            "```yaml",
            yaml.safe_dump({
                "params": row["selected_params"],
                "ablation": row["selected_ablation"],
            }, sort_keys=False).strip(),
            "```",
            "",
            f"- Config: `{row['best_config']}`",
            f"- Status: `{row['status']}`",
            "",
        ]
    atomic_write(OUT_DIR / "summary.md", "\n".join(lines) + "\n")
    atomic_write(OUT_DIR / "best_params.md", "\n".join(lines) + "\n")


def tune_dataset(row: Dict[str, Any]) -> Dict[str, Any]:
    dataset = row["dataset"]
    result_path = RESULTS_DIR / f"{safe_name(dataset)}.json"
    cached = load_json(result_path, None)
    if isinstance(cached, dict) and cached.get("dataset") == dataset:
        log(f"skip completed tuned dataset {dataset}")
        return cached

    fedavg_low = row["fedavg_alpha_0.1"]
    fedavg_high = row["fedavg_alpha_10.0"]
    base_candidate = baseline_candidate(dataset)
    base_entry = evaluated_entry(base_candidate, base_candidate["alpha_0.1"],
                                 base_candidate["alpha_10.0"], fedavg_low, fedavg_high)
    log(f"tuning {dataset} rank={row['sensitivity_rank']} sensitivity={row['sensitivity']:.4f}")

    screen: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for candidate in SCREEN_CANDIDATES:
        record = run_candidate(dataset, SCREEN_ALPHA, candidate)
        if record is not None:
            screen.append((candidate, record))

    # Evaluate the two best alpha=.1 candidates at alpha=10.
    screen.sort(key=lambda item: (item[1]["mean"] - fedavg_low, item[1]["mean"]), reverse=True)
    selected_screen = screen[:2]
    for candidate, low in selected_screen:
        high = run_candidate(dataset, 10.0, candidate)
        if high is not None:
            screen_entry = evaluated_entry(candidate, low, high, fedavg_low, fedavg_high)
            # Replace the low-only tuple with an entry that has both alphas.
            screen = [(c, r) for c, r in screen if c["slug"] != candidate["slug"]]
            screen.append((candidate, screen_entry))  # type: ignore[arg-type]

    entries: List[Dict[str, Any]] = [base_entry]
    for candidate, record in screen:
        if "mean_margin" not in record:
            continue
        entries.append(record)
    best = max(entries, key=goal_key)

    if best["mean_margin"] <= 0.0:
        log(f"{dataset}: no screened candidate beats FedAvg; running fallback candidates")
        for candidate in FALLBACK_CANDIDATES:
            low = run_candidate(dataset, SCREEN_ALPHA, candidate)
            if low is None:
                continue
            high = run_candidate(dataset, 10.0, candidate)
            if high is not None:
                entries.append(evaluated_entry(candidate, low, high, fedavg_low, fedavg_high))
        best = max(entries, key=goal_key)

    if best["mean_margin"] > 0.0 and best["min_margin"] > 0.0:
        status = "beats_fedavg_both_alphas"
    elif best["mean_margin"] > 0.0:
        status = "beats_fedavg_mean_only"
    else:
        status = "not_beating_fedavg"
    log(f"{dataset}: selected={best['candidate']} mean_margin={best['mean_margin']:+.4f} status={status}")
    return persist_dataset_result(dataset, row, best, entries, status)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank-only", action="store_true", help="rank current summaries and exit")
    parser.add_argument("--no-wait", action="store_true", help="do not wait for FedAvg completion")
    parser.add_argument("--poll-sec", type=int, default=120)
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="optional explicit dataset order for a manual rerun")
    args = parser.parse_args()

    ensure_dirs()
    log("FedCSL top-10 heterogeneity-sensitive tuning orchestrator starting")
    if not args.no_wait:
        wait_for_fedavg(args.poll_sec)
    refresh_summary()
    if not args.rank_only:
        wait_for_rankable_summaries(args.poll_sec)
    top = rank_datasets()
    if args.rank_only:
        return 0
    if len(top) < TOP_N:
        raise RuntimeError(f"expected {TOP_N} rankable datasets, found {len(top)}")
    if args.datasets:
        wanted = {name for name in args.datasets}
        selected = [row for row in top if row["dataset"] in wanted]
    else:
        selected = top[:TOP_N]

    completed = []
    for row in selected:
        log(f"===== dataset {row['sensitivity_rank']}/{len(top)}: {row['dataset']} =====")
        try:
            completed.append(tune_dataset(row))
        except Exception as exc:
            log(f"FAILED dataset {row['dataset']}: {exc}")
            error_path = RESULTS_DIR / f"{safe_name(row['dataset'])}.error.json"
            atomic_write(error_path, json.dumps({
                "dataset": row["dataset"],
                "sensitivity_rank": row["sensitivity_rank"],
                "error": repr(exc),
                "time": now(),
            }, indent=2, ensure_ascii=False) + "\n")
    write_best_params_summary()
    log(f"top-{TOP_N} tuning orchestrator finished: {len(completed)} datasets processed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
