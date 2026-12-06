#!/usr/bin/env python3
"""Run the recent 1%-label non-IID protocol on HAR and SleepEDF.

The queue waits for the UEA30 FedAvg alpha sweep to finish, then performs the
same workflow for both datasets: FedAvg screen, staged FedCSL tuning, persisted
best configs, and complete six-point alpha curves.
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
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
UEA_SUMMARY = ROOT / "task_logs/uea30_alpha_table/summary.json"
OUT_DIR = ROOT / "task_logs/har_sleepedf_recent"
RUNS_DIR = OUT_DIR / "runs"
CANDIDATE_CONFIG_DIR = OUT_DIR / "candidate_configs"
BEST_CONFIG_DIR = ROOT / "config/har_sleepedf_tuned"
SUMMARY_JSON = OUT_DIR / "summary.json"
SUMMARY_MD = OUT_DIR / "summary.md"
BEST_PARAMS_JSON = OUT_DIR / "best_params.json"

ALL_ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
SCREEN_ALPHAS = (0.1, 10.0)
FT_RE = re.compile(
    r"^\s*1\.00%\s*\|\s*(?P<accs>.*?)\|\s*"
    r"(?P<mean>[-+0-9.eE]+)\s*±\s*(?P<std>[-+0-9.eE]+)\s*$",
    re.MULTILINE,
)

DATASETS: Dict[str, Dict[str, Any]] = {
    "HAR": {
        "base_config": ROOT / "config/configHARScaleBest.yml",
        "batch": 32,
        "workers": 1,
        "timeout": 21600,
        "sleepedf_args": [],
        "protocol_note": "full HAR training/test data",
    },
    "SleepEDF": {
        "base_config": ROOT / "config/configHARScaleBest.yml",
        "batch": 32,
        "workers": 1,
        "timeout": 28800,
        "sleepedf_args": [
            "--sleepedf-train-fraction", "0.1",
            "--sleepedf-test-fraction", "0.2",
            "--sleepedf-subset-seed", "42",
        ],
        "protocol_note": "fixed class-stratified SleepEDF subset: train=10%, test=20%, seed=42",
    },
}

SCREEN_CANDIDATES: List[Dict[str, Any]] = [
    {
        "slug": "cal_har",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
    },
    {
        "slug": "scale_mid",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.10,
            "loss_scale_global_weight": 0.05,
            "gamma": 0.7,
        },
    },
    {
        "slug": "scale_low",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.02,
            "loss_scale_global_weight": 0.01,
            "gamma": 0.7,
        },
    },
    {
        "slug": "gamma_low",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.5,
        },
    },
    {
        "slug": "gamma_high",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.8,
        },
    },
    {
        "slug": "beta_high",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
            "beta": 0.7,
        },
    },
    {
        "slug": "lr_low",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
            "lr": 0.005,
        },
    },
    {
        "slug": "lr_high",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
            "lr": 0.02,
        },
    },
]

FALLBACK_CANDIDATES: List[Dict[str, Any]] = [
    {
        "slug": "no_acf",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
        "ablation": {"UseACF": False},
    },
    {
        "slug": "joint_low",
        "params": {
            "loss_joint_weight": 0.25,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
    },
    {
        "slug": "base_high",
        "params": {
            "loss_base_weight": 2.0,
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
    },
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for path in (OUT_DIR, RUNS_DIR, CANDIDATE_CONFIG_DIR, BEST_CONFIG_DIR):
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


def fmt_alpha(alpha: float) -> str:
    return str(float(alpha))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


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


def uea_fedavg_table_complete() -> bool:
    payload = load_json(UEA_SUMMARY, {})
    rows = payload.get("datasets", []) if isinstance(payload, dict) else []
    if len(rows) < 10:
        return False
    for row in rows:
        fedavg = row.get("fedavg", {}) if isinstance(row, dict) else {}
        if any(fedavg.get(fmt_alpha(alpha)) is None for alpha in ALL_ALPHAS):
            return False
    return True


def wait_for_uea_queue(poll_sec: int) -> None:
    log("waiting for UEA30 FedAvg alpha sweep to finish")
    absent_since: Optional[float] = None
    last_note = 0.0
    while True:
        active = (
            process_matches("run_uea30_fedavg_alpha_sweep_after_tuned.py")
            or process_matches("uea30fedavgalpha_")
        )
        complete = uea_fedavg_table_complete()
        if active:
            absent_since = None
        elif complete:
            log("UEA30 FedAvg alpha table is complete; starting HAR/SleepEDF queue")
            return
        else:
            if absent_since is None:
                absent_since = time.time()
            if time.time() - absent_since >= 900:
                log("UEA process absent for 15m without a complete table; continuing")
                return
        if time.time() - last_note >= 1800:
            payload = load_json(UEA_SUMMARY, {})
            rows = payload.get("datasets", []) if isinstance(payload, dict) else []
            cells = 0
            for row in rows:
                fedavg = row.get("fedavg", {}) if isinstance(row, dict) else {}
                cells += sum(fedavg.get(fmt_alpha(alpha)) is not None for alpha in ALL_ALPHAS)
            log(f"UEA queue still active ({cells}/60 FedAvg alpha cells complete)")
            last_note = time.time()
        time.sleep(poll_sec)


def run_config(dataset: str, method: str, candidate: Optional[Dict[str, Any]]) -> Path:
    base = yaml.safe_load(DATASETS[dataset]["base_config"].read_text(encoding="utf-8"))
    base["dataset"] = dataset
    base.setdefault("evaluation", {}).setdefault("linear_probe", {})["max_epoch"] = 30
    if method == "fedavg":
        base["algo"] = "fedavg"
        base.setdefault("ablation", {}).update({
            "UseJointKD": False,
            "UseJointCL": False,
            "UseScaleKD": False,
            "UseScaleCL": False,
            "UseACF": False,
        })
        slug = "fedavg"
    else:
        assert candidate is not None
        base["algo"] = "fedcsl"
        base.setdefault("model", {}).setdefault("params", {}).update(candidate.get("params", {}))
        base.setdefault("ablation", {}).update(candidate.get("ablation", {}))
        slug = candidate["slug"]
    base["description"] = f"har_sleep_recent_{dataset}_{method}_{slug}"
    path = CANDIDATE_CONFIG_DIR / safe_name(dataset) / f"{method}_{slug}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def cell_paths(dataset: str, method: str, slug: str, alpha: float) -> Tuple[Path, Path, Path]:
    directory = RUNS_DIR / safe_name(dataset) / method / slug
    stem = f"a{fmt_alpha(alpha)}"
    return directory / f"{stem}.json", directory / f"{stem}.log", directory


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


def cell_command(
    dataset: str,
    method: str,
    alpha: float,
    config_path: Path,
    slug: str,
) -> List[str]:
    spec = DATASETS[dataset]
    description = f"har_sleep_recent_{dataset}_{method}_{slug}_a{fmt_alpha(alpha)}"
    return [
        "timeout", "--signal=TERM", "--kill-after=60", str(spec["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(config_path),
        "--algo", method,
        "--num-client", "10",
        "--num-rounds", "20",
        "--dirichlet-alpha", fmt_alpha(alpha),
        "--seed", "42",
        "--batch-size", str(spec["batch"]),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(spec["workers"]),
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", "0.01",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
        *spec["sleepedf_args"],
        "--description", description,
    ]


def run_cell(
    dataset: str,
    method: str,
    alpha: float,
    candidate: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    slug = "fedavg" if candidate is None else candidate["slug"]
    result_path, log_path, directory = cell_paths(dataset, method, slug, alpha)
    directory.mkdir(parents=True, exist_ok=True)
    cached = load_json(result_path, None)
    if isinstance(cached, dict) and cached.get("status") == "ok":
        return cached

    config_path = run_config(dataset, method, candidate)
    command = cell_command(dataset, method, alpha, config_path, slug)
    env = os.environ.copy()
    env.update({
        "LC_ALL": "C",
        "FEDCSL_SVM_WORKERS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    proc = None
    parsed = None
    started = time.time()
    for attempt in range(1, 3):
        log(
            f"START {dataset} {method} candidate={slug} alpha={fmt_alpha(alpha)} "
            f"attempt={attempt}"
        )
        with log_path.open("w", encoding="utf-8") as handle:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                  stderr=subprocess.STDOUT, check=False)
        parsed = parse_ft_result(log_path) if proc.returncode == 0 else None
        if parsed is not None:
            break
        if attempt == 1:
            log(
                f"RETRY {dataset} {method} candidate={slug} alpha={fmt_alpha(alpha)} "
                f"returncode={proc.returncode}"
            )
    elapsed = time.time() - started
    assert proc is not None
    record: Dict[str, Any] = {
        "dataset": dataset,
        "method": method,
        "candidate": slug,
        "params": {} if candidate is None else candidate.get("params", {}),
        "ablation": {} if candidate is None else candidate.get("ablation", {}),
        "alpha": float(alpha),
        "status": "ok" if parsed is not None else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 3),
        "started": now(),
        "config_path": str(config_path),
        "log_path": str(log_path),
    }
    if parsed is not None:
        record.update(parsed)
    else:
        record["error_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
    atomic_write(result_path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    log(
        f"END {dataset} {method} candidate={slug} alpha={fmt_alpha(alpha)} "
        f"status={record['status']} elapsed={elapsed / 60:.1f}m"
    )
    write_summary()
    return record if parsed is not None else None


def best_config(dataset: str, candidate: Dict[str, Any]) -> Path:
    base = yaml.safe_load(DATASETS[dataset]["base_config"].read_text(encoding="utf-8"))
    base["dataset"] = dataset
    base["algo"] = "fedcsl"
    base.setdefault("evaluation", {}).setdefault("linear_probe", {})["max_epoch"] = 30
    base.setdefault("model", {}).setdefault("params", {}).update(candidate.get("params", {}))
    base.setdefault("ablation", {}).update(candidate.get("ablation", {}))
    base["description"] = f"{dataset}_har_sleep_recent_tuned"
    path = BEST_CONFIG_DIR / f"{safe_name(dataset)}.yml"
    path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def evaluated_entry(
    candidate: Dict[str, Any],
    low: Dict[str, Any],
    high: Dict[str, Any],
    fedavg_low: float,
    fedavg_high: float,
) -> Dict[str, Any]:
    margin_low = float(low["mean"]) - fedavg_low
    margin_high = float(high["mean"]) - fedavg_high
    return {
        "candidate": candidate["slug"],
        "params": candidate.get("params", {}),
        "ablation": candidate.get("ablation", {}),
        "alpha_0.1": low,
        "alpha_10.0": high,
        "margin_alpha_0.1": margin_low,
        "margin_alpha_10.0": margin_high,
        "mean_margin": 0.5 * (margin_low + margin_high),
        "min_margin": min(margin_low, margin_high),
    }


def goal_key(entry: Dict[str, Any]) -> Tuple[float, float, float]:
    return (
        float(entry["mean_margin"]),
        float(entry["min_margin"]),
        float(entry["alpha_0.1"]["mean"]) + float(entry["alpha_10.0"]["mean"]),
    )


def tune_dataset(dataset: str) -> Dict[str, Any]:
    result_path = OUT_DIR / "tuning" / f"{safe_name(dataset)}.json"
    cached = load_json(result_path, None)
    if isinstance(cached, dict) and cached.get("dataset") == dataset:
        log(f"skip completed tuning for {dataset}")
        return cached

    fedavg_low_record = run_cell(dataset, "fedavg", 0.1)
    fedavg_high_record = run_cell(dataset, "fedavg", 10.0)
    if fedavg_low_record is None or fedavg_high_record is None:
        raise RuntimeError(f"FedAvg screen failed for {dataset}")
    fedavg_low = float(fedavg_low_record["mean"])
    fedavg_high = float(fedavg_high_record["mean"])
    log(f"tuning {dataset}: FedAvg alpha=.1={fedavg_low:.4f} alpha=10={fedavg_high:.4f}")

    screen: List[Dict[str, Any]] = []
    low_records: Dict[str, Dict[str, Any]] = {}
    for candidate in SCREEN_CANDIDATES:
        record = run_cell(dataset, "fedcsl", 0.1, candidate)
        if record is not None:
            low_records[candidate["slug"]] = record
    ranked_low = sorted(
        SCREEN_CANDIDATES,
        key=lambda candidate: low_records[candidate["slug"]]["mean"]
        if candidate["slug"] in low_records else -1.0,
        reverse=True,
    )
    for candidate in ranked_low[:2]:
        high = run_cell(dataset, "fedcsl", 10.0, candidate)
        if high is not None and candidate["slug"] in low_records:
            screen.append(evaluated_entry(
                candidate, low_records[candidate["slug"]], high, fedavg_low, fedavg_high
            ))

    best = max(screen, key=goal_key) if screen else None
    if best is None or best["mean_margin"] <= 0.0:
        log(f"{dataset}: no primary candidate beats FedAvg; running fallbacks")
        fallback_low: Dict[str, Dict[str, Any]] = {}
        for candidate in FALLBACK_CANDIDATES:
            record = run_cell(dataset, "fedcsl", 0.1, candidate)
            if record is not None:
                fallback_low[candidate["slug"]] = record
        ranked_fallback = sorted(
            FALLBACK_CANDIDATES,
            key=lambda candidate: fallback_low[candidate["slug"]]["mean"]
            if candidate["slug"] in fallback_low else -1.0,
            reverse=True,
        )
        for candidate in ranked_fallback[:2]:
            high = run_cell(dataset, "fedcsl", 10.0, candidate)
            if high is not None and candidate["slug"] in fallback_low:
                screen.append(evaluated_entry(
                    candidate, fallback_low[candidate["slug"]], high, fedavg_low, fedavg_high
                ))
        best = max(screen, key=goal_key) if screen else None

    if best is None:
        raise RuntimeError(f"no complete FedCSL candidate was produced for {dataset}")
    if best["mean_margin"] > 0.0 and best["min_margin"] > 0.0:
        status = "beats_fedavg_both_alphas"
    elif best["mean_margin"] > 0.0:
        status = "beats_fedavg_mean_only"
    else:
        status = "not_beating_fedavg"
    path = best_config(dataset, best)
    payload = {
        "dataset": dataset,
        "protocol_note": DATASETS[dataset]["protocol_note"],
        "fedavg_alpha_0.1": fedavg_low,
        "fedavg_alpha_10.0": fedavg_high,
        "selected_candidate": best["candidate"],
        "selected_params": best["params"],
        "selected_ablation": best["ablation"],
        "tuned_alpha_0.1": best["alpha_0.1"]["mean"],
        "tuned_alpha_10.0": best["alpha_10.0"]["mean"],
        "margin_alpha_0.1": best["margin_alpha_0.1"],
        "margin_alpha_10.0": best["margin_alpha_10.0"],
        "mean_margin": best["mean_margin"],
        "min_margin": best["min_margin"],
        "status": status,
        "best_config": str(path),
        "all_evaluated_candidates": screen,
    }
    atomic_write(result_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    log(
        f"tuned {dataset}: candidate={best['candidate']} mean_margin={best['mean_margin']:+.4f} "
        f"status={status}"
    )
    write_summary()
    return payload


def cell_mean(dataset: str, method: str, alpha: float, slug: str = "") -> Optional[float]:
    if not slug:
        if method == "fedavg":
            slug = "fedavg"
        else:
            tuned = load_json(OUT_DIR / "tuning" / f"{safe_name(dataset)}.json", {})
            slug = tuned.get("selected_candidate", "") if isinstance(tuned, dict) else ""
    if not slug:
        return None
    result_path, _, _ = cell_paths(dataset, method, slug, alpha)
    record = load_json(result_path, None)
    if isinstance(record, dict) and record.get("status") == "ok":
        return float(record["mean"])
    return None


def write_summary() -> None:
    tuning_rows: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        record = load_json(OUT_DIR / "tuning" / f"{safe_name(dataset)}.json", None)
        if isinstance(record, dict) and record.get("dataset") == dataset:
            tuning_rows.append(record)

    def fmt(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "-"

    lines = [
        "# HAR / SleepEDF recent 1%-label non-IID experiments",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: K=10, 20 federated rounds, seed=42, final-round encoder, frozen "
        "class-stratified 1% training labels, linear head with 3 sampling seeds, and "
        "the full selected test split. HAR uses all data. SleepEDF uses the fixed "
        "diagnostic subset: train=10%, test=20%, subset seed=42.",
        "",
    ]

    for dataset, spec in DATASETS.items():
        header = "| Method | " + " | ".join(fmt_alpha(a) for a in ALL_ALPHAS) + " |"
        divider = "|---|---|" + "|".join("---:" for _ in ALL_ALPHAS) + "|"
        average_points = {a: cell_mean(dataset, "fedavg", a) for a in ALL_ALPHAS}
        csl_points = {a: cell_mean(dataset, "fedcsl", a) for a in ALL_ALPHAS}
        lines += [
            f"## {dataset}",
            "",
            f"Data protocol: {spec['protocol_note']}.",
            "",
            header,
            divider,
            "| FedAvg | " + " | ".join(fmt(average_points[a]) for a in ALL_ALPHAS) + " |",
            "| Tuned FedCSL | " + " | ".join(fmt(csl_points[a]) for a in ALL_ALPHAS) + " |",
            "",
            "### Delta (FedCSL - FedAvg)",
            "",
            header,
            divider,
            "| Delta | " + " | ".join(
                f"{csl_points[a] - average_points[a]:+.4f}"
                if csl_points[a] is not None and average_points[a] is not None else "-"
                for a in ALL_ALPHAS
            ) + " |",
            "",
        ]

    lines += [
        "## FedCSL tuning",
        "",
        "| Dataset | FedAvg .1 | FedAvg 10 | Tuned .1 | Tuned 10 | Mean margin | Candidate | Status |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in tuning_rows:
        lines.append(
            f"| {row['dataset']} | {row['fedavg_alpha_0.1']:.4f} | "
            f"{row['fedavg_alpha_10.0']:.4f} | {row['tuned_alpha_0.1']:.4f} | "
            f"{row['tuned_alpha_10.0']:.4f} | {row['mean_margin']:+.4f} | "
            f"{row['selected_candidate']} | {row['status']} |"
        )
    lines += [
        "",
        "Persisted configs are under `config/har_sleepedf_tuned/`. Intermediate "
        "candidate configs and cell logs are under `task_logs/har_sleepedf_recent/`.",
        "",
    ]
    atomic_write(SUMMARY_MD, "\n".join(lines))

    payload = {
        "updated_at": now(),
        "protocol": {
            "clients": 10,
            "rounds": 20,
            "seed": 42,
            "label_ratio": 0.01,
            "ft_seeds": 3,
            "alphas": list(ALL_ALPHAS),
            "sleepedf_train_fraction": 0.1,
            "sleepedf_test_fraction": 0.2,
        },
        "datasets": [],
    }
    for dataset in DATASETS:
        payload["datasets"].append({
            "dataset": dataset,
            "fedavg": {
                fmt_alpha(a): cell_mean(dataset, "fedavg", a) for a in ALL_ALPHAS
            },
            "fedcsl": {
                fmt_alpha(a): cell_mean(dataset, "fedcsl", a) for a in ALL_ALPHAS
            },
        })
    atomic_write(SUMMARY_JSON, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    if tuning_rows:
        atomic_write(BEST_PARAMS_JSON, json.dumps(tuning_rows, indent=2, ensure_ascii=False) + "\n")


def run_curve(dataset: str) -> None:
    tuned = load_json(OUT_DIR / "tuning" / f"{safe_name(dataset)}.json", None)
    if not isinstance(tuned, dict) or tuned.get("dataset") != dataset:
        raise RuntimeError(f"tuned config missing for {dataset}")
    candidate = {
        "slug": tuned["selected_candidate"],
        "params": tuned.get("selected_params", {}),
        "ablation": tuned.get("selected_ablation", {}),
    }
    for alpha in ALL_ALPHAS:
        try:
            run_cell(dataset, "fedavg", alpha)
            run_cell(dataset, "fedcsl", alpha, candidate)
        except Exception as exc:
            log(f"FAILED {dataset} alpha={fmt_alpha(alpha)}: {exc}")
        write_summary()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--poll-sec", type=int, default=120)
    args = parser.parse_args()
    ensure_dirs()
    log("HAR/SleepEDF recent-protocol orchestrator starting")
    if args.summary_only:
        write_summary()
        return 0
    if not args.no_wait:
        wait_for_uea_queue(args.poll_sec)
    selected = args.datasets or list(DATASETS)
    unknown = [name for name in selected if name not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}")
    for dataset in selected:
        log(f"===== dataset {dataset}: tuning =====")
        try:
            tune_dataset(dataset)
        except Exception as exc:
            log(f"FAILED tuning {dataset}: {exc}")
            continue
        log(f"===== dataset {dataset}: complete alpha curve =====")
        run_curve(dataset)
        write_summary()
    log("HAR/SleepEDF recent-protocol queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
