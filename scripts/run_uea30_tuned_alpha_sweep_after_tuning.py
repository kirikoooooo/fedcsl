#!/usr/bin/env python3
"""Run the remaining Dirichlet-alpha sweep with each dataset's tuned FedCSL config.

Waits for the top-10 parameter search to finish, then evaluates alpha in
{0.05, 0.3, 0.5, 1.0}. Existing tuned alpha=0.1 and alpha=10.0 results are
reused, so the final table contains the complete six-point heterogeneity curve.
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
TUNING_DIR = ROOT / "task_logs/uea30_tuning"
TUNING_BEST = TUNING_DIR / "best_params.json"
TUNING_TOP10 = TUNING_DIR / "top10_datasets.json"
TUNING_RESULTS = TUNING_DIR / "dataset_results"
OUT_DIR = ROOT / "task_logs/uea30_tuned_alpha_sweep"
RUN_DIR = OUT_DIR / "runs"
NEW_ALPHAS = (0.05, 0.3, 0.5, 1.0)
ALL_ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def ensure_dirs() -> None:
    for path in (OUT_DIR, RUN_DIR):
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


def tuning_best_payload() -> Dict[str, Any]:
    payload = load_json(TUNING_BEST, {})
    return payload if isinstance(payload, dict) else {}


def tuning_results() -> List[Dict[str, Any]]:
    payload = tuning_best_payload()
    results = payload.get("results", []) if isinstance(payload, dict) else []
    if not isinstance(results, list):
        return []
    valid = [row for row in results if isinstance(row, dict) and row.get("dataset")]
    valid.sort(key=lambda row: row.get("sensitivity_rank", 10**9))
    return valid


def wait_for_tuning(poll_sec: int) -> List[Dict[str, Any]]:
    log("waiting for top-10 FedCSL parameter search to finish")
    last_note = 0.0
    inactive_since: Optional[float] = None
    while True:
        results = tuning_results()
        count = len(results)
        active = process_matches("run_uea30_fedcsl_tuning_after_fedavg.py")
        if count >= 10:
            log(f"tuning results available for {count} datasets; starting alpha sweep")
            return results
        if active:
            inactive_since = None
        else:
            if inactive_since is None:
                inactive_since = time.time()
            if count > 0 and time.time() - inactive_since >= 1800:
                log(f"tuning process absent for 30m with {count} completed datasets; continuing")
                return results
        if time.time() - last_note >= 1800:
            log(f"tuning progress: {count}/10 datasets complete")
            last_note = time.time()
        time.sleep(poll_sec)


def selected_datasets(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    top = load_json(TUNING_TOP10, [])
    rank_by_dataset = {
        row["dataset"]: row.get("sensitivity_rank", 10**9)
        for row in top if isinstance(row, dict) and row.get("dataset")
    }
    selected = []
    for row in results:
        dataset = row["dataset"]
        config_path = Path(row.get("best_config", ROOT / "config/uea30_fedcsl_tuned" / f"{safe_name(dataset)}.yml"))
        if not config_path.is_file():
            fallback = ROOT / "config/uea30_fedcsl_tuned" / f"{safe_name(dataset)}.yml"
            if fallback.is_file():
                config_path = fallback
        if not config_path.is_file():
            log(f"skip {dataset}: tuned config not found ({config_path})")
            continue
        selected.append({
            **row,
            "dataset": dataset,
            "best_config": str(config_path),
            "_rank": rank_by_dataset.get(dataset, row.get("sensitivity_rank", 10**9)),
        })
    selected.sort(key=lambda row: (row["_rank"], row["dataset"]))
    return selected[:10]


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


def run_alpha(dataset: str, alpha: float, tuned_row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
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
    description = f"uea30tunealpha_{dataset}_a{fmt_alpha(alpha)}"
    command = [
        "timeout", "--signal=TERM", "--kill-after=60", str(settings["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", tuned_row["best_config"],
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
    log(f"START {dataset} alpha={fmt_alpha(alpha)} candidate={tuned_row.get('selected_candidate', '?')}")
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
        "alpha": float(alpha),
        "candidate": tuned_row.get("selected_candidate"),
        "config_path": tuned_row["best_config"],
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
    (dataset_dir / f"{stem}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log(f"END {dataset} alpha={fmt_alpha(alpha)} status={record['status']} elapsed={elapsed/60:.1f}m")
    return record if parsed is not None else None


def collect_points(dataset: str, tuned_row: Dict[str, Any]) -> Dict[float, Dict[str, Any]]:
    points: Dict[float, Dict[str, Any]] = {
        0.1: {
            "mean": float(tuned_row["tuned_alpha_0.1"]),
            "std": None,
            "source": "tuning_search",
        },
        10.0: {
            "mean": float(tuned_row["tuned_alpha_10.0"]),
            "std": None,
            "source": "tuning_search",
        },
    }
    for alpha in NEW_ALPHAS:
        path = RUN_DIR / safe_name(dataset) / f"a{fmt_alpha(alpha)}.json"
        record = load_json(path, None)
        if isinstance(record, dict) and record.get("status") == "ok":
            points[float(alpha)] = {
                "mean": float(record["mean"]),
                "std": record.get("std"),
                "source": "alpha_sweep",
                "log_path": record.get("log_path"),
            }
    return points


def write_summary(selected: List[Dict[str, Any]]) -> None:
    payload = {"updated_at": now(), "alphas": list(ALL_ALPHAS), "datasets": []}
    lines = [
        "# UEA30 tuned FedCSL heterogeneity alpha sweep",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Each dataset uses its persisted best FedCSL config from the top-10 parameter search. "
        "Alpha=0.1 and 10.0 reuse the tuned search result; 0.05, 0.3, 0.5, and 1.0 are newly run.",
        "",
        "| Rank | Dataset | Best candidate | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 | Status |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in selected:
        points = collect_points(row["dataset"], row)
        values = []
        for alpha in ALL_ALPHAS:
            point = points.get(float(alpha))
            values.append(f"{point['mean']:.4f}" if point else "-")
        done = all(float(alpha) in points for alpha in ALL_ALPHAS)
        status = "complete" if done else f"{len(points)}/6"
        lines.append(
            f"| {row['_rank']} | {row['dataset']} | {row.get('selected_candidate', '?')} | "
            + " | ".join(values)
            + f" | {status} |"
        )
        payload["datasets"].append({
            "sensitivity_rank": row["_rank"],
            "dataset": row["dataset"],
            "selected_candidate": row.get("selected_candidate"),
            "best_config": row["best_config"],
            "points": {str(alpha): points.get(float(alpha)) for alpha in ALL_ALPHAS},
            "status": status,
        })
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--poll-sec", type=int, default=120)
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()
    ensure_dirs()
    log("tuned FedCSL alpha-sweep orchestrator starting")

    if args.summary_only:
        selected = selected_datasets(tuning_results())
        write_summary(selected)
        return 0

    results = tuning_results() if args.no_wait else wait_for_tuning(args.poll_sec)
    selected = selected_datasets(results)
    if args.datasets:
        wanted = set(args.datasets)
        selected = [row for row in selected if row["dataset"] in wanted]
    if not selected:
        raise RuntimeError("no tuned datasets/configs available for alpha sweep")
    write_summary(selected)

    for row in selected:
        dataset = row["dataset"]
        log(f"===== tuned alpha sweep {row['_rank']}/10: {dataset} =====")
        for alpha in NEW_ALPHAS:
            try:
                run_alpha(dataset, alpha, row)
            except Exception as exc:
                log(f"FAILED {dataset} alpha={fmt_alpha(alpha)}: {exc}")
            write_summary(selected)
    write_summary(selected)
    log("tuned FedCSL alpha-sweep orchestrator finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
