#!/usr/bin/env python3
"""Second-stage FedCSL tuning for HAR and SleepEDF.

Only runs when the first tuning pass did not beat FedAvg. It searches targeted
combinations suggested by the observed HAR results, persists a better config,
and reruns the alpha curve when the selected candidate changes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_har_sleepedf_recent as recent  # noqa: E402

OUT_DIR = ROOT / "task_logs/har_sleepedf_refine"
DONE_MARKER = OUT_DIR / "DONE"
TUNING_DIR = recent.OUT_DIR / "tuning"

REFINE_CANDIDATES: List[Dict[str, Any]] = [
    {
        "slug": "no_acf_base_high",
        "params": {
            "loss_base_weight": 2.0,
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
        "ablation": {"UseACF": False},
    },
    {
        "slug": "no_acf_scale_kd_off",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.0,
            "gamma": 0.7,
        },
        "ablation": {"UseACF": False, "UseScaleKD": False},
    },
    {
        "slug": "scale_kd_off",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.0,
            "gamma": 0.7,
        },
        "ablation": {"UseScaleKD": False},
    },
    {
        "slug": "no_joint_all",
        "params": {
            "loss_joint_weight": 0.0,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
        "ablation": {"UseJointCL": False, "UseJointKD": False},
    },
    {
        "slug": "base_high5",
        "params": {
            "loss_base_weight": 5.0,
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
        },
    },
    {
        "slug": "no_acf_lr_low",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.7,
            "lr": 0.005,
        },
        "ablation": {"UseACF": False},
    },
    {
        "slug": "gamma03_lr_low",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.04,
            "loss_scale_global_weight": 0.02,
            "gamma": 0.3,
            "lr": 0.005,
        },
    },
    {
        "slug": "scale_zero",
        "params": {
            "loss_joint_weight": 0.5,
            "loss_scale_local_weight": 0.0,
            "loss_scale_global_weight": 0.0,
            "gamma": 0.7,
        },
    },
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def wait_for_recent_queue(poll_sec: int) -> None:
    log("waiting for the first-stage HAR/SleepEDF queue")
    absent_since: Optional[float] = None
    recent_log = recent.OUT_DIR / "orchestrator.log"
    while True:
        text = (
            recent_log.read_text(encoding="utf-8", errors="replace")
            if recent_log.is_file() else ""
        )
        if "HAR/SleepEDF recent-protocol queue finished" in text:
            log("first-stage queue finished")
            return
        active = (
            recent.process_matches("run_har_sleepedf_recent.py")
            or recent.process_matches("har_sleep_recent_")
        )
        if active:
            absent_since = None
        else:
            if absent_since is None:
                absent_since = time.time()
            if time.time() - absent_since >= 1800:
                log("first-stage queue absent for 30m without DONE; continuing")
                return
        time.sleep(poll_sec)


def evaluate(dataset: str, current: Dict[str, Any]) -> Dict[str, Any]:
    fedavg_low = float(current["fedavg_alpha_0.1"])
    fedavg_high = float(current["fedavg_alpha_10.0"])
    low_records: Dict[str, Dict[str, Any]] = {}
    for candidate in REFINE_CANDIDATES:
        record = recent.run_cell(dataset, "fedcsl", 0.1, candidate)
        if record is not None:
            low_records[candidate["slug"]] = record

    ranked = sorted(
        REFINE_CANDIDATES,
        key=lambda candidate: low_records[candidate["slug"]]["mean"]
        if candidate["slug"] in low_records else -1.0,
        reverse=True,
    )
    entries: List[Dict[str, Any]] = []
    for candidate in ranked[:2]:
        high = recent.run_cell(dataset, "fedcsl", 10.0, candidate)
        if high is not None and candidate["slug"] in low_records:
            entries.append(recent.evaluated_entry(
                candidate, low_records[candidate["slug"]], high, fedavg_low, fedavg_high
            ))
    if not entries:
        raise RuntimeError(f"no complete refinement candidate for {dataset}")
    return max(entries, key=recent.goal_key)


def status_for(entry: Dict[str, Any]) -> str:
    if entry["mean_margin"] > 0.0 and entry["min_margin"] > 0.0:
        return "beats_fedavg_both_alphas"
    if entry["mean_margin"] > 0.0:
        return "beats_fedavg_mean_only"
    return "not_beating_fedavg"


def refine_dataset(dataset: str) -> None:
    path = TUNING_DIR / f"{recent.safe_name(dataset)}.json"
    current = recent.load_json(path, None)
    if not isinstance(current, dict) or current.get("dataset") != dataset:
        log(f"skip {dataset}: first-stage tuning result missing")
        return
    if current.get("status") == "beats_fedavg_both_alphas":
        log(f"skip {dataset}: already beats FedAvg at both alphas")
        return

    log(f"refining {dataset}; current candidate={current.get('selected_candidate')}")
    best = evaluate(dataset, current)
    old_key = (
        float(current.get("mean_margin", -1.0)),
        float(current.get("min_margin", -1.0)),
        float(current.get("tuned_alpha_0.1", 0.0)) + float(current.get("tuned_alpha_10.0", 0.0)),
    )
    new_config = recent.best_config(dataset, best)
    if recent.goal_key(best) > old_key:
        status = status_for(best)
        current.update({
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
            "best_config": str(new_config),
        })
        current.setdefault("all_evaluated_candidates", []).extend(
            best.get("_refine_entries", []) or [best]
        )
        atomic_write(path, json.dumps(current, indent=2, ensure_ascii=False) + "\n")
        log(
            f"refined {dataset}: candidate={best['candidate']} "
            f"mean_margin={best['mean_margin']:+.4f} status={status}; rerunning alpha curve"
        )
        recent.run_curve(dataset)
    else:
        log(
            f"no improvement for {dataset}: best refined margin={best['mean_margin']:+.4f}, "
            f"keeping {current.get('selected_candidate')}"
        )
    recent.write_summary()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--poll-sec", type=int, default=120)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("second-stage FedCSL refinement orchestrator starting")
    if not args.no_wait:
        wait_for_recent_queue(args.poll_sec)
    datasets = args.datasets or list(recent.DATASETS)
    for dataset in datasets:
        try:
            refine_dataset(dataset)
        except Exception as exc:
            log(f"FAILED refinement {dataset}: {exc}")
    atomic_write(DONE_MARKER, now() + "\n")
    log("second-stage FedCSL refinement finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
