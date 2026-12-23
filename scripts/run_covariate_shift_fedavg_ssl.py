#!/usr/bin/env python3
"""Queue controllable covariate-shift experiments for FedAvg + SSL.

The shift construction follows the client-bin nuisance protocol from
Louizos et al., ICLR 2024, adapted to time series.  Labels are IID for the
pure covariate-shift cells; the training inputs are then transformed per
client.  The clean test set is never transformed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
CONFIG = ROOT / "config/diagnosis_fedavg_ssl_e5.yml"
OUT_DIR = ROOT / "task_logs/covariate_shift_mi"
LOG_DIR = OUT_DIR / "logs"
RUN_DIR = OUT_DIR / "runs"
META_DIR = OUT_DIR / "meta"
ORCHESTRATOR_LOG = OUT_DIR / "orchestrator.log"
FINAL_RE = re.compile(r"training done in ([0-9.]+)s, best round=(-?\d+) best_acc=([0-9.]+)")
LEGACY_FINAL_RE = re.compile(r"best round is (-?\d+), acc is ([0-9.]+)")
CLASSIFICATION_RE = re.compile(r"Classification: train=([0-9.]+) test=([0-9.]+) round=(-?\d+)")


@dataclass(frozen=True)
class Job:
    dataset: str
    name: str
    scheme: str
    label_partition: str
    cov_alpha: float
    bin_mode: str
    dirichlet_alpha: float
    seed: int = 42
    selection_ratio: float = 1.0
    time_delta: float = 0.25
    gain_amp: float = 0.5
    offset_amp: float = 0.2
    lowpass_sigma: float = 1.5

    @property
    def key(self) -> str:
        return f"{self.dataset}__{self.name}__s{self.seed}"

    def artifact_key(self, rounds: int, epochs: int) -> str:
        participation = ""
        if self.selection_ratio < 0.999:
            participation = f"__p{self.selection_ratio:g}"
        knobs = []
        if self.scheme == "none":
            knobs = []
            severity = ""
            return f"{self.key}{participation}{severity}__r{int(rounds)}_e{int(epochs)}"
        if self.scheme in {"time", "composite"} and abs(self.time_delta - 0.25) > 1e-9:
            knobs.append(f"td{self.time_delta:g}")
        if self.scheme in {"sensor", "composite"} and abs(self.gain_amp - 0.5) > 1e-9:
            knobs.append(f"ga{self.gain_amp:g}")
        if self.scheme in {"sensor", "composite"} and abs(self.offset_amp - 0.2) > 1e-9:
            knobs.append(f"oa{self.offset_amp:g}")
        if self.scheme in {"sensor", "composite"} and abs(self.lowpass_sigma - 1.5) > 1e-9:
            knobs.append(f"lp{self.lowpass_sigma:g}")
        severity = f"__{'_'.join(knobs)}" if knobs else ""
        return f"{self.key}{participation}{severity}__r{int(rounds)}_e{int(epochs)}"

    def log_path(self, rounds: int, epochs: int) -> Path:
        return LOG_DIR / f"{self.artifact_key(rounds, epochs)}.log"

    def result_path(self, rounds: int, epochs: int) -> Path:
        return RUN_DIR / f"{self.artifact_key(rounds, epochs)}.json"

    def meta_path(self, rounds: int, epochs: int) -> Path:
        return META_DIR / f"{self.artifact_key(rounds, epochs)}.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with ORCHESTRATOR_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_jobs(
    datasets: Sequence[str],
    seeds: Sequence[int],
    selection_ratio: float = 1.0,
    time_delta: float = 0.25,
    gain_amp: float = 0.5,
    offset_amp: float = 0.2,
    lowpass_sigma: float = 1.5,
) -> List[Job]:
    specs = [
        ("clean_iid", "none", "iid", 10.0, "client", 10.0),
        ("label_a0.1", "none", "keep", 10.0, "client", 0.1),
        ("cov_time_a0.01", "time", "iid", 0.01, "client", 10.0),
        ("cov_time_a0.1", "time", "iid", 0.1, "client", 10.0),
        ("cov_time_a0.5", "time", "iid", 0.5, "client", 10.0),
        ("cov_time_a1", "time", "iid", 1.0, "client", 10.0),
        ("cov_time_a10", "time", "iid", 10.0, "client", 10.0),
        ("cov_sensor_a0.1", "sensor", "iid", 0.1, "client", 10.0),
        ("cov_sensor_a0.01", "sensor", "iid", 0.01, "client", 10.0),
        ("cov_sensor_a0.5", "sensor", "iid", 0.5, "client", 10.0),
        ("cov_sensor_a1", "sensor", "iid", 1.0, "client", 10.0),
        ("cov_sensor_a10", "sensor", "iid", 10.0, "client", 10.0),
        ("joint_time_a0.1", "time", "keep", 0.1, "client", 0.1),
        ("joint_sensor_a0.1", "sensor", "keep", 0.1, "client", 0.1),
    ]
    jobs: List[Job] = []
    for dataset in datasets:
        for seed in seeds:
            for name, scheme, label_partition, cov_alpha, bin_mode, dirichlet_alpha in specs:
                jobs.append(Job(
                    dataset=dataset,
                    name=name,
                    scheme=scheme,
                    label_partition=label_partition,
                    cov_alpha=float(cov_alpha),
                    bin_mode=bin_mode,
                    dirichlet_alpha=float(dirichlet_alpha),
                    seed=int(seed),
                    selection_ratio=float(selection_ratio),
                    time_delta=float(time_delta),
                    gain_amp=float(gain_amp),
                    offset_amp=float(offset_amp),
                    lowpass_sigma=float(lowpass_sigma),
                ))
    return jobs


def parse_log(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"complete": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    finals = FINAL_RE.findall(text)
    legacy_finals = LEGACY_FINAL_RE.findall(text)
    rows = CLASSIFICATION_RE.findall(text)
    if not finals and not legacy_finals:
        return {"complete": False, "tail": "\n".join(text.splitlines()[-12:])}
    if finals:
        elapsed, best_round, best_acc = finals[-1]
    else:
        best_round, best_acc = legacy_finals[-1]
        elapsed = None
    return {
        "complete": True,
        "elapsed_seconds": float(elapsed) if elapsed is not None else None,
        "best_round": int(best_round),
        "best_acc": float(best_acc),
        "train_acc": float(rows[-1][0]) if rows else None,
        "test_acc": float(rows[-1][1]) if rows else float(best_acc),
    }


def _job_env(job: Job, rounds: int, epochs: int, batch_size: int, threads: int) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FEDCSL_COVARIATE_")}
    env.update({
        "LC_ALL": "C",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "FEDCSL_COVARIATE_SCHEME": job.scheme,
        "FEDCSL_COVARIATE_LABEL_PARTITION": job.label_partition,
        "FEDCSL_COVARIATE_ALPHA": f"{job.cov_alpha:g}",
        "FEDCSL_COVARIATE_BINS": "10",
        "FEDCSL_COVARIATE_BIN_MODE": job.bin_mode,
        "FEDCSL_COVARIATE_SEED": str(job.seed),
        "FEDCSL_COVARIATE_TIME_DELTA": f"{job.time_delta:g}",
        "FEDCSL_COVARIATE_GAIN_AMP": f"{job.gain_amp:g}",
        "FEDCSL_COVARIATE_OFFSET_AMP": f"{job.offset_amp:g}",
        "FEDCSL_COVARIATE_LOWPASS_SIGMA": f"{job.lowpass_sigma:g}",
        "FEDCSL_COVARIATE_META_PATH": str(job.meta_path(rounds, epochs)),
    })
    return env


def run_job(job: Job, *, rounds: int, epochs: int, batch_size: int, threads: int, timeout: int) -> Dict[str, Any]:
    result_path = job.result_path(rounds, epochs)
    log_path = job.log_path(rounds, epochs)
    meta_path = job.meta_path(rounds, epochs)
    cached = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
    if cached and cached.get("complete"):
        log(f"skip complete {job.key}")
        return cached

    log_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", job.dataset,
        "--config", str(CONFIG),
        "--algo", "fedavg",
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--num-epoch", str(epochs),
        "--dirichlet-alpha", f"{job.dirichlet_alpha:g}",
        "--seed", str(job.seed),
        "--batch-size", str(batch_size),
        "--sync-global-each-round",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "1",
        "--eval-protocol", "linear_probe",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", job.artifact_key(rounds, epochs),
    ]
    if job.selection_ratio < 0.999:
        cmd.extend([
            "--use-client-selection",
            "--client-selection-ratio", f"{job.selection_ratio:g}",
            "--client-selection-method", "uniform",
            "--select-before-local-training",
        ])
    log(f"start {job.key} rounds={rounds} epochs={epochs}")
    t0 = time.time()
    return_code = None
    with log_path.open("w", encoding="utf-8") as handle:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=_job_env(job, rounds, epochs, batch_size, threads),
                check=False,
            )
            return_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            return_code = 124
    parsed = parse_log(log_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    result = {
        **asdict(job),
        "artifact": job.artifact_key(rounds, epochs),
        "rounds": int(rounds),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "return_code": return_code,
        "wall_seconds_orchestrator": round(time.time() - t0, 2),
        "log": str(log_path.relative_to(ROOT)),
        "meta": meta,
        **parsed,
    }
    atomic_json(result_path, result)
    if parsed.get("complete"):
        elapsed_text = (
            f"{parsed['elapsed_seconds']:.1f}s"
            if parsed.get("elapsed_seconds") is not None
            else "unknown"
        )
        log(
            f"end {job.key} acc={parsed['best_acc']:.4f} "
            f"time={elapsed_text} label_nmi={meta.get('label_client_nmi', float('nan')):.4f} "
            f"bin_nmi={meta.get('bin_client_nmi', float('nan')):.4f}"
        )
    else:
        log(f"FAILED {job.key} rc={return_code} tail={parsed.get('tail', '')[-500:]}")
    return result


def _row_artifact_key(row: Dict[str, Any]) -> str:
    ratio = float(row.get("selection_ratio", 1.0))
    participation = f"__p{ratio:g}" if ratio < 0.999 else ""
    return (
        f"{row['dataset']}__{row['name']}__s{row['seed']}{participation}"
        f"{_row_severity_suffix(row)}__r{int(row['rounds'])}_e{int(row['epochs'])}"
    )


def _row_severity_suffix(row: Dict[str, Any]) -> str:
    scheme = str(row.get("scheme", "")).lower()
    if scheme == "none":
        return ""
    knobs = []
    checks = [
        ("time_delta", 0.25, "td"),
        ("gain_amp", 0.5, "ga"),
        ("offset_amp", 0.2, "oa"),
        ("lowpass_sigma", 1.5, "lp"),
    ]
    for key, default, tag in checks:
        if tag == "td" and scheme not in {"time", "composite"}:
            continue
        if tag in {"ga", "oa", "lp"} and scheme not in {"sensor", "composite"}:
            continue
        value = float(row.get(key, default))
        if abs(value - default) > 1e-9:
            knobs.append(f"{tag}{value:g}")
    return f"__{'_'.join(knobs)}" if knobs else ""


def _collect_results(current: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    for path in sorted(RUN_DIR.glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not row.get("complete"):
            continue
        by_key[path.stem] = row
    for row in current:
        if row.get("complete"):
            by_key[row.get("artifact") or _row_artifact_key(row)] = row
    return list(by_key.values())


def summarize(results: Sequence[Dict[str, Any]]) -> None:
    all_results = _collect_results(results)
    valid = [row for row in all_results if row.get("complete")]
    atomic_json(OUT_DIR / "summary.json", all_results)
    fields = [
        "dataset", "name", "scheme", "label_partition", "cov_alpha", "bin_mode",
        "selection_ratio", "seed", "rounds", "epochs", "best_acc", "test_acc", "elapsed_seconds",
        "time_delta", "gain_amp", "offset_amp", "lowpass_sigma",
        "label_client_nmi", "bin_client_nmi", "mean_applied_time_scale",
        "std_applied_time_scale",
    ]
    flat = []
    for row in all_results:
        meta = row.get("meta", {}) or {}
        flat.append({
            **row,
            "label_client_nmi": meta.get("label_client_nmi"),
            "bin_client_nmi": meta.get("bin_client_nmi"),
            "mean_applied_time_scale": meta.get("mean_applied_time_scale"),
            "std_applied_time_scale": meta.get("std_applied_time_scale"),
        })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = (OUT_DIR / "summary.csv").with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)
    os.replace(tmp, OUT_DIR / "summary.csv")

    lines = [
        "# Controllable covariate shift for FedAvg + SSL",
        "",
        f"Updated: {now()}",
        "",
        "Labels are IID in pure covariate-shift cells. The client-level transform",
        "is never applied to the test set. Downstream evaluation is a fixed linear",
        "probe on the transformed training clients, so clean training data are not",
        "leaked into the probe.",
        "",
        "| Dataset | Cell | Scheme | Label | Cov alpha | Participation | Severity | Seed | R | E | Acc | Label NMI | Bin NMI |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(valid, key=lambda r: (r["dataset"], r["name"], r["seed"])):
        meta = row.get("meta", {}) or {}
        lines.append(
            f"| {row['dataset']} | {row['name']} | {row['scheme']} | {row['label_partition']} | "
            f"{row['cov_alpha']:g} | {float(row.get('selection_ratio', 1.0)):g} | "
            f"{_row_severity_suffix(row).lstrip('_') or 'default'} | "
            f"{row['seed']} | {row['rounds']} | {row['epochs']} | "
            f"{row['best_acc']:.4f} | {float(meta.get('label_client_nmi', float('nan'))):.4f} | "
            f"{float(meta.get('bin_client_nmi', float('nan'))):.4f} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy-TSTCC"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cells", nargs="+", default=None,
                        help="Optional cell names to run, e.g. clean_iid cov_time_a0.1")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Only rebuild summary files from runs/*.json")
    parser.add_argument(
        "--selection-ratio", type=float, default=1.0,
        help="Uniform client participation ratio per round (default: 1.0, full participation)",
    )
    parser.add_argument("--time-delta", type=float, default=0.25,
                        help="Maximum fractional time-scale change for temporal shift")
    parser.add_argument("--gain-amp", type=float, default=0.5,
                        help="Maximum fractional channel gain change for sensor shift")
    parser.add_argument("--offset-amp", type=float, default=0.2,
                        help="Maximum channel offset for sensor shift")
    parser.add_argument("--lowpass-sigma", type=float, default=1.5,
                        help="Maximum low-pass sigma for sensor shift")
    args = parser.parse_args()

    if not 0.0 < float(args.selection_ratio) <= 1.0:
        parser.error("--selection-ratio must be in (0, 1]")
    jobs = build_jobs(
        args.datasets,
        args.seeds,
        selection_ratio=float(args.selection_ratio),
        time_delta=float(args.time_delta),
        gain_amp=float(args.gain_amp),
        offset_amp=float(args.offset_amp),
        lowpass_sigma=float(args.lowpass_sigma),
    )
    if args.cells:
        requested = set(args.cells)
        jobs = [job for job in jobs if job.name in requested]
    if args.limit > 0:
        jobs = jobs[:args.limit]
    if args.summarize_only:
        summarize([])
        log(f"summary rebuilt from {len(list(RUN_DIR.glob('*.json')))} run files")
        return
    log(f"queue start jobs={len(jobs)} args={vars(args)}")
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.parallel))) as pool:
        futures = {
            pool.submit(
                run_job,
                job,
                rounds=int(args.rounds),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                threads=int(args.threads),
                timeout=int(args.timeout),
            ): job for job in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                log(f"FAILED {job.key}: {type(exc).__name__}: {exc}")
                results.append({**asdict(job), "complete": False, "error": f"{type(exc).__name__}: {exc}"})
            summarize(results)
    summarize(results)
    log(f"queue finished complete={sum(1 for r in results if r.get('complete'))}/{len(jobs)}")


if __name__ == "__main__":
    main()
