#!/usr/bin/env python3
"""FT-only Acc100% linear probe for prune_acc_best_setting final-round checkpoints.

Original prune runs measured only FT 1%/5%. This reload of the same final-round
checkpoint adds 100% LP and checks that 1%/5% reproduce. Never writes SVM into
Acc100%.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = r"E:\code_tools\miniconda3\envs\CSL\python.exe"
OUT = ROOT / "result" / "prune_acc_best_setting"
STATUS = OUT / "acc100_lp_status.jsonl"
LOG_DIR = OUT / "logs_acc100_lp"
PLAN_ROOT = ROOT / "result" / "discovery_plans"

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)

# Demo table rho rows.
JOBS = [
    ("UWaveGestureLibrary", "sax_spread_r25", 0.25),
    ("UWaveGestureLibrary", "sax_spread_r50", 0.50),
    ("UWaveGestureLibrary", "sax_spread_r75", 0.75),
    ("UWaveGestureLibrary", "sax_spread_r875", 0.875),
    ("SelfRegulationSCP1", "sax_spread_r25", 0.25),
    ("SelfRegulationSCP1", "sax_spread_r50", 0.50),
    ("SelfRegulationSCP1", "sax_spread_r75", 0.75),
    ("SelfRegulationSCP1", "sax_spread_r875", 0.875),
    ("Epilepsy", "sax_spread_r25", 0.25),
    ("Epilepsy", "sax_spread_r50", 0.50),
    ("Epilepsy", "sax_spread_r75", 0.75),
    ("Epilepsy", "sax_spread_r875", 0.875),
    ("LSST", "sax_spread_r25", 0.25),
    ("LSST", "sax_spread_r50", 0.50),
    ("LSST", "sax_spread_r75", 0.75),
    ("LSST", "sax_spread_r875", 0.875),
]

MEM = {
    "SelfRegulationSCP1": {"workers": "1", "batch": "16"},
    "LSST": {"workers": "1", "batch": "32"},
    "Epilepsy": {"workers": "3", "batch": "32"},
}

JOINT_SCALE = [
    "--disable-joint-kd",
    "--disable-scale-kd",
    "--disable-acf",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "2.0",
    "--enable-scale-cl",
    "--enable-joint-cl",
    "--loss-joint-weight", "1.0",
]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def plan_csv(dataset: str, rho: float) -> Path:
    name = "spread_r875.csv" if abs(rho - 0.875) < 1e-9 else f"spread_r{int(round(rho * 100)):02d}.csv"
    return PLAN_ROOT / f"{dataset}_K10_alpha0.1" / "sax" / name


def ckpt_path(dataset: str, method_id: str) -> Path:
    folder = ROOT / "checkpoint" / dataset
    hits = sorted(folder.glob(f"*prune_best_{dataset}_{method_id}_{dataset}_model_final_round.pt"))
    if not hits:
        raise FileNotFoundError(f"missing final-round ckpt for {dataset} {method_id}")
    return hits[-1]


def parse_ft(text: str) -> dict[float, tuple[float, float]]:
    out: dict[float, tuple[float, float]] = {}
    for m in FT_RE.finditer(text):
        out[round(float(m.group("pct")) / 100.0, 4)] = (float(m.group("mean")), float(m.group("std")))
    return out


def load_done() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok" and rec.get("reproduced_1_5"):
            done.add((rec["dataset"], rec["method_id"]))
    return done


def expected_15(dataset: str, method_id: str) -> tuple[float | None, float | None]:
    summary_status = OUT / "status.jsonl"
    if not summary_status.is_file():
        return None, None
    ft1 = ft5 = None
    for line in summary_status.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("dataset") == dataset and rec.get("method_id") == method_id and rec.get("status") == "ok":
            ft1 = rec.get("ft1p_mean")
            ft5 = rec.get("ft5p_mean")
    return ft1, ft5


def run_one(dataset: str, method_id: str, rho: float, cpu: bool) -> dict:
    mem = MEM.get(dataset, {"workers": "1", "batch": "32"})
    ckpt = ckpt_path(dataset, method_id)
    csv = plan_csv(dataset, rho)
    desc = f"p100_{dataset[:6]}_{method_id}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", "config/configACF.yml",
        "--algo", "spilter",
        "--num-client", "10",
        "--num-rounds", "0",
        "--seed", "42",
        "--dirichlet-alpha", "0.1",
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
        "--batch-size", mem["batch"],
        "--load-state", str(ckpt),
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--scale-memory-cache",
        "--capacity-csv", str(csv),
        "--capacity-eval", "union",
        "--spilter-top-m", "4",
        *JOINT_SCALE,
    ]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        # Windows drops an empty CUDA_VISIBLE_DEVICES. Id 99 hides the GPU.
        # Torch may then exit with an access violation after a successful CPU run.
        "CUDA_VISIBLE_DEVICES": "99" if cpu else "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
    }
    print("=====", dataset, method_id, flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    exp1, exp5 = expected_15(dataset, method_id)
    got1 = None if 0.01 not in ft else ft[0.01][0]
    got5 = None if 0.05 not in ft else ft[0.05][0]
    got100 = None if 1.0 not in ft else ft[1.0][0]
    repro = (
        got1 is not None
        and got5 is not None
        and exp1 is not None
        and exp5 is not None
        and abs(got1 - float(exp1)) <= 0.0015
        and abs(got5 - float(exp5)) <= 0.0015
    )
    # CPU-hidden CUDA on this Windows torch build can AV during interpreter exit.
    finished = proc.returncode == 0 or (cpu and got100 is not None)
    ok = finished and got100 is not None and repro
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method_id": method_id,
        "rho": rho,
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "cpu": cpu,
        "ckpt": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "ft1p_mean": got1,
        "ft5p_mean": got5,
        "ft100p_mean": got100,
        "ft100p_std": None if 1.0 not in ft else ft[1.0][1],
        "expected_ft1p": exp1,
        "expected_ft5p": exp5,
        "reproduced_1_5": repro,
        "error": None if ok else f"rc={proc.returncode} repro={repro} ft100={got100}",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--only", default="", help="dataset:method_id")
    args = ap.parse_args()
    done = load_done()
    jobs = JOBS
    if args.only:
        ds, mid = args.only.split(":", 1)
        jobs = [j for j in JOBS if j[0] == ds and j[1] == mid]
        if not jobs:
            raise SystemExit(f"unknown job {args.only}")
    for dataset, method_id, rho in jobs:
        if (dataset, method_id) in done and not args.only:
            print("skip done", dataset, method_id, flush=True)
            continue
        rec = run_one(dataset, method_id, rho, cpu=args.cpu)
        if rec["status"] != "ok":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
