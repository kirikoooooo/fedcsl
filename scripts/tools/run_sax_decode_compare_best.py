#!/usr/bin/env python3
"""SAX decode comparison under the demo joint_scale FedCSL setting.

Same protocol as result/prune_acc_best_setting: configACF, JointCL+ScaleCL
(w_j=1, w_sg=2), KD/ACF off, K=10, 20r, alpha=0.1, seed=42.
Acc 1%/5%/100% = frozen-encoder linear probe. SVM is not written as Acc100%.

Only trains the missing decode arms sax_joint_r50 and sax_mass75_r50.
full and sax_spread_r50 are reused from prune_acc_best_setting.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CSL = Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe")
PY = str(_CSL if _CSL.is_file() else Path(sys.executable))
OUT = ROOT / "result" / "sax_decode_compare_best"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
CFG = "config/configACF.yml"

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
    "HandMovementDirection",
]
METHODS = ("sax_joint_r50", "sax_mass75_r50")
PLAN = {
    "sax_joint_r50": "joint_r50.csv",
    "sax_mass75_r50": "mass75_r50.csv",
}
LOW_MEM = {
    # workers=1: workers=2 hung on SCP1 joint round 0 with a frozen log.
    "SelfRegulationSCP1": {"workers": "1", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
    "HandMovementDirection": {"workers": "2", "batch": "16"},
}
JOINT_SCALE_FLAGS = [
    "--disable-joint-kd",
    "--disable-scale-kd",
    "--disable-acf",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "2.0",
    "--enable-scale-cl",
    "--enable-joint-cl",
    "--loss-joint-weight", "1.0",
]

# Reuse the prune runner parser so FT lines stay identical.
sys.path.insert(0, str(ROOT / "scripts"))
from run_prune_acc_best_setting import parse_log  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def mem_for(dataset: str) -> dict:
    return LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})


def plan_csv(dataset: str, method_id: str) -> Path:
    return PLAN_ROOT / f"{dataset}_K10_alpha0.1" / "sax" / PLAN[method_id]


def load_done() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok" and rec.get("ft100p_mean") is not None:
            done.add((rec["dataset"], rec["method_id"]))
    return done


def run_one(dataset: str, method_id: str) -> dict:
    csv = plan_csv(dataset, method_id)
    if not csv.is_file():
        raise FileNotFoundError(csv)
    mem = mem_for(dataset)
    desc = f"decode_best_{dataset}_{method_id}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG,
        "--algo", "spilter",
        "--num-client", "10",
        "--num-rounds", "20",
        "--seed", "42",
        "--dirichlet-alpha", "0.1",
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
        "--batch-size", mem["batch"],
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--eval-skip-round0",
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--scale-memory-cache",
        "--capacity-csv", str(csv),
        "--capacity-eval", "union",
        "--spilter-top-m", "4",
        *JOINT_SCALE_FLAGS,
    ]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = parse_log(text)
    ok = proc.returncode == 0 and stats.get("ft1p_mean") is not None and stats.get("ft100p_mean") is not None
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method_id": method_id,
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "setting": "joint_scale",
        "config": CFG,
        "k": 10,
        **stats,
        "error": None if ok else f"rc={proc.returncode}",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("dataset", "method_id", "status", "ft1p_mean", "ft5p_mean", "ft100p_mean", "wall_sec")}, ensure_ascii=False), flush=True)
    return rec


def main() -> None:
    done = load_done()
    jobs = [(ds, mid) for ds in DATASETS for mid in METHODS]
    print(f"===== START sax decode compare n={len(jobs)} =====", flush=True)
    for i, (ds, mid) in enumerate(jobs, 1):
        if (ds, mid) in done:
            print(f"[{i}/{len(jobs)}] SKIP {ds}/{mid}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] RUN {ds}/{mid}", flush=True)
        rec = run_one(ds, mid)
        if rec["status"] != "ok":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
