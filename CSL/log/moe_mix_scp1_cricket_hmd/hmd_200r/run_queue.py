"""HMD mix 200r random vs moe_knapsack, seed 42, for later inference weighting."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSL = HERE.parents[2]
PY = sys.executable
WORKERS = 2
PLAN = json.loads((ROOT / "budgets.json").read_text(encoding="utf-8"))
REC = PLAN["datasets"]["HandMovementDirection"]
ALGOS = ("random", "moe_knapsack")
BUDGETS = (
    ("budget25_200r", "25"),
    ("budget50_200r", "50"),
    ("budget75_200r", "75"),
)


def common_args() -> list[str]:
    return [
        "--dataset-path", "../Multivariate_ts",
        "--num-clients", "3",
        "--partition", "dirichlet",
        "--dirichlet-alpha", "1",
        "--rounds", "200",
        "--local-epochs", "3",
        "--batch-size", "8",
        "--lr", "0.05",
        "--wd", "0",
        "--momentum", "0.9",
        "--dist-measure", "mix",
        "--optimizer-mode", "per_round",
        "--client-state-mode", "sync",
        "--loss-base-weight", "1.0",
        "--loss-scale-weight", "1.0",
        "--device", "cuda",
        "--eval-method", "both",
        "--eval-every", "10",
        "--probe-epochs", "200",
        "--seed", "42",
        "--memory-profile-json", REC["profile"],
    ]


def tasks() -> list[dict]:
    out = []
    for label, frac in BUDGETS:
        budget = REC["budgets_gb"][frac]
        budget_csv = f"{budget:.6f},{budget:.6f},{budget:.6f}"
        for algo in ALGOS:
            out.append({"budget_label": label, "budget": budget_csv, "algo": algo})
    return out


def task_key(task: dict) -> str:
    return f"HandMovementDirection/{task['budget_label']}/{task['algo']}"


def run_one(task: dict) -> tuple[str, int, float]:
    key = task_key(task)
    out_dir = HERE / "HandMovementDirection" / task["budget_label"] / task["algo"]
    done_flag = out_dir / "DONE"
    if done_flag.exists() and (out_dir / "fedavg_model.pt").exists():
        print(f"[skip] {key} already DONE", flush=True)
        return key, 0, 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        PY, "-u", "fedavg_train.py", "HandMovementDirection",
        *common_args(),
        "--memory-budget", task["budget"],
        "--value-algorithm", task["algo"],
        "--save-dir", str(out_dir),
    ]
    print(f"[start] {key}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("CMD: " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=str(CSL), stdout=fh, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    if rc == 0 and (out_dir / "fedavg_model.pt").exists():
        done_flag.write_text("ok\n", encoding="utf-8")
        print(f"[done] {key} rc=0 sec={elapsed:.0f}", flush=True)
    else:
        print(f"[fail] {key} rc={rc} sec={elapsed:.0f}", flush=True)
        if rc == 0:
            rc = 1
    return key, rc, elapsed


def main() -> None:
    jobs = tasks()
    status_path = HERE / "status.json"
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    print(f"HMD QUEUE START jobs={len(jobs)} workers={WORKERS}", flush=True)
    failed = False
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(run_one, task) for task in jobs]
        for fut in as_completed(futs):
            key, rc, elapsed = fut.result()
            status[key] = {"rc": rc, "sec": round(elapsed, 1)}
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            if rc != 0:
                failed = True
    if failed:
        print("HMD QUEUE FAILED", flush=True)
        raise SystemExit(1)
    (HERE / "DONE").write_text("ok\n", encoding="utf-8")
    print("HMD QUEUE DONE", flush=True)


if __name__ == "__main__":
    main()
