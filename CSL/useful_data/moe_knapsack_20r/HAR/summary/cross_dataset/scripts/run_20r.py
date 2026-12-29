"""Run 20-round HAR / SleepEDF MoE-knapsack training with per-round checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_SUITE = HERE.parent / "moe_vs_random_har_sleepedf"
CSL = HERE.parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
BUDGET_LABELS = ("0.75xfull", "0.50xfull", "0.25xfull")


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_setting(dataset_key):
    path = OLD_SUITE / "configs" / f"{dataset_key}_setting.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_budgets(dataset_key):
    path = OLD_SUITE / "profiles" / f"{dataset_key}_budgets.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_paths(base_root, dataset_key, run_tag, seed):
    if int(seed) == 42:
        run_dir = base_root / "runs" / dataset_key / run_tag
        log_path = base_root / "logs" / dataset_key / f"{run_tag}.log"
    else:
        run_dir = base_root / "runs" / dataset_key / f"seed_{seed}" / run_tag
        log_path = base_root / "logs" / dataset_key / f"seed_{seed}" / f"{run_tag}.log"
    return run_dir, log_path


def run_complete(run_dir, summary_path, rounds, seed):
    if not summary_path.exists() or not (run_dir / "fedavg_model.pt").exists():
        return False
    round_files = [
        run_dir / f"fedavg_model_round_{round_idx:02d}.pt"
        for round_idx in range(1, int(rounds) + 1)
    ]
    if not all(path.exists() for path in round_files):
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return (
        summary.get("returncode") == 0
        and int(summary.get("rounds", -1)) == int(rounds)
        and int(summary.get("seed", -1)) == int(seed)
    )


def run_one(dataset_key, setting, budget_meta, run_tag, seed, rounds, base_root):
    run_dir, log_path = run_paths(base_root, dataset_key, run_tag, seed)
    summary_path = run_dir / "run_summary.json"
    if run_complete(run_dir, summary_path, rounds, seed):
        print(f"[skip] {dataset_key}/{run_tag} seed={seed} already complete", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    budget_label = run_tag.rsplit("_", 1)[-1]
    budget_bytes = int(budget_meta["budgets_bytes"][budget_label])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    profile_path = OLD_SUITE / "profiles" / f"{dataset_key}_profile.json"
    scorer = setting["moe_scorer"]
    cmd = [
        PYTHON,
        "-u",
        str(CSL / "fedavg_train.py"),
        setting["dataset"],
        "--dataset-path",
        setting["dataset_path"],
        "--num-clients",
        str(setting["num_clients"]),
        "--partition",
        setting["partition"],
        "--dirichlet-alpha",
        str(setting["dirichlet_alpha"]),
        "--rounds",
        str(rounds),
        "--local-epochs",
        str(setting["local_epochs"]),
        "--batch-size",
        str(setting["batch_size"]),
        "--lr",
        str(setting["lr"]),
        "--momentum",
        str(setting["momentum"]),
        "--wd",
        str(setting["wd"]),
        "--dist-measure",
        setting["dist_measure"],
        "--num-shapelets",
        str(setting["num_shapelets"]),
        "--seed",
        str(seed),
        "--memory-profile-json",
        str(profile_path),
        "--value-algorithm",
        "moe_knapsack",
        "--eval-method",
        "none",
        "--eval-every",
        "0",
        "--eval-first-rounds",
        "0",
        "--device",
        "cuda",
        "--save-dir",
        str(run_dir),
        "--save-every-round",
        "--memory-budget",
        f"{budget_bytes / 1024**3:.12f}",
        "--scorer-lr",
        str(scorer["scorer_lr"]),
        "--scorer-epochs",
        str(scorer["scorer_epochs"]),
        "--scorer-entropy-weight",
        str(scorer["scorer_entropy_weight"]),
    ]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(CSL),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
        }
    )
    print(
        f"[run] {dataset_key}/{run_tag} seed={seed} rounds={rounds} budget={budget_label}",
        flush=True,
    )
    start = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, cwd=CSL, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    summary = {
        "dataset_key": dataset_key,
        "dataset": setting["dataset"],
        "dataset_path": setting["dataset_path"],
        "run_tag": run_tag,
        "seed": int(seed),
        "algorithm": "moe_knapsack",
        "budget_label": budget_label,
        "budget_bytes": budget_bytes,
        "budget_gb": budget_bytes / 1024**3,
        "rounds": rounds,
        "eval_method": "none",
        "save_every_round": True,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_dir": str(run_dir),
        "log_path": str(log_path),
        "command": cmd,
    }
    atomic_write_json(summary_path, summary)
    print(
        f"[done] {dataset_key}/{run_tag} seed={seed} rc={proc.returncode} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-key", required=True, choices=["HAR", "SleepEDF_sub10"])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--budgets", nargs="*", default=None, choices=list(BUDGET_LABELS))
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--output-subdir", default="")
    args = parser.parse_args()

    setting = load_setting(args.dataset_key)
    budget_meta = load_budgets(args.dataset_key)
    budgets = tuple(args.budgets) if args.budgets else BUDGET_LABELS
    seeds = (
        [int(seed) for seed in args.seeds]
        if args.seeds
        else [int(seed) for seed in setting.get("seeds", [setting["seed"]])]
    )
    base_root = HERE / args.output_subdir if args.output_subdir else HERE
    if args.output_subdir:
        base_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (f"moe_knapsack_{budget_label}", int(seed))
        for seed in seeds
        for budget_label in budgets
    ]
    max_parallel = max(1, min(int(args.max_parallel), len(tasks)))
    print(
        f"[suite] dataset={args.dataset_key} runs={len(tasks)} rounds={args.rounds} "
        f"max_parallel={max_parallel}",
        flush=True,
    )

    suite_path = base_root / f"suite_summary_{args.dataset_key}.json"
    results = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = {
            pool.submit(
                run_one,
                args.dataset_key,
                setting,
                budget_meta,
                run_tag,
                seed,
                args.rounds,
                base_root,
            ): (run_tag, seed)
            for run_tag, seed in tasks
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            atomic_write_json(
                suite_path,
                {
                    "dataset_key": args.dataset_key,
                    "dataset": setting["dataset"],
                    "rounds": args.rounds,
                    "runs": sorted(results, key=lambda row: (row["seed"], row["run_tag"])),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
    failures = [row for row in results if row.get("returncode") != 0]
    print(
        f"[suite done] dataset={args.dataset_key} ok={len(results) - len(failures)} failed={len(failures)}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
