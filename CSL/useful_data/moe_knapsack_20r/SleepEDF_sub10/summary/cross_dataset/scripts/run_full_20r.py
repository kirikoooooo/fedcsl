"""Run the 20-round unpruned full baseline on HAR and SleepEDF."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_SUITE = HERE.parent / "moe_vs_random_har_sleepedf"
CSL = HERE.parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"

DATASETS = ("HAR", "SleepEDF_sub10")
METRIC_FIELDS = [
    "round",
    "avg_loss",
    "linear_train_acc",
    "linear_test_acc",
    "linear_train_auc_roc",
    "linear_test_auc_roc",
    "linear_train_f1",
    "linear_test_f1",
    "linear_train_auc_pr",
    "linear_test_auc_pr",
    "linear_train_map",
    "linear_test_map",
    "svm_train_acc",
    "svm_test_acc",
]


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_setting(dataset_key):
    path = OLD_SUITE / "configs" / f"{dataset_key}_setting.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_paths(base_root, dataset_key, seed, base_seed):
    if int(seed) == int(base_seed):
        run_dir = base_root / "runs" / dataset_key / "full"
        log_path = base_root / "logs" / dataset_key / "full.log"
    else:
        run_dir = base_root / "runs" / dataset_key / f"seed_{seed}" / "full"
        log_path = base_root / "logs" / dataset_key / f"seed_{seed}" / "full.log"
    return run_dir, log_path


def finite_number(value):
    if value in (None, ""):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def read_metric_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def round_is_complete(row, eval_method):
    if row is None or not finite_number(row.get("avg_loss")):
        return False
    if eval_method == "linear":
        return all(
            finite_number(row.get(metric))
            for metric in (
                "linear_test_acc",
                "linear_test_auc_roc",
                "linear_test_f1",
                "linear_test_auc_pr",
                "linear_test_map",
            )
        )
    return True


def run_complete(run_dir, summary_path, rounds, seed, eval_method):
    if not summary_path.exists() or not (run_dir / "fedavg_model.pt").exists():
        return False
    for round_idx in range(1, int(rounds) + 1):
        if not (run_dir / f"fedavg_model_round_{round_idx:02d}.pt").exists():
            return False
    metrics_by_round = {}
    for row in read_metric_rows(run_dir / "metrics.csv"):
        if row.get("round") in (None, ""):
            continue
        try:
            metrics_by_round[int(float(row["round"]))] = row
        except (TypeError, ValueError):
            continue
    for round_idx in range(1, int(rounds) + 1):
        if not round_is_complete(metrics_by_round.get(round_idx), eval_method):
            return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        summary.get("returncode") == 0
        and int(summary.get("rounds", -1)) == int(rounds)
        and int(summary.get("seed", -1)) == int(seed)
        and summary.get("algorithm") == "full"
        and summary.get("eval_method") == eval_method
    )


def find_resume_round(run_dir, rounds, eval_method):
    metrics_by_round = {}
    for row in read_metric_rows(run_dir / "metrics.csv"):
        if row.get("round") in (None, ""):
            continue
        try:
            metrics_by_round[int(float(row["round"]))] = row
        except (TypeError, ValueError):
            continue
    for round_idx in range(int(rounds) - 1, 0, -1):
        checkpoint = run_dir / f"fedavg_model_round_{round_idx:02d}.pt"
        if checkpoint.exists() and round_is_complete(
            metrics_by_round.get(round_idx), eval_method
        ):
            return round_idx
    return 0


def write_resume_metrics(run_dir, resume_round):
    target = run_dir / ".resume_metrics.csv"
    selected = []
    for row in read_metric_rows(run_dir / "metrics.csv"):
        if row.get("round") in (None, ""):
            continue
        try:
            round_idx = int(float(row["round"]))
        except (TypeError, ValueError):
            continue
        if 0 <= round_idx <= int(resume_round):
            selected.append(row)
    selected.sort(key=lambda row: int(float(row["round"])))
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow({key: row.get(key, "") for key in METRIC_FIELDS})
    return target


def build_command(
    setting,
    seed,
    rounds,
    run_dir,
    eval_method="none",
    start_round=1,
    resume_from=None,
    resume_metrics_from=None,
):
    profile_path = OLD_SUITE / "profiles" / f"{setting['dataset_key']}_profile.json"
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
        "large_memory_first",
        "--eval-method",
        eval_method,
        "--eval-every",
        "1" if eval_method == "linear" else "0",
        "--eval-first-rounds",
        "0",
        "--probe-epochs",
        str(setting["probe_epochs"]),
        "--probe-batch-size",
        str(setting["probe_batch_size"]),
        "--probe-lr",
        str(setting["probe_lr"]),
        "--probe-wd",
        str(setting["probe_wd"]),
        "--device",
        "cuda",
        "--save-dir",
        str(run_dir),
        "--save-every-round",
    ]
    if int(start_round) > 1:
        cmd.extend(
            [
                "--start-round",
                str(start_round),
                "--resume-from",
                str(resume_from),
                "--resume-metrics-from",
                str(resume_metrics_from),
            ]
        )
    for key, flag in (
        ("temperature", "--temperature"),
        ("lmd", "--lmd"),
        ("lmd_s", "--lmd-s"),
        ("cov_alpha", "--cov-alpha"),
        ("frac", "--frac"),
        ("min_client_samples", "--min-client-samples"),
        ("loss_base_weight", "--loss-base-weight"),
        ("loss_scale_weight", "--loss-scale-weight"),
        ("client_state_mode", "--client-state-mode"),
        ("optimizer_mode", "--optimizer-mode"),
    ):
        if key in setting:
            cmd.extend([flag, str(setting[key])])
    return cmd


def run_one(dataset_key, seed, rounds, base_root, setting, eval_method):
    run_dir, log_path = run_paths(
        base_root, dataset_key, seed, setting["seed"]
    )
    summary_path = run_dir / "run_summary.json"
    if run_complete(run_dir, summary_path, rounds, seed, eval_method):
        print(
            f"[skip] {dataset_key}/full seed={seed} complete", flush=True
        )
        return json.loads(summary_path.read_text(encoding="utf-8"))

    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_round = find_resume_round(run_dir, rounds, eval_method)
    start_round = resume_round + 1
    resume_ckpt = None
    resume_metrics = None
    if resume_round > 0:
        resume_ckpt = run_dir / f"fedavg_model_round_{resume_round:02d}.pt"
        resume_metrics = write_resume_metrics(run_dir, resume_round)
    cmd = build_command(
        setting,
        seed,
        rounds,
        run_dir,
        eval_method=eval_method,
        start_round=start_round,
        resume_from=resume_ckpt,
        resume_metrics_from=resume_metrics,
    )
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
        f"[run] {dataset_key}/full seed={seed} rounds={rounds} "
        f"start_round={start_round}",
        flush=True,
    )
    start = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            cmd, cwd=CSL, env=env, stdout=handle, stderr=subprocess.STDOUT
        )
    if resume_metrics is not None:
        try:
            resume_metrics.unlink()
        except FileNotFoundError:
            pass
    elapsed = time.time() - start
    summary = {
        "dataset_key": dataset_key,
        "dataset": setting["dataset"],
        "dataset_path": setting["dataset_path"],
        "run_tag": "full",
        "algorithm": "full",
        "budget_label": "full",
        "budget_bytes": None,
        "budget_gb": None,
        "seed": int(seed),
        "rounds": int(rounds),
        "eval_method": eval_method,
        "eval_every": 1 if eval_method == "linear" else 0,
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
        f"[done] {dataset_key}/full seed={seed} rc={proc.returncode} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-key", choices=list(DATASETS) + ["all"], default="all"
    )
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument(
        "--eval-method", choices=["none", "linear"], default="none"
    )
    parser.add_argument("--output-subdir", default="full_20r")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = DATASETS if args.dataset_key == "all" else (args.dataset_key,)
    base_root = HERE / args.output_subdir
    base_root.mkdir(parents=True, exist_ok=True)
    lock_path = base_root / ".runner_full.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_handle.close()
        raise SystemExit("another full-20r runner is active") from exc

    tasks = []
    settings = {}
    for dataset_key in datasets:
        setting = load_setting(dataset_key)
        settings[dataset_key] = setting
        seeds = (
            [int(seed) for seed in args.seeds]
            if args.seeds
            else [int(seed) for seed in setting.get("seeds", [setting["seed"]])]
        )
        for seed in seeds:
            tasks.append((dataset_key, int(seed)))

    max_parallel = max(1, min(int(args.max_parallel), len(tasks)))
    print(
        f"[suite] runs={len(tasks)} rounds={args.rounds} "
        f"max_parallel={max_parallel} eval_method={args.eval_method}",
        flush=True,
    )

    suite_path = base_root / "suite_summary_full.json"
    suite_runs = {}
    if suite_path.exists():
        try:
            previous = json.loads(suite_path.read_text(encoding="utf-8"))
            for row in previous.get("runs", []):
                key = (row["dataset_key"], int(row["seed"]))
                suite_runs[key] = row
        except (OSError, ValueError, KeyError, TypeError):
            pass

    results = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = {
            pool.submit(
                run_one,
                dataset_key,
                seed,
                args.rounds,
                base_root,
                settings[dataset_key],
                args.eval_method,
            ): (dataset_key, seed)
            for dataset_key, seed in tasks
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            suite_runs[(result["dataset_key"], int(result["seed"]))] = result
            atomic_write_json(
                suite_path,
                {
                    "rounds": args.rounds,
                    "runs": [
                        row
                        for _, row in sorted(
                            suite_runs.items(), key=lambda item: item[0]
                        )
                    ],
                    "updated_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    ),
                },
            )

    failures = [row for row in results if row.get("returncode") != 0]
    print(
        f"[suite done] ok={len(results) - len(failures)} "
        f"failed={len(failures)}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
