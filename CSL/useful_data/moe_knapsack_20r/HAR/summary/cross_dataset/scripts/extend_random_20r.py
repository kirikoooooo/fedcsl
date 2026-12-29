"""Continue the previous 10-round random-pruning runs from round 11 to 20."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_SUITE = HERE.parent / "moe_vs_random_har_sleepedf"
OUT_ROOT = HERE / "random_20r"
CSL = HERE.parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
DATASETS = ("HAR", "SleepEDF_sub10")
BUDGETS = ("0.75xfull", "0.50xfull", "0.25xfull")
SEEDS = (42, 43, 44)
BASE_ROUND = 10
FINAL_ROUND = 20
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


def run_paths(base_root, dataset_key, budget_label, seed):
    run_tag = f"random_{budget_label}"
    if int(seed) == 42:
        run_dir = base_root / "runs" / dataset_key / run_tag
        log_path = base_root / "logs" / dataset_key / f"{run_tag}.log"
    else:
        run_dir = base_root / "runs" / dataset_key / f"seed_{seed}" / run_tag
        log_path = base_root / "logs" / dataset_key / f"seed_{seed}" / f"{run_tag}.log"
    return run_dir, log_path


def read_metric_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def metrics_has_round(path, round_idx):
    return any(
        str(row.get("round", "")).strip() == str(round_idx)
        for row in read_metric_rows(path)
    )


def run_complete(new_dir, seed):
    summary_path = new_dir / "run_summary.json"
    if not summary_path.exists():
        return False
    if not (new_dir / "fedavg_model.pt").exists():
        return False
    if not (new_dir / f"fedavg_model_round_{FINAL_ROUND:02d}.pt").exists():
        return False
    if not metrics_has_round(new_dir / "metrics.csv", FINAL_ROUND):
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        int(summary.get("seed", -1)) == int(seed)
        and int(summary.get("rounds", -1)) == FINAL_ROUND
        and int(summary.get("returncode", -1)) == 0
    )


def latest_checkpoint(new_dir, old_dir):
    latest = None
    latest_round = BASE_ROUND
    for round_idx in range(BASE_ROUND + 1, FINAL_ROUND):
        candidate = new_dir / f"fedavg_model_round_{round_idx:02d}.pt"
        if not candidate.exists():
            break
        latest = candidate
        latest_round = round_idx
    if latest is None:
        return old_dir / "fedavg_model.pt", BASE_ROUND + 1
    return latest, latest_round + 1


def build_resume_metrics(old_metrics_path, new_metrics_path, start_round, target):
    rows = [
        row
        for row in read_metric_rows(old_metrics_path)
        if str(row.get("round", "")).strip() != ""
        and int(float(row["round"])) <= BASE_ROUND
    ]
    if start_round > BASE_ROUND + 1:
        rows.extend(
            row
            for row in read_metric_rows(new_metrics_path)
            if str(row.get("round", "")).strip() != ""
            and BASE_ROUND < int(float(row["round"])) < start_round
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in METRIC_FIELDS})


def build_command(old_config, resume_ckpt, resume_metrics, new_dir, start_round):
    cmd = [
        PYTHON,
        "-u",
        str(CSL / "fedavg_train.py"),
        old_config["dataset"],
        "--dataset-path",
        old_config["dataset_path"],
        "--num-clients",
        str(old_config["num_clients"]),
        "--partition",
        old_config["partition"],
        "--dirichlet-alpha",
        str(old_config["dirichlet_alpha"]),
        "--rounds",
        str(FINAL_ROUND),
        "--start-round",
        str(start_round),
        "--resume-from",
        str(resume_ckpt),
        "--resume-metrics-from",
        str(resume_metrics),
        "--local-epochs",
        str(old_config["local_epochs"]),
        "--batch-size",
        str(old_config["batch_size"]),
        "--lr",
        str(old_config["lr"]),
        "--momentum",
        str(old_config["momentum"]),
        "--wd",
        str(old_config["wd"]),
        "--dist-measure",
        old_config["dist_measure"],
        "--num-shapelets",
        str(old_config["num_shapelets"]),
        "--seed",
        str(old_config["seed"]),
        "--memory-profile-json",
        old_config["memory_profile_json"],
        "--value-algorithm",
        old_config["value_algorithm"],
        "--eval-method",
        old_config.get("eval_method", "linear"),
        "--eval-every",
        "0",
        "--eval-first-rounds",
        "0",
        "--probe-epochs",
        str(old_config.get("probe_epochs", 200)),
        "--probe-batch-size",
        str(old_config.get("probe_batch_size", 256)),
        "--probe-lr",
        str(old_config.get("probe_lr", 1e-3)),
        "--probe-wd",
        str(old_config.get("probe_wd", 1e-4)),
        "--device",
        old_config.get("device", "cuda"),
        "--save-dir",
        str(new_dir),
        "--save-every-round",
        "--memory-budget",
        str(old_config["memory_budget"]),
    ]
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
        if key in old_config:
            cmd.extend([flag, str(old_config[key])])
    return cmd


def run_one(dataset_key, budget_label, seed, old_root, new_root):
    old_dir, _ = run_paths(old_root, dataset_key, budget_label, seed)
    new_dir, log_path = run_paths(new_root, dataset_key, budget_label, seed)
    old_config_path = old_dir / "config.json"
    old_metrics_path = old_dir / "metrics.csv"
    old_checkpoint = old_dir / "fedavg_model.pt"
    if not old_config_path.exists() or not old_checkpoint.exists():
        raise FileNotFoundError(f"missing old random run: {old_dir}")
    if run_complete(new_dir, seed):
        return json.loads((new_dir / "run_summary.json").read_text(encoding="utf-8"))

    new_dir.mkdir(parents=True, exist_ok=True)
    bridge_checkpoint = new_dir / f"fedavg_model_round_{BASE_ROUND:02d}.pt"
    if not bridge_checkpoint.exists():
        shutil.copy2(old_checkpoint, bridge_checkpoint)

    resume_ckpt, start_round = latest_checkpoint(new_dir, old_dir)
    resume_metrics = new_dir / ".resume_metrics.csv"
    build_resume_metrics(
        old_metrics_path, new_dir / "metrics.csv", start_round, resume_metrics
    )
    old_config = json.loads(old_config_path.read_text(encoding="utf-8"))
    old_config["seed"] = int(seed)
    cmd = build_command(
        old_config, resume_ckpt, resume_metrics, new_dir, start_round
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
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[run] {dataset_key}/{budget_label} seed={seed} "
        f"resume_round={start_round - 1} -> {FINAL_ROUND}",
        flush=True,
    )
    start = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, cwd=CSL, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    summary = {
        "dataset_key": dataset_key,
        "dataset": old_config["dataset"],
        "dataset_path": old_config["dataset_path"],
        "run_tag": f"random_{budget_label}",
        "algorithm": "random",
        "budget_label": budget_label,
        "budget_bytes": int(round(float(old_config["memory_budget"]) * 1024**3)),
        "seed": int(seed),
        "base_round": BASE_ROUND,
        "resumed_from_round": start_round - 1,
        "resumed_from_checkpoint": str(resume_ckpt),
        "rounds": FINAL_ROUND,
        "save_every_round": True,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "old_run_dir": str(old_dir),
        "run_dir": str(new_dir),
        "log_path": str(log_path),
        "command": cmd,
    }
    try:
        resume_metrics.unlink()
    except FileNotFoundError:
        pass
    atomic_write_json(new_dir / "run_summary.json", summary)
    print(
        f"[done] {dataset_key}/{budget_label} seed={seed} "
        f"rc={proc.returncode} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-key", choices=list(DATASETS) + ["all"], default="all"
    )
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--budgets", nargs="*", default=list(BUDGETS))
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = DATASETS if args.dataset_key == "all" else (args.dataset_key,)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lock_handles = []
    for dataset in datasets:
        lock_handle = (OUT_ROOT / f".runner_{dataset}.lock").open(
            "w", encoding="utf-8"
        )
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            for opened in lock_handles:
                opened.close()
            lock_handle.close()
            raise SystemExit(
                f"another random-extension runner is already active for {dataset}"
            ) from exc
        lock_handles.append(lock_handle)

    tasks = [
        (dataset, budget, int(seed))
        for dataset in datasets
        for seed in args.seeds
        for budget in args.budgets
    ]
    max_parallel = max(1, min(int(args.max_parallel), len(tasks)))
    print(
        f"[suite] random extension runs={len(tasks)} max_parallel={max_parallel} "
        f"base_round={BASE_ROUND} final_round={FINAL_ROUND}",
        flush=True,
    )
    suite_runs = {}
    for dataset in datasets:
        suite_path = OUT_ROOT / f"suite_summary_{dataset}.json"
        if not suite_path.exists():
            continue
        try:
            previous = json.loads(suite_path.read_text(encoding="utf-8"))
            for row in previous.get("runs", []):
                suite_runs[(row["dataset_key"], int(row["seed"]), row["run_tag"])] = row
        except (OSError, ValueError, KeyError, TypeError):
            continue

    results = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = {
            pool.submit(
                run_one, dataset, budget, seed, OLD_SUITE, OUT_ROOT
            ): (dataset, budget, seed)
            for dataset, budget, seed in tasks
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            suite_runs[
                (result["dataset_key"], int(result["seed"]), result["run_tag"])
            ] = result
            dataset_key = result["dataset_key"]
            suite_path = OUT_ROOT / f"suite_summary_{dataset_key}.json"
            dataset_results = sorted(
                [
                    row
                    for (key_dataset, _, _), row in suite_runs.items()
                    if key_dataset == dataset_key
                ],
                key=lambda row: (int(row["seed"]), row["run_tag"]),
            )
            atomic_write_json(
                suite_path,
                {
                    "dataset_key": dataset_key,
                    "dataset": result["dataset"],
                    "base_round": BASE_ROUND,
                    "rounds": FINAL_ROUND,
                    "runs": dataset_results,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
    extension_path = OUT_ROOT / "extension_summary.json"
    extension_runs = {}
    if extension_path.exists():
        try:
            previous = json.loads(extension_path.read_text(encoding="utf-8"))
            for row in previous.get("runs", []):
                extension_runs[
                    (row["dataset_key"], int(row["seed"]), row["run_tag"])
                ] = row
        except (OSError, ValueError, KeyError, TypeError):
            pass
    for row in results:
        extension_runs[
            (row["dataset_key"], int(row["seed"]), row["run_tag"])
        ] = row
    atomic_write_json(
        extension_path,
        {
            "base_round": BASE_ROUND,
            "rounds": FINAL_ROUND,
            "source_suite": str(OLD_SUITE),
            "output_root": str(OUT_ROOT),
            "runs": sorted(
                extension_runs.values(),
                key=lambda row: (
                    row["dataset_key"],
                    int(row["seed"]),
                    row["run_tag"],
                ),
            ),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    failures = [row for row in results if row.get("returncode") != 0]
    print(
        f"[suite done] ok={len(results) - len(failures)} failed={len(failures)}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
