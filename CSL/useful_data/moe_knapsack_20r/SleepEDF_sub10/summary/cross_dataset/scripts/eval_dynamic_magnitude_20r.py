"""Evaluate per-round dynamic-magnitude pruning checkpoints on HAR and SleepEDF."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_memory_20r as memory_eval  # noqa: E402
import eval_raw_scorer_inference as base  # noqa: E402

ROOT = HERE / "dynamic_magnitude_20r"
RUNS = ROOT / "runs"
RESULTS = ROOT / "checkpoint_results"
ALGORITHM = "dynamic_magnitude"
DATASETS = memory_eval.DATASETS
BUDGETS = memory_eval.BUDGETS
SEEDS = (42, 43, 44)
REQUIRED_METRICS = memory_eval.REQUIRED_METRICS


def run_dir_for(dataset, budget, seed):
    run_tag = f"{ALGORITHM}_{budget}"
    if int(seed) == 42:
        return RUNS / dataset / run_tag
    return RUNS / dataset / f"seed_{seed}" / run_tag


def result_path(job):
    return (
        RESULTS
        / job["dataset"]
        / f"seed_{job['seed']}"
        / job["run_tag"]
        / f"round_{job['round']:02d}.json"
    )


def metrics_complete_for_round(metrics_path, round_idx):
    if not metrics_path.exists():
        return False
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("round"):
                continue
            if int(float(row["round"])) != int(round_idx):
                continue
            return all(
                memory_eval.finite_number(row.get(metric))
                for metric in REQUIRED_METRICS
            )
    return False


def discover_jobs(dataset_keys, rounds, skip_completed_metrics):
    jobs = []
    for dataset in dataset_keys:
        for budget in BUDGETS:
            for seed in SEEDS:
                run_dir = run_dir_for(dataset, budget, seed)
                for round_idx in range(1, int(rounds) + 1):
                    checkpoint = run_dir / f"fedavg_model_round_{round_idx:02d}.pt"
                    if not checkpoint.exists():
                        continue
                    job = {
                        "dataset": dataset,
                        "algorithm": ALGORITHM,
                        "run_tag": f"{ALGORITHM}_{budget}",
                        "budget_label": budget,
                        "seed": int(seed),
                        "round": int(round_idx),
                        "ckpt": str(checkpoint),
                    }
                    if result_path(job).exists():
                        continue
                    if skip_completed_metrics and metrics_complete_for_round(
                        run_dir / "metrics.csv", round_idx
                    ):
                        continue
                    jobs.append(job)
    return jobs


def worker_eval(jobs, device_name, encode_batch_size):
    device = torch.device(device_name)
    data_cache = {}
    written = []
    for index, job in enumerate(jobs, start=1):
        target = result_path(job)
        if target.exists():
            continue
        if job["dataset"] not in data_cache:
            preview = torch.load(
                job["ckpt"], map_location="cpu", weights_only=False
            )
            data_cache[job["dataset"]] = base.load_series(
                job["dataset"], preview["args"]["dataset_path"]
            )
        print(
            f"[{index}/{len(jobs)}] eval {job['dataset']}/{job['run_tag']}/"
            f"seed{job['seed']}/r{job['round']:02d}",
            flush=True,
        )
        payload = memory_eval.evaluate_one(
            job, data_cache[job["dataset"]], device, encode_batch_size
        )
        memory_eval.atomic_write_json(target, payload)
        print(
            f"  acc={payload['metrics']['linear_test_acc']:.4f} "
            f"sec={payload['sec']:.1f}",
            flush=True,
        )
        written.append(str(target))
    return written


def apply_metrics(dataset_keys, rounds):
    updated = 0
    filled = 0
    for dataset in dataset_keys:
        for budget in BUDGETS:
            for seed in SEEDS:
                run_dir = run_dir_for(dataset, budget, seed)
                metrics_path = run_dir / "metrics.csv"
                if not metrics_path.exists():
                    continue
                with metrics_path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    fieldnames = list(reader.fieldnames or [])
                    rows = [dict(row) for row in reader]
                changed = False
                for row in rows:
                    if not row.get("round"):
                        continue
                    round_idx = int(float(row["round"]))
                    if round_idx < 1 or round_idx > int(rounds):
                        continue
                    path = (
                        RESULTS
                        / dataset
                        / f"seed_{seed}"
                        / f"{ALGORITHM}_{budget}"
                        / f"round_{round_idx:02d}.json"
                    )
                    if not path.exists():
                        continue
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    for key in REQUIRED_METRICS:
                        row[key] = payload["metrics"][key]
                    changed = True
                    filled += 1
                if changed:
                    tmp = metrics_path.with_suffix(".csv.tmp")
                    with tmp.open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    os.replace(tmp, metrics_path)
                    updated += 1
    print(f"updated_metrics_files={updated} filled_rounds={filled}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-key", choices=list(DATASETS) + ["all"], default="all"
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--apply-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_keys = DATASETS if args.dataset_key == "all" else (args.dataset_key,)
    if not args.apply_only:
        jobs = discover_jobs(
            dataset_keys, args.rounds, skip_completed_metrics=False
        )
        print(
            f"discovered_pending={len(jobs)} workers={args.workers} "
            f"device={args.device}",
            flush=True,
        )
        if jobs:
            buckets = memory_eval.split_jobs(jobs, args.workers)
            with ProcessPoolExecutor(max_workers=len(buckets)) as pool:
                futures = [
                    pool.submit(
                        worker_eval,
                        bucket,
                        args.device,
                        args.encode_batch_size,
                    )
                    for bucket in buckets
                ]
                for future in as_completed(futures):
                    future.result()
    apply_metrics(dataset_keys, args.rounds)


if __name__ == "__main__":
    main()
