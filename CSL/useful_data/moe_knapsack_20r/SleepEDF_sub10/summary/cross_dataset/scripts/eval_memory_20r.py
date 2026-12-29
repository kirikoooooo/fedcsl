"""Evaluate per-round large/small-memory-first checkpoints on HAR and SleepEDF."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE / "memory_20r"
RUNS = ROOT / "runs"
RESULTS = ROOT / "checkpoint_results"
OLD_EVAL = HERE.parent / "moe_vs_random_har_sleepedf" / "raw_scorer_inference_eval"
sys.path.insert(0, str(OLD_EVAL))

import eval_raw_scorer_inference as base  # noqa: E402
from eval_multi_infer import encode_all  # noqa: E402

DATASETS = ("HAR", "SleepEDF_sub10")
ALGORITHMS = ("large_memory_first", "small_memory_first")
BUDGETS = ("0.25xfull", "0.50xfull", "0.75xfull")
REQUIRED_METRICS = (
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
)


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def finite_number(value):
    if value in (None, ""):
        return False
    try:
        number = float(value)
        return np.isfinite(number)
    except (TypeError, ValueError):
        return False


def run_dir_for(dataset, algorithm, budget, seed):
    run_tag = f"{algorithm}_{budget}"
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
            return all(finite_number(row.get(metric)) for metric in REQUIRED_METRICS)
    return False


def discover_jobs(dataset_keys, rounds, skip_completed_metrics):
    jobs = []
    for dataset in dataset_keys:
        for algorithm in ALGORITHMS:
            for seed in (42, 43, 44):
                for budget in BUDGETS:
                    run_dir = run_dir_for(dataset, algorithm, budget, seed)
                    for round_idx in range(1, int(rounds) + 1):
                        checkpoint = (
                            run_dir
                            / f"fedavg_model_round_{round_idx:02d}.pt"
                        )
                        if not checkpoint.exists():
                            continue
                        target = result_path(
                            {
                                "dataset": dataset,
                                "run_tag": f"{algorithm}_{budget}",
                                "seed": int(seed),
                                "round": int(round_idx),
                            }
                        )
                        if target.exists():
                            continue
                        if skip_completed_metrics and metrics_complete_for_round(
                            run_dir / "metrics.csv", round_idx
                        ):
                            continue
                        jobs.append(
                            {
                                "dataset": dataset,
                                "algorithm": algorithm,
                                "run_tag": f"{algorithm}_{budget}",
                                "budget_label": budget,
                                "seed": int(seed),
                                "round": int(round_idx),
                                "ckpt": str(checkpoint),
                            }
                        )
    return jobs


def evaluate_one(job, data, device, encode_batch_size):
    start = time.time()
    ckpt = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
    encoder = base.build_encoder(ckpt, device)
    train_features = encode_all(
        encoder, data["z_train"], device, batch_size=int(encode_batch_size)
    )
    test_features = encode_all(
        encoder, data["z_test"], device, batch_size=int(encode_batch_size)
    )
    result = base.run_method(
        base.l2(train_features),
        base.l2(test_features),
        data,
        ckpt,
        device,
    )
    payload = {
        **job,
        "metrics": {key: result[key] for key in REQUIRED_METRICS},
        "sec": round(time.time() - start, 3),
    }
    del encoder, train_features, test_features
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def worker_eval(jobs, device_name, encode_batch_size):
    device = torch.device(device_name)
    data_cache = {}
    written = []
    for index, job in enumerate(jobs, start=1):
        target = result_path(job)
        if target.exists():
            continue
        if job["dataset"] not in data_cache:
            preview = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
            data_cache[job["dataset"]] = base.load_series(
                job["dataset"], preview["args"]["dataset_path"]
            )
        print(
            f"[{index}/{len(jobs)}] eval {job['dataset']}/{job['run_tag']}/"
            f"seed{job['seed']}/r{job['round']:02d}",
            flush=True,
        )
        payload = evaluate_one(
            job, data_cache[job["dataset"]], device, encode_batch_size
        )
        atomic_write_json(target, payload)
        print(
            f"  acc={payload['metrics']['linear_test_acc']:.4f} "
            f"sec={payload['sec']:.1f}",
            flush=True,
        )
        written.append(str(target))
    return written


def split_jobs(jobs, workers):
    buckets = [[] for _ in range(max(1, min(int(workers), len(jobs) or 1)))]
    for index, job in enumerate(jobs):
        buckets[index % len(buckets)].append(job)
    return buckets


def apply_metrics(dataset_keys, rounds):
    updated = 0
    filled = 0
    for dataset in dataset_keys:
        for algorithm in ALGORITHMS:
            for seed in (42, 43, 44):
                for budget in BUDGETS:
                    run_dir = run_dir_for(dataset, algorithm, budget, seed)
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
                            / f"{algorithm}_{budget}"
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
                            writer = csv.DictWriter(
                                handle, fieldnames=fieldnames
                            )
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--apply-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_keys = DATASETS if args.dataset_key == "all" else (args.dataset_key,)
    if not args.apply_only:
        jobs = discover_jobs(
            dataset_keys,
            args.rounds,
            skip_completed_metrics=False,
        )
        print(
            f"discovered_pending={len(jobs)} workers={args.workers} "
            f"device={args.device}",
            flush=True,
        )
        if jobs:
            buckets = split_jobs(jobs, args.workers)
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
