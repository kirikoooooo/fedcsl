"""Evaluate per-round 20-round MoE-knapsack checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD_EVAL = HERE.parent / "moe_vs_random_har_sleepedf" / "raw_scorer_inference_eval"
sys.path.insert(0, str(OLD_EVAL))

import eval_raw_scorer_inference as base  # noqa: E402
from eval_multi_infer import (  # noqa: E402
    apply_module_weights,
    encode_all,
    pool_mean_std,
    scorer_logits,
    softmax_np,
)

DATASETS = ("HAR", "SleepEDF_sub10")
BUDGET_ORDER = ("0.25xfull", "0.50xfull", "0.75xfull")
BUDGET_DISPLAY = {"0.25xfull": "25%", "0.50xfull": "50%", "0.75xfull": "75%"}
METRIC_NAMES = ("acc", "auc_roc", "f1", "auc_pr", "map")
METHOD_METRICS = (
    ("linear_train_acc", "train_acc"),
    ("linear_test_acc", "acc"),
    ("linear_test_auc_roc", "auc_roc"),
    ("linear_test_f1", "f1"),
    ("linear_test_auc_pr", "auc_pr"),
    ("linear_test_map", "map"),
)
ROUND_PATTERN = re.compile(r"^fedavg_model_round_(\d+)\.pt$")


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def method_name(temperature: float) -> str:
    return f"raw_meanstd_T{temperature:g}"


def discover_jobs(dataset_keys, rounds: int) -> list[dict]:
    jobs = []
    runs_dir = HERE / "runs"
    for dataset in dataset_keys:
        dataset_dir = runs_dir / dataset
        if not dataset_dir.exists():
            continue
        for checkpoint in sorted(dataset_dir.rglob("fedavg_model_round_*.pt")):
            match = ROUND_PATTERN.match(checkpoint.name)
            if match is None:
                continue
            round_idx = int(match.group(1))
            if round_idx < 1 or round_idx > rounds:
                continue
            relative = checkpoint.relative_to(runs_dir)
            parts = relative.parts
            if len(parts) < 3 or parts[0] != dataset:
                continue
            if len(parts) == 4 and parts[1].startswith("seed_"):
                seed = int(parts[1].split("_", 1)[1])
            else:
                seed = 42
            run_tag = parts[-2]
            if not run_tag.startswith("moe_knapsack_"):
                continue
            budget_label = run_tag.rsplit("_", 1)[-1]
            if budget_label not in BUDGET_ORDER:
                continue
            jobs.append(
                {
                    "dataset": dataset,
                    "run_tag": run_tag,
                    "algorithm": "moe_knapsack",
                    "budget_label": budget_label,
                    "seed": seed,
                    "round": round_idx,
                    "ckpt": str(checkpoint),
                }
            )
    dataset_rank = {name: idx for idx, name in enumerate(DATASETS)}
    budget_rank = {name: idx for idx, name in enumerate(BUDGET_ORDER)}
    jobs.sort(
        key=lambda job: (
            dataset_rank.get(job["dataset"], 99),
            job["seed"],
            budget_rank.get(job["budget_label"], 99),
            job["round"],
        )
    )
    return jobs


def checkpoint_result_path(job: dict) -> Path:
    return (
        HERE
        / "checkpoint_results"
        / job["dataset"]
        / f"seed_{job['seed']}"
        / job["run_tag"]
        / f"round_{job['round']:02d}.json"
    )


def result_is_complete(path: Path, temperatures) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    methods = payload.get("methods", {})
    required = ["equal"] + [method_name(temp) for temp in temperatures]
    return all(name in methods for name in required)


def evaluate_checkpoint(
    job: dict,
    data: dict,
    temperatures,
    device: torch.device,
    encode_batch_size: int = 512,
) -> dict:
    start = time.time()
    ckpt = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
    encoder = base.build_encoder(ckpt, device)
    scorer = base.build_scorer(ckpt, device)
    dist = ckpt["args"]["dist_measure"]
    ssl = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    n_modules = len(ssl) * (3 if dist == "mix" else 1)

    feature_train = encode_all(
        encoder, data["z_train"], device, batch_size=int(encode_batch_size)
    )
    feature_test = encode_all(
        encoder, data["z_test"], device, batch_size=int(encode_batch_size)
    )
    feature_dim = int(feature_train.shape[1])
    uniform_test = np.full(
        (len(data["y_test"]), n_modules), 1.0 / n_modules, dtype=np.float32
    )

    methods = {
        "equal": base.run_method(
            base.l2(feature_train),
            base.l2(feature_test),
            data,
            ckpt,
            device,
            weight_test=uniform_test,
        )
    }

    raw_logits_train = scorer_logits(scorer, pool_mean_std(data["raw_train"]), device)
    raw_logits_test = scorer_logits(scorer, pool_mean_std(data["raw_test"]), device)
    for temperature in temperatures:
        train_weights = softmax_np(raw_logits_train / float(temperature))
        test_weights = softmax_np(raw_logits_test / float(temperature))
        methods[method_name(temperature)] = base.run_method(
            apply_module_weights(feature_train, train_weights, dist, ssl),
            apply_module_weights(feature_test, test_weights, dist, ssl),
            data,
            ckpt,
            device,
            weight_test=test_weights,
        )

    equal_metrics = methods["equal"]
    for result in methods.values():
        for source, target in METHOD_METRICS:
            result[f"delta_{target}_vs_equal"] = (
                result[source] - equal_metrics[source]
            )

    payload = {
        **job,
        "n_train": int(len(data["y_train"])),
        "n_test": int(len(data["y_test"])),
        "in_channels": int(ckpt["in_channels"]),
        "n_modules": int(n_modules),
        "feature_dim": feature_dim,
        "temperatures": [float(value) for value in temperatures],
        "primary_method": method_name(8.0),
        "methods": methods,
        "sec": round(time.time() - start, 3),
    }
    del encoder, scorer, feature_train, feature_test
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def worker_eval(
    jobs: list[dict], temperatures, device_name: str, encode_batch_size: int
) -> list[str]:
    device = torch.device(device_name)
    data_cache = {}
    written = []
    for index, job in enumerate(jobs, start=1):
        target = checkpoint_result_path(job)
        if result_is_complete(target, temperatures):
            print(
                f"[skip] {job['dataset']}/{job['run_tag']}/seed{job['seed']}/r{job['round']:02d}",
                flush=True,
            )
            continue
        cache_key = (job["dataset"],)
        if cache_key not in data_cache:
            preview = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
            data_cache[cache_key] = base.load_series(
                job["dataset"], preview["args"]["dataset_path"]
            )
        print(
            f"[{index}/{len(jobs)}] eval {job['dataset']}/{job['run_tag']}/"
            f"seed{job['seed']}/r{job['round']:02d}",
            flush=True,
        )
        payload = evaluate_checkpoint(
            job,
            data_cache[cache_key],
            temperatures,
            device,
            encode_batch_size=encode_batch_size,
        )
        atomic_write_json(target, payload)
        primary = payload["methods"].get(payload["primary_method"])
        if primary is not None:
            print(
                f"  acc={primary['linear_test_acc']:.4f} "
                f"delta={primary['delta_acc_vs_equal']:+.4f} sec={payload['sec']:.1f}",
                flush=True,
            )
        written.append(str(target))
    return written


def split_jobs(jobs: list[dict], workers: int) -> list[list[dict]]:
    buckets = [[] for _ in range(max(1, min(workers, len(jobs) or 1)))]
    for index, job in enumerate(jobs):
        buckets[index % len(buckets)].append(job)
    return buckets


def run_eval(
    dataset_keys,
    temperatures,
    rounds: int,
    workers: int,
    device: str,
    encode_batch_size: int,
) -> None:
    jobs = discover_jobs(dataset_keys, rounds)
    pending = [
        job
        for job in jobs
        if not result_is_complete(checkpoint_result_path(job), temperatures)
    ]
    print(
        f"discovered={len(jobs)} pending={len(pending)} workers={workers} "
        f"temperatures={list(temperatures)} device={device}",
        flush=True,
    )
    if not pending:
        return
    if workers <= 1:
        worker_eval(pending, temperatures, device, encode_batch_size)
        return
    buckets = split_jobs(pending, workers)
    with ProcessPoolExecutor(max_workers=len(buckets)) as pool:
        futures = [
            pool.submit(
                worker_eval, bucket, temperatures, device, encode_batch_size
            )
            for bucket in buckets
        ]
        for future in as_completed(futures):
            future.result()


def load_checkpoint_results(dataset_keys, rounds: int) -> list[dict]:
    rows = []
    for job in discover_jobs(dataset_keys, rounds):
        path = checkpoint_result_path(job)
        if not path.exists():
            continue
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
    return rows


def flatten_results(rows: list[dict], temperatures) -> list[dict]:
    flat_rows = []
    method_order = ["equal"] + [method_name(temp) for temp in temperatures]
    for row in rows:
        for method in method_order:
            result = row.get("methods", {}).get(method)
            if result is None:
                continue
            weight = result.get("weight_test") or {}
            flat_rows.append(
                {
                    "dataset": row["dataset"],
                    "run_tag": row["run_tag"],
                    "algorithm": row["algorithm"],
                    "budget_label": row["budget_label"],
                    "seed": int(row["seed"]),
                    "round": int(row["round"]),
                    "ckpt": row["ckpt"],
                    "method": method,
                    "temperature": 1.0 if method == "equal" else float(method.rsplit("_T", 1)[1]),
                    "is_primary": bool(method == row.get("primary_method")),
                    "linear_train_acc": result.get("linear_train_acc"),
                    "linear_test_acc": result.get("linear_test_acc"),
                    "linear_test_auc_roc": result.get("linear_test_auc_roc"),
                    "linear_test_f1": result.get("linear_test_f1"),
                    "linear_test_auc_pr": result.get("linear_test_auc_pr"),
                    "linear_test_map": result.get("linear_test_map"),
                    "delta_acc_vs_equal": result.get("delta_acc_vs_equal"),
                    "delta_auc_roc_vs_equal": result.get("delta_auc_roc_vs_equal"),
                    "delta_f1_vs_equal": result.get("delta_f1_vs_equal"),
                    "delta_auc_pr_vs_equal": result.get("delta_auc_pr_vs_equal"),
                    "delta_map_vs_equal": result.get("delta_map_vs_equal"),
                    "weight_std_max": weight.get("sample_std_max"),
                    "weight_entropy_mean": weight.get("entropy_mean"),
                    "effective_modules_mean": weight.get("effective_modules_mean"),
                    "effective_modules_min": weight.get("effective_modules_min"),
                    "sec": result.get("sec"),
                }
            )
    dataset_rank = {name: idx for idx, name in enumerate(DATASETS)}
    budget_rank = {name: idx for idx, name in enumerate(BUDGET_ORDER)}
    method_rank = {name: idx for idx, name in enumerate(method_order)}
    flat_rows.sort(
        key=lambda row: (
            dataset_rank.get(row["dataset"], 99),
            row["seed"],
            budget_rank.get(row["budget_label"], 99),
            row["round"],
            method_rank.get(row["method"], 99),
        )
    )
    return flat_rows


def mean_std(values):
    numeric = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not numeric:
        return None, None
    std = float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0
    return float(np.mean(numeric)), std


def summarize_flat_rows(flat_rows: list[dict], *, round_filter=None) -> list[dict]:
    grouped = {}
    for row in flat_rows:
        if round_filter is not None and int(row["round"]) != int(round_filter):
            continue
        key = (row["dataset"], row["budget_label"], row["round"], row["method"])
        grouped.setdefault(key, []).append(row)

    dataset_rank = {name: idx for idx, name in enumerate(DATASETS)}
    budget_rank = {name: idx for idx, name in enumerate(BUDGET_ORDER)}
    summaries = []
    for key in sorted(
        grouped,
        key=lambda item: (
            dataset_rank.get(item[0], 99),
            int(item[2]),
            budget_rank.get(item[1], 99),
            item[3],
        ),
    ):
        dataset, budget, round_idx, method = key
        group = grouped[key]
        summary = {
            "dataset": dataset,
            "budget_label": budget,
            "round": int(round_idx),
            "method": method,
            "temperature": group[0]["temperature"],
            "is_primary": group[0]["is_primary"],
            "n_seeds": len(group),
        }
        for metric in METRIC_NAMES:
            mean, std = mean_std([row[f"linear_test_{metric}"] for row in group])
            summary[f"test_{metric}_mean"] = mean
            summary[f"test_{metric}_std"] = std
            if metric != "acc":
                delta_mean, delta_std = mean_std(
                    [row[f"delta_{metric}_vs_equal"] for row in group]
                )
                summary[f"delta_{metric}_mean"] = delta_mean
                summary[f"delta_{metric}_std"] = delta_std
        train_mean, train_std = mean_std(
            [row["linear_train_acc"] for row in group]
        )
        summary["train_acc_mean"] = train_mean
        summary["train_acc_std"] = train_std
        delta_mean, delta_std = mean_std(
            [row["delta_acc_vs_equal"] for row in group]
        )
        summary["delta_acc_mean"] = delta_mean
        summary["delta_acc_std"] = delta_std
        deltas = [
            float(row["delta_acc_vs_equal"])
            for row in group
            if row["delta_acc_vs_equal"] is not None
        ]
        summary["wins"] = sum(value > 1e-12 for value in deltas)
        summary["ties"] = sum(abs(value) <= 1e-12 for value in deltas)
        summary["losses"] = sum(value < -1e-12 for value in deltas)
        for field in (
            "weight_std_max",
            "weight_entropy_mean",
            "effective_modules_mean",
            "effective_modules_min",
        ):
            field_mean, field_std = mean_std([row.get(field) for row in group])
            summary[f"{field}_mean"] = field_mean
            summary[f"{field}_std"] = field_std
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers, rows) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return lines


def format_pair(mean, std, digits=4) -> str:
    if mean is None:
        return ""
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def write_summary_markdown(path: Path, summaries: list[dict], *, title: str) -> None:
    lines = [f"# {title}", ""]
    for dataset in DATASETS:
        dataset_rows = [row for row in summaries if row["dataset"] == dataset]
        if not dataset_rows:
            continue
        lines.extend([f"## {dataset}", ""])
        table_rows = []
        for row in dataset_rows:
            table_rows.append(
                [
                    row["round"],
                    BUDGET_DISPLAY.get(row["budget_label"], row["budget_label"]),
                    row["method"],
                    format_pair(row["test_acc_mean"], row["test_acc_std"]),
                    format_pair(row["delta_acc_mean"], row["delta_acc_std"]),
                    format_pair(row["test_auc_roc_mean"], row["test_auc_roc_std"]),
                    format_pair(row["test_f1_mean"], row["test_f1_std"]),
                    format_pair(row["test_auc_pr_mean"], row["test_auc_pr_std"]),
                    format_pair(row["test_map_mean"], row["test_map_std"]),
                    f"{row['wins']}/{row['ties']}/{row['losses']}",
                    format_pair(
                        row["effective_modules_mean_mean"],
                        row["effective_modules_mean_std"],
                        digits=2,
                    ),
                ]
            )
        lines.extend(
            markdown_table(
                [
                    "Round",
                    "Budget",
                    "Method",
                    "Acc",
                    "ΔAcc vs equal",
                    "AUC-ROC",
                    "F1",
                    "AUC-PR",
                    "mAP",
                    "W/T/L",
                    "Eff. modules",
                ],
                table_rows,
            )
        )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def best_round_summaries(summaries: list[dict], primary_method: str) -> list[dict]:
    best = {}
    for row in summaries:
        key = (row["dataset"], row["budget_label"], row["method"])
        current = best.get(key)
        if current is None or float(row["test_acc_mean"]) > float(current["test_acc_mean"]):
            best[key] = row
    dataset_rank = {name: idx for idx, name in enumerate(DATASETS)}
    budget_rank = {name: idx for idx, name in enumerate(BUDGET_ORDER)}
    return sorted(
        best.values(),
        key=lambda row: (
            dataset_rank.get(row["dataset"], 99),
            budget_rank.get(row["budget_label"], 99),
            row["method"] != primary_method,
            row["method"],
        ),
    )


def aggregate(dataset_keys, temperatures, rounds: int, global_output: bool) -> None:
    rows = load_checkpoint_results(dataset_keys, rounds)
    if not rows:
        raise SystemExit("no checkpoint results found")
    flat_rows = flatten_results(rows, temperatures)
    summary_rows = summarize_flat_rows(flat_rows)
    round20_rows = summarize_flat_rows(flat_rows, round_filter=rounds)
    primary_method = method_name(8.0)
    best_rows = best_round_summaries(summary_rows, primary_method)

    if global_output:
        prefix = "20r"
    elif len(dataset_keys) == 1:
        prefix = f"20r_{dataset_keys[0]}"
    else:
        prefix = "20r"

    result_payload = {
        "n_checkpoints": len(rows),
        "n_flat_rows": len(flat_rows),
        "dataset_keys": list(dataset_keys),
        "temperatures": [float(value) for value in temperatures],
        "primary_method": primary_method,
        "protocol": {
            "encoder_input": "z_normalize(raw_series)",
            "scorer_input": "raw_series channel-wise mean and std",
            "weighting": "softmax(scorer_logits / T) multiplied into module feature slices",
            "classifier": "L2 normalize + RobustScaler + 200-epoch linear probe",
            "probe_seed": 42,
        },
        "rows": flat_rows,
    }
    atomic_write_json(HERE / f"results_{prefix}.json", result_payload)
    write_csv(HERE / f"results_{prefix}.csv", flat_rows)
    write_csv(HERE / f"summary_{prefix}.csv", summary_rows)
    write_csv(HERE / f"round20_summary_{prefix}.csv", round20_rows)
    write_csv(HERE / f"best_round_summary_{prefix}.csv", best_rows)
    write_summary_markdown(
        HERE / f"summary_{prefix}.md", summary_rows, title=f"20-round summary ({prefix})"
    )
    write_summary_markdown(
        HERE / f"round20_summary_{prefix}.md",
        round20_rows,
        title=f"Round {rounds} summary ({prefix})",
    )
    write_summary_markdown(
        HERE / f"best_round_summary_{prefix}.md",
        best_rows,
        title=f"Best-accuracy round summary ({prefix})",
    )
    print(
        f"aggregated checkpoints={len(rows)} rows={len(flat_rows)} prefix={prefix}",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-key",
        choices=list(DATASETS) + ["all"],
        default="all",
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument(
        "--temperatures",
        nargs="*",
        type=float,
        default=[8.0],
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_keys = DATASETS if args.dataset_key == "all" else (args.dataset_key,)
    temperatures = tuple(float(value) for value in args.temperatures)
    if not args.aggregate_only:
        run_eval(
            dataset_keys,
            temperatures,
            args.rounds,
            args.workers,
            args.device,
            args.encode_batch_size,
        )
    aggregate(
        dataset_keys,
        temperatures,
        args.rounds,
        global_output=args.dataset_key == "all",
    )


if __name__ == "__main__":
    main()
