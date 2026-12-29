"""Summarize 20-round large/small-memory-first runs and all-method comparisons."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "memory_20r"
RUNS = ROOT / "runs"
MOE_SUMMARY = HERE / "summary_20r.csv"
RANDOM_SUMMARY = HERE / "random_20r" / "summary_random_20r.csv"
STATIC_RANDOM_SUMMARY = (
    HERE / "static_random_20r" / "summary_static_random_20r.csv"
)
FULL_SUMMARY = HERE / "full_20r" / "summary_full_20r.csv"
DYNAMIC_MAGNITUDE_SUMMARY = (
    HERE / "dynamic_magnitude_20r" / "summary_dynamic_magnitude_20r.csv"
)

DATASETS = ("HAR", "SleepEDF_sub10")
BUDGETS = ("0.25xfull", "0.50xfull", "0.75xfull")
BUDGET_LABELS = {"0.25xfull": "25%", "0.50xfull": "50%", "0.75xfull": "75%"}
METHODS = ("large_memory_first", "small_memory_first")
METHOD_LABELS = {
    "moe_t8": "MoE T=8",
    "random": "Random",
    "random_static": "Static random",
    "large_memory_first": "Large memory first",
    "small_memory_first": "Small memory first",
    "dynamic_magnitude": "Dynamic magnitude",
    "full": "Full (no pruning)",
}
METRICS = (
    "linear_test_acc",
    "linear_test_auc_roc",
    "linear_test_f1",
    "linear_test_auc_pr",
    "linear_test_map",
)
METRIC_NAMES = ("acc", "auc_roc", "f1", "auc_pr", "map")
MOE_METHOD = "raw_meanstd_T8"


def as_float(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean_std(values):
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None, None
    std = float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0
    return float(np.mean(numeric)), std


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def discover_memory_runs(
    runs_root=RUNS, methods=METHODS, datasets=DATASETS, budgets=BUDGETS
):
    runs = []
    for metrics_path in sorted(Path(runs_root).rglob("metrics.csv")):
        relative = metrics_path.relative_to(runs_root)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in datasets:
            continue
        dataset = parts[0]
        seed = (
            int(parts[1].split("_", 1)[1])
            if len(parts) == 4 and parts[1].startswith("seed_")
            else 42
        )
        run_tag = parts[-2]
        algorithm = next(
            (name for name in methods if run_tag.startswith(f"{name}_")),
            None,
        )
        if algorithm is None:
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in budgets:
            continue
        rows = []
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                if raw.get("round") in (None, ""):
                    continue
                round_idx = int(float(raw["round"]))
                parsed = {"round": round_idx, "avg_loss": as_float(raw.get("avg_loss"))}
                for metric in METRICS:
                    parsed[metric] = as_float(raw.get(metric))
                rows.append(parsed)
        runs.append(
            {
                "dataset": dataset,
                "seed": seed,
                "algorithm": algorithm,
                "budget": budget,
                "run_tag": run_tag,
                "metrics_path": metrics_path,
                "rows": rows,
                "by_round": {row["round"]: row for row in rows},
            }
        )
    return runs


def build_memory_summaries(
    runs, methods=METHODS, datasets=DATASETS, budgets=BUDGETS
):
    curve_rows = []
    loss_rows = []
    round20_rows = []
    for dataset in datasets:
        for algorithm in methods:
            for budget in budgets:
                group = [
                    run
                    for run in runs
                    if run["dataset"] == dataset
                    and run["algorithm"] == algorithm
                    and run["budget"] == budget
                ]
                for round_idx in range(1, 21):
                    complete = [
                        run
                        for run in group
                        if round_idx in run["by_round"]
                        and all(
                            run["by_round"][round_idx].get(metric) is not None
                            for metric in METRICS
                        )
                    ]
                    if not complete:
                        continue
                    row = {
                        "dataset": dataset,
                        "budget_label": budget,
                        "round": round_idx,
                        "method": algorithm,
                        "temperature": "",
                        "is_primary": True,
                        "n_seeds": len(complete),
                    }
                    for metric, name in zip(METRICS, METRIC_NAMES):
                        mean, std = mean_std(
                            [
                                run["by_round"][round_idx].get(metric)
                                for run in complete
                            ]
                        )
                        row[f"test_{name}_mean"] = mean
                        row[f"test_{name}_std"] = std
                    curve_rows.append(row)

                for round_idx in range(1, 21):
                    mean, std = mean_std(
                        [
                            run["by_round"].get(round_idx, {}).get("avg_loss")
                            for run in group
                        ]
                    )
                    if mean is not None:
                        loss_rows.append(
                            {
                                "dataset": dataset,
                                "algorithm": algorithm,
                                "budget_label": budget,
                                "round": round_idx,
                                "n_seeds": len(
                                    [
                                        run
                                        for run in group
                                        if round_idx in run["by_round"]
                                    ]
                                ),
                                "avg_loss_mean": mean,
                                "avg_loss_std": std,
                            }
                        )

                complete20 = [
                    run
                    for run in group
                    if 20 in run["by_round"]
                    and all(
                        run["by_round"][20].get(metric) is not None
                        for metric in METRICS
                    )
                ]
                if complete20:
                    row = {
                        "dataset": dataset,
                        "algorithm": algorithm,
                        "budget_label": budget,
                        "n_seeds": len(complete20),
                    }
                    for metric, name in zip(METRICS, METRIC_NAMES):
                        mean, std = mean_std(
                            [run["by_round"][20].get(metric) for run in complete20]
                        )
                        row[f"{name}_mean"] = mean
                        row[f"{name}_std"] = std
                    round20_rows.append(row)
    return curve_rows, loss_rows, round20_rows


def load_normalized_summary(path, method_filter, method_name):
    rows = []
    if not path.exists():
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("method") != method_filter:
                continue
            round_idx = int(float(raw["round"]))
            if not 1 <= round_idx <= 20:
                continue
            parsed = {
                "dataset": raw["dataset"],
                "budget_label": raw["budget_label"],
                "round": round_idx,
                "method": method_name,
                "n_seeds": int(float(raw["n_seeds"])),
            }
            for name in METRIC_NAMES:
                parsed[f"test_{name}_mean"] = as_float(
                    raw.get(f"test_{name}_mean")
                )
                parsed[f"test_{name}_std"] = as_float(
                    raw.get(f"test_{name}_std")
                )
            rows.append(parsed)
    return rows


def format_pair(mean, std):
    if mean is None:
        return ""
    return f"{mean:.4f} ± {std:.4f}"


def main():
    runs = discover_memory_runs()
    expected = len(DATASETS) * len(METHODS) * len(BUDGETS) * 3
    curve_rows, loss_rows, round20_rows = build_memory_summaries(runs)
    complete_runs = [
        run
        for run in runs
        if all(
            run["by_round"].get(20, {}).get(metric) is not None
            for metric in METRICS
        )
    ]
    print(
        f"discovered={len(runs)} complete_round20={len(complete_runs)} "
        f"expected={expected}",
        flush=True,
    )

    write_csv(ROOT / "summary_memory_20r.csv", curve_rows)
    write_csv(ROOT / "training_loss_memory_summary.csv", loss_rows)
    write_csv(ROOT / "round20_memory_summary.csv", round20_rows)

    lines = [
        "# Large/Small-memory-first pruning: 20-round summary",
        "",
        f"Completed runs: {len(complete_runs)}/{expected}.",
        "",
        "| Dataset | Method | Budget | n | Acc | AUC-ROC | F1 | AUC-PR | mAP |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in round20_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["algorithm"],
                    BUDGET_LABELS[row["budget_label"]],
                    str(row["n_seeds"]),
                    format_pair(row["acc_mean"], row["acc_std"]),
                    format_pair(row["auc_roc_mean"], row["auc_roc_std"]),
                    format_pair(row["f1_mean"], row["f1_std"]),
                    format_pair(row["auc_pr_mean"], row["auc_pr_std"]),
                    format_pair(row["map_mean"], row["map_std"]),
                ]
            )
            + " |"
        )
    (ROOT / "round20_memory_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    all_rows = []
    all_rows.extend(
        load_normalized_summary(MOE_SUMMARY, MOE_METHOD, "moe_t8")
    )
    all_rows.extend(
        load_normalized_summary(RANDOM_SUMMARY, "random", "random")
    )
    all_rows.extend(
        load_normalized_summary(
            STATIC_RANDOM_SUMMARY, "random_static", "random_static"
        )
    )
    all_rows.extend(
        load_normalized_summary(FULL_SUMMARY, "full", "full")
    )
    all_rows.extend(
        load_normalized_summary(
            DYNAMIC_MAGNITUDE_SUMMARY,
            "dynamic_magnitude",
            "dynamic_magnitude",
        )
    )
    all_rows.extend(
        [
            {
                "dataset": row["dataset"],
                "budget_label": row["budget_label"],
                "round": row["round"],
                "method": row["method"],
                "n_seeds": row["n_seeds"],
                **{
                    f"test_{name}_{suffix}": row[f"test_{name}_{suffix}"]
                    for name in METRIC_NAMES
                    for suffix in ("mean", "std")
                },
            }
            for row in curve_rows
            if row["round"] >= 1
        ]
    )
    budget_order = {
        "0.25xfull": 0,
        "0.50xfull": 1,
        "0.75xfull": 2,
        "full": 3,
    }
    method_order = {
        "moe_t8": 0,
        "random": 1,
        "random_static": 2,
        "large_memory_first": 3,
        "small_memory_first": 4,
        "dynamic_magnitude": 5,
        "full": 6,
    }
    all_rows.sort(
        key=lambda row: (
            DATASETS.index(row["dataset"]),
            int(row["round"]),
            budget_order[row["budget_label"]],
            method_order[row["method"]],
        )
    )
    write_csv(ROOT / "all_methods_20r_summary.csv", all_rows)

    round20_all = [row for row in all_rows if int(row["round"]) == 20]
    write_csv(ROOT / "round20_all_methods_summary.csv", round20_all)
    lines = [
        "# Round-20 comparison: MoE, Random, Static random, Large/Small-memory-first, Dynamic magnitude, and Full",
        "",
        "| Dataset | Budget | Method | n | Acc | AUC-ROC | F1 | AUC-PR | mAP |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in round20_all:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    BUDGET_LABELS.get(row["budget_label"], "Full"),
                    METHOD_LABELS[row["method"]],
                    str(row["n_seeds"]),
                    format_pair(
                        row["test_acc_mean"], row["test_acc_std"]
                    ),
                    format_pair(
                        row["test_auc_roc_mean"], row["test_auc_roc_std"]
                    ),
                    format_pair(row["test_f1_mean"], row["test_f1_std"]),
                    format_pair(
                        row["test_auc_pr_mean"], row["test_auc_pr_std"]
                    ),
                    format_pair(row["test_map_mean"], row["test_map_std"]),
                ]
            )
            + " |"
        )
    (ROOT / "round20_all_methods_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {ROOT / 'summary_memory_20r.csv'}", flush=True)
    print(f"wrote {ROOT / 'round20_memory_summary.csv'}", flush=True)
    print(f"wrote {ROOT / 'round20_all_methods_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
