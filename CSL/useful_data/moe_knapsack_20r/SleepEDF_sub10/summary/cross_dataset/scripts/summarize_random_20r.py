"""Summarize the resumed 20-round random-pruning runs."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "random_20r"
RUNS = ROOT / "runs"
MOE_SUMMARY = HERE / "summary_20r.csv"
DATASETS = ("HAR", "SleepEDF_sub10")
BUDGETS = ("0.25xfull", "0.50xfull", "0.75xfull")
BUDGET_LABELS = {"0.25xfull": "25%", "0.50xfull": "50%", "0.75xfull": "75%"}
METRICS = ("linear_test_acc", "linear_test_auc_roc", "linear_test_f1",
           "linear_test_auc_pr", "linear_test_map")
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


def discover_runs():
    runs = []
    for metrics_path in sorted(RUNS.rglob("metrics.csv")):
        relative = metrics_path.relative_to(RUNS)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in DATASETS:
            continue
        dataset = parts[0]
        seed = (
            int(parts[1].split("_", 1)[1])
            if len(parts) == 4 and parts[1].startswith("seed_")
            else 42
        )
        run_tag = parts[-2]
        if not run_tag.startswith("random_"):
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        rows = []
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                row = dict(raw)
                round_idx = int(float(row["round"]))
                parsed = {"round": round_idx}
                for key in ("avg_loss",) + METRICS:
                    parsed[key] = as_float(row.get(key))
                rows.append(parsed)
        runs.append(
            {
                "dataset": dataset,
                "seed": seed,
                "budget": budget,
                "run_tag": run_tag,
                "metrics_path": metrics_path,
                "rows": rows,
                "by_round": {row["round"]: row for row in rows},
            }
        )
    return runs


def read_moe_summary():
    rows = {}
    if not MOE_SUMMARY.exists():
        return rows
    with MOE_SUMMARY.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("method") != MOE_METHOD:
                continue
            key = (
                raw["dataset"],
                raw["budget_label"],
                int(float(raw["round"])),
            )
            parsed = {"method": raw["method"], "n_seeds": int(float(raw["n_seeds"]))}
            for metric in METRIC_NAMES:
                for suffix in ("mean", "std"):
                    parsed[f"test_{metric}_{suffix}"] = as_float(
                        raw.get(f"test_{metric}_{suffix}")
                    )
            rows[key] = parsed
    return rows


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = discover_runs()
    expected = len(DATASETS) * 3 * 3
    complete = [
        run for run in runs
        if 20 in run["by_round"]
        and all(run["by_round"][20].get(metric) is not None for metric in METRICS)
    ]
    print(
        f"discovered={len(runs)} complete_round20={len(complete)} expected={expected}",
        flush=True,
    )
    if len(complete) != expected:
        missing = [
            f"{dataset}/{budget}/seed{seed}"
            for dataset in DATASETS
            for budget in BUDGETS
            for seed in (42, 43, 44)
            if not any(
                run["dataset"] == dataset
                and run["budget"] == budget
                and int(run["seed"]) == seed
                and run in complete
                for run in runs
            )
        ]
        print("missing:", ", ".join(missing), flush=True)

    round20_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            group = [
                run for run in complete
                if run["dataset"] == dataset and run["budget"] == budget
            ]
            row = {"dataset": dataset, "budget_label": budget, "n_seeds": len(group)}
            for metric in METRICS:
                mean, std = mean_std(
                    [run["by_round"][20].get(metric) for run in group]
                )
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
            round20_rows.append(row)

    round20_path = ROOT / "round20_random_summary.csv"
    write_csv(round20_path, round20_rows)

    curve_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            group = [
                run for run in runs
                if run["dataset"] == dataset and run["budget"] == budget
            ]
            for round_idx in range(0, 21):
                metric_group = [
                    run for run in group
                    if round_idx in run["by_round"]
                    and all(
                        run["by_round"][round_idx].get(metric) is not None
                        for metric in METRICS
                    )
                ]
                if not metric_group:
                    continue
                row = {
                    "dataset": dataset,
                    "budget_label": budget,
                    "round": round_idx,
                    "method": "random",
                    "temperature": "",
                    "is_primary": True,
                    "n_seeds": len(metric_group),
                }
                for metric, name in zip(METRICS, METRIC_NAMES):
                    mean, std = mean_std(
                        [run["by_round"][round_idx].get(metric) for run in metric_group]
                    )
                    row[f"test_{name}_mean"] = mean
                    row[f"test_{name}_std"] = std
                curve_rows.append(row)
    curve_path = ROOT / "summary_random_20r.csv"
    write_csv(curve_path, curve_rows)

    moe_rows = read_moe_summary()
    comparison_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for round_idx in range(1, 21):
                random_curve = next(
                    (
                        row for row in curve_rows
                        if row["dataset"] == dataset
                        and row["budget_label"] == budget
                        and int(row["round"]) == round_idx
                    ),
                    None,
                )
                moe_curve = moe_rows.get((dataset, budget, round_idx))
                if random_curve is None or moe_curve is None:
                    continue
                row = {
                    "dataset": dataset,
                    "budget_label": budget,
                    "round": round_idx,
                    "n_seeds_random": random_curve["n_seeds"],
                    "n_seeds_moe": moe_curve["n_seeds"],
                }
                for name in METRIC_NAMES:
                    random_mean = random_curve[f"test_{name}_mean"]
                    moe_mean = moe_curve[f"test_{name}_mean"]
                    row[f"random_{name}_mean"] = random_mean
                    row[f"random_{name}_std"] = random_curve[f"test_{name}_std"]
                    row[f"moe_{name}_mean"] = moe_mean
                    row[f"moe_{name}_std"] = moe_curve[f"test_{name}_std"]
                    row[f"delta_moe_minus_random_{name}"] = (
                        moe_mean - random_mean
                        if moe_mean is not None and random_mean is not None
                        else None
                    )
                comparison_rows.append(row)
    comparison_path = ROOT / "random_vs_moe_20r_summary.csv"
    write_csv(comparison_path, comparison_rows)

    loss_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            group = [
                run for run in complete
                if run["dataset"] == dataset and run["budget"] == budget
            ]
            for round_idx in range(1, 21):
                mean, std = mean_std(
                    [run["by_round"].get(round_idx, {}).get("avg_loss") for run in group]
                )
                loss_rows.append(
                    {
                        "dataset": dataset,
                        "budget_label": budget,
                        "round": round_idx,
                        "n_seeds": len(group),
                        "avg_loss_mean": mean,
                        "avg_loss_std": std,
                    }
                )
    loss_path = ROOT / "training_loss_random_summary.csv"
    write_csv(loss_path, loss_rows)

    lines = [
        "# Random pruning: resumed 20-round summary",
        "",
        f"Completed runs: {len(complete)}/{expected}; resumed from round 10.",
        "",
        "| Dataset | Budget | n | Acc | AUC-ROC | F1 | AUC-PR | mAP |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in round20_rows:
        pairs = []
        for metric in METRICS:
            mean = row[f"{metric}_mean"]
            std = row[f"{metric}_std"]
            pairs.append("" if mean is None else f"{mean:.4f} ± {std:.4f}")
        lines.append(
            "| " + " | ".join(
                [
                    row["dataset"],
                    BUDGET_LABELS[row["budget_label"]],
                    str(row["n_seeds"]),
                    *pairs,
                ]
            ) + " |"
        )

    comparison_round20 = [
        row for row in comparison_rows if int(row["round"]) == 20
    ]
    if comparison_round20:
        lines.extend(
            [
                "",
                "## Round 20: MoE T=8 vs Random",
                "",
                "| Dataset | Budget | Random Acc | MoE Acc | ΔAcc | Random AUC-ROC | MoE AUC-ROC | Random F1 | MoE F1 | Random AUC-PR | MoE AUC-PR | Random mAP | MoE mAP |",
                "| --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in comparison_round20:
            def pair(prefix, name):
                mean = row[f"{prefix}_{name}_mean"]
                std = row[f"{prefix}_{name}_std"]
                return "" if mean is None else f"{mean:.4f} ± {std:.4f}"

            delta = row["delta_moe_minus_random_acc"]
            delta_text = "" if delta is None else f"{delta * 100:+.2f} pp"
            lines.append(
                "| " + " | ".join(
                    [
                        row["dataset"],
                        BUDGET_LABELS[row["budget_label"]],
                        pair("random", "acc"),
                        pair("moe", "acc"),
                        delta_text,
                        pair("random", "auc_roc"),
                        pair("moe", "auc_roc"),
                        pair("random", "f1"),
                        pair("moe", "f1"),
                        pair("random", "auc_pr"),
                        pair("moe", "auc_pr"),
                        pair("random", "map"),
                        pair("moe", "map"),
                    ]
                ) + " |"
            )
    (ROOT / "round20_random_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {round20_path}", flush=True)
    print(f"wrote {curve_path}", flush=True)
    print(f"wrote {comparison_path}", flush=True)
    print(f"wrote {loss_path}", flush=True)


if __name__ == "__main__":
    main()
