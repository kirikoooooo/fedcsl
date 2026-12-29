"""Summarize 20-round unpruned full-baseline runs."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "full_20r"
RUNS = ROOT / "runs"
DATASETS = ("HAR", "SleepEDF_sub10")
METRICS = (
    "linear_test_acc",
    "linear_test_auc_roc",
    "linear_test_f1",
    "linear_test_auc_pr",
    "linear_test_map",
)
METRIC_NAMES = ("acc", "auc_roc", "f1", "auc_pr", "map")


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


def discover_full_runs():
    runs = []
    for metrics_path in sorted(RUNS.rglob("metrics.csv")):
        relative = metrics_path.relative_to(RUNS)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in DATASETS:
            continue
        if parts[-2] != "full":
            continue
        dataset = parts[0]
        seed = (
            int(parts[1].split("_", 1)[1])
            if len(parts) == 4 and parts[1].startswith("seed_")
            else 42
        )
        rows = []
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                if raw.get("round") in (None, ""):
                    continue
                round_idx = int(float(raw["round"]))
                parsed = {
                    "round": round_idx,
                    "avg_loss": as_float(raw.get("avg_loss")),
                }
                for metric in METRICS:
                    parsed[metric] = as_float(raw.get(metric))
                rows.append(parsed)
        runs.append(
            {
                "dataset": dataset,
                "seed": seed,
                "rows": rows,
                "by_round": {row["round"]: row for row in rows},
            }
        )
    return runs


def build_summaries(runs):
    curve_rows = []
    loss_rows = []
    round20_rows = []
    for dataset in DATASETS:
        group = [run for run in runs if run["dataset"] == dataset]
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
                "budget_label": "full",
                "round": round_idx,
                "method": "full",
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
            values = [
                run["by_round"].get(round_idx, {}).get("avg_loss")
                for run in group
            ]
            mean, std = mean_std(values)
            if mean is not None:
                loss_rows.append(
                    {
                        "dataset": dataset,
                        "method": "full",
                        "budget_label": "full",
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
                "algorithm": "full",
                "budget_label": "full",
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


def format_pair(mean, std):
    if mean is None:
        return ""
    return f"{mean:.4f} ± {std:.4f}"


def main():
    runs = discover_full_runs()
    expected = len(DATASETS) * 3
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
    curve_rows, loss_rows, round20_rows = build_summaries(runs)
    write_csv(ROOT / "summary_full_20r.csv", curve_rows)
    write_csv(ROOT / "training_loss_full_summary.csv", loss_rows)
    write_csv(ROOT / "round20_full_summary.csv", round20_rows)

    lines = [
        "# Full (no pruning): 20-round summary",
        "",
        f"Completed runs: {len(complete_runs)}/{expected}.",
        "",
        "| Dataset | Method | n | Acc | AUC-ROC | F1 | AUC-PR | mAP |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in round20_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    "Full (no pruning)",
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
    (ROOT / "round20_full_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {ROOT / 'summary_full_20r.csv'}", flush=True)
    print(f"wrote {ROOT / 'round20_full_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
