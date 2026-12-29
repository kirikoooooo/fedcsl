"""Plot 20-round HAR / SleepEDF MoE-knapsack results."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE / "figures"
DATASETS = ("HAR", "SleepEDF_sub10")
DATASET_LABELS = {"HAR": "HAR", "SleepEDF_sub10": "SleepEDF"}
BUDGETS = ("0.25xfull", "0.50xfull", "0.75xfull")
BUDGET_LABELS = {"0.25xfull": "25%", "0.50xfull": "50%", "0.75xfull": "75%"}
PRIMARY_METHOD = "raw_meanstd_T8"
TEMPERATURE_METHODS = (
    ("raw_meanstd_T1", "T=1", "#7f0000"),
    ("raw_meanstd_T8", "T=8 (primary)", "#d73027"),
    ("raw_meanstd_T16", "T=16", "#fdae61"),
)

COLOR_EQUAL = "#4d4d4d"
COLOR_PRIMARY = "#d73027"
COLOR_GRID = "#cccccc"


def as_float(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key, value in list(row.items()):
                if key in (
                    "dataset",
                    "budget_label",
                    "method",
                    "ckpt",
                    "run_tag",
                    "algorithm",
                ):
                    continue
                parsed = as_float(value)
                if parsed is not None:
                    row[key] = parsed
            rows.append(row)
    return rows


def style_axis(ax):
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8, color=COLOR_GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def select_summary(rows, dataset, method, budget, metric, round_filter=None):
    values = []
    for row in rows:
        if row["dataset"] != dataset or row["method"] != method or row["budget_label"] != budget:
            continue
        if round_filter is not None and int(row["round"]) != int(round_filter):
            continue
        mean = row.get(f"test_{metric}_mean")
        std = row.get(f"test_{metric}_std")
        if mean is None:
            continue
        values.append((int(row["round"]), float(mean), float(std or 0.0)))
    values.sort(key=lambda item: item[0])
    return values


def plot_accuracy_curves(summary_rows):
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True, sharey=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            equal = select_summary(summary_rows, dataset, "equal", budget, "acc")
            primary = select_summary(summary_rows, dataset, PRIMARY_METHOD, budget, "acc")
            if equal:
                x = [item[0] for item in equal]
                y = [item[1] * 100.0 for item in equal]
                err = [item[2] * 100.0 for item in equal]
                ax.plot(x, y, color=COLOR_EQUAL, linestyle="--", marker="o", markersize=3.6,
                        linewidth=1.5, label="Equal weighting")
                ax.fill_between(x, np.array(y) - err, np.array(y) + err,
                                color=COLOR_EQUAL, alpha=0.12, linewidth=0)
            if primary:
                x = [item[0] for item in primary]
                y = [item[1] * 100.0 for item in primary]
                err = [item[2] * 100.0 for item in primary]
                ax.plot(x, y, color=COLOR_PRIMARY, marker="s", markersize=3.8,
                        linewidth=1.9, label="MoE raw mean/std, T=8")
                ax.fill_between(x, np.array(y) - err, np.array(y) + err,
                                color=COLOR_PRIMARY, alpha=0.15, linewidth=0)
                equal_end = equal[-1][1] * 100.0 if equal else None
                delta = y[-1] - equal_end if equal_end is not None else None
                if delta is not None:
                    ax.text(0.98, 0.05, f"Round 20: {delta:+.2f} pp",
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=8.2, color=COLOR_PRIMARY,
                            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.85})
            ax.set_title(
                f"{DATASET_LABELS[dataset]} · {BUDGET_LABELS[budget]} budget",
                loc="left",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.set_xlim(1, 20)
            ax.set_xticks([1, 5, 10, 15, 20])
            if col_idx == 0:
                ax.set_ylabel("Test accuracy (%)")
            if row_idx == 1:
                ax.set_xlabel("Communication round")
            style_axis(ax)
    axes[0, 0].legend(fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: 20-Round Test Accuracy under MoE-Knapsack",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "Seeds 42–44 · mean ± std · encoder z-normalized · scorer uses raw mean/std · primary T=8",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_test_accuracy.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_temperature_curves(summary_rows):
    methods = [method for method, _, _ in TEMPERATURE_METHODS]
    available = [
        method
        for method in methods
        if any(row["method"] == method for row in summary_rows)
    ]
    if len(available) < 2:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True, sharey=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            equal = select_summary(summary_rows, dataset, "equal", budget, "acc")
            if equal:
                ax.plot(
                    [item[0] for item in equal],
                    [item[1] * 100.0 for item in equal],
                    color=COLOR_EQUAL,
                    linestyle="--",
                    linewidth=1.3,
                    label="Equal",
                )
            for method, label, color in TEMPERATURE_METHODS:
                values = select_summary(summary_rows, dataset, method, budget, "acc")
                if not values:
                    continue
                ax.plot(
                    [item[0] for item in values],
                    [item[1] * 100.0 for item in values],
                    color=color,
                    linewidth=1.8 if method == PRIMARY_METHOD else 1.25,
                    marker="o" if method == PRIMARY_METHOD else None,
                    markersize=2.8,
                    label=label,
                )
            ax.set_title(
                f"{DATASET_LABELS[dataset]} · {BUDGET_LABELS[budget]} budget",
                loc="left",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.set_xlim(1, 20)
            ax.set_xticks([1, 5, 10, 15, 20])
            if col_idx == 0:
                ax.set_ylabel("Test accuracy (%)")
            if row_idx == 1:
                ax.set_xlabel("Communication round")
            style_axis(ax)
    axes[0, 0].legend(fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: Temperature Sensitivity of Raw-Scorer Weighting",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "Mean test accuracy over 3 seeds · equal weighting shown as dashed baseline",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_temperature_accuracy.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def round20_value(summary_rows, dataset, method, budget, metric):
    rows = select_summary(summary_rows, dataset, method, budget, metric, round_filter=20)
    return rows[0] if rows else None


def plot_round20_metrics(summary_rows):
    metrics = (
        ("acc", "Accuracy"),
        ("auc_roc", "AUC-ROC"),
        ("f1", "Macro F1"),
        ("auc_pr", "AUC-PR"),
        ("map", "mAP"),
    )
    fig, axes = plt.subplots(2, 5, figsize=(20.0, 6.8), sharey=True)
    x = np.arange(len(BUDGETS), dtype=float)
    width = 0.34
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, (metric, metric_label) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            equal_means, equal_stds = [], []
            primary_means, primary_stds = [], []
            for budget in BUDGETS:
                equal = round20_value(summary_rows, dataset, "equal", budget, metric)
                primary = round20_value(summary_rows, dataset, PRIMARY_METHOD, budget, metric)
                equal_means.append(equal[1] if equal else np.nan)
                equal_stds.append(equal[2] if equal else 0.0)
                primary_means.append(primary[1] if primary else np.nan)
                primary_stds.append(primary[2] if primary else 0.0)
            ax.bar(
                x - width / 2,
                equal_means,
                width,
                yerr=equal_stds,
                capsize=2.5,
                color="#bdbdbd",
                edgecolor="#737373",
                linewidth=0.6,
                label="Equal",
            )
            ax.bar(
                x + width / 2,
                primary_means,
                width,
                yerr=primary_stds,
                capsize=2.5,
                color=COLOR_PRIMARY,
                edgecolor="#8f1d14",
                linewidth=0.6,
                label="MoE raw T=8",
            )
            for budget_idx in range(len(BUDGETS)):
                if math.isfinite(primary_means[budget_idx]) and math.isfinite(equal_means[budget_idx]):
                    delta = primary_means[budget_idx] - equal_means[budget_idx]
                    top = max(
                        primary_means[budget_idx] + primary_stds[budget_idx],
                        equal_means[budget_idx] + equal_stds[budget_idx],
                    )
                    ax.text(
                        x[budget_idx],
                        top + 0.015,
                        f"{delta * 100:+.1f}pp",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#333333",
                    )
            ax.set_title(
                f"{DATASET_LABELS[dataset]} · {metric_label}",
                loc="left",
                fontsize=9.8,
                fontweight="bold",
            )
            ax.set_xticks(x)
            ax.set_xticklabels([BUDGET_LABELS[budget] for budget in BUDGETS])
            ax.set_xlabel("Memory budget")
            if col_idx == 0:
                ax.set_ylabel("Round 20 score")
            style_axis(ax)
    axes[0, 0].legend(fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: Round-20 Classification Metrics",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.94,
        "Bars: mean ± std over 3 seeds · labels show Δ vs equal weighting in percentage points",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.8, w_pad=1.05)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_round20_metrics.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def discover_loss_runs():
    runs = []
    runs_dir = HERE / "runs"
    for metrics_path in sorted(runs_dir.rglob("metrics.csv")):
        relative = metrics_path.relative_to(runs_dir)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in DATASETS:
            continue
        dataset = parts[0]
        seed = int(parts[1].split("_", 1)[1]) if len(parts) == 4 and parts[1].startswith("seed_") else 42
        run_tag = parts[-2]
        if not run_tag.startswith("moe_knapsack_"):
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        losses = {}
        text = metrics_path.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
        with io.StringIO(text, newline="") as handle:
            for row in csv.DictReader(handle):
                loss = as_float(row.get("avg_loss"))
                if loss is not None:
                    losses[int(float(row["round"]))] = loss
        runs.append({"dataset": dataset, "budget": budget, "seed": seed, "losses": losses})
    return runs


def plot_training_loss():
    runs = discover_loss_runs()
    if not runs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            matching = [
                run["losses"]
                for run in runs
                if run["dataset"] == dataset
                and run["budget"] == budget
                and len(run["losses"]) >= 19
            ]
            max_round = max((max(losses) for losses in matching if losses), default=0)
            xs, means, stds = [], [], []
            for round_idx in range(1, max_round + 1):
                values = [
                    losses[round_idx]
                    for losses in matching
                    if round_idx in losses
                ]
                if not values:
                    continue
                xs.append(round_idx)
                means.append(float(np.mean(values)))
                stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            if xs:
                ax.plot(
                    xs,
                    means,
                    color=COLOR_PRIMARY,
                    marker="o",
                    markersize=3.0,
                    linewidth=1.7,
                    label="Training loss",
                )
                ax.fill_between(
                    xs,
                    np.array(means) - np.array(stds),
                    np.array(means) + np.array(stds),
                    color=COLOR_PRIMARY,
                    alpha=0.15,
                    linewidth=0,
                )
                ax.text(
                    0.02,
                    0.05,
                    f"n={len(matching)} seeds",
                    transform=ax.transAxes,
                    fontsize=7.5,
                    color="#555555",
                )
            ax.set_title(
                f"{DATASET_LABELS[dataset]} · {BUDGET_LABELS[budget]} budget",
                loc="left",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.set_xlim(1, 20)
            ax.set_xticks([1, 5, 10, 15, 20])
            if col_idx == 0:
                ax.set_ylabel("Average training loss")
            if row_idx == 1:
                ax.set_xlabel("Communication round")
            style_axis(ax)
    axes[0, 0].legend(fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: 20-Round MoE-Knapsack Training Loss",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "Solid line mean, shaded band ±1 std · complete 20-round loss logs only",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_training_loss.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = HERE / "summary_20r.csv"
    summary_rows = read_csv(summary_path)
    if summary_rows:
        plot_accuracy_curves(summary_rows)
        plot_temperature_curves(summary_rows)
        plot_round20_metrics(summary_rows)
    plot_training_loss()


if __name__ == "__main__":
    main()
