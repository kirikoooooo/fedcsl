"""Plot 20-round accuracy/loss for MoE, Random, Static random, and memory pruning."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE / "figures"
ALL_SUMMARY = HERE / "memory_20r" / "all_methods_20r_summary.csv"
MEMORY_LOSS = HERE / "memory_20r" / "training_loss_memory_summary.csv"
RANDOM_LOSS = HERE / "random_20r" / "training_loss_random_summary.csv"
STATIC_RANDOM_LOSS = (
    HERE / "static_random_20r" / "training_loss_static_random_summary.csv"
)
FULL_LOSS = HERE / "full_20r" / "training_loss_full_summary.csv"
DYNAMIC_MAGNITUDE_LOSS = (
    HERE / "dynamic_magnitude_20r" / "training_loss_dynamic_magnitude_summary.csv"
)
MOE_RUNS = HERE / "runs"

DATASETS = ("HAR", "SleepEDF_sub10")
DATASET_LABELS = {"HAR": "HAR", "SleepEDF_sub10": "SleepEDF"}
BUDGETS = ("0.25xfull", "0.50xfull", "0.75xfull")
BUDGET_LABELS = {"0.25xfull": "25%", "0.50xfull": "50%", "0.75xfull": "75%"}
METRICS = (
    ("acc", "Accuracy"),
    ("auc_roc", "AUC-ROC"),
    ("f1", "Macro F1"),
    ("auc_pr", "AUC-PR"),
    ("map", "mAP"),
)

METHODS = (
    ("moe_t8", "MoE knapsack (raw scorer, T=8)", "#d73027", "-", "s"),
    ("random", "Random pruning", "#1f78b4", "--", "o"),
    ("random_static", "Static random pruning", "#2ca25f", (0, (4, 1)), "v"),
    ("large_memory_first", "Large-memory-first", "#e69138", "-.", "^"),
    ("small_memory_first", "Small-memory-first", "#7b3294", ":", "D"),
    ("dynamic_magnitude", "Dynamic weight-magnitude", "#8c564b", (0, (5, 1, 2, 1)), "P"),
)
COLOR_GRID = "#cccccc"
FULL_COLOR = "#222222"
FULL_LABEL = "Full (no pruning)"


def clean_text(path):
    return path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")


def as_float(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_csv(path):
    if not path.exists():
        return []
    rows = []
    with io.StringIO(clean_text(path), newline="") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key, value in list(row.items()):
                parsed = as_float(value)
                if parsed is not None:
                    row[key] = parsed
            if row.get("round") is not None:
                row["round"] = int(float(row["round"]))
            rows.append(row)
    return rows


def style_axis(ax):
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8, color=COLOR_GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def metric_curve(rows, dataset, method, budget, metric):
    values = []
    for row in rows:
        if (
            row.get("dataset") != dataset
            or row.get("method") != method
            or row.get("budget_label") != budget
        ):
            continue
        mean = as_float(row.get(f"test_{metric}_mean"))
        std = as_float(row.get(f"test_{metric}_std")) or 0.0
        if mean is not None:
            values.append((int(row["round"]), mean, std))
    values.sort(key=lambda item: item[0])
    return values


def round20_value(rows, dataset, method, budget, metric):
    for row in rows:
        if (
            row.get("dataset") == dataset
            and row.get("method") == method
            and row.get("budget_label") == budget
            and int(row.get("round", -1)) == 20
        ):
            mean = as_float(row.get(f"test_{metric}_mean"))
            std = as_float(row.get(f"test_{metric}_std")) or 0.0
            if mean is not None:
                return mean, std
    return None


def discover_moe_losses():
    grouped = {}
    for metrics_path in sorted(MOE_RUNS.rglob("metrics.csv")):
        relative = metrics_path.relative_to(MOE_RUNS)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in DATASETS:
            continue
        run_tag = parts[-2]
        if not run_tag.startswith("moe_knapsack_"):
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        losses = {}
        with io.StringIO(clean_text(metrics_path), newline="") as handle:
            for row in csv.DictReader(handle):
                round_idx = as_float(row.get("round"))
                loss = as_float(row.get("avg_loss"))
                if round_idx is not None and loss is not None:
                    losses[int(round_idx)] = loss
        grouped.setdefault((parts[0], budget), []).append(losses)

    rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            runs = grouped.get((dataset, budget), [])
            for round_idx in range(1, 21):
                values = [run[round_idx] for run in runs if round_idx in run]
                if not values:
                    continue
                rows.append(
                    {
                        "dataset": dataset,
                        "method": "moe_t8",
                        "budget_label": budget,
                        "round": round_idx,
                        "avg_loss_mean": float(np.mean(values)),
                        "avg_loss_std": (
                            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                        ),
                    }
                )
    return rows


def discover_loss_rows():
    rows = discover_moe_losses()
    for row in read_csv(RANDOM_LOSS):
        rows.append(
            {
                "dataset": row["dataset"],
                "method": "random",
                "budget_label": row["budget_label"],
                "round": row["round"],
                "avg_loss_mean": row["avg_loss_mean"],
                "avg_loss_std": row["avg_loss_std"],
            }
        )
    for row in read_csv(STATIC_RANDOM_LOSS):
        rows.append(
            {
                "dataset": row["dataset"],
                "method": "random_static",
                "budget_label": row["budget_label"],
                "round": row["round"],
                "avg_loss_mean": row["avg_loss_mean"],
                "avg_loss_std": row["avg_loss_std"],
            }
        )
    for row in read_csv(MEMORY_LOSS):
        rows.append(
            {
                "dataset": row["dataset"],
                "method": row["algorithm"],
                "budget_label": row["budget_label"],
                "round": row["round"],
                "avg_loss_mean": row["avg_loss_mean"],
                "avg_loss_std": row["avg_loss_std"],
            }
        )
    for row in read_csv(DYNAMIC_MAGNITUDE_LOSS):
        rows.append(
            {
                "dataset": row["dataset"],
                "method": "dynamic_magnitude",
                "budget_label": row["budget_label"],
                "round": row["round"],
                "avg_loss_mean": row["avg_loss_mean"],
                "avg_loss_std": row["avg_loss_std"],
            }
        )
    for row in read_csv(FULL_LOSS):
        rows.append(
            {
                "dataset": row["dataset"],
                "method": "full",
                "budget_label": row["budget_label"],
                "round": row["round"],
                "avg_loss_mean": row["avg_loss_mean"],
                "avg_loss_std": row["avg_loss_std"],
            }
        )
    return rows


def loss_curve(rows, dataset, method, budget):
    values = []
    for row in rows:
        if (
            row["dataset"] == dataset
            and row["method"] == method
            and row["budget_label"] == budget
        ):
            values.append(
                (
                    int(row["round"]),
                    float(row["avg_loss_mean"]),
                    float(row["avg_loss_std"]),
                )
            )
    values.sort(key=lambda item: item[0])
    return values


def plot_metric_curves(summary_rows, metric, ylabel, title, filename, scale=100.0):
    if not summary_rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True, sharey=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            for method, label, color, linestyle, marker in METHODS:
                values = metric_curve(summary_rows, dataset, method, budget, metric)
                if not values:
                    continue
                x = [item[0] for item in values]
                y = np.array([item[1] * scale for item in values])
                err = np.array([item[2] * scale for item in values])
                ax.plot(
                    x,
                    y,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=2.9,
                    linewidth=1.65,
                    label=label,
                )
                if np.any(err > 0):
                    ax.fill_between(
                        x,
                        y - err,
                        y + err,
                        color=color,
                        alpha=0.065,
                        linewidth=0,
                    )
            full_values = metric_curve(
                summary_rows, dataset, "full", "full", metric
            )
            if full_values:
                x = [item[0] for item in full_values]
                y = np.array([item[1] * scale for item in full_values])
                err = np.array([item[2] * scale for item in full_values])
                ax.plot(
                    x,
                    y,
                    color=FULL_COLOR,
                    linestyle="-",
                    marker="X",
                    markersize=3.7,
                    linewidth=1.9,
                    label=FULL_LABEL,
                    zorder=4,
                )
                if np.any(err > 0):
                    ax.fill_between(
                        x,
                        y - err,
                        y + err,
                        color=FULL_COLOR,
                        alpha=0.055,
                        linewidth=0,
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
                ax.set_ylabel(ylabel)
            if row_idx == 1:
                ax.set_xlabel("Communication round")
            style_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_ncol = 4 if len(labels) > 6 else (3 if any(label == FULL_LABEL for label in labels) else 2)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_ncol,
        bbox_to_anchor=(0.5, 0.927),
        fontsize=8.5,
        frameon=False,
    )
    fig.suptitle(title, fontsize=15.0, fontweight="bold", y=0.992)
    fig.text(
        0.5,
        0.947,
        "Seeds 42–44 · mean ± std · red = MoE knapsack · brown = Dynamic weight-magnitude · black = Full (no pruning)",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.885), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / filename
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_loss_curves(loss_rows):
    if not loss_rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            for method, label, color, linestyle, marker in METHODS:
                values = loss_curve(loss_rows, dataset, method, budget)
                if not values:
                    continue
                x = [item[0] for item in values]
                mean = np.array([item[1] for item in values])
                std = np.array([item[2] for item in values])
                linewidth = 2.8 if method == "moe_t8" else 1.5
                markersize = 3.4 if method == "moe_t8" else 2.4
                ax.plot(
                    x,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    linewidth=linewidth,
                    label=label,
                )
                if np.any(std > 0):
                    ax.fill_between(
                        x,
                        mean - std,
                        mean + std,
                        color=color,
                        alpha=0.065,
                        linewidth=0,
                    )
            full_values = loss_curve(loss_rows, dataset, "full", "full")
            if full_values:
                x = [item[0] for item in full_values]
                mean = np.array([item[1] for item in full_values])
                std = np.array([item[2] for item in full_values])
                ax.plot(
                    x,
                    mean,
                    color=FULL_COLOR,
                    linestyle="-",
                    marker="X",
                    markersize=3.5,
                    linewidth=1.9,
                    label=FULL_LABEL,
                    zorder=4,
                )
                if np.any(std > 0):
                    ax.fill_between(
                        x,
                        mean - std,
                        mean + std,
                        color=FULL_COLOR,
                        alpha=0.055,
                        linewidth=0,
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
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_ncol = 4 if len(labels) > 6 else (3 if any(label == FULL_LABEL for label in labels) else 2)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_ncol,
        bbox_to_anchor=(0.5, 0.927),
        fontsize=8.5,
        frameon=False,
    )
    fig.suptitle(
        "HAR and SleepEDF: 20-Round Training Loss across Pruning Methods",
        fontsize=15.0,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.947,
        "Mean lines with ±1 std bands · red = MoE knapsack · brown = Dynamic weight-magnitude · black = Full (no pruning)",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.885), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_all_methods_training_loss.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_round20_metrics(summary_rows):
    if not summary_rows:
        return
    fig, axes = plt.subplots(2, 5, figsize=(22.0, 7.2))
    x = np.arange(len(BUDGETS), dtype=float)
    bar_width = 0.16
    offsets = (
        np.linspace(-(len(METHODS) - 1) / 2.0, (len(METHODS) - 1) / 2.0, len(METHODS))
        * bar_width
    )
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, (metric, metric_label) in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            for method_idx, (method, label, color, _linestyle, _marker) in enumerate(
                METHODS
            ):
                means, stds = [], []
                for budget in BUDGETS:
                    value = round20_value(
                        summary_rows, dataset, method, budget, metric
                    )
                    means.append(value[0] if value else np.nan)
                    stds.append(value[1] if value else 0.0)
                ax.bar(
                    x + offsets[method_idx],
                    means,
                    bar_width,
                    yerr=stds,
                    capsize=2.0,
                    color=color,
                    edgecolor="#444444",
                    linewidth=0.35,
                    label=label,
                )
            full_value = round20_value(
                summary_rows, dataset, "full", "full", metric
            )
            if full_value is not None:
                full_mean, full_std = full_value
                if full_std > 0:
                    ax.axhspan(
                        full_mean - full_std,
                        full_mean + full_std,
                        color=FULL_COLOR,
                        alpha=0.06,
                        linewidth=0,
                        zorder=1,
                    )
                ax.axhline(
                    full_mean,
                    color=FULL_COLOR,
                    linestyle="--",
                    linewidth=1.4,
                    label=FULL_LABEL,
                    zorder=4,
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
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_ncol = len(METHODS) + (1 if any(label == FULL_LABEL for label in labels) else 0)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_ncol,
        bbox_to_anchor=(0.5, 0.915),
        fontsize=7.9,
        frameon=False,
    )
    fig.suptitle(
        "HAR and SleepEDF: Round-20 Metrics across Pruning Methods",
        fontsize=15.0,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.95,
        "Mean ± std over 3 seeds · red = MoE knapsack · brown = Dynamic weight-magnitude · dashed line = Full (no pruning)",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87), h_pad=1.8, w_pad=1.05)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_all_methods_round20_metrics.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = read_csv(ALL_SUMMARY)
    loss_rows = discover_loss_rows()
    plot_metric_curves(
        summary_rows,
        "acc",
        "Test accuracy (%)",
        "HAR and SleepEDF: 20-Round Test Accuracy across Pruning Methods",
        "HAR_SleepEDF_20r_all_methods_accuracy.png",
    )
    plot_loss_curves(loss_rows)
    plot_round20_metrics(summary_rows)


if __name__ == "__main__":
    main()
