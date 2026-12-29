"""Plot per-dataset 20-round metric curves for all pruning methods."""
from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE / "figures"
ALL_SUMMARY = HERE / "memory_20r" / "all_methods_20r_summary.csv"
INITIAL_SUMMARY = HERE / "random_20r" / "summary_random_20r.csv"
RANDOM_LOSS = HERE / "random_20r" / "training_loss_random_summary.csv"
STATIC_RANDOM_LOSS = (
    HERE / "static_random_20r" / "training_loss_static_random_summary.csv"
)
MEMORY_LOSS = HERE / "memory_20r" / "training_loss_memory_summary.csv"
DYNAMIC_MAGNITUDE_LOSS = (
    HERE / "dynamic_magnitude_20r" / "training_loss_dynamic_magnitude_summary.csv"
)
FULL_LOSS = HERE / "full_20r" / "training_loss_full_summary.csv"
MOE_RUNS = HERE / "runs"

DATASETS = (
    ("HAR", "HAR", "HAR"),
    ("SleepEDF_sub10", "SleepEDF", "SleepEDF_sub10"),
)
METRICS = (
    ("acc", "Test Accuracy"),
    ("auc_roc", "AUC-ROC"),
    ("f1", "Macro F1"),
    ("auc_pr", "AUC-PR"),
    ("map", "mAP"),
)
BUDGETS = ("0.75xfull", "0.50xfull", "0.25xfull")
BUDGET_LABELS = {"0.75xfull": "75%", "0.50xfull": "50%", "0.25xfull": "25%"}
METHODS = (
    ("moe_t8", "MoE knapsack", "#d73027", 2.3, 3.9),
    ("random", "Random", "#1f78b4", 1.4, 3.2),
    ("random_static", "Static random", "#2ca25f", 1.4, 3.2),
    ("large_memory_first", "Large-memory-first", "#e69138", 1.35, 3.0),
    ("small_memory_first", "Small-memory-first", "#7b3294", 1.4, 3.2),
    ("dynamic_magnitude", "Dynamic magnitude", "#8c564b", 1.45, 3.2),
)
METHOD_LABELS = {method: label for method, label, *_ in METHODS}
FULL_LABEL = "Full (no pruning)"
FULL_COLOR = "#222222"
FULL_MARKER = "X"
LINESTYLES = {"0.75xfull": "-", "0.50xfull": "--", "0.25xfull": ":"}
MARKERS = {"0.75xfull": "o", "0.50xfull": "s", "0.25xfull": "^"}
COLOR_GRID = "#d9d9d9"


def clean_text(path):
    return path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")


def read_csv(path):
    if not path.exists():
        return []
    return list(csv.DictReader(io.StringIO(clean_text(path))))


def as_float(value):
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def mean_std(values):
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None, None
    return (
        float(np.mean(numeric)),
        float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0,
    )


def style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="both", color=COLOR_GRID, alpha=0.55, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def draw_curve(
    ax,
    curve,
    color,
    linestyle,
    marker,
    label,
    scale=100.0,
    linewidth=1.6,
    markersize=3.4,
    markevery=2,
    band_alpha=0.06,
):
    if not curve:
        return None
    x = np.array([point[0] for point in curve], dtype=float)
    y = np.array([point[1] * scale for point in curve], dtype=float)
    err = np.array(
        [0.0 if point[2] is None else point[2] * scale for point in curve],
        dtype=float,
    )
    (line,) = ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        markevery=markevery,
        label=label,
        zorder=3,
    )
    if np.any(err > 0):
        ax.fill_between(
            x,
            y - err,
            y + err,
            color=color,
            alpha=band_alpha,
            linewidth=0,
            zorder=1,
        )
    return line


def prepare_metric_curves(summary_rows, initial_rows):
    initial = defaultdict(dict)
    for row in initial_rows:
        if row.get("method") != "random":
            continue
        round_idx = as_float(row.get("round"))
        if round_idx != 0:
            continue
        dataset = row.get("dataset")
        budget = row.get("budget_label")
        if budget not in BUDGETS:
            continue
        for metric, _ in METRICS:
            mean = as_float(row.get(f"test_{metric}_mean"))
            std = as_float(row.get(f"test_{metric}_std")) or 0.0
            if mean is not None:
                initial[(dataset, budget)][metric] = (0, mean, std)

    grouped = defaultdict(list)
    for row in summary_rows:
        dataset = row.get("dataset")
        budget = row.get("budget_label")
        method = row.get("method")
        if method == "full":
            if budget != "full":
                continue
        elif budget not in BUDGETS or method not in METHOD_LABELS:
            continue
        round_idx = as_float(row.get("round"))
        if round_idx is None or round_idx < 1:
            continue
        for metric, _ in METRICS:
            mean = as_float(row.get(f"test_{metric}_mean"))
            std = as_float(row.get(f"test_{metric}_std")) or 0.0
            if mean is not None:
                grouped[(dataset, method, budget, metric)].append(
                    (int(round_idx), mean, std)
                )

    curves = {}
    for dataset, _label, _key in DATASETS:
        for method, *_ in METHODS:
            for budget in BUDGETS:
                for metric, _ in METRICS:
                    key = (dataset, method, budget, metric)
                    points = sorted(grouped.get(key, []), key=lambda item: item[0])
                    start = initial.get((dataset, budget), {}).get(metric)
                    if start is not None:
                        points = [start] + points
                    curves[key] = points
        for budget in ("full",):
            for metric, _ in METRICS:
                key = (dataset, "full", budget, metric)
                points = sorted(grouped.get(key, []), key=lambda item: item[0])
                start = initial.get((dataset, BUDGETS[0]), {}).get(metric)
                if start is not None:
                    points = [start] + points
                curves[key] = points
    return curves


def moe_loss_curves():
    dataset_keys = {key for _label, _name, key in DATASETS}
    grouped = defaultdict(list)
    for metrics_path in sorted(MOE_RUNS.rglob("metrics.csv")):
        relative = metrics_path.relative_to(MOE_RUNS)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in dataset_keys:
            continue
        run_tag = parts[-2]
        if not run_tag.startswith("moe_knapsack_"):
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        losses = {}
        for row in read_csv(metrics_path):
            round_idx = as_float(row.get("round"))
            loss = as_float(row.get("avg_loss"))
            if round_idx is not None and loss is not None:
                losses[int(round_idx)] = loss
        grouped[(parts[0], "moe_t8", budget)].append(losses)

    curves = defaultdict(list)
    for (dataset, method, budget), runs in grouped.items():
        for round_idx in range(1, 21):
            values = [run[round_idx] for run in runs if round_idx in run]
            mean, std = mean_std(values)
            if mean is not None:
                curves[(dataset, method, budget)].append(
                    (round_idx, mean, std)
                )
    return curves


def summary_loss_curves():
    curves = defaultdict(list)
    for row in read_csv(RANDOM_LOSS):
        dataset = row.get("dataset")
        budget = row.get("budget_label")
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if budget in BUDGETS and round_idx is not None and mean is not None:
            curves[(dataset, "random", budget)].append(
                (int(round_idx), mean, std)
            )
    for row in read_csv(STATIC_RANDOM_LOSS):
        dataset = row.get("dataset")
        budget = row.get("budget_label")
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if budget in BUDGETS and round_idx is not None and mean is not None:
            curves[(dataset, "random_static", budget)].append(
                (int(round_idx), mean, std)
            )
    for row in read_csv(MEMORY_LOSS):
        dataset = row.get("dataset")
        method = row.get("algorithm")
        budget = row.get("budget_label")
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if (
            method in METHOD_LABELS
            and budget in BUDGETS
            and round_idx is not None
            and mean is not None
        ):
            curves[(dataset, method, budget)].append(
                (int(round_idx), mean, std)
            )
    for row in read_csv(DYNAMIC_MAGNITUDE_LOSS):
        dataset = row.get("dataset")
        budget = row.get("budget_label")
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if budget in BUDGETS and round_idx is not None and mean is not None:
            curves[(dataset, "dynamic_magnitude", budget)].append(
                (int(round_idx), mean, std)
            )
    for row in read_csv(FULL_LOSS):
        dataset = row.get("dataset")
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if round_idx is not None and mean is not None:
            curves[(dataset, "full", "full")].append(
                (int(round_idx), mean, std)
            )
    for values in curves.values():
        values.sort(key=lambda item: item[0])
    return curves


def plot_dataset(dataset, label, file_prefix, metric_data, loss_data):
    fig, axes = plt.subplots(2, 3, figsize=(18.4, 11.0))
    handles = []
    full_handle = None

    for index, (metric, metric_label) in enumerate(METRICS):
        ax = axes.flat[index]
        for method, method_label, color, linewidth, markersize in METHODS:
            for budget in BUDGETS:
                line = draw_curve(
                    ax,
                    metric_data[(dataset, method, budget, metric)],
                    color,
                    LINESTYLES[budget],
                    MARKERS[budget],
                    f"{method_label} · {BUDGET_LABELS[budget]}",
                    linewidth=linewidth,
                    markersize=markersize,
                    markevery=2,
                )
                if index == 0 and line is not None:
                    handles.append(line)
        line = draw_curve(
            ax,
            metric_data.get((dataset, "full", "full", metric), []),
            FULL_COLOR,
            "-",
            FULL_MARKER,
            FULL_LABEL,
            linewidth=1.9,
            markersize=4.0,
            markevery=2,
            band_alpha=0.055,
        )
        if index == 0 and line is not None:
            full_handle = line
        ax.set_title(metric_label, fontsize=11.5, fontweight="bold", pad=7)
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Communication round")
        if index % 3 == 0:
            ax.set_ylabel("Score (%)")
        style_axis(ax)

    loss_ax = axes.flat[5]
    for method, _method_label, color, linewidth, markersize in METHODS:
        for budget in BUDGETS:
            draw_curve(
                loss_ax,
                loss_data[(dataset, method, budget)],
                color,
                LINESTYLES[budget],
                MARKERS[budget],
                f"{METHOD_LABELS[method]} · {BUDGET_LABELS[budget]}",
                scale=1.0,
                linewidth=linewidth,
                markersize=markersize,
                markevery=2,
            )
    draw_curve(
        loss_ax,
        loss_data.get((dataset, "full", "full"), []),
        FULL_COLOR,
        "-",
        FULL_MARKER,
        FULL_LABEL,
        scale=1.0,
        linewidth=1.9,
        markersize=4.0,
        markevery=2,
        band_alpha=0.055,
    )
    loss_ax.set_title("Client-average CSL Loss", fontsize=11.5, fontweight="bold", pad=7)
    loss_ax.set_xlim(0, 20)
    loss_ax.set_xticks([0, 5, 10, 15, 20])
    loss_ax.set_xlabel("Communication round")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_ylim(bottom=0)
    style_axis(loss_ax)

    fig.suptitle(
        f"{label}: Test Metrics over 20 Rounds (All Pruning Methods, mean±std, n=3)",
        fontsize=16.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.957,
        f"MoE-knapsack, Random, Static random, Large-memory-first, Small-memory-first, Dynamic magnitude, Full · {dataset} · "
        "seeds 42–44 · mean ± sample std; round 0 = shared initial evaluation",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.085, 1, 0.935), h_pad=2.6, w_pad=1.8)
    legend_handles = list(handles)
    legend_ncol = len(METHODS)
    if full_handle is not None:
        legend_handles.append(full_handle)
        legend_ncol += 1
    target_handles = legend_ncol * len(BUDGETS)
    while len(legend_handles) < target_handles:
        legend_handles.append(Line2D([], [], linestyle="none", label=""))
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=legend_ncol,
        frameon=False,
        fontsize=8.2,
        columnspacing=1.4,
        handlelength=2.8,
        labelspacing=0.45,
    )
    output = FIGURES_DIR / f"{file_prefix}_20r_all_methods_metrics_curves.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main():
    summary_rows = read_csv(ALL_SUMMARY)
    initial_rows = read_csv(INITIAL_SUMMARY)
    metric_data = prepare_metric_curves(summary_rows, initial_rows)
    loss_data = moe_loss_curves()
    loss_data.update(summary_loss_curves())
    for dataset, label, file_prefix in DATASETS:
        plot_dataset(dataset, label, file_prefix, metric_data, loss_data)


if __name__ == "__main__":
    main()
