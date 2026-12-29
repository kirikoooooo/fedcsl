"""Plot per-dataset 20-round MoE-knapsack vs random pruning results."""
from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE / "figures"
MOE_SUMMARY = HERE / "summary_20r.csv"
RANDOM_SUMMARY = HERE / "random_20r" / "summary_random_20r.csv"
RANDOM_LOSS = HERE / "random_20r" / "training_loss_random_summary.csv"

DATASETS = (
    ("HAR", "HAR", "HAR"),
    ("SleepEDF_sub10", "SleepEDF", "SleepEDF_sub10"),
)
BUDGETS = ("0.75xfull", "0.50xfull", "0.25xfull")
BUDGET_LABELS = {"0.75xfull": "75%", "0.50xfull": "50%", "0.25xfull": "25%"}
METRICS = (
    ("acc", "Test Accuracy"),
    ("auc_roc", "AUC-ROC"),
    ("f1", "Macro F1"),
    ("auc_pr", "AUC-PR"),
    ("map", "mAP"),
)

MOE_METHOD = "raw_meanstd_T8"
COLOR_MOE = "#d95f02"
COLOR_RANDOM = "#1f77b4"
COLOR_GRID = "#d9d9d9"
LINESTYLES = {"0.75xfull": "-", "0.50xfull": "--", "0.25xfull": ":"}
MARKERS = {"0.75xfull": "o", "0.50xfull": "s", "0.25xfull": "^"}


def clean_text(path):
    return path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")


def read_csv(path):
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
    return float(np.mean(numeric)), float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0


def lookup(curve, round_idx):
    for item in curve:
        if item[0] == round_idx:
            return item
    return None


def summary_curves(rows, dataset, method, metric, start_round=0):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("dataset") != dataset or row.get("budget_label") not in BUDGETS:
            continue
        if method is not None and row.get("method") != method:
            continue
        raw_round = as_float(row.get("round"))
        mean = as_float(row.get(f"test_{metric}_mean"))
        std = as_float(row.get(f"test_{metric}_std"))
        if raw_round is None or mean is None:
            continue
        round_idx = int(raw_round)
        if round_idx >= start_round:
            grouped[row["budget_label"]].append((round_idx, mean, std or 0.0))
    curves = {}
    for budget, values in grouped.items():
        values.sort(key=lambda item: item[0])
        curves[budget] = values
    return curves


def moe_metric_curves(moe_rows, random_rows, dataset):
    curves = {budget: {} for budget in BUDGETS}
    for metric, _ in METRICS:
        moe_values = summary_curves(moe_rows, dataset, MOE_METHOD, metric, start_round=1)
        initial_values = summary_curves(random_rows, dataset, "random", metric, start_round=0)
        for budget in BUDGETS:
            initial = lookup(initial_values.get(budget, []), 0)
            points = moe_values.get(budget, [])
            curves[budget][metric] = ([initial] if initial else []) + points
    return curves


def random_metric_curves(random_rows, dataset):
    curves = {budget: {} for budget in BUDGETS}
    for metric, _ in METRICS:
        values = summary_curves(random_rows, dataset, "random", metric, start_round=0)
        for budget in BUDGETS:
            curves[budget][metric] = values.get(budget, [])
    return curves


def parse_loss_csv(path):
    losses = {}
    for row in read_csv(path):
        round_idx = as_float(row.get("round"))
        loss = as_float(row.get("avg_loss"))
        if round_idx is not None and loss is not None:
            losses[int(round_idx)] = loss
    return losses


def parse_loss_log(path):
    pattern = re.compile(
        r"\[round\s+(\d+)/\d+\]\s+avg_loss=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    )
    return {
        int(match.group(1)): float(match.group(2))
        for match in pattern.finditer(clean_text(path))
    }


def infer_seed(parts):
    for part in parts[:2]:
        if part.startswith("seed_"):
            return int(part.split("_", 1)[1])
    return 42


def moe_loss_curves(dataset):
    grouped = {}

    runs_root = HERE / "runs" / dataset
    for metrics_path in sorted(runs_root.rglob("metrics.csv")):
        relative = metrics_path.relative_to(runs_root)
        budget = relative.parts[-2].rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        seed = infer_seed(relative.parts)
        grouped[(seed, budget)] = parse_loss_csv(metrics_path)

    logs_root = HERE / "logs" / dataset
    for log_path in sorted(logs_root.rglob("moe_knapsack_*.log")):
        relative = log_path.relative_to(logs_root)
        budget = log_path.stem.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        seed = infer_seed(relative.parts)
        key = (seed, budget)
        merged = dict(grouped.get(key, {}))
        merged.update(parse_loss_log(log_path))
        grouped[key] = merged

    curves = {}
    counts = {}
    for budget in BUDGETS:
        complete = [
            losses
            for (seed, run_budget), losses in grouped.items()
            if run_budget == budget and all(round_idx in losses for round_idx in range(1, 21))
        ]
        counts[budget] = len(complete)
        points = []
        for round_idx in range(1, 21):
            values = [losses[round_idx] for losses in complete]
            mean, std = mean_std(values)
            if mean is not None:
                points.append((round_idx, mean, std))
        curves[budget] = points
    return curves, counts


def random_loss_curves(dataset):
    rows = read_csv(RANDOM_LOSS)
    grouped = defaultdict(list)
    for row in rows:
        if row.get("dataset") != dataset or row.get("budget_label") not in BUDGETS:
            continue
        round_idx = as_float(row.get("round"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if round_idx is not None and mean is not None:
            grouped[row["budget_label"]].append((int(round_idx), mean, std))
    for values in grouped.values():
        values.sort(key=lambda item: item[0])
    return grouped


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
    linewidth=1.7,
    markevery=1,
    markersize=4.0,
    zorder=3,
):
    if not curve:
        return None
    x = np.array([point[0] for point in curve], dtype=float)
    y = np.array([point[1] * scale for point in curve], dtype=float)
    err = np.array([0.0 if point[2] is None else point[2] * scale for point in curve], dtype=float)
    (line,) = ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize if marker else None,
        markevery=markevery if marker else None,
        label=label,
        zorder=zorder,
    )
    if np.any(err > 0):
        ax.fill_between(
            x,
            y - err,
            y + err,
            color=color,
            alpha=0.13,
            linewidth=0,
            zorder=zorder - 1,
        )
    return line


def plot_accuracy(dataset, label, file_prefix, moe_curves, random_curves):
    fig, ax = plt.subplots(figsize=(12.0, 6.9))
    handles = []
    for budget in BUDGETS:
        handles.append(
            draw_curve(
                ax,
                moe_curves[budget]["acc"],
                COLOR_MOE,
                LINESTYLES[budget],
                MARKERS[budget],
                f"MoE-knapsack 20r {budget}",
                linewidth=1.9,
            )
        )
    for budget in BUDGETS:
        handles.append(
            draw_curve(
                ax,
                random_curves[budget]["acc"],
                COLOR_RANDOM,
                LINESTYLES[budget],
                MARKERS[budget],
                f"Random 20r {budget}",
                linewidth=1.6,
            )
        )

    ax.set_xlim(0, 20)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test Accuracy (%)")
    style_axis(ax)

    fig.suptitle(
        f"{label}: 20-Round MoE-Knapsack vs Random Pruning",
        fontsize=16.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.932,
        f"MoE-knapsack (T=8) vs random pruning: 20 rounds · {dataset} · "
        "seeds 42–44 · mean ± sample std, n=3",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.90))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.7,
        handlelength=2.8,
    )
    output = FIGURES_DIR / f"{file_prefix}_20r_test_accuracy.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_metrics_curves(
    dataset,
    label,
    file_prefix,
    moe_curves,
    random_curves,
    moe_loss,
    random_loss,
    loss_counts,
):
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.0))
    handles = None

    for index, (metric, metric_label) in enumerate(METRICS):
        ax = axes.flat[index]
        panel_handles = []
        for budget in BUDGETS:
            panel_handles.append(
                draw_curve(
                    ax,
                    moe_curves[budget][metric],
                    COLOR_MOE,
                    LINESTYLES[budget],
                    MARKERS[budget],
                    f"MoE-knapsack 20r {budget}",
                    linewidth=1.8,
                    markevery=2,
                )
            )
        for budget in BUDGETS:
            panel_handles.append(
                draw_curve(
                    ax,
                    random_curves[budget][metric],
                    COLOR_RANDOM,
                    LINESTYLES[budget],
                    MARKERS[budget],
                    f"Random 20r {budget}",
                    linewidth=1.6,
                    markevery=2,
                )
            )
        if handles is None:
            handles = panel_handles
        ax.set_title(metric_label, fontsize=11.5, fontweight="bold", pad=7)
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Communication round")
        if index % 3 == 0:
            ax.set_ylabel("Score (%)")
        style_axis(ax)

    loss_ax = axes.flat[5]
    for budget in BUDGETS:
        draw_curve(
            loss_ax,
            moe_loss[budget],
            COLOR_MOE,
            LINESTYLES[budget],
            MARKERS[budget],
            f"MoE-knapsack 20r {budget}",
            scale=1.0,
            linewidth=1.8,
            markevery=2,
        )
    for budget in BUDGETS:
        draw_curve(
            loss_ax,
            random_loss.get(budget, []),
            COLOR_RANDOM,
            LINESTYLES[budget],
            MARKERS[budget],
            f"Random 20r {budget}",
            scale=1.0,
            linewidth=1.6,
            markevery=2,
        )
    loss_ax.set_title("Client-average CSL Loss", fontsize=11.5, fontweight="bold", pad=7)
    loss_ax.set_xlim(0, 20)
    loss_ax.set_xticks([0, 5, 10, 15, 20])
    loss_ax.set_xlabel("Communication round")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_ylim(bottom=0)
    style_axis(loss_ax)
    if loss_counts["0.25xfull"] < 3:
        loss_ax.text(
            0.99,
            0.04,
            f"0.25x MoE loss: n={loss_counts['0.25xfull']} complete logs",
            transform=loss_ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#666666",
        )

    subtitle = (
        f"MoE-knapsack (T=8) vs random pruning · {dataset} · seeds 42–44 · "
        "mean ± sample std; complete 20-round MoE loss logs only"
    )
    fig.suptitle(
        f"{label}: Test Metrics over 20 Rounds (MoE-Knapsack vs Random, mean±std, n=3)",
        fontsize=16.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.958,
        subtitle,
        ha="center",
        va="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.935), h_pad=2.6, w_pad=1.8)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=4,
        frameon=False,
        fontsize=8.8,
        columnspacing=1.8,
        handlelength=2.8,
    )
    output = FIGURES_DIR / f"{file_prefix}_20r_metrics_curves.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_metric_bars(
    label,
    file_prefix,
    round_idx,
    moe_curves,
    random_curves,
    output_name,
):
    fig, axes = plt.subplots(1, 5, figsize=(22.0, 5.6))
    x_positions = np.arange(len(BUDGETS), dtype=float)
    width = 0.34

    for ax, (metric, metric_label) in zip(axes, METRICS):
        moe_values, moe_errors = [], []
        random_values, random_errors = [], []
        for budget in BUDGETS:
            moe_point = lookup(moe_curves[budget][metric], round_idx)
            random_point = lookup(random_curves[budget][metric], round_idx)
            moe_values.append(np.nan if moe_point is None else moe_point[1] * 100.0)
            moe_errors.append(0.0 if moe_point is None else moe_point[2] * 100.0)
            random_values.append(np.nan if random_point is None else random_point[1] * 100.0)
            random_errors.append(0.0 if random_point is None else random_point[2] * 100.0)

        ax.bar(
            x_positions - width / 2.0,
            moe_values,
            width=width,
            yerr=moe_errors,
            capsize=2.5,
            color=COLOR_MOE,
            edgecolor="none",
            alpha=0.94,
            label=f"MoE-knapsack @r{round_idx}",
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        ax.bar(
            x_positions + width / 2.0,
            random_values,
            width=width,
            yerr=random_errors,
            capsize=2.5,
            color=COLOR_RANDOM,
            edgecolor="none",
            alpha=0.94,
            label=f"Random @r{round_idx}",
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )

        for budget_idx in range(len(BUDGETS)):
            if math.isfinite(moe_values[budget_idx]) and math.isfinite(random_values[budget_idx]):
                delta = moe_values[budget_idx] - random_values[budget_idx]
                top = max(
                    moe_values[budget_idx] + moe_errors[budget_idx],
                    random_values[budget_idx] + random_errors[budget_idx],
                )
                ax.text(
                    x_positions[budget_idx],
                    top + 1.5,
                    f"{delta:+.1f}pp",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#333333",
                )

        ax.set_title(metric_label, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(x_positions)
        ax.set_xticklabels([BUDGET_LABELS[budget] for budget in BUDGETS])
        ax.set_xlabel("Memory budget")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        style_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"{label}: Round-{round_idx} Fair Comparison (MoE-Knapsack vs Random)",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.918,
        "Bars: mean ± std over 3 seeds · labels show Δ(MoE−Random) in percentage points",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.83), w_pad=2.4)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.8,
    )
    output = FIGURES_DIR / output_name
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_training_loss(
    dataset,
    label,
    file_prefix,
    moe_loss,
    random_loss,
    loss_counts,
):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3))
    legend_handles = None
    titles = {"0.75xfull": "75%", "0.50xfull": "50%", "0.25xfull": "25%"}

    for index, (ax, budget) in enumerate(zip(axes, BUDGETS)):
        panel_handles = []
        panel_handles.append(
            draw_curve(
                ax,
                moe_loss[budget],
                COLOR_MOE,
                "-",
                "o",
                "MoE-knapsack 20r",
                scale=1.0,
                linewidth=1.75,
                markevery=1,
                markersize=3.6,
            )
        )
        panel_handles.append(
            draw_curve(
                ax,
                random_loss.get(budget, []),
                COLOR_RANDOM,
                "--",
                "o",
                "Random 20r",
                scale=1.0,
                linewidth=1.55,
                markevery=1,
                markersize=3.6,
            )
        )
        if legend_handles is None:
            legend_handles = panel_handles

        ax.set_title(
            f"{label} · {titles[budget]} memory budget",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Communication round")
        if index == 0:
            ax.set_ylabel("Client-average CSL loss")
        ax.set_ylim(bottom=0)
        style_axis(ax)
        if loss_counts[budget] < 3:
            ax.text(
                0.02,
                0.06,
                f"MoE loss: n={loss_counts[budget]} complete logs",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.5,
                color="#666666",
            )

    fig.suptitle(
        f"{label}: 20-Round Training Loss (MoE-Knapsack vs Random)",
        fontsize=15.0,
        fontweight="bold",
        y=0.985,
    )
    subtitle = (
        f"MoE-knapsack (T=8) vs random pruning · {dataset} · seeds 42–44 · "
        "mean ± sample std; complete 20-round MoE loss logs only"
    )
    if loss_counts["0.25xfull"] < 3:
        subtitle += f" ({dataset} 0.25x MoE n={loss_counts['0.25xfull']})"
    fig.text(
        0.5,
        0.928,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.88), w_pad=1.5)
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        fontsize=9.2,
        columnspacing=1.8,
        handlelength=2.8,
    )
    output = FIGURES_DIR / f"{file_prefix}_20r_training_loss.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    moe_rows = read_csv(MOE_SUMMARY)
    random_rows = read_csv(RANDOM_SUMMARY)

    for dataset, label, file_prefix in DATASETS:
        moe_curves = moe_metric_curves(moe_rows, random_rows, dataset)
        random_curves = random_metric_curves(random_rows, dataset)
        moe_loss, loss_counts = moe_loss_curves(dataset)
        random_loss = random_loss_curves(dataset)

        plot_accuracy(dataset, label, file_prefix, moe_curves, random_curves)
        plot_metrics_curves(
            dataset,
            label,
            file_prefix,
            moe_curves,
            random_curves,
            moe_loss,
            random_loss,
            loss_counts,
        )
        plot_metric_bars(
            label,
            file_prefix,
            round_idx=10,
            moe_curves=moe_curves,
            random_curves=random_curves,
            output_name=f"{file_prefix}_20r_round10_common_metrics.png",
        )
        plot_metric_bars(
            label,
            file_prefix,
            round_idx=20,
            moe_curves=moe_curves,
            random_curves=random_curves,
            output_name=f"{file_prefix}_20r_round20_metrics.png",
        )
        plot_training_loss(
            dataset,
            label,
            file_prefix,
            moe_loss,
            random_loss,
            loss_counts,
        )
        print(f"{dataset} complete MoE loss runs:", loss_counts)


if __name__ == "__main__":
    main()
