#!/usr/bin/env python3
"""Plot one combined HAR/SleepEDF accuracy-and-loss figure."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


DATASETS = [("HAR", "HAR"), ("SleepEDF_sub10", "SleepEDF")]

METRICS = [
    ("accuracy", "Accuracy", "linear_test_acc", 100.0, False, "Test accuracy (%)"),
    ("loss", "Loss", "avg_loss", 1.0, True, "Client-average CSL loss"),
]

RUN_STYLES = [
    ("full", "Full (no pruning)", "#242424", (0, (7, 3)), None),
    ("moe_knapsack_0.75xfull", "MoE-knapsack 0.75× full", "#C62828", "-", "o"),
    ("moe_knapsack_0.50xfull", "MoE-knapsack 0.50× full", "#E15759", (0, (5, 2)), "s"),
    ("moe_knapsack_0.25xfull", "MoE-knapsack 0.25× full", "#F08A8A", (0, (1.5, 2)), "^"),
    ("random_0.75xfull", "Random 0.75× full", "#1F77B4", "-", "o"),
    ("random_0.50xfull", "Random 0.50× full", "#4E9FD1", (0, (5, 2)), "s"),
    ("random_0.25xfull", "Random 0.25× full", "#83BDE5", (0, (1.5, 2)), "^"),
]


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=repo_root / "CSL/log/moe_vs_random_har_sleepedf/runs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "CSL/log/moe_vs_random_har_sleepedf/figures",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_metrics_path(runs_dir, dataset_key, run_tag, seed):
    seed_dir = runs_dir / dataset_key
    if seed != 42:
        seed_dir = seed_dir / f"seed_{seed}"
    return seed_dir / run_tag / "metrics.csv"


def load_curve(path, value_column, scale=1.0, positive_round=False):
    rounds = []
    values = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            round_idx = int(row["round"])
            raw_value = row.get(value_column, "")
            if not raw_value or (positive_round and round_idx <= 0):
                continue
            rounds.append(round_idx)
            values.append(float(raw_value) * scale)
    return rounds, values


def style_axis(ax, title, ylabel, rounds, show_xlabel=True):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="semibold", pad=8)
    ax.set_xlabel("Communication round" if show_xlabel else "", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(rounds)
    ax.set_xlim(min(rounds) - 0.25, max(rounds) + 0.25)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.grid(True, axis="both", color="#CFD4DA", linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8A8F95")
    ax.spines["bottom"].set_color("#8A8F95")
    ax.tick_params(colors="#333333", labelsize=9.5)
    if not show_xlabel:
        ax.tick_params(labelbottom=False)


def draw_series(ax, dataset_key, runs_dir, seed, value_column, scale, positive_round):
    handles = {}
    panel_rounds = set()
    for run_tag, label, color, linestyle, marker in RUN_STYLES:
        metrics_path = run_metrics_path(runs_dir, dataset_key, run_tag, seed)
        rounds, values = load_curve(
            metrics_path,
            value_column,
            scale=scale,
            positive_round=positive_round,
        )
        marker_face = "white" if marker == "s" and linestyle == "-" else color
        line, = ax.plot(
            rounds,
            values,
            color=color,
            linestyle=linestyle,
            linewidth=2.15 if run_tag == "full" else 1.9,
            marker=marker,
            markersize=4.8 if marker else 0,
            markerfacecolor=marker_face,
            markeredgewidth=1.0 if marker else 0,
            label=label,
            zorder=3 if run_tag == "full" else 2,
        )
        handles[run_tag] = line
        panel_rounds.update(rounds)
    return handles, sorted(panel_rounds)


def plot_combined(runs_dir, output_dir, seed):
    output_path = output_dir / "HAR_SleepEDF_acc_loss.png"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "legend.fontsize": 9.2,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "savefig.dpi": 300,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.6, 9.0),
        sharex="col",
    )
    handles = {}
    panel_letters = iter("abcd")
    for row_idx, (
        metric,
        metric_label,
        value_column,
        scale,
        positive_round,
        ylabel,
    ) in enumerate(METRICS):
        for col_idx, (dataset_key, dataset_label) in enumerate(DATASETS):
            ax = axes[row_idx, col_idx]
            panel_handles, panel_rounds = draw_series(
                ax,
                dataset_key,
                runs_dir,
                seed,
                value_column,
                scale,
                positive_round,
            )
            handles.update(panel_handles)
            panel_title = (
                f"({next(panel_letters)}) {dataset_label} · {metric_label}"
            )
            style_axis(
                ax,
                panel_title,
                ylabel,
                panel_rounds,
                show_xlabel=row_idx == len(METRICS) - 1,
            )
            if metric == "accuracy":
                ax.margins(y=0.07)
            else:
                ax.set_ylim(0.0, 32.0)

    fig.suptitle(
        "HAR and SleepEDF: Accuracy and Loss",
        fontsize=15,
        fontweight="semibold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.947,
        f"Seed {seed} · K = 3 clients · Dirichlet α = 0.1 · 10 communication rounds",
        ha="center",
        va="center",
        fontsize=9,
        color="#5A5F65",
    )

    legend_order = [style[0] for style in RUN_STYLES]
    legend_labels = {style[0]: style[1] for style in RUN_STYLES}
    fig.legend(
        [handles[key] for key in legend_order],
        [legend_labels[key] for key in legend_order],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.014),
        ncol=4,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.5,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.985,
        top=0.895,
        bottom=0.14,
        hspace=0.24,
        wspace=0.18,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[OK] {output_path}")


def main():
    args = parse_args()
    plot_combined(args.runs_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
