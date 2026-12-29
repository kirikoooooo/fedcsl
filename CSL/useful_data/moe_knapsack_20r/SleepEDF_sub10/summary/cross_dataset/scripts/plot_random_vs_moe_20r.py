"""Plot 20-round MoE-knapsack vs random-pruning results for HAR and SleepEDF."""
from __future__ import annotations

import csv
import io
import math
import re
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

MOE_METHOD = "raw_meanstd_T8"
COLOR_MOE = "#d95f02"
COLOR_RANDOM = "#1f77b4"
COLOR_EQUAL = "#777777"
COLOR_GRID = "#cccccc"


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
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key, value in list(row.items()):
                parsed = as_float(value)
                if parsed is not None:
                    row[key] = parsed
            if "round" in row and row["round"] is not None:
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
        std = as_float(row.get(f"test_{metric}_std"))
        if mean is None:
            continue
        values.append((int(row["round"]), mean, std or 0.0))
    values.sort(key=lambda item: item[0])
    return values


def round20_value(rows, dataset, method, budget, metric):
    matches = [
        row for row in rows
        if row.get("dataset") == dataset
        and row.get("method") == method
        and row.get("budget_label") == budget
        and int(row.get("round", -1)) == 20
    ]
    if not matches:
        return None
    mean = as_float(matches[-1].get(f"test_{metric}_mean"))
    std = as_float(matches[-1].get(f"test_{metric}_std")) or 0.0
    if mean is None:
        return None
    return mean, std


def clean_text(path):
    return path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")


def parse_loss_csv(path):
    losses = {}
    with io.StringIO(clean_text(path), newline="") as handle:
        for row in csv.DictReader(handle):
            loss = as_float(row.get("avg_loss"))
            round_idx = as_float(row.get("round"))
            if loss is not None and round_idx is not None:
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
    if len(parts) >= 2 and parts[1].startswith("seed_"):
        return int(parts[1].split("_", 1)[1])
    return 42


def discover_moe_losses():
    grouped = {}

    for metrics_path in sorted(MOE_RUNS.rglob("metrics.csv")):
        relative = metrics_path.relative_to(MOE_RUNS)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in DATASETS:
            continue
        dataset = parts[0]
        run_tag = parts[-2]
        if not run_tag.startswith("moe_knapsack_"):
            continue
        budget = run_tag.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        seed = infer_seed(parts)
        grouped[(dataset, budget, seed)] = parse_loss_csv(metrics_path)

    logs_root = HERE / "logs"
    for log_path in sorted(logs_root.rglob("moe_knapsack_*.log")):
        relative = log_path.relative_to(logs_root)
        parts = relative.parts
        if len(parts) < 2 or parts[0] not in DATASETS:
            continue
        dataset = parts[0]
        budget = log_path.stem.rsplit("_", 1)[-1]
        if budget not in BUDGETS:
            continue
        seed = infer_seed(parts)
        key = (dataset, budget, seed)
        merged = dict(grouped.get(key, {}))
        merged.update(parse_loss_log(log_path))
        grouped[key] = merged

    summary = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            runs = [
                losses
                for (run_dataset, run_budget, _), losses in grouped.items()
                if run_dataset == dataset
                and run_budget == budget
                and all(round_idx in losses for round_idx in range(1, 21))
            ]
            for round_idx in range(1, 21):
                values = [run[round_idx] for run in runs]
                if not values:
                    continue
                summary.append(
                    {
                        "dataset": dataset,
                        "budget_label": budget,
                        "method": "moe",
                        "round": round_idx,
                        "n_seeds": len(values),
                        "avg_loss_mean": float(np.mean(values)),
                        "avg_loss_std": (
                            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                        ),
                    }
                )
    return summary


def random_loss_curves(rows):
    curves = {}
    for row in rows:
        key = (row.get("dataset"), row.get("budget_label"))
        mean = as_float(row.get("avg_loss_mean"))
        std = as_float(row.get("avg_loss_std")) or 0.0
        if mean is None:
            continue
        curves.setdefault(key, []).append((int(row["round"]), mean, std))
    for values in curves.values():
        values.sort(key=lambda item: item[0])
    return curves


def plot_accuracy(moe_rows, random_rows):
    if not moe_rows or not random_rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True, sharey=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            series = (
                ("equal", COLOR_EQUAL, ":", "Equal weighting", 1.3, None),
                ("random", COLOR_RANDOM, "--", "Random pruning", 1.7, "o"),
                (MOE_METHOD, COLOR_MOE, "-", "MoE knapsack (raw scorer, T=8)", 2.0, "s"),
            )
            for method, color, linestyle, label, linewidth, marker in series:
                values = metric_curve(moe_rows + random_rows, dataset, method, budget, "acc")
                if not values:
                    continue
                x = [item[0] for item in values]
                y = np.array([item[1] * 100.0 for item in values])
                err = np.array([item[2] * 100.0 for item in values])
                ax.plot(
                    x,
                    y,
                    color=color,
                    linestyle=linestyle,
                    linewidth=linewidth,
                    marker=marker,
                    markersize=3.2,
                    label=label,
                )
                if method != "equal":
                    ax.fill_between(
                        x,
                        y - err,
                        y + err,
                        color=color,
                        alpha=0.12,
                        linewidth=0,
                    )
            moe20 = round20_value(moe_rows, dataset, MOE_METHOD, budget, "acc")
            random20 = round20_value(random_rows, dataset, "random", budget, "acc")
            if moe20 is not None and random20 is not None:
                delta = (moe20[0] - random20[0]) * 100.0
                ax.text(
                    0.98,
                    0.05,
                    f"Round 20 Δ(MoE−Random): {delta:+.2f} pp",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.0,
                    color=COLOR_MOE,
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.88,
                    },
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
    axes[0, 0].legend(fontsize=7.7, frameon=True, framealpha=0.94, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: 20-Round Test Accuracy, MoE Knapsack vs Random",
        fontsize=15.0,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.942,
        "Seeds 42–44 · mean ± std · orange = MoE knapsack, blue = random pruning",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_moe_vs_random_accuracy.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_loss(moe_loss_rows, random_loss_rows):
    if not moe_loss_rows or not random_loss_rows:
        return
    random_curves = random_loss_curves(random_loss_rows)
    moe_grouped = {}
    moe_counts = {}
    for row in moe_loss_rows:
        key = (row["dataset"], row["budget_label"])
        moe_grouped.setdefault(key, []).append(
            (int(row["round"]), row["avg_loss_mean"], row["avg_loss_std"])
        )
        moe_counts[key] = int(row.get("n_seeds", 3))
    for values in moe_grouped.values():
        values.sort(key=lambda item: item[0])

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), sharex=True)
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, budget in enumerate(BUDGETS):
            ax = axes[row_idx, col_idx]
            for label, color, linestyle, marker, values in (
                ("Random pruning", COLOR_RANDOM, "--", "o", random_curves.get((dataset, budget), [])),
                ("MoE knapsack (raw scorer, T=8)", COLOR_MOE, "-", "s", moe_grouped.get((dataset, budget), [])),
            ):
                if not values:
                    continue
                x = [item[0] for item in values]
                mean = np.array([item[1] for item in values])
                std = np.array([item[2] for item in values])
                ax.plot(
                    x,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.8,
                    marker=marker,
                    markersize=3.0,
                    label=label,
                )
                ax.fill_between(
                    x,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.13,
                    linewidth=0,
                )
            ax.set_title(
                f"{DATASET_LABELS[dataset]} · {BUDGET_LABELS[budget]} budget",
                loc="left",
                fontsize=10.5,
                fontweight="bold",
            )
            n_moe = moe_counts.get((dataset, budget), 0)
            if 0 < n_moe < 3:
                ax.text(
                    0.02,
                    0.06,
                    f"MoE loss: n={n_moe} complete logs",
                    transform=ax.transAxes,
                    fontsize=7.2,
                    color="#666666",
                )
            ax.set_xlim(1, 20)
            ax.set_xticks([1, 5, 10, 15, 20])
            if col_idx == 0:
                ax.set_ylabel("Average training loss")
            if row_idx == 1:
                ax.set_xlabel("Communication round")
            style_axis(ax)
    axes[0, 0].legend(fontsize=7.8, frameon=True, framealpha=0.94, edgecolor="none")
    fig.suptitle(
        "HAR and SleepEDF: 20-Round Training Loss, MoE Knapsack vs Random",
        fontsize=15.0,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.942,
        "Solid line mean, shaded band ±1 std · orange = MoE knapsack, blue = random pruning",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.8, w_pad=1.3)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_moe_vs_random_training_loss.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def plot_round20_metrics(moe_rows, random_rows):
    if not moe_rows or not random_rows:
        return
    fig, axes = plt.subplots(2, 5, figsize=(20.0, 6.8))
    x = np.arange(len(BUDGETS), dtype=float)
    width = 0.34
    for row_idx, dataset in enumerate(DATASETS):
        for col_idx, (metric, metric_label) in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            random_means, random_stds = [], []
            moe_means, moe_stds = [], []
            for budget in BUDGETS:
                random = round20_value(random_rows, dataset, "random", budget, metric)
                moe = round20_value(moe_rows, dataset, MOE_METHOD, budget, metric)
                random_means.append(random[0] * 100.0 if random else np.nan)
                random_stds.append(random[1] * 100.0 if random else 0.0)
                moe_means.append(moe[0] * 100.0 if moe else np.nan)
                moe_stds.append(moe[1] * 100.0 if moe else 0.0)
            ax.bar(
                x - width / 2,
                random_means,
                width,
                yerr=random_stds,
                capsize=2.5,
                color=COLOR_RANDOM,
                edgecolor="#16527c",
                linewidth=0.6,
                label="Random",
            )
            ax.bar(
                x + width / 2,
                moe_means,
                width,
                yerr=moe_stds,
                capsize=2.5,
                color=COLOR_MOE,
                edgecolor="#8f4a05",
                linewidth=0.6,
                label="MoE raw T=8",
            )
            for budget_idx in range(len(BUDGETS)):
                if math.isfinite(moe_means[budget_idx]) and math.isfinite(random_means[budget_idx]):
                    delta = moe_means[budget_idx] - random_means[budget_idx]
                    top = max(
                        random_means[budget_idx] + random_stds[budget_idx],
                        moe_means[budget_idx] + moe_stds[budget_idx],
                    )
                    ax.text(
                        x[budget_idx],
                        top + 1.5,
                        f"{delta:+.1f}pp",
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
                ax.set_ylabel("Round 20 score (%)")
            ax.set_ylim(0, 108)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            style_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.905),
        fontsize=8.5,
        frameon=False,
    )
    fig.suptitle(
        "HAR and SleepEDF: Round-20 Metrics, MoE Knapsack vs Random",
        fontsize=15.0,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.94,
        "Bars: mean ± std over 3 seeds · labels show Δ(MoE−Random) in percentage points",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=1.8, w_pad=1.05)
    output = FIGURES_DIR / "HAR_SleepEDF_20r_moe_vs_random_round20_metrics.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    moe_rows = read_csv(MOE_SUMMARY)
    random_rows = read_csv(RANDOM_SUMMARY)
    random_loss_rows = read_csv(RANDOM_LOSS)
    moe_loss_rows = discover_moe_losses()
    plot_accuracy(moe_rows, random_rows)
    plot_loss(moe_loss_rows, random_loss_rows)
    plot_round20_metrics(moe_rows, random_rows)


if __name__ == "__main__":
    main()
