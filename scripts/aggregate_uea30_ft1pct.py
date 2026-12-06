#!/usr/bin/env python3
"""Aggregate the UEA30 1%-label downstream heterogeneity screen.

The output is deliberately paired with the full-label 20-round screen so the
same alpha contrast can be compared under two label budgets without any manual
table stitching.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aggregate_har_scale_ablation import extract_description  # noqa: E402


FEDCSL_DESC_RE = re.compile(r"uea30ft1_(?P<dataset>.+)_a(?P<alpha>[0-9.]+)$")
FEDAVG_DESC_RE = re.compile(r"uea30fedavg1_(?P<dataset>.+)_a(?P<alpha>[0-9.]+)$")
FT_RE = re.compile(
    r"^\s*(?P<ratio>[0-9.]+)%\s*\|\s*(?P<accs>.*?)\|\s*"
    r"(?P<mean>[-+0-9.eE]+)\s*±\s*(?P<std>[-+0-9.eE]+)\s*$"
)
ARGV_RE = re.compile(r"^argv:\s*(?P<value>.+)$")


def parse_ft(path: str):
    description = None
    result = None
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = ARGV_RE.search(line.strip())
            if match:
                description = extract_description(match.group("value"), path)
                continue
            match = FT_RE.match(line.rstrip("\n"))
            if match and abs(float(match.group("ratio")) - 1.0) < 1e-9:
                accs = [
                    float(v) for v in re.findall(r"[-+0-9.eE]+", match.group("accs"))
                    if v.strip()
                ]
                result = {
                    "mean": float(match.group("mean")),
                    "std": float(match.group("std")),
                    "per_seed": accs,
                }
    return description, result


def collect(paths, desc_re):
    rows = {}
    for path in paths:
        try:
            description, result = parse_ft(path)
        except OSError:
            continue
        if not description or result is None:
            continue
        match = desc_re.search(description)
        if not match:
            continue
        rows[(match.group("dataset"), float(match.group("alpha")))] = {
            **result,
            "path": path,
        }
    return rows


def fmt(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "-"


def load_full_summary(path):
    """Load the full-label aggregate emitted by aggregate_uea30_heterogeneity.py."""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return {row["dataset"]: row for row in rows if "dataset" in row}


def build_paired(cells):
    completed = []
    for dataset in sorted({dataset for dataset, _ in cells}):
        low = cells.get((dataset, 0.1))
        high = cells.get((dataset, 10.0))
        if low is None or high is None:
            continue
        delta = low["mean"] - high["mean"]
        rel = delta / high["mean"] if high["mean"] else None
        completed.append({
            "dataset": dataset,
            "low": low,
            "high": high,
            "delta": delta,
            "relative": rel,
        })
    return completed


def summarize_paired(completed):
    n = len(completed)
    mean_low = sum(row["low"]["mean"] for row in completed) / n
    mean_high = sum(row["high"]["mean"] for row in completed) / n
    mean_delta = sum(row["delta"] for row in completed) / n
    mean_abs = sum(abs(row["delta"]) for row in completed) / n
    wins = sum(row["delta"] > 0 for row in completed)
    losses = sum(row["delta"] < 0 for row in completed)
    ties = n - wins - losses
    return {
        "n": n,
        "mean_low": mean_low,
        "mean_high": mean_high,
        "mean_delta": mean_delta,
        "mean_abs": mean_abs,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def write_current_results(fedcsl_cells, fedavg_cells):
    """Write one consolidated table for the currently available 1% results."""
    datasets = sorted(set(dataset for dataset, _ in fedcsl_cells) |
                      set(dataset for dataset, _ in fedavg_cells))
    rows = []
    for dataset in datasets:
        csl_low = fedcsl_cells.get((dataset, 0.1))
        csl_high = fedcsl_cells.get((dataset, 10.0))
        avg_low = fedavg_cells.get((dataset, 0.1))
        avg_high = fedavg_cells.get((dataset, 10.0))
        paired = all(v is not None for v in (csl_low, csl_high, avg_low, avg_high))
        if paired:
            csl_delta = csl_low["mean"] - csl_high["mean"]
            avg_delta = avg_low["mean"] - avg_high["mean"]
            sensitivity = 0.5 * (abs(csl_delta) + abs(avg_delta))
            gap = ((csl_low["mean"] + csl_high["mean"]) -
                   (avg_low["mean"] + avg_high["mean"])) / 2.0
            status = "complete"
        else:
            csl_delta = (
                csl_low["mean"] - csl_high["mean"]
                if csl_low is not None and csl_high is not None else None
            )
            avg_delta = (
                avg_low["mean"] - avg_high["mean"]
                if avg_low is not None and avg_high is not None else None
            )
            sensitivity = None
            gap = None
            if csl_low is not None and csl_high is not None:
                status = "waiting FedAvg baseline"
            elif avg_low is not None and avg_high is not None:
                status = "waiting FedCSL result"
            else:
                status = "partial cells"
        rows.append({
            "dataset": dataset,
            "status": status,
            "sensitivity": sensitivity,
            "fedcsl_delta": csl_delta,
            "fedavg_delta": avg_delta,
            "fedcsl_minus_fedavg": gap,
            "fedcsl_alpha_0.1": csl_low["mean"] if csl_low else None,
            "fedcsl_alpha_10.0": csl_high["mean"] if csl_high else None,
            "fedavg_alpha_0.1": avg_low["mean"] if avg_low else None,
            "fedavg_alpha_10.0": avg_high["mean"] if avg_high else None,
            "csl_low_done": csl_low is not None,
            "csl_high_done": csl_high is not None,
            "avg_low_done": avg_low is not None,
            "avg_high_done": avg_high is not None,
        })
    rows.sort(key=lambda row: (
        row["status"] != "complete",
        -(row["sensitivity"] if row["sensitivity"] is not None else -1.0),
        row["dataset"],
    ))
    rank = 0
    for row in rows:
        if row["status"] == "complete":
            rank += 1
            row["sensitivity_rank"] = rank
        else:
            row["sensitivity_rank"] = None

    def number(value):
        return f"{value:.4f}" if value is not None else "-"

    complete = sum(row["status"] == "complete" for row in rows)
    lines = [
        "# UEA30 1% current results",
        "",
        f"Updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        f"Paired completed datasets: {complete}. Incomplete datasets remain in the table with '-'.",
        "Sensitivity is the mean of |FedAvg delta| and |FedCSL delta|, where delta is "
        "alpha=0.1 minus alpha=10.0.",
        "",
        "| Rank | Status | Dataset | FedAvg a=.1 | FedAvg a=10 | FedAvg delta | FedCSL a=.1 | FedCSL a=10 | FedCSL delta | FedCSL - FedAvg | Sensitivity |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sensitivity_rank'] or '-'} | {row['status']} | {row['dataset']} | "
            f"{number(row['fedavg_alpha_0.1'])} | {number(row['fedavg_alpha_10.0'])} | "
            f"{number(row['fedavg_delta'])} | {number(row['fedcsl_alpha_0.1'])} | "
            f"{number(row['fedcsl_alpha_10.0'])} | {number(row['fedcsl_delta'])} | "
            f"{number(row['fedcsl_minus_fedavg'])} | {number(row['sensitivity'])} |"
        )
    out_md = os.path.join(ROOT, "task_logs/uea30_ft1pct/current_results.md")
    out_json = os.path.join(ROOT, "task_logs/uea30_ft1pct/current_results.json")
    with open(out_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "logs",
        nargs="*",
        default=[
            os.path.join(ROOT, "result/*/*uea30ft1_*.txt"),
            os.path.join(ROOT, "result/*/*uea30fedavg1_*.txt"),
        ],
        help="Result-log files or globs (default: FedCSL and FedAvg 1% result logs)",
    )
    parser.add_argument("--md-out", default=os.path.join(ROOT, "task_logs/uea30_ft1pct/summary.md"))
    parser.add_argument("--json-out", default=os.path.join(ROOT, "task_logs/uea30_ft1pct/summary.json"))
    parser.add_argument(
        "--full-summary",
        default=os.path.join(ROOT, "task_logs/uea30_heterogeneity/summary.json"),
        help="Full-label summary.json from aggregate_uea30_heterogeneity.py",
    )
    args = parser.parse_args()

    paths = []
    for pattern in args.logs:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    paths = list(dict.fromkeys(paths))
    fedcsl_cells = collect(paths, FEDCSL_DESC_RE)
    fedavg_cells = collect(paths, FEDAVG_DESC_RE)
    full = load_full_summary(args.full_summary)
    completed = build_paired(fedcsl_cells)
    fedavg_completed = build_paired(fedavg_cells)

    has_full = bool(full) and all(row["dataset"] in full for row in completed)
    if has_full:
        lines = [
            "# UEA30 heterogeneity: full labels vs 1% downstream labels",
            "",
            "Full-label protocol: final-round test accuracy from the 20-round full-FedCSL screen "
            "(SVM on all labels). 1%-label protocol: the same final-round encoder, frozen, with a "
            "class-stratified 1% training subset and a linear head (3 sampling seeds). Full test set "
            "in both rows. Delta is always alpha=0.1 minus alpha=10.0; amplification is "
            "|delta_1%| / |delta_full|.",
            "",
            "| Dataset | Full a=0.1 | Full a=10.0 | Full delta | 1% a=0.1 | 1% a=10.0 | 1% delta | Amplification |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in completed:
            full_row = full[row["dataset"]]
            full_delta = float(full_row["delta"])
            amp = abs(row["delta"]) / abs(full_delta) if abs(full_delta) > 1e-12 else None
            row["full"] = full_row
            row["amplification"] = amp
            amp_text = f"{amp:.2f}x" if amp is not None else "-"
            lines.append(
                f"| {row['dataset']} | {fmt(full_row['alpha_0.1'])} | "
                f"{fmt(full_row['alpha_10.0'])} | {full_delta:+.4f} | "
                f"{fmt(row['low']['mean'])} ± {fmt(row['low']['std'])} | "
                f"{fmt(row['high']['mean'])} ± {fmt(row['high']['std'])} | "
                f"{row['delta']:+.4f} | {amp_text} |"
            )
    else:
        lines = [
            "# UEA30 heterogeneity with 1% downstream labels",
            "",
            "Protocol: final-round model from the 20-round full-FedCSL screen; frozen encoder + "
            "linear head; class-stratified 1% training subset; 3 sampling seeds; full test set.",
            "",
            "| Dataset | alpha=0.1 | alpha=10.0 | delta (0.1 - 10.0) | relative |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in completed:
            rel = row["relative"]
            rel_text = f"{rel:+.2%}" if rel is not None else "-"
            lines.append(
                f"| {row['dataset']} | {fmt(row['low']['mean'])} ± {fmt(row['low']['std'])} | "
                f"{fmt(row['high']['mean'])} ± {fmt(row['high']['std'])} | "
                f"{row['delta']:+.4f} | {rel_text} |"
            )

    if completed:
        stats = summarize_paired(completed)
        lines += [
            "",
            "## 1% summary",
            "",
            f"- Completed datasets: {stats['n']}",
            f"- Mean alpha=0.1: {stats['mean_low']:.4f}",
            f"- Mean alpha=10.0: {stats['mean_high']:.4f}",
            f"- Mean delta (0.1 - 10.0): {stats['mean_delta']:+.4f}",
            f"- Mean absolute delta: {stats['mean_abs']:.4f}",
            f"- alpha=0.1 better / worse / tied: {stats['wins']} / {stats['losses']} / {stats['ties']}",
        ]
        if has_full:
            shared = [row for row in completed if row["dataset"] in full]
            full_deltas = [float(full[row["dataset"]]["delta"]) for row in shared]
            lines += [
                "",
                "## Paired comparison",
                "",
                f"- Full-label mean absolute delta: {sum(abs(v) for v in full_deltas) / len(full_deltas):.4f}",
                f"- 1%-label mean absolute delta: {sum(abs(row['delta']) for row in shared) / len(shared):.4f}",
                f"- Mean absolute-delta ratio: "
                f"{(sum(abs(row['delta']) for row in shared) / len(shared)) / (sum(abs(v) for v in full_deltas) / len(full_deltas)):.2f}x",
            ]

    if fedavg_completed:
        avg_stats = summarize_paired(fedavg_completed)
        lines += [
            "",
            "## FedAvg 1% baseline",
            "",
            "Protocol: 20-round FedAvg pretraining, then the same frozen-encoder + class-stratified "
            "1% linear-head evaluation (3 sampling seeds, full test set). Delta is alpha=0.1 minus "
            "alpha=10.0.",
            "",
            "| Dataset | FedAvg a=0.1 | FedAvg a=10.0 | FedAvg delta |",
            "|---|---:|---:|---:|",
        ]
        for row in fedavg_completed:
            lines.append(
                f"| {row['dataset']} | {fmt(row['low']['mean'])} ± {fmt(row['low']['std'])} | "
                f"{fmt(row['high']['mean'])} ± {fmt(row['high']['std'])} | "
                f"{row['delta']:+.4f} |"
            )
        lines += [
            "",
            "### FedAvg 1% summary",
            "",
            f"- Completed datasets: {avg_stats['n']}",
            f"- Mean alpha=0.1: {avg_stats['mean_low']:.4f}",
            f"- Mean alpha=10.0: {avg_stats['mean_high']:.4f}",
            f"- Mean delta (0.1 - 10.0): {avg_stats['mean_delta']:+.4f}",
            f"- Mean absolute delta: {avg_stats['mean_abs']:.4f}",
            f"- alpha=0.1 better / worse / tied: "
            f"{avg_stats['wins']} / {avg_stats['losses']} / {avg_stats['ties']}",
        ]
        fedcsl_by_dataset = {row["dataset"]: row for row in completed}
        shared = [
            row for row in fedavg_completed if row["dataset"] in fedcsl_by_dataset
        ]
        if shared:
            fedavg_mean = sum(
                (row["low"]["mean"] + row["high"]["mean"]) / 2.0 for row in shared
            ) / len(shared)
            fedcsl_mean = sum(
                (fedcsl_by_dataset[row["dataset"]]["low"]["mean"]
                 + fedcsl_by_dataset[row["dataset"]]["high"]["mean"]) / 2.0
                for row in shared
            ) / len(shared)
            fedcsl_wins = sum(
                (fedcsl_by_dataset[row["dataset"]]["low"]["mean"]
                 + fedcsl_by_dataset[row["dataset"]]["high"]["mean"]) / 2.0
                > (row["low"]["mean"] + row["high"]["mean"]) / 2.0
                for row in shared
            )
            lines += [
                "",
                "## FedAvg vs FedCSL 1% baseline (shared datasets)",
                "",
                f"- Shared datasets: {len(shared)}",
                f"- FedAvg mean accuracy (average of the two alphas): {fedavg_mean:.4f}",
                f"- FedCSL mean accuracy (average of the two alphas): {fedcsl_mean:.4f}",
                f"- FedCSL - FedAvg: {fedcsl_mean - fedavg_mean:+.4f}",
                f"- FedCSL better / equal / worse: "
                f"{fedcsl_wins} / {len(shared) - fedcsl_wins - sum((fedcsl_by_dataset[row['dataset']]['low']['mean'] + fedcsl_by_dataset[row['dataset']]['high']['mean']) / 2.0 < (row['low']['mean'] + row['high']['mean']) / 2.0 for row in shared)} / "
                f"{sum((fedcsl_by_dataset[row['dataset']]['low']['mean'] + fedcsl_by_dataset[row['dataset']]['high']['mean']) / 2.0 < (row['low']['mean'] + row['high']['mean']) / 2.0 for row in shared)}",
                "",
                "| Dataset | FedAvg a=0.1 | FedAvg a=10.0 | FedAvg delta | FedCSL a=0.1 | FedCSL a=10.0 | FedCSL delta | FedCSL - FedAvg |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for avg_row in shared:
                csl_row = fedcsl_by_dataset[avg_row["dataset"]]
                avg_mean = (avg_row["low"]["mean"] + avg_row["high"]["mean"]) / 2.0
                csl_mean = (csl_row["low"]["mean"] + csl_row["high"]["mean"]) / 2.0
                lines.append(
                    f"| {avg_row['dataset']} | {fmt(avg_row['low']['mean'])} | "
                    f"{fmt(avg_row['high']['mean'])} | {avg_row['delta']:+.4f} | "
                    f"{fmt(csl_row['low']['mean'])} | {fmt(csl_row['high']['mean'])} | "
                    f"{csl_row['delta']:+.4f} | {csl_mean - avg_mean:+.4f} |"
                )

    markdown = "\n".join(lines) + "\n"
    print(markdown)
    with open(args.md_out, "w", encoding="utf-8") as handle:
        handle.write(markdown)
    fedavg_json_out = os.path.join(os.path.dirname(args.md_out), "summary_fedavg.json")
    with open(fedavg_json_out, "w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "dataset": row["dataset"],
                    "alpha_0.1_mean": row["low"]["mean"],
                    "alpha_0.1_std": row["low"]["std"],
                    "alpha_10.0_mean": row["high"]["mean"],
                    "alpha_10.0_std": row["high"]["std"],
                    "delta": row["delta"],
                    "relative": row["relative"],
                    "alpha_0.1_per_seed": row["low"]["per_seed"],
                    "alpha_10.0_per_seed": row["high"]["per_seed"],
                    "alpha_0.1_path": row["low"]["path"],
                    "alpha_10.0_path": row["high"]["path"],
                }
                for row in fedavg_completed
            ],
            handle,
            indent=2,
            ensure_ascii=False,
        )

    with open(args.json_out, "w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "dataset": row["dataset"],
                    "alpha_0.1_mean": row["low"]["mean"],
                    "alpha_0.1_std": row["low"]["std"],
                    "alpha_10.0_mean": row["high"]["mean"],
                    "alpha_10.0_std": row["high"]["std"],
                    "delta": row["delta"],
                    "relative": row["relative"],
                    "alpha_0.1_per_seed": row["low"]["per_seed"],
                    "alpha_10.0_per_seed": row["high"]["per_seed"],
                    "alpha_0.1_path": row["low"]["path"],
                    "alpha_10.0_path": row["high"]["path"],
                    "full_alpha_0.1": row.get("full", {}).get("alpha_0.1"),
                    "full_alpha_10.0": row.get("full", {}).get("alpha_10.0"),
                    "full_delta": row.get("full", {}).get("delta"),
                    "amplification": row.get("amplification"),
                }
                for row in completed
            ],
            handle,
            indent=2,
            ensure_ascii=False,
        )
    write_current_results(fedcsl_cells, fedavg_cells)


if __name__ == "__main__":
    main()
