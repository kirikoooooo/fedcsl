#!/usr/bin/env python3
"""Aggregate the 30-dataset UEA heterogeneity screen (final-round test accuracy)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aggregate_har_scale_ablation import parse_log, summarize  # noqa: E402

DESC_RE = re.compile(r"ueahetero_(?P<dataset>.+)_a(?P<alpha>[0-9.]+)$")


def collect(paths):
    rows = {}
    for path in paths:
        try:
            record = parse_log(path)
        except (OSError, ValueError):
            continue
        match = DESC_RE.search(record.get("description", ""))
        if not match:
            continue
        key = (match.group("dataset"), float(match.group("alpha")))
        try:
            summary = summarize(record, 1)
        except ValueError:
            continue
        rows[key] = summary
    return rows


def fmt(value):
    return f"{value:.4f}" if value is not None else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "logs",
        nargs="*",
        default=[os.path.join(ROOT, "result/*/*ueahetero_*.txt")],
        help="Result-log files or globs (default: result/<dataset>/*ueahetero_*.txt)",
    )
    parser.add_argument("--md-out", default=os.path.join(ROOT, "task_logs/uea30_heterogeneity/summary.md"))
    parser.add_argument("--json-out", default=os.path.join(ROOT, "task_logs/uea30_heterogeneity/summary.json"))
    args = parser.parse_args()

    paths = []
    for pattern in args.logs:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    paths = list(dict.fromkeys(paths))
    cells = collect(paths)
    datasets = sorted({dataset for dataset, _ in cells})
    completed = []
    lines = [
        "# UEA30 heterogeneity screen (full FedCSL, final-round test)",
        "",
        "Protocol: K=10, seed=42, 20 rounds, batch=32, lr=0.01, 1 local epoch, SVM, "
        "early heterogeneity alpha=0.1 vs near-IID alpha=10.0.",
        "",
        "| Dataset | alpha=0.1 | alpha=10.0 | delta (0.1 - 10.0) | relative |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        low = cells.get((dataset, 0.1))
        high = cells.get((dataset, 10.0))
        if low is None or high is None:
            continue
        low_acc = low["last_test"]
        high_acc = high["last_test"]
        delta = low_acc - high_acc
        rel = delta / high_acc if high_acc else None
        rel_text = f"{rel:+.2%}" if rel is not None else "-"
        completed.append((dataset, low_acc, high_acc, delta, rel))
        lines.append(
            f"| {dataset} | {fmt(low_acc)} | {fmt(high_acc)} | {delta:+.4f} | {rel_text} |"
        )

    if completed:
        n = len(completed)
        mean_low = sum(x[1] for x in completed) / n
        mean_high = sum(x[2] for x in completed) / n
        mean_delta = sum(x[3] for x in completed) / n
        mean_abs = sum(abs(x[3]) for x in completed) / n
        wins = sum(x[3] > 0 for x in completed)
        losses = sum(x[3] < 0 for x in completed)
        ties = n - wins - losses
        lines += [
            "",
            "## Summary",
            "",
            f"- Completed datasets: {n}",
            f"- Mean alpha=0.1: {mean_low:.4f}",
            f"- Mean alpha=10.0: {mean_high:.4f}",
            f"- Mean delta (0.1 - 10.0): {mean_delta:+.4f}",
            f"- Mean absolute delta: {mean_abs:.4f}",
            f"- alpha=0.1 better / worse / tied: {wins} / {losses} / {ties}",
        ]

    markdown = "\n".join(lines) + "\n"
    print(markdown)
    with open(args.md_out, "w", encoding="utf-8") as handle:
        handle.write(markdown)
    with open(args.json_out, "w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "dataset": dataset,
                    "alpha_0.1": low_acc,
                    "alpha_10.0": high_acc,
                    "delta": delta,
                    "relative": rel,
                }
                for dataset, low_acc, high_acc, delta, rel in completed
            ],
            handle,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    main()
