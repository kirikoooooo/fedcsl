#!/usr/bin/env python3
"""Aggregate the SleepEDF alpha/client-count heterogeneity diagnostic."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aggregate_har_scale_ablation import parse_log, summarize  # noqa: E402


DESC_RE = re.compile(r"sleephetero_(?P<method>.+?)_k(?P<k>\d+)_a(?P<alpha>[0-9.]+)$")
METHOD_ORDER = {"fedavg": 0, "fedcsl": 1, "spilter_m2": 2}


def collect(paths, last_n):
    rows = []
    for path in paths:
        record = parse_log(path)
        desc = record.get("description", "")
        match = DESC_RE.search(desc)
        if not match:
            print(f"[skip] unexpected description: {desc} ({path})")
            continue
        summary = summarize(record, last_n)
        summary.update(
            method=match.group("method"),
            k=int(match.group("k")),
            alpha=float(match.group("alpha")),
        )
        rows.append(summary)
    return rows


def fmt(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "-"


def render(rows):
    cells = {(r["method"], r["k"], r["alpha"]): r for r in rows}
    methods = sorted({r["method"] for r in rows}, key=lambda m: (METHOD_ORDER.get(m, 99), m))
    alphas = sorted({r["alpha"] for r in rows})
    ks = sorted({r["k"] for r in rows})
    lines = [
        "# SleepEDF heterogeneity quick diagnostic",
        "",
        "Fixed stratified subset: train=10%, test=20%, seed=42; 20 rounds; last 10 eval rounds.",
        "",
        "## Alpha effect",
        "",
        "| Method | K | alpha=0.1 | alpha=10.0 | mean(0.1) - mean(10.0) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        for k in ks:
            low = cells.get((method, k, 0.1))
            high = cells.get((method, k, 10.0))
            if low is None or high is None:
                continue
            gap = low["test_mean"] - high["test_mean"]
            lines.append(
                f"| {method} | {k} | {fmt(low['test_mean'])} ± {fmt(low['test_std'])} | "
                f"{fmt(high['test_mean'])} ± {fmt(high['test_std'])} | {gap:+.4f} |"
            )

    lines += [
        "",
        "## Client-count effect",
        "",
        "| Method | alpha | K=10 | K=50 | mean(K=50) - mean(K=10) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        for alpha in alphas:
            k10 = cells.get((method, 10, alpha))
            k50 = cells.get((method, 50, alpha))
            if k10 is None or k50 is None:
                continue
            gap = k50["test_mean"] - k10["test_mean"]
            lines.append(
                f"| {method} | {alpha:g} | {fmt(k10['test_mean'])} ± {fmt(k10['test_std'])} | "
                f"{fmt(k50['test_mean'])} ± {fmt(k50['test_std'])} | {gap:+.4f} |"
            )

    lines += [
        "",
        "## All runs",
        "",
        "| Method | K | alpha | test mean ± std | window | path |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in sorted(rows, key=lambda r: (METHOD_ORDER.get(r["method"], 99), r["k"], r["alpha"])):
        lines.append(
            f"| {row['method']} | {row['k']} | {row['alpha']:g} | "
            f"{fmt(row['test_mean'])} ± {fmt(row['test_std'])} | "
            f"{row['window_rounds'][0]}–{row['window_rounds'][1]} | {row['path']} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--last-n", type=int, default=10)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args()

    paths = []
    for pattern in args.logs:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    paths = list(dict.fromkeys(paths))
    rows = collect(paths, args.last_n)
    markdown = render(rows)
    print(markdown)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, ensure_ascii=False)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as handle:
            handle.write(markdown)


if __name__ == "__main__":
    main()
