#!/usr/bin/env python3
"""Aggregate HAR FedCSL scale-ablation logs using last-N test-SVM rounds."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
from typing import Dict, List


EVAL_RE = re.compile(
    r"dataset:\s*(?P<dataset>\S*?)round:(?P<round>\d+).*?"
    r"testACC:(?P<test>[-+0-9.eE]+).*?trainACC:(?P<train>[-+0-9.eE]+)"
)
TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s.*?"
    r"eval=(?P<eval>[-+0-9.eE]+)s.*?total=(?P<total>[-+0-9.eE]+)s"
)
LOSS_RE = re.compile(r"\b(?P<key>[A-Za-z_]+):(?P<value>[-+0-9.eE]+)")
WEIGHTS_RE = re.compile(r"effective_loss_weights:\s*(?P<value>.+)$")
ARGV_RE = re.compile(r"^argv:\s*(?P<value>.+)$")
ROUNDS_RE = re.compile(r"^round num:\s*(?P<value>\d+)$")


def parse_log(path: str) -> Dict:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    rounds: List[Dict] = []
    timings: Dict[int, Dict] = {}
    metadata = {"path": path}
    for line in lines:
        stripped = line.strip()
        match = EVAL_RE.search(stripped)
        if match:
            losses = {}
            for item in LOSS_RE.finditer(stripped[match.end():]):
                key = item.group("key")
                if key in {"avg_loss", "testACC", "trainACC"}:
                    try:
                        losses[key] = float(item.group("value"))
                    except ValueError:
                        pass
                    continue
                if key in {"total", "base", "structure", "joint", "scale",
                           "scale_local", "scale_global", "cca", "sdl",
                           "proximal", "moon"}:
                    try:
                        losses[key] = float(item.group("value"))
                    except ValueError:
                        pass
            rounds.append({
                "round": int(match.group("round")),
                "test": float(match.group("test")),
                "train": float(match.group("train")),
                "losses": losses,
            })
            continue

        match = TIMING_RE.search(stripped)
        if match:
            timings[int(match.group("round"))] = {
                "train_sec": float(match.group("train")),
                "eval_sec": float(match.group("eval")),
                "total_sec": float(match.group("total")),
            }
            continue

        match = WEIGHTS_RE.search(stripped)
        if match:
            metadata["loss_weights"] = match.group("value").strip()
            continue
        match = ARGV_RE.search(stripped)
        if match:
            metadata["argv"] = match.group("value").strip()
            continue
        match = ROUNDS_RE.search(stripped)
        if match:
            metadata["num_rounds"] = int(match.group("value"))

    rounds.sort(key=lambda item: item["round"])
    metadata["rounds"] = rounds
    metadata["timings"] = timings
    metadata["description"] = extract_description(metadata.get("argv", ""), path)
    return metadata


def extract_description(argv: str, path: str) -> str:
    match = re.search(r"--description\s+(\S+)", argv)
    if match:
        return match.group(1)
    basename = os.path.basename(path)
    match = re.search(r"alphadir[-+0-9.]+_(.+?)_?\.txt$", basename)
    return match.group(1) if match else os.path.splitext(basename)[0]


def summarize(record: Dict, last_n: int) -> Dict:
    rounds = record["rounds"]
    if not rounds:
        raise ValueError(f"No evaluation rows found in {record['path']}")
    tail = rounds[-last_n:] if last_n > 0 else rounds
    tests = [row["test"] for row in tail]
    summary = {
        "description": record["description"],
        "path": record["path"],
        "n_eval_rounds": len(rounds),
        "window_rounds": [tail[0]["round"], tail[-1]["round"]],
        "last_n": len(tail),
        "test_mean": statistics.mean(tests),
        "test_std": statistics.stdev(tests) if len(tests) > 1 else 0.0,
        "test_min": min(tests),
        "test_max": max(tests),
        "last_test": tests[-1],
        "train_mean": statistics.mean(row["train"] for row in tail),
        "loss_weights": record.get("loss_weights", ""),
    }
    loss_keys = ["total", "base", "structure", "joint", "scale",
                 "scale_local", "scale_global", "cca", "sdl"]
    for key in loss_keys:
        values = [row["losses"][key] for row in tail if key in row["losses"]]
        summary[f"loss_{key}_mean"] = statistics.mean(values) if values else None
    times = [record["timings"][row["round"]]["total_sec"]
             for row in tail if row["round"] in record["timings"]]
    summary["round_total_sec_mean"] = statistics.mean(times) if times else None
    return summary


def fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def to_markdown(rows: List[Dict], last_n: int) -> str:
    lines = [
        f"# HAR scale-loss aggregation (last {last_n} evaluated rounds)",
        "",
        "| run | test mean ± std | min | max | last | base | joint | scale | scale-local | scale-global |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: item["test_mean"], reverse=True):
        lines.append(
            "| {desc} | {mean} ± {std} | {minv} | {maxv} | {last} | {base} | {joint} | "
            "{scale} | {sl} | {sg} |".format(
                desc=row["description"],
                mean=fmt(row["test_mean"]),
                std=fmt(row["test_std"]),
                minv=fmt(row["test_min"]),
                maxv=fmt(row["test_max"]),
                last=fmt(row["last_test"]),
                base=fmt(row.get("loss_base_mean")),
                joint=fmt(row.get("loss_joint_mean")),
                scale=fmt(row.get("loss_scale_mean")),
                sl=fmt(row.get("loss_scale_local_mean")),
                sg=fmt(row.get("loss_scale_global_mean")),
            )
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="Log paths or glob patterns")
    parser.add_argument("--last-n", type=int, default=10)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args()

    paths = []
    for pattern in args.logs:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    paths = list(dict.fromkeys(paths))

    rows = []
    for path in paths:
        if not os.path.isfile(path):
            print(f"[skip] missing log: {path}")
            continue
        record = parse_log(path)
        try:
            rows.append(summarize(record, args.last_n))
        except ValueError as exc:
            print(f"[skip] {exc}")

    rows.sort(key=lambda item: item["test_mean"], reverse=True)
    markdown = to_markdown(rows, args.last_n)
    print(markdown)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, ensure_ascii=False)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as handle:
            handle.write(markdown)


if __name__ == "__main__":
    main()
