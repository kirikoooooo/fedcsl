#!/usr/bin/env python3
"""Summarize controllable covariate-shift runs with paired clean deltas."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "task_logs/covariate_shift_mi"


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if not len(arr):
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def _severity(row: Dict[str, Any]) -> str:
    scheme = str(row.get("scheme", "")).lower()
    if scheme == "none":
        return "default"
    knobs = []
    for key, default, tag in (
        ("time_delta", 0.25, "td"),
        ("gain_amp", 0.5, "ga"),
        ("offset_amp", 0.2, "oa"),
        ("lowpass_sigma", 1.5, "lp"),
    ):
        if tag == "td" and scheme not in {"time", "composite"}:
            continue
        if tag in {"ga", "oa", "lp"} and scheme not in {"sensor", "composite"}:
            continue
        value = float(row.get(key, default))
        if abs(value - default) > 1e-9:
            knobs.append(f"{tag}{value:g}")
    return "_".join(knobs) if knobs else "default"


WIDE_CELLS = [
    ("clean_iid", "Clean"),
    ("cov_sensor_a0.01", "α=0.01"),
    ("cov_sensor_a0.1", "α=0.1"),
    ("cov_sensor_a0.5", "α=0.5"),
    ("cov_sensor_a1", "α=1"),
    ("cov_sensor_a10", "α=10"),
]

DATASET_ORDER = [
    "Epilepsy-TSTCC",
    "HAR",
    "LSST",
    "SpokenArabicDigits",
    "FaceDetection",
    "AtrialFibrillation",
    "ERing",
    "Handwriting",
    "ArticularyWordRecognition",
    "JapaneseVowels",
    "Libras",
]


def _wide_rows(rows: Sequence[Dict[str, Any]], datasets: Sequence[str] | None = None) -> List[Dict[str, Any]]:
    allowed = set(datasets) if datasets is not None else None
    cells = {name for name, _ in WIDE_CELLS}
    selected = []
    for row in rows:
        if allowed is not None and row["dataset"] not in allowed:
            continue
        if abs(float(row.get("selection_ratio", 1.0)) - 0.3) > 1e-9:
            continue
        if row["name"] not in cells:
            continue
        if row["name"] != "clean_iid" and _severity(row) != "ga0.8_oa0.4_lp3":
            continue
        selected.append(row)
    return selected


def wide_tables_markdown(rows: Sequence[Dict[str, Any]], datasets: Sequence[str] | None = None) -> str:
    selected = _wide_rows(rows, datasets)
    by_key = {(row["dataset"], row["name"], int(row["seed"])): float(row["best_acc"]) for row in selected}
    datasets_present = {row["dataset"] for row in selected}
    order = {name: index for index, name in enumerate(DATASET_ORDER)}
    ordered_datasets = sorted(datasets_present, key=lambda name: (order.get(name, len(order)), name))

    def fmt_mean_std(values: Sequence[float]) -> str:
        mean, std = _mean_std(values)
        if not math.isfinite(mean):
            return "—"
        return f"{mean:.4f}±{std:.4f}"

    def fmt_delta(values: Sequence[float]) -> str:
        mean, std = _mean_std(values)
        if not math.isfinite(mean):
            return "—"
        return f"{mean:+.4f}±{std:.4f}"

    lines = [
        "# Covariate-shift wide tables",
        "",
        "Protocol: strong sensor shift `ga0.8_oa0.4_lp3`, 30% uniform participation, 5 rounds, 5 local epochs, seeds 42/43/44.",
        "Accuracy cells are mean±sample std across seeds. Delta tables are paired by dataset and seed; negative means degradation.",
        "",
        "## Accuracy",
        "",
        "| Dataset | " + " | ".join(label for _, label in WIDE_CELLS) + " |",
        "|---|" + "---:|" * len(WIDE_CELLS),
    ]
    for dataset in ordered_datasets:
        values = []
        for cell, _ in WIDE_CELLS:
            accs = [by_key[(dataset, cell, seed)] for seed in (42, 43, 44) if (dataset, cell, seed) in by_key]
            values.append(fmt_mean_std(accs))
        lines.append(f"| {dataset} | " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Paired change vs clean",
        "",
        "| Dataset | " + " | ".join(label for (_, label) in WIDE_CELLS[1:]) + " |",
        "|---|" + "---:|" * (len(WIDE_CELLS) - 1),
    ])
    for dataset in ordered_datasets:
        values = []
        for cell, _ in WIDE_CELLS[1:]:
            deltas = [
                by_key[(dataset, cell, seed)] - by_key[(dataset, "clean_iid", seed)]
                for seed in (42, 43, 44)
                if (dataset, cell, seed) in by_key and (dataset, "clean_iid", seed) in by_key
            ]
            values.append(fmt_delta(deltas))
        lines.append(f"| {dataset} | " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Paired change vs global α=10",
        "",
        "| Dataset | " + " | ".join(label for (_, label) in WIDE_CELLS[1:-1]) + " |",
        "|---|" + "---:|" * (len(WIDE_CELLS) - 2),
    ])
    for dataset in ordered_datasets:
        values = []
        for cell, _ in WIDE_CELLS[1:-1]:
            deltas = [
                by_key[(dataset, cell, seed)] - by_key[(dataset, "cov_sensor_a10", seed)]
                for seed in (42, 43, 44)
                if (dataset, cell, seed) in by_key and (dataset, "cov_sensor_a10", seed) in by_key
            ]
            values.append(fmt_delta(deltas))
        lines.append(f"| {dataset} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = []
    for path in sorted((OUT_DIR / "runs").glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("complete"):
            rows.append(row)
    clean = {
        (r["dataset"], float(r.get("selection_ratio", 1.0)), int(r["seed"])): float(r["best_acc"])
        for r in rows
        if r["name"] == "clean_iid"
    }

    grouped: Dict[tuple[str, float, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (row["dataset"], float(row.get("selection_ratio", 1.0)), row["name"], _severity(row))
        ].append(row)

    aggregate: List[Dict[str, Any]] = []
    for (dataset, ratio, cell, severity), group in sorted(grouped.items()):
        accs = [float(r["best_acc"]) for r in group]
        deltas = []
        for row in group:
            base = clean.get((dataset, ratio, int(row["seed"])))
            if base is not None:
                deltas.append(float(row["best_acc"]) - base)
        mean_acc, std_acc = _mean_std(accs)
        mean_delta, std_delta = _mean_std(deltas) if deltas else (float("nan"), float("nan"))
        label_nmis = [float(r.get("meta", {}).get("label_client_nmi", math.nan)) for r in group]
        bin_nmis = [float(r.get("meta", {}).get("bin_client_nmi", math.nan)) for r in group]
        aggregate.append({
            "dataset": dataset,
            "selection_ratio": ratio,
            "cell": cell,
            "severity": severity,
            "n": len(group),
            "acc_mean": mean_acc,
            "acc_std": std_acc,
            "delta_clean_mean": mean_delta,
            "delta_clean_std": std_delta,
            "label_nmi_mean": float(np.nanmean(label_nmis)) if label_nmis else math.nan,
            "bin_nmi_mean": float(np.nanmean(bin_nmis)) if bin_nmis else math.nan,
        })

    by_key_seed = {
        (r["dataset"], float(r.get("selection_ratio", 1.0)), r["name"], _severity(r), int(r["seed"])): float(r["best_acc"])
        for r in rows
    }
    for row in aggregate:
        row["delta_vs_global"] = math.nan
        row["delta_vs_global_std"] = math.nan
        row["n_global_pairs"] = 0
        control = re.sub(r"_a[0-9.]+$", "_a10", str(row["cell"]))
        if row["cell"].startswith("cov_") and control != row["cell"]:
            seeds = sorted(
                {
                    seed
                    for (dataset, ratio, cell, severity, seed) in by_key_seed
                    if dataset == row["dataset"]
                    and ratio == row["selection_ratio"]
                    and cell == row["cell"]
                    and severity == row["severity"]
                }
                & {
                    seed
                    for (dataset, ratio, cell, severity, seed) in by_key_seed
                    if dataset == row["dataset"]
                    and ratio == row["selection_ratio"]
                    and cell == control
                    and severity == row["severity"]
                }
            )
            paired = [
                by_key_seed[(row["dataset"], row["selection_ratio"], row["cell"], row["severity"], seed)]
                - by_key_seed[(row["dataset"], row["selection_ratio"], control, row["severity"], seed)]
                for seed in seeds
            ]
            if paired:
                row["delta_vs_global"], row["delta_vs_global_std"] = _mean_std(paired)
                row["n_global_pairs"] = len(paired)

    fields = [
        "dataset", "selection_ratio", "cell", "severity", "n", "acc_mean", "acc_std",
        "delta_clean_mean", "delta_clean_std", "delta_vs_global",
        "delta_vs_global_std", "n_global_pairs",
        "label_nmi_mean", "bin_nmi_mean",
    ]
    with (OUT_DIR / "cell_aggregate.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(aggregate)

    lines = [
        "# Covariate-shift result analysis",
        "",
        "Delta is paired by dataset/participation/seed against `clean_iid`.",
        "A negative delta means lower clean-test accuracy. `delta_vs_global`",
        "compares each client-concentrated cell (`alpha=0.1`, `alpha=1`) with the",
        "same transform whose nuisance marginal is global (`alpha=10`).",
        "",
        "| Dataset | Participation | Cell | Severity | n | Acc mean±std | Δ clean | Δ vs global α=10 | Label NMI | Bin NMI |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        def fmt(value: float) -> str:
            return "—" if not math.isfinite(value) else f"{value:+.4f}"
        global_delta = fmt(row["delta_vs_global"])
        if math.isfinite(row["delta_vs_global"]) and row["n_global_pairs"] > 1:
            global_delta += f"±{row['delta_vs_global_std']:.4f} (n={row['n_global_pairs']})"
        lines.append(
            f"| {row['dataset']} | {row['selection_ratio']:g} | {row['cell']} | {row['severity']} | "
            f"{row['n']} | "
            f"{row['acc_mean']:.4f}±{row['acc_std']:.4f} | {fmt(row['delta_clean_mean'])} | "
            f"{global_delta} | {row['label_nmi_mean']:.4f} | "
            f"{row['bin_nmi_mean']:.4f} |"
        )

    lines.extend([
        "",
        "## Seed-level rows",
        "",
        "| Dataset | Participation | Cell | Severity | Seed | Acc | Label NMI | Bin NMI |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ])
    for row in sorted(rows, key=lambda r: (r["dataset"], float(r.get("selection_ratio", 1.0)), r["name"], r["seed"])):
        meta = row.get("meta", {}) or {}
        lines.append(
            f"| {row['dataset']} | {float(row.get('selection_ratio', 1.0)):g} | {row['name']} | "
            f"{_severity(row)} | "
            f"{row['seed']} | {float(row['best_acc']):.4f} | "
            f"{float(meta.get('label_client_nmi', math.nan)):.4f} | "
            f"{float(meta.get('bin_client_nmi', math.nan)):.4f} |"
        )
    (OUT_DIR / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "wide_tables.md").write_text(wide_tables_markdown(rows), encoding="utf-8")
    print(
        f"wrote {OUT_DIR / 'analysis.md'}, {OUT_DIR / 'cell_aggregate.csv'}, "
        f"and {OUT_DIR / 'wide_tables.md'}"
    )


if __name__ == "__main__":
    main()
