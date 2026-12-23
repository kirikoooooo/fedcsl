#!/usr/bin/env python3
"""Quantify 1%-label probe noise against the alpha contrast.

The UEA30 1% table has three class-stratified probe-sampling seeds per alpha.
Small datasets therefore have only a handful of labels per seed.  This script
reports both the unpaired gap and a paired-by-seed gap, so a flat mean cannot
be mistaken for evidence that heterogeneity has no effect.
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "task_logs/uea30_ft1pct/summary_fedavg.json"
OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_r_1pct_noise"


def main() -> None:
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    paired = []
    all_deltas = []
    within_stds = []
    for row in rows:
        low = [float(value) for value in row["alpha_0.1_per_seed"]]
        high = [float(value) for value in row["alpha_10.0_per_seed"]]
        deltas = [a - b for a, b in zip(low, high)]
        all_deltas.extend(deltas)
        within_stds.extend(
            [float(row["alpha_0.1_std"]), float(row["alpha_10.0_std"])]
        )
        mean_delta = statistics.mean(deltas)
        sd_delta = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
        se_delta = sd_delta / math.sqrt(len(deltas)) if sd_delta else 0.0
        unpaired_noise = math.sqrt(
            (float(row["alpha_0.1_std"]) ** 2 + float(row["alpha_10.0_std"]) ** 2)
            / 2.0
        )
        paired.append(
            {
                "dataset": row["dataset"],
                "mean_delta": mean_delta,
                "sd_delta": sd_delta,
                "se_delta": se_delta,
                "t_like": abs(mean_delta) / se_delta if se_delta else 0.0,
                "unpaired_noise": unpaired_noise,
            }
        )

    n_datasets = len(paired)
    unpaired_flat = sum(
        abs(item["mean_delta"]) < item["unpaired_noise"] for item in paired
    )
    paired_flat = sum(
        abs(item["mean_delta"]) < item["sd_delta"] for item in paired
    )
    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": n_datasets,
        "mean_within_cell_std": statistics.mean(within_stds),
        "median_within_cell_std": statistics.median(within_stds),
        "mean_paired_delta": statistics.mean(all_deltas),
        "mean_abs_paired_delta": statistics.mean(abs(value) for value in all_deltas),
        "paired_delta_std": statistics.stdev(all_deltas),
        "datasets_abs_mean_delta_below_unpaired_noise": unpaired_flat,
        "datasets_abs_mean_delta_below_paired_sd": paired_flat,
        "datasets_t_like_gt_2": sum(item["t_like"] > 2.0 for item in paired),
        "rows": sorted(paired, key=lambda item: item["t_like"], reverse=True),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# 1%-probe signal-to-noise analysis",
        "",
        f"Updated: {summary['updated_at']}",
        "",
        f"Source: `{SOURCE.relative_to(ROOT)}` (30 datasets, 3 probe seeds per cell).",
        "Delta is `alpha=0.1 - alpha=10`; negative means the low-alpha group is lower.",
        "",
        "## Aggregate",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Datasets | {summary['datasets']} |",
        f"| Mean within-cell std | {summary['mean_within_cell_std']:.4f} |",
        f"| Median within-cell std | {summary['median_within_cell_std']:.4f} |",
        f"| Mean paired delta | {summary['mean_paired_delta']:+.4f} |",
        f"| Mean absolute paired delta | {summary['mean_abs_paired_delta']:.4f} |",
        f"| Paired-delta std | {summary['paired_delta_std']:.4f} |",
        f"| Absolute gap below unpaired noise | {unpaired_flat}/{n_datasets} |",
        f"| Absolute gap below paired-seed std | {paired_flat}/{n_datasets} |",
        f"| Rough absolute t > 2 | {summary['datasets_t_like_gt_2']}/{n_datasets} |",
        "",
        "## Per-dataset paired contrast",
        "",
        "| Dataset | Mean delta | Paired seed std | Rough abs t |",
        "|---|---:|---:|---:|",
    ]
    for item in summary["rows"]:
        lines.append(
            f"| {item['dataset']} | {item['mean_delta']:+.4f} | "
            f"{item['sd_delta']:.4f} | {item['t_like']:.2f} |"
        )
    lines.extend([
        "",
        "A near-zero average does not prove a null effect: individual datasets move",
        "in both directions, while the 1% probe has a large within-cell standard error.",
        "Use this table only as a warning that the 1% protocol cannot resolve small",
        "heterogeneity effects; use full-label probes or more labeled samples for claims.",
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
