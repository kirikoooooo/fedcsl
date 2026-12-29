"""Summarize 20-round dynamic weight-magnitude pruning runs."""
from __future__ import annotations

from pathlib import Path

from summarize_memory_20r import (
    BUDGETS,
    DATASETS,
    METRICS,
    build_memory_summaries,
    discover_memory_runs,
    format_pair,
    write_csv,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE / "dynamic_magnitude_20r"
RUNS = ROOT / "runs"
METHOD = "dynamic_magnitude"


def main():
    runs = discover_memory_runs(
        RUNS, methods=(METHOD,), datasets=DATASETS, budgets=BUDGETS
    )
    expected = len(DATASETS) * len(BUDGETS) * 3
    complete_runs = [
        run
        for run in runs
        if all(
            run["by_round"].get(20, {}).get(metric) is not None
            for metric in METRICS
        )
    ]
    curve_rows, loss_rows, round20_rows = build_memory_summaries(
        runs, methods=(METHOD,), datasets=DATASETS, budgets=BUDGETS
    )
    print(
        f"discovered={len(runs)} complete_round20={len(complete_runs)} "
        f"expected={expected}",
        flush=True,
    )

    write_csv(ROOT / "summary_dynamic_magnitude_20r.csv", curve_rows)
    write_csv(ROOT / "training_loss_dynamic_magnitude_summary.csv", loss_rows)
    write_csv(ROOT / "round20_dynamic_magnitude_summary.csv", round20_rows)

    lines = [
        "# Dynamic weight-magnitude pruning: 20-round summary",
        "",
        f"Completed runs: {len(complete_runs)}/{expected}.",
        "",
        "| Dataset | Budget | n | Acc | AUC-ROC | F1 | AUC-PR | mAP |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in round20_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["budget_label"].replace("xfull", ""),
                    str(row["n_seeds"]),
                    format_pair(row["acc_mean"], row["acc_std"]),
                    format_pair(row["auc_roc_mean"], row["auc_roc_std"]),
                    format_pair(row["f1_mean"], row["f1_std"]),
                    format_pair(row["auc_pr_mean"], row["auc_pr_std"]),
                    format_pair(row["map_mean"], row["map_std"]),
                ]
            )
            + " |"
        )
    (ROOT / "round20_dynamic_magnitude_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {ROOT / 'summary_dynamic_magnitude_20r.csv'}", flush=True)
    print(f"wrote {ROOT / 'round20_dynamic_magnitude_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
