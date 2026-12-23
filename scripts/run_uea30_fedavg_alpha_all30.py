#!/usr/bin/env python3
"""Complete the FedAvg 1%-label alpha curve on all 30 UEA datasets.

The initial sweep covered alpha={0.1, 10.0} on all datasets and the remaining
alpha grid on the ten most heterogeneity-sensitive datasets. This runner fills
the four missing alphas for every other dataset, reuses the existing cached
cells, and rewrites a complete 30-dataset table after each finished cell.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_uea30_fedavg_alpha_sweep_after_tuned as sweep  # noqa: E402

OUT_DIR = ROOT / "task_logs/uea30_fedavg_alpha_all30"
SUMMARY_MD = OUT_DIR / "summary.md"
SUMMARY_JSON = OUT_DIR / "summary.json"
SENSITIVITY_RANKING = ROOT / "task_logs/uea30_tuning/sensitivity_ranking.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def dataset_rows() -> List[Dict[str, Any]]:
    summary = load_json(sweep.FEDAVG_SUMMARY, [])
    if not isinstance(summary, list):
        raise RuntimeError(f"invalid FedAvg summary: {sweep.FEDAVG_SUMMARY}")
    rankings = load_json(SENSITIVITY_RANKING, [])
    rank_by_dataset = {
        row["dataset"]: int(row["sensitivity_rank"])
        for row in rankings
        if isinstance(row, dict) and {"dataset", "sensitivity_rank"} <= row.keys()
    }
    rows = []
    for row in summary:
        if not isinstance(row, dict) or not row.get("dataset"):
            continue
        dataset = str(row["dataset"])
        rows.append({
            "dataset": dataset,
            "sensitivity_rank": rank_by_dataset.get(dataset),
        })
    rows.sort(key=lambda row: (
        row["sensitivity_rank"] is None,
        row["sensitivity_rank"] or 0,
        row["dataset"],
    ))
    return rows


def points_for(dataset: str) -> Dict[float, Optional[float]]:
    return sweep.fedavg_points(dataset)


def pending_cells(rows: List[Dict[str, Any]],
                  priority: Optional[List[str]] = None) -> List[Tuple[str, float]]:
    pending = []
    for row in rows:
        points = points_for(row["dataset"])
        for alpha in sweep.ALL_ALPHAS:
            if points.get(float(alpha)) is None:
                pending.append((row["dataset"], float(alpha)))
    if priority:
        order = {dataset: index for index, dataset in enumerate(priority)}
        alpha_order = {float(alpha): index for index, alpha in enumerate(sweep.ALL_ALPHAS)}
        pending.sort(key=lambda cell: (
            0,
            order.get(cell[0], len(order)),
            alpha_order.get(cell[1], len(alpha_order)),
        ) if cell[0] in order else (1, 0, 0))
    return pending


def write_summary(rows: List[Dict[str, Any]], expected_total: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload_rows = []
    complete_cells = 0
    complete_datasets = 0
    for row in rows:
        points = points_for(row["dataset"])
        alphas = {sweep.fmt_alpha(alpha): points.get(float(alpha))
                  for alpha in sweep.ALL_ALPHAS}
        complete = all(value is not None for value in alphas.values())
        complete_cells += sum(value is not None for value in alphas.values())
        complete_datasets += int(complete)
        payload_rows.append({
            "dataset": row["dataset"],
            "sensitivity_rank": row["sensitivity_rank"],
            "complete": complete,
            "alphas": alphas,
        })

    payload = {
        "updated_at": now(),
        "protocol": "20 rounds, K=10, seed=42, final-round frozen encoder, "
                    "class-stratified 1% linear-head evaluation",
        "alphas": list(sweep.ALL_ALPHAS),
        "completed_cells": complete_cells,
        "expected_cells": expected_total,
        "complete_datasets": complete_datasets,
        "dataset_count": len(rows),
        "datasets": payload_rows,
    }
    SUMMARY_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def cell(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "-"

    header = "| Sens rank | Dataset | " + " | ".join(
        sweep.fmt_alpha(alpha) for alpha in sweep.ALL_ALPHAS
    ) + " | Complete |"
    divider = "|---:|---|" + "|".join("---:" for _ in sweep.ALL_ALPHAS) + "|---|"
    lines = [
        "# UEA30 FedAvg 1%-label heterogeneity alpha curve",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Protocol: 20 federated rounds, K=10, seed=42, final-round encoder frozen, "
        "class-stratified 1% labeled training subset, 3 linear-head sampling seeds, full test set.",
        "",
        f"- Complete cells: {complete_cells}/{expected_total}",
        f"- Complete datasets: {complete_datasets}/{len(rows)}",
        "- Raw cells are reused from `task_logs/uea30_fedavg_alpha_sweep/runs/`.",
        "",
        header,
        divider,
    ]
    for row in payload_rows:
        values = " | ".join(cell(row["alphas"][sweep.fmt_alpha(alpha)])
                            for alpha in sweep.ALL_ALPHAS)
        rank = row["sensitivity_rank"] if row["sensitivity_rank"] is not None else "-"
        complete = "yes" if row["complete"] else "no"
        lines.append(f"| {rank} | {row['dataset']} | {values} | {complete} |")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--priority", nargs="*", default=[],
                        help="datasets to run first, in the supplied order")
    args = parser.parse_args()

    rows = dataset_rows()
    expected_total = len(rows) * len(sweep.ALL_ALPHAS)
    write_summary(rows, expected_total)
    if args.summary_only:
        return 0

    log(f"FedAvg all-30 alpha completion starting: {len(rows)} datasets, "
        f"{len(pending_cells(rows, args.priority))} missing cells")
    if args.priority:
        log("priority datasets: " + ", ".join(args.priority))
    for attempt in range(1, max(1, args.attempts) + 1):
        pending = pending_cells(rows, args.priority)
        if not pending:
            break
        log(f"attempt {attempt}/{max(1, args.attempts)}: {len(pending)} cells pending")
        failed: List[Tuple[str, float]] = []
        for dataset, alpha in pending:
            if points_for(dataset).get(alpha) is not None:
                continue
            log(f"START FedAvg {dataset} alpha={sweep.fmt_alpha(alpha)}")
            try:
                record = sweep.run_alpha(dataset, alpha)
            except Exception as exc:  # Keep the queue alive and retry later.
                log(f"FAILED FedAvg {dataset} alpha={sweep.fmt_alpha(alpha)}: {exc}")
                failed.append((dataset, alpha))
            else:
                if record is None:
                    failed.append((dataset, alpha))
                else:
                    log(f"END FedAvg {dataset} alpha={sweep.fmt_alpha(alpha)} "
                        f"accuracy={record['mean']:.4f}")
            write_summary(rows, expected_total)
        if not failed:
            break
        log(f"attempt {attempt} finished with {len(failed)} failed cells")
    write_summary(rows, expected_total)
    remaining = len(pending_cells(rows, args.priority))
    log(f"FedAvg all-30 alpha completion finished with {remaining} missing cells")
    return 0 if remaining == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
