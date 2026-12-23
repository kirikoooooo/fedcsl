#!/usr/bin/env python3
"""Run isolated FedCSL SCALA/Joint weight search on full SleepEDF.

The search is allowed only after all four full SleepEDF SCALA/SCAP arms in
result/sleepedf_fedcsl_full have completed successfully. It reuses the exact
full protocol from scripts/run_sleepedf_fedcsl_full.py, including configACF,
wd=1e-4, momentum=0.9, K=50, full train/test data, and frozen-encoder linear
probe FT at 1%/5%/100%.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_pendigits_ft_compare as base  # noqa: E402
import run_sleepedf_fedcsl_full as full  # noqa: E402


OUT_DEFAULT = ROOT / "result" / "sleepedf_fedcsl_weight_search_full"
DATA_MIRROR = ROOT / "data" / "sleepedf_fedcsl_weight_search_full.md"
DOC_MIRROR = ROOT / "docs" / "sleepedf_fedcsl_weight_search_full.md"
ESTIMATE_MIN_PER_CELL = 240.0
DEFAULT_CELLS = (
    (0.5, 0.02),
    (0.5, 0.1),
    (1.0, 0.1),
    (0.25, 0.1),
)


def _tag(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def _parse_cells(raw: str | None) -> list[tuple[float, float]]:
    if not raw:
        return list(DEFAULT_CELLS)
    cells: list[tuple[float, float]] = []
    for item in str(raw).split(","):
        text = item.strip()
        if not text:
            continue
        if ":" not in text:
            raise SystemExit(f"bad cell {text!r}; expected w_j:w_sg")
        wj_text, wsg_text = text.split(":", 1)
        wj = float(wj_text)
        wsg = float(wsg_text)
        if wj < 0.0 or wsg < 0.0:
            raise SystemExit("weights must be non-negative")
        cells.append((wj, wsg))
    if not cells:
        raise SystemExit("empty cell grid")
    return cells


def _paths(out_dir: Path) -> dict[str, Path]:
    return {
        "root": out_dir,
        "configs": out_dir / "configs",
        "logs": out_dir / "logs",
        "result": out_dir / "result",
        "checkpoints": out_dir / "checkpoints",
        "resume": out_dir / "resume",
        "status": out_dir / "status.jsonl",
        "summary_md": out_dir / "summary.md",
        "summary_json": out_dir / "summary.json",
        "running": out_dir / "RUNNING",
        "done": out_dir / "DONE",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in ("root", "configs", "logs", "result", "checkpoints", "resume"):
        paths[key].mkdir(parents=True, exist_ok=True)


def _load_jsonl_latest(path: Path, key_fn) -> dict[Any, dict[str, Any]]:
    latest: dict[Any, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        latest[key_fn(record)] = record
    return latest


def _full_arms_complete() -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
    status_path = full.OUT_DEFAULT / "status.jsonl"
    latest = _load_jsonl_latest(status_path, lambda rec: str(rec.get("arm_id") or ""))
    missing: list[str] = []
    for arm_id in full.ARM_ORDER:
        arm = full.ARMS[arm_id]
        record = latest.get(arm_id)
        if record is None or not full._record_matches(record, arm_id, arm):
            missing.append(arm_id)
    done = (full.OUT_DEFAULT / "DONE").is_file()
    return done and not missing, missing, latest


def _reference_record() -> dict[str, Any] | None:
    complete, missing, latest = _full_arms_complete()
    if not complete:
        return None
    record = dict(latest["fedcsl_full"])
    record["method"] = "fedcsl"
    record["w_j"] = float(record["effective_config"]["loss_joint_weight"])
    record["w_sg"] = float(record["effective_config"]["loss_scale_global_weight"])
    record["reference"] = True
    record["extra_args"] = []
    return record


def _cell_key(record: dict[str, Any]) -> tuple[float, float]:
    return (round(float(record.get("w_j", -1.0)), 8), round(float(record.get("w_sg", -1.0)), 8))


def _record_matches(record: dict[str, Any], w_j: float, w_sg: float) -> bool:
    if record.get("status") != "ok":
        return False
    expected = {
        "dataset": full.DATASET,
        "k": full.NUM_CLIENTS,
        "rounds": full.NUM_ROUNDS,
        "seed": full.SEED,
        "alpha": full.ALPHA,
        "batch_size": full.BATCH_SIZE,
        "client_workers": full.CLIENT_WORKERS,
        "ft_ratios": full.FT_RATIOS,
        "ft_seeds": full.FT_SEEDS,
        "ft_val_split": full.FT_VAL_SPLIT,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        return False
    if abs(float(record.get("w_j", -1.0)) - float(w_j)) > 1e-12:
        return False
    if abs(float(record.get("w_sg", -1.0)) - float(w_sg)) > 1e-12:
        return False
    cfg = record.get("effective_config") or {}
    return (
        abs(float(cfg.get("wd", 0.0)) - 1e-4) < 1e-12
        and abs(float(cfg.get("momentum", 0.0)) - 0.9) < 1e-12
        and bool(cfg.get("use_joint_cl"))
        and bool(cfg.get("use_scale_cl"))
        and not bool(cfg.get("use_joint_kd"))
        and not bool(cfg.get("use_scale_kd"))
        and not bool(cfg.get("use_acf"))
        and abs(float(cfg.get("loss_joint_weight", -1.0)) - float(w_j)) < 1e-12
        and abs(float(cfg.get("loss_scale_local_weight", -1.0))) < 1e-12
        and abs(float(cfg.get("loss_scale_global_weight", -1.0)) - float(w_sg)) < 1e-12
        and int(cfg.get("linear_probe_max_epoch", 0)) == full.LP_MAX_EPOCH
    )


def _find_result_log(paths: dict[str, Path], description: str) -> Path | None:
    folder = paths["result"] / full.DATASET
    if not folder.is_dir():
        return None
    candidates = sorted(
        (path for path in folder.glob(f"*{description}*") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _run_cell(
    *,
    paths: dict[str, Path],
    w_j: float,
    w_sg: float,
    force: bool,
) -> dict[str, Any]:
    arm_id = f"wj{_tag(w_j)}_wsg{_tag(w_sg)}"
    description = (
        f"sdf_wsearch_{arm_id}_{full.DATASET}_k{full.NUM_CLIENTS}"
        f"_r{full.NUM_ROUNDS}_s{full.SEED}"
    )
    arm = {
        "group": "SCALA weight search",
        "algo": "fedcsl",
        "use_joint": True,
        "use_scale": True,
        "w_j": float(w_j),
        "w_sg": float(w_sg),
        "capacity_csv": None,
        "estimate_min": ESTIMATE_MIN_PER_CELL,
        "label": f"FedCSL full w_j={w_j:g} w_sg={w_sg:g}",
    }
    config_path, effective = full._write_config(
        paths=paths,
        arm_id=arm_id,
        arm=arm,
        description=description,
    )
    log_path = paths["logs"] / f"{description}.log"
    cmd = full._build_cmd(arm=arm, config_path=config_path, description=description)
    if force and log_path.exists():
        log_path.unlink()
    rc, wall = full._run_cmd(cmd, log_path, paths)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = base._parse_log(text)

    error: str | None = None
    if rc != 0:
        error = f"rc={rc}"
    else:
        error = full._check_effective_log(text, arm)
    if error is None and int(stats.get("n_svm") or 0) < 1:
        error = "missing_svm_acc"
    if error is None:
        missing_ft = base._missing_requested_ft(stats, full.FT_RATIOS)
        if missing_ft:
            error = f"missing_ft_results:{','.join(missing_ft)}"
        elif not stats.get("ft_sampling_mode"):
            error = "missing_ft_sampling"
        elif not stats.get("ft_subset_sizes"):
            error = "missing_ft_subset_sizes"
        elif int(stats.get("ft_n_train") or 0) != full.EXPECTED_TRAIN:
            error = f"unexpected_ft_train_size:{stats.get('ft_n_train')}"
        elif int((stats.get("ft_subset_sizes") or {}).get("1.0") or 0) != full.EXPECTED_TRAIN:
            error = "unexpected_ft100p_subset_size"
        elif int(stats.get("ft_n_classes") or 0) != full.EXPECTED_NUM_CLASSES:
            error = f"unexpected_ft_classes:{stats.get('ft_n_classes')}"

    result_log = _find_result_log(paths, description)
    if error is None:
        if result_log is None:
            error = "missing_result_log"
        else:
            header_error = full._check_result_header(
                result_log.read_text(encoding="utf-8", errors="replace"),
                arm,
            )
            if header_error is not None:
                error = header_error

    return {
        "ts": full._now(),
        "dataset": full.DATASET,
        "method": "fedcsl",
        "arm_id": arm_id,
        "w_j": float(w_j),
        "w_sg": float(w_sg),
        "k": int(full.NUM_CLIENTS),
        "rounds": int(full.NUM_ROUNDS),
        "seed": int(full.SEED),
        "alpha": float(full.ALPHA),
        "batch_size": int(full.BATCH_SIZE),
        "client_workers": int(full.CLIENT_WORKERS),
        "train_fraction": 1.0,
        "test_fraction": 1.0,
        "ft_ratios": full.FT_RATIOS,
        "ft_seeds": int(full.FT_SEEDS),
        "ft_val_split": float(full.FT_VAL_SPLIT),
        "eval_last_n": int(full.EVAL_LAST_N),
        "description": description,
        "config": full._rel(config_path),
        "effective_config": effective,
        "status": "ok" if error is None else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": full._rel(log_path),
        "result_log": None if result_log is None else full._rel(result_log),
        "cmd": cmd,
        "error": error,
        **stats,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _fmt_ft(record: dict[str, Any] | None, mean_key: str, std_key: str) -> str:
    if not record or record.get(mean_key) is None:
        return "—"
    mean = float(record[mean_key])
    std = record.get(std_key)
    return f"{mean:.4f} ± {float(std):.4f}" if std is not None else f"{mean:.4f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    cells: list[tuple[float, float]],
    latest: dict[tuple[float, float], dict[str, Any]],
) -> None:
    reference = _reference_record()
    arm_status = _load_jsonl_latest(
        full.OUT_DEFAULT / "status.jsonl",
        lambda rec: str(rec.get("arm_id") or ""),
    )
    rows: list[dict[str, Any]] = []
    if reference is not None:
        rows.append({
            "w_j": reference["w_j"],
            "w_sg": reference["w_sg"],
            "record": reference,
        })
    for w_j, w_sg in cells:
        record = latest.get((round(float(w_j), 8), round(float(w_sg), 8)))
        if record is not None:
            record = dict(record)
            record["reference"] = False
        rows.append({"w_j": float(w_j), "w_sg": float(w_sg), "record": record})

    ok_rows = [row for row in rows if row["record"] and row["record"].get("status") == "ok"]
    complete = all(record is not None and record.get("status") == "ok" for record in latest.values())
    complete = complete and all(
        latest.get((round(float(w_j), 8), round(float(w_sg), 8))) is not None
        for w_j, w_sg in cells
    )
    rankings: dict[str, list[tuple[str, float]]] = {}
    for metric in ("ft1p_mean", "ft5p_mean", "ft100p_mean", "svm_last10", "balanced"):
        pairs: list[tuple[str, float]] = []
        for row in ok_rows:
            record = row["record"]
            if metric == "balanced":
                values = [record.get("ft1p_mean"), record.get("ft5p_mean"), record.get("ft100p_mean")]
                if any(value is None for value in values):
                    continue
                value = sum(float(item) for item in values) / 3.0
            else:
                if record.get(metric) is None:
                    continue
                value = float(record[metric])
            name = f"wj{row['w_j']:g}_wsg{row['w_sg']:g}"
            pairs.append((name, value))
        rankings[metric] = sorted(pairs, key=lambda item: item[1], reverse=True)

    lines = [
        "# SleepEDF FedCSL full SCALA/Joint weight search",
        "",
        f"- Updated: {full._now()}",
        "- Dataset: `SleepEDF` full data (train=25,612; val=7,786; test=8,910; 5 classes).",
        f"- Protocol: K={full.NUM_CLIENTS}, rounds={full.NUM_ROUNDS}, alpha={full.ALPHA}, seed={full.SEED}, batch={full.BATCH_SIZE}, local_epoch=1, workers={full.CLIENT_WORKERS}.",
        f"- Fixed: `{full._rel(full.SOURCE_CONFIG)}`, `algo=fedcsl`, `wd=1e-4`, `momentum=0.9`, JointCL+ScaleCL on, ACF/JointKD/ScaleKD off, `loss_scale_local_weight=0`.",
        f"- FT: frozen encoder + linear head, ratios={full.FT_RATIOS}, seeds={full.FT_SEEDS}, val_split={full.FT_VAL_SPLIT}, max_epoch={full.LP_MAX_EPOCH}.",
        "- Acc100% is linear probe only; SVM is auxiliary (final round).",
        "- Tuning is gated on completion of all four full SleepEDF SCALA/SCAP arms.",
        f"- Isolated output: `{full._rel(paths['root'])}`.",
        "",
        "| w_j | w_sg | Source | FT 1% | FT 5% | Acc100% (LP) | SVM (aux) | Balanced | wall_h | status |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        record = row["record"] or {}
        values = [record.get("ft1p_mean"), record.get("ft5p_mean"), record.get("ft100p_mean")]
        balanced = None if any(value is None for value in values) else sum(float(item) for item in values) / 3.0
        source = "reference" if record.get("reference") else "search"
        wall_h = None if record.get("wall_sec") is None else float(record["wall_sec"]) / 3600.0
        lines.append(
            f"| {row['w_j']:g} | {row['w_sg']:g} | {source} | "
            f"{_fmt_ft(record, 'ft1p_mean', 'ft1p_std')} | {_fmt_ft(record, 'ft5p_mean', 'ft5p_std')} | "
            f"{_fmt_ft(record, 'ft100p_mean', 'ft100p_std')} | {_fmt(record.get('svm_last'))} | "
            f"{_fmt(balanced)} | {_fmt(wall_h, 2)} | {record.get('status') or 'pending'} |"
        )

    lines.extend(["", "## Best by metric", ""])
    for metric, title in (
        ("ft1p_mean", "FT 1%"),
        ("ft5p_mean", "FT 5%"),
        ("ft100p_mean", "Acc100% (LP)"),
        ("svm_last10", "SVM (aux)"),
        ("balanced", "Balanced mean"),
    ):
        ranking = rankings.get(metric) or []
        if ranking:
            top = ", ".join(f"{name} {value:.4f}" for name, value in ranking[:3])
        else:
            top = "—"
        lines.append(f"- {title}: {top}")

    lines.extend(
        [
            "",
            "## Full-protocol FedCSL arm references",
            "",
            "| Arm | JointCL | ScaleCL | w_j | w_sg | Capacity | FT 1% | FT 5% | Acc100% (LP) | SVM (aux) | status |",
            "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for arm_id in full.ARM_ORDER:
        arm = full.ARMS[arm_id]
        record = arm_status.get(arm_id)
        capacity = "SAX spread r50" if arm["capacity_csv"] is not None else "—"
        lines.append(
            f"| {arm_id} | {'on' if arm['use_joint'] else 'off'} | {'on' if arm['use_scale'] else 'off'} | "
            f"{arm['w_j']:g} | {arm['w_sg']:g} | {capacity} | "
            f"{_fmt_ft(record, 'ft1p_mean', 'ft1p_std')} | {_fmt_ft(record, 'ft5p_mean', 'ft5p_std')} | "
            f"{_fmt_ft(record, 'ft100p_mean', 'ft100p_std')} | {_fmt((record or {}).get('svm_last'))} | "
            f"{(record or {}).get('status', 'pending')} |"
        )

    lines.extend(
        [
            "",
            "## Isolation note",
            "",
            "- Earlier SleepEDF K=10 / train 10% / test 20% diagnostic-subset runs are excluded and are not used for this full-protocol weight search.",
        ]
    )

    paths["summary_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    DATA_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    DOC_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    DATA_MIRROR.write_text("\n".join(lines) + "\n", encoding="utf-8")
    DOC_MIRROR.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "generated_at": full._now(),
        "dataset": full.DATASET,
        "complete": complete,
        "protocol": {
            "k": full.NUM_CLIENTS,
            "rounds": full.NUM_ROUNDS,
            "alpha": full.ALPHA,
            "seed": full.SEED,
            "batch_size": full.BATCH_SIZE,
            "client_workers": full.CLIENT_WORKERS,
            "train_fraction": 1.0,
            "test_fraction": 1.0,
            "train_samples": full.EXPECTED_TRAIN,
            "test_samples": full.EXPECTED_TEST,
            "ft_ratios": full.FT_RATIOS,
            "ft_seeds": full.FT_SEEDS,
            "ft_val_split": full.FT_VAL_SPLIT,
            "linear_probe_max_epoch": full.LP_MAX_EPOCH,
            "source_config": full._rel(full.SOURCE_CONFIG),
            "wd": 0.0001,
            "momentum": 0.9,
            "use_joint_cl": True,
            "use_scale_cl": True,
            "use_joint_kd": False,
            "use_scale_kd": False,
            "use_acf": False,
            "loss_scale_local_weight": 0.0,
        },
        "cells": [{"w_j": float(w_j), "w_sg": float(w_sg)} for w_j, w_sg in cells],
        "rankings": {
            metric: [{"cell": name, "value": value} for name, value in ranking]
            for metric, ranking in rankings.items()
        },
        "full_arm_references": arm_status,
        "results": rows,
    }
    paths["summary_json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if complete:
        paths["done"].write_text(f"{full._now()}\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default=None, help="Comma-separated w_j:w_sg pairs")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--allow-active", action="store_true")
    args = parser.parse_args()

    cells = _parse_cells(args.cells)
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DEFAULT
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    print(
        f"===== SleepEDF full FedCSL weight search: cells={cells} "
        f"K={full.NUM_CLIENTS} R={full.NUM_ROUNDS} alpha={full.ALPHA} seed={full.SEED}",
        flush=True,
    )
    print(f"===== output root: {full._rel(paths['root'])}", flush=True)
    print(
        f"===== source_config={full._rel(full.SOURCE_CONFIG)} wd=1e-4 momentum=0.9 "
        f"train/test=1.0/1.0 FT={full.FT_RATIOS} LP_max_epoch={full.LP_MAX_EPOCH} workers={full.CLIENT_WORKERS}",
        flush=True,
    )
    total_min = ESTIMATE_MIN_PER_CELL * len(cells)
    print(
        f"[estimate] {len(cells)} cells x ~{ESTIMATE_MIN_PER_CELL:.0f} min = "
        f"~{total_min:.0f} min (~{total_min / 60.0:.1f} h) single-GPU serial",
        flush=True,
    )
    if args.estimate_only:
        print("===== dry-run: no training launched", flush=True)
        return 0

    complete, missing, _ = _full_arms_complete()
    if not complete:
        raise SystemExit(
            "full SleepEDF SCALA/SCAP arms are not all complete; refusing to start weight search. "
            f"missing={missing} done={(full.OUT_DEFAULT / 'DONE').is_file()}"
        )

    if paths["running"].is_file():
        try:
            old = json.loads(paths["running"].read_text(encoding="utf-8"))
            old_pid = int(old.get("pid") or 0)
        except (OSError, ValueError, json.JSONDecodeError):
            old_pid = 0
        if old_pid and old_pid != os.getpid() and full._pid_alive(old_pid) and not args.allow_active:
            raise SystemExit(f"another weight-search runner appears active (PID {old_pid})")

    active = base._active_trainers()
    if active and not args.allow_active:
        raise SystemExit(
            "active FedCSL_All.py process(es) found; refusing parallel launch:\n" + "\n".join(active)
        )

    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": full._now(),
                "dataset": full.DATASET,
                "cells": cells,
                "estimate_min": total_min,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if paths["done"].exists():
        paths["done"].unlink()

    latest = {} if args.force else _load_jsonl_latest(paths["status"], _cell_key)
    _write_summary(paths=paths, cells=cells, latest=latest)
    try:
        for w_j, w_sg in cells:
            key = (round(float(w_j), 8), round(float(w_sg), 8))
            previous = latest.get(key)
            if previous and not args.force and _record_matches(previous, w_j, w_sg):
                print(f"SKIP ok w_j={w_j:g} w_sg={w_sg:g}", flush=True)
                continue
            print(f"RUN w_j={w_j:g} w_sg={w_sg:g} estimate~{ESTIMATE_MIN_PER_CELL:.0f}m", flush=True)
            try:
                record = _run_cell(
                    paths=paths,
                    w_j=w_j,
                    w_sg=w_sg,
                    force=args.force,
                )
            except Exception as exc:
                record = {
                    "ts": full._now(),
                    "dataset": full.DATASET,
                    "method": "fedcsl",
                    "w_j": float(w_j),
                    "w_sg": float(w_sg),
                    "status": "fail",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            with paths["status"].open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            latest[key] = record
            _write_summary(paths=paths, cells=cells, latest=latest)
            print(
                f"DONE w_j={w_j:g} w_sg={w_sg:g} status={record.get('status')} "
                f"ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
                f"acc100lp={record.get('ft100p_mean')} svm={record.get('svm_last')} "
                f"wall={record.get('wall_sec')}s error={record.get('error')}",
                flush=True,
            )
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    _write_summary(paths=paths, cells=cells, latest=latest)
    missing_cells = [
        (w_j, w_sg)
        for w_j, w_sg in cells
        if not (
            latest.get((round(float(w_j), 8), round(float(w_sg), 8)))
            and _record_matches(latest[(round(float(w_j), 8), round(float(w_sg), 8))], w_j, w_sg)
        )
    ]
    complete = not missing_cells
    if complete:
        paths["done"].write_text(f"{full._now()}\n", encoding="utf-8")
    print(
        f"===== summary: {full._rel(paths['summary_md'])} complete={complete} missing={missing_cells}",
        flush=True,
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
