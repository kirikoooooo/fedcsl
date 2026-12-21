#!/usr/bin/env python3
"""Re-run Shapelet pruning for Epilepsy and UWaveGestureLibrary.

This runner reuses the existing Demo5 full_r20 checkpoints and writes to a
separate output directory.  It re-evaluates Full@20 and Pruned@20 with the
frozen-encoder linear probe protocol, without modifying the original Demo5
results or rerunning full federated training.  The default allocation mode is
``parameter_constrained`` (参数限制剪枝); legacy ``balanced_branch`` and
``global_importance`` remain selectable for reproduction.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_demo5_shapelet_knapsack as knapsack_mod  # noqa: E402


SOURCE_ROOT = ROOT / "result" / "demo5_shapelet_knapsack"
OUTPUT_PREFIX = {
    "parameter_constrained": "demo5_parameter_constrained_ep_uw",
    "balanced_branch": "demo5_balanced_branch_ep_uw",
    "global_importance": "demo5_global_importance_ep_uw",
}
METHOD_LABELS = {
    "parameter_constrained": "参数限制剪枝",
    "balanced_branch": "尺度分支均衡剪枝",
    "global_importance": "全局重要性剪枝",
}
ALLOCATION_MODE = "parameter_constrained"
OUT_ROOT = ROOT / "result" / f"{OUTPUT_PREFIX[ALLOCATION_MODE]}" / "knapsack"
DATA_MD = ROOT / "data" / f"{OUTPUT_PREFIX[ALLOCATION_MODE]}.md"
DOCS_MD = ROOT / "docs" / f"{OUTPUT_PREFIX[ALLOCATION_MODE]}.md"
LOCK_PATH = ROOT / "result" / "queue_state" / f"{OUTPUT_PREFIX[ALLOCATION_MODE]}.lock"
PROTOCOL_ID = f"{OUTPUT_PREFIX[ALLOCATION_MODE]}_v1"
DATASETS = ("Epilepsy", "UWaveGestureLibrary")
METHODS = ("fedavg", "fedu2")
STAGES = ("full_r20_ft", "prune", "pruned_pre_ft")
FULL_ROUNDS = 20
PRUNE_RATE = 0.50
MIN_SLOTS_PER_SCALE = 3
BUDGET_MODE = "closest"
IMPORTANCE_METHOD = "std"


def _configure_outputs(allocation_mode: str) -> None:
    global ALLOCATION_MODE, OUT_ROOT, DATA_MD, DOCS_MD, LOCK_PATH, PROTOCOL_ID
    ALLOCATION_MODE = str(allocation_mode)
    prefix = OUTPUT_PREFIX[ALLOCATION_MODE]
    OUT_ROOT = ROOT / "result" / prefix / "knapsack"
    DATA_MD = ROOT / "data" / f"{prefix}.md"
    DOCS_MD = ROOT / "docs" / f"{prefix}.md"
    LOCK_PATH = ROOT / "result" / "queue_state" / f"{prefix}.lock"
    PROTOCOL_ID = f"{prefix}_v1"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_int(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _fmt_exact(value: Any) -> str:
    if value is None:
        return "—"
    return "yes" if bool(value) else "no"


def _branch_tuple(values: Any) -> str:
    if not isinstance(values, dict):
        return "—"
    return "/".join(_fmt_int(values.get(branch)) for branch in ("eu", "co", "cc"))


def _ft_tuple(record: dict[str, Any] | None) -> str:
    if not record or record.get("status") != "ok":
        return "—"
    return "/".join(
        _fmt(record.get(key)) for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )


def _delta_tuple(new_record: dict[str, Any] | None, base_record: dict[str, Any] | None) -> str:
    if (
        not new_record
        or not base_record
        or new_record.get("status") != "ok"
        or base_record.get("status") != "ok"
    ):
        return "—"
    parts = []
    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"):
        if new_record.get(key) is None or base_record.get(key) is None:
            parts.append("—")
        else:
            parts.append(f"{(float(new_record[key]) - float(base_record[key])) * 100:+.2f}pp")
    return "/".join(parts)


def _paths(dataset: str, method: str) -> dict[str, Path]:
    paths = knapsack_mod._paths(dataset, method)
    paths["full_r20"] = (
        SOURCE_ROOT / "checkpoints" / dataset / method / f"full_r{FULL_ROUNDS}.pt"
    )
    return paths


def _render_summary(records: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    done = sum(
        1
        for dataset in DATASETS
        for method in METHODS
        for stage in STAGES
        if records.get((dataset, method, stage), {}).get("status") == "ok"
    )
    total = len(DATASETS) * len(METHODS) * len(STAGES)
    if (OUT_ROOT / "FAILED").is_file():
        state = "FAILED"
    elif (OUT_ROOT / "RUNNING").is_file():
        state = "RUNNING"
    elif done == total:
        state = "DONE"
    else:
        state = "INCOMPLETE"

    method_label = METHOD_LABELS[ALLOCATION_MODE]
    title_suffix = (
        "参数限制剪枝复测"
        if ALLOCATION_MODE == "parameter_constrained"
        else "均衡 Shapelet 剪枝复测"
    )
    pruned_column = (
        "参数限制剪枝 Pruned@20"
        if ALLOCATION_MODE == "parameter_constrained"
        else "Balanced Pruned@20"
    )

    lines = [
        f"# Demo5 Epilepsy / UWaveGestureLibrary {title_suffix}",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{state}",
        f"- 进度：{done}/{total} stages",
        "- 协议：K=10，α=0.1，seed=42，batch=32；复用原 Demo5 20r full checkpoint，"
        f"重跑 Full@20 FT、`{ALLOCATION_MODE}` 剪枝和剪枝后直接 FT，不做恢复或 25r 续训；"
        "训练侧 `wd=0`、`momentum=0`；纯 FedAvg 开启 `--sync-global-each-round`；"
        "FedU2 保持标准 SSL 聚合。",
        f"- 剪枝：{method_label}（完整 Shapelet Knapsack），目标实际参数剪枝率 `p={PRUNE_RATE:.2f}`，"
        "`c_i=D*L_i`，"
        f"`allocation_mode={ALLOCATION_MODE}`，`min_slots_per_scale={MIN_SLOTS_PER_SCALE}`，"
        f"`budget_mode={BUDGET_MODE}`，重要性 `{IMPORTANCE_METHOD}`。",
        "- 预算口径：第一目标最小化 `|actual_deleted_parameters - target_deleted_parameters|`；"
        "无法精确达到目标时如实报告误差；每个尺度内 EU/CO/CC 同时均衡删除数与保留数。",
        "- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，"
        "`val_split=0.2`，`max_epoch=200`。",
        f"- 隔离说明：full 权重读取自 `{_rel(SOURCE_ROOT / 'checkpoints')}`，"
        f"本次{method_label}产物写入独立结果目录，不覆盖原 Demo5 输出。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 为复用 full 权重的重新评估；"
        f"`{pruned_column}` 为剪枝后直接评估，不做恢复训练。",
        "",
        f"| Dataset | Backbone | Full@20 | {pruned_column} | ΔPruned−Full |",
        "|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            full_record = records.get((dataset, method, "full_r20_ft"))
            pruned_record = records.get((dataset, method, "pruned_pre_ft"))
            lines.append(
                f"| {dataset} | {method} | {_ft_tuple(full_record)} | "
                f"{_ft_tuple(pruned_record)} | {_delta_tuple(pruned_record, full_record)} |"
            )

    lines += [
        "",
        "## 2. 结构预算",
        "",
        "| Dataset | Backbone | Total params | Target deleted | Actual deleted | Budget error | Error rate | Exact | Retained slots | Param prune | Slot prune | Branch deleted EU/CO/CC |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            prune_record = records.get((dataset, method, "prune"))
            if prune_record and prune_record.get("status") == "ok":
                branch_text = _branch_tuple(prune_record.get("deleted_branch_totals"))
                lines.append(
                    f"| {dataset} | {method} | "
                    f"{_fmt_int(prune_record.get('total_parameters'))} | "
                    f"{_fmt(prune_record.get('target_deleted_parameters'))} | "
                    f"{_fmt_int(prune_record.get('actual_deleted_parameters'))} | "
                    f"{_fmt(prune_record.get('abs_budget_error'))} | "
                    f"{_fmt(prune_record.get('abs_budget_error_rate'))} | "
                    f"{_fmt_exact(prune_record.get('exact_budget_feasible'))} | "
                    f"{prune_record.get('retained_slots')}/{prune_record.get('original_slots')} | "
                    f"{_fmt(prune_record.get('actual_prune_rate'))} | "
                    f"{_fmt(prune_record.get('actual_slot_prune_rate'))} | {branch_text} |"
                )
            else:
                lines.append(f"| {dataset} | {method} | — | — | — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "## 3. 每尺度三分支均衡",
        "",
        "括号内顺序均为 `EU/CO/CC`；`del_imb`/`ret_imb` 为该尺度删除数与保留数的三分支极差。",
        "",
        "| Dataset | Backbone | Scale L | Original EU/CO/CC | Deleted EU/CO/CC | Retained EU/CO/CC | del_imb | ret_imb |",
        "|---|---|---:|---|---|---|---:|---:|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            prune_record = records.get((dataset, method, "prune"))
            per_scale = (
                prune_record.get("per_scale")
                if prune_record and prune_record.get("status") == "ok"
                else None
            )
            if not per_scale:
                lines.append(f"| {dataset} | {method} | — | — | — | — | — | — |")
                continue
            for entry in per_scale:
                lines.append(
                    f"| {dataset} | {method} | {entry.get('length')} | "
                    f"{_branch_tuple(entry.get('original_branch_counts'))} | "
                    f"{_branch_tuple(entry.get('deleted_branch_counts'))} | "
                    f"{_branch_tuple(entry.get('retained_branch_counts'))} | "
                    f"{_fmt_int(entry.get('deleted_branch_imbalance'))} | "
                    f"{_fmt_int(entry.get('retained_branch_imbalance'))} |"
                )

    lines += ["", "## 4. 阶段状态", ""]
    for dataset in DATASETS:
        for method in METHODS:
            states = ["full_train=reused"]
            for stage in STAGES:
                record = records.get((dataset, method, stage))
                if record and record.get("status") == "ok":
                    states.append(f"{stage}=ok")
                elif record and record.get("status") == "fail":
                    states.append(f"{stage}=fail")
                else:
                    states.append(f"{stage}=pending")
            lines.append(f"- `{dataset}/{method}`：{', '.join(states)}")

    lines += [
        "",
        "## 5. 产物",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总：`{_rel(OUT_ROOT / 'summary.md')}`",
        f"- 剪枝计划：`{_rel(OUT_ROOT / 'plans')}`",
        f"- 权重与日志：`{_rel(OUT_ROOT / 'checkpoints')}`、`{_rel(OUT_ROOT / 'logs')}`",
        "",
    ]
    return "\n".join(lines)


def _write_summary(records: dict[tuple[str, str, str], dict[str, Any]]) -> None:
    text = _render_summary(records)
    for path in (DATA_MD, DOCS_MD, OUT_ROOT / "summary.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    payload = {
        "updated_at": _now(),
        "protocol_id": PROTOCOL_ID,
        "source_root": _rel(SOURCE_ROOT),
        "datasets": list(DATASETS),
        "methods": list(METHODS),
        "full_rounds": FULL_ROUNDS,
        "prune_rate": PRUNE_RATE,
        "min_slots_per_scale": MIN_SLOTS_PER_SCALE,
        "budget_mode": BUDGET_MODE,
        "allocation_mode": ALLOCATION_MODE,
        "method_label": METHOD_LABELS[ALLOCATION_MODE],
        "importance_method": IMPORTANCE_METHOD,
        "records": [
            records[(dataset, method, stage)]
            for dataset in DATASETS
            for method in METHODS
            for stage in STAGES
            if (dataset, method, stage) in records
        ],
    }
    (OUT_ROOT / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _configure_module() -> None:
    knapsack_mod.OUT_ROOT = OUT_ROOT
    knapsack_mod.DATA_MD = DATA_MD
    knapsack_mod.DOCS_MD = DOCS_MD
    knapsack_mod.LOCK_PATH = LOCK_PATH
    knapsack_mod.DATASETS = DATASETS
    knapsack_mod.METHODS = METHODS
    knapsack_mod.FULL_ROUNDS = FULL_ROUNDS
    knapsack_mod.PRUNE_RATE = PRUNE_RATE
    knapsack_mod.MIN_SLOTS_PER_SCALE = MIN_SLOTS_PER_SCALE
    knapsack_mod.BUDGET_MODE = BUDGET_MODE
    knapsack_mod.ALLOCATION_MODE = ALLOCATION_MODE
    knapsack_mod.IMPORTANCE_METHOD = IMPORTANCE_METHOD
    knapsack_mod.PROTOCOL_ID = PROTOCOL_ID
    knapsack_mod._write_summary = _write_summary


def _run_arm(
    dataset: str,
    method: str,
    records: dict[tuple[str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = _paths(dataset, method)
    paths["ckpt_dir"].mkdir(parents=True, exist_ok=True)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    knapsack_mod._write_configs(dataset, method)

    if not (
        args.resume
        and knapsack_mod._stage_ok(
            records,
            dataset,
            method,
            "full_r20_ft",
            [paths["stripped"] / "full_r20_ft.pt"],
        )
    ):
        knapsack_mod._run_ft_stage(
            stage="full_r20_ft",
            dataset=dataset,
            method=method,
            paths=paths,
            records=records,
            source_checkpoint=paths["full_r20"],
            use_plan=False,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{method}/full_r20_ft", flush=True)

    prune_required = [paths["plan"], paths["pruned_encoder"]]
    if method == "fedu2":
        prune_required.append(paths["pruned_full"])
    if not (
        args.resume
        and knapsack_mod._stage_ok(records, dataset, method, "prune", prune_required)
    ):
        knapsack_mod._run_prune_stage(
            dataset=dataset,
            method=method,
            paths=paths,
            records=records,
            args=args,
        )
        plan = json.loads(paths["plan"].read_text(encoding="utf-8"))
        if plan.get("allocation_mode") != ALLOCATION_MODE:
            raise RuntimeError(
                f"plan allocation_mode mismatch for {dataset}/{method}: "
                f"{plan.get('allocation_mode')} != {ALLOCATION_MODE}"
            )
    else:
        print(f"[{_now()}] SKIP {dataset}/{method}/prune", flush=True)

    if not (
        args.resume
        and knapsack_mod._stage_ok(
            records,
            dataset,
            method,
            "pruned_pre_ft",
            [paths["stripped"] / "pruned_pre_ft.pt"],
        )
    ):
        knapsack_mod._run_ft_stage(
            stage="pruned_pre_ft",
            dataset=dataset,
            method=method,
            paths=paths,
            records=records,
            source_checkpoint=paths["pruned_encoder"],
            use_plan=True,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{method}/pruned_pre_ft", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--prune-rate", type=float, default=PRUNE_RATE)
    parser.add_argument("--min-slots-per-scale", type=int, default=MIN_SLOTS_PER_SCALE)
    parser.add_argument("--budget-mode", choices=["closest", "at_most"], default=BUDGET_MODE)
    parser.add_argument(
        "--allocation-mode",
        choices=[
            "parameter_constrained",
            "slot_balanced",
            "balanced_branch",
            "global_importance",
        ],
        default=ALLOCATION_MODE,
    )
    parser.add_argument("--importance-method", choices=["std", "mean_abs"], default=IMPORTANCE_METHOD)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--resume", action="store_true", help="Skip stages already recorded as ok")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    datasets = tuple(item.strip() for item in str(args.datasets).split(",") if item.strip())
    methods = tuple(item.strip() for item in str(args.methods).split(",") if item.strip())
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(f"unsupported dataset: {dataset}; expected subset of {DATASETS}")
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"unsupported method: {method}; expected subset of {METHODS}")
    if not datasets or not methods:
        raise SystemExit("datasets and methods must be non-empty")

    _configure_outputs(str(args.allocation_mode))

    missing_sources = []
    for dataset in datasets:
        for method in methods:
            source_checkpoint = _paths(dataset, method)["full_r20"]
            if not source_checkpoint.is_file():
                missing_sources.append(str(source_checkpoint))
    if missing_sources:
        raise SystemExit(f"missing reusable full_r20 checkpoint(s): {missing_sources}")

    estimate_minutes = round(len(datasets) * len(methods) * 0.6, 1)
    estimate = {
        "datasets": list(datasets),
        "methods": list(methods),
        "full_rounds": FULL_ROUNDS,
        "full_train": "reused from existing Demo5 checkpoint",
        "stages_per_arm": list(STAGES),
        "prune_rate": float(args.prune_rate),
        "allocation_mode": str(args.allocation_mode),
        "estimate_minutes": estimate_minutes,
        "note": "Estimate assumes four arms (Epilepsy/UWave x FedAvg/FedU2) and reruns Full@20 FT, prune, and Pruned@20 FT serially.",
    }
    print(json.dumps(estimate, ensure_ascii=False, indent=2), flush=True)
    if args.estimate_only:
        return 0

    _configure_module()
    knapsack_mod._ensure_dirs()
    knapsack_mod._acquire_lock()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    running_marker = OUT_ROOT / "RUNNING"
    done_marker = OUT_ROOT / "DONE"
    fail_marker = OUT_ROOT / "FAILED"
    running_marker.write_text(_now() + "\n", encoding="utf-8")
    done_marker.unlink(missing_ok=True)
    fail_marker.unlink(missing_ok=True)

    records = (
        knapsack_mod._load_records(OUT_ROOT / "status.jsonl") if args.resume else {}
    )
    _write_summary(records)
    started = time.perf_counter()
    try:
        for dataset in datasets:
            for method in methods:
                _run_arm(dataset, method, records, args)
        all_ok = all(
            records.get((dataset, method, stage), {}).get("status") == "ok"
            for dataset in datasets
            for method in methods
            for stage in STAGES
        )
        if not all_ok:
            _write_summary(records)
            raise RuntimeError("not all pruning stages completed successfully")
        running_marker.unlink(missing_ok=True)
        done_marker.write_text(_now() + "\n", encoding="utf-8")
        _write_summary(records)
        print(
            f"[{_now()}] DONE {ALLOCATION_MODE} pruning for {','.join(datasets)} in "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )
        return 0
    except Exception as exc:
        running_marker.unlink(missing_ok=True)
        fail_marker.write_text(f"{_now()}\n{exc}\n", encoding="utf-8")
        _write_summary(records)
        print(f"[{_now()}] FAILED: {exc}", flush=True)
        raise
    finally:
        knapsack_mod._release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
