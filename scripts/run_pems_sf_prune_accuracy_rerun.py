#!/usr/bin/env python3
"""Re-run PEMS-SF balanced Shapelet pruning accuracy experiments.

The PEMS-SF full FedAvg checkpoint in the original queue was trained before
the gradient-checkpointing fix.  Its Euclidean/Cosine branches were wrapped
with reentrant checkpointing while the input did not require grad, so those
branches may have missed backward gradients.  This runner retrains FedAvg with
the fixed checkpointing path, then evaluates Full@20 and balanced_branch
Pruned@20 at frozen-encoder linear probe FT 1%/5%/100%.

FedU2 did not enable gradient checkpointing before the fix, so its existing
full_r20 checkpoint remains valid and is reused.  Its balanced plan and pruned
encoder are regenerated and both Full@20 and Pruned@20 are evaluated.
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


DATASET = "PEMS-SF"
OUT_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune_balanced" / "knapsack"
DATA_MD = ROOT / "data" / "pems_sf_shapelet_prune_accuracy.md"
DOCS_MD = ROOT / "docs" / "pems_sf_shapelet_prune_accuracy.md"
LOCK_PATH = ROOT / "result" / "queue_state" / "pems_sf_prune_accuracy.lock"

PROTOCOL_ID = "pems_sf_shapelet_prune_accuracy_v1"
BACKBONES = ("fedu2", "fedavg")
STAGES = ("full_train", "full_r20_ft", "prune", "pruned_pre_ft")
BATCH_SIZE = 16
PRUNE_BATCH_SIZE = 8
FULL_ROUNDS = 20
PRUNE_RATE = 0.50
ALLOCATION_MODE = "balanced_branch"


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


def _ft_tuple(rec: dict[str, Any] | None) -> str:
    if not rec or rec.get("status") != "ok":
        return "—"
    return "/".join(
        _fmt(rec.get(key)) for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )


def _delta_tuple(new: dict[str, Any] | None, base: dict[str, Any] | None) -> str:
    if not new or not base or new.get("status") != "ok" or base.get("status") != "ok":
        return "—"
    parts = []
    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"):
        if new.get(key) is None or base.get(key) is None:
            parts.append("—")
        else:
            parts.append(f"{(float(new[key]) - float(base[key])) * 100:+.2f}pp")
    return "/".join(parts)


def _render_summary(records: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    done = sum(
        1
        for method in BACKBONES
        for stage in STAGES
        if records.get((DATASET, method, stage), {}).get("status") == "ok"
    )
    total = len(BACKBONES) * len(STAGES)
    state = (
        "FAILED"
        if (OUT_ROOT / "FAILED").is_file()
        else "RUNNING"
        if (OUT_ROOT / "RUNNING").is_file()
        else "DONE"
        if done == total
        else "STOPPED/INCOMPLETE"
    )
    lines = [
        "# PEMS-SF 均衡 Shapelet 剪枝精度复测",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{state}",
        f"- 进度：{done}/{total} stages",
        f"- 协议：K=10，α=0.1，seed=42，batch={BATCH_SIZE}，初始 {FULL_ROUNDS}r；"
        "训练侧 `wd=0`、`momentum=0`，JointCL/JointKD/ScaleCL/ScaleKD/ACF 全部关闭；"
        "纯 FedAvg 开启 `--sync-global-each-round`。",
        f"- 剪枝：完整 Shapelet Knapsack，目标成本剪枝率 `p={PRUNE_RATE:.2f}`，"
        f"`allocation_mode={ALLOCATION_MODE}`，`min_slots_per_scale=3`，重要性 `std`。",
        "- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。",
        "- 说明：原 PEMS-SF/FedAvg 20r 权重受 reentrant checkpoint 缺陷影响，"
        "本次用修复后的 checkpointing 重训；FedU2 预修复阶段未启用 checkpointing，复用其有效 full 权重。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 为剪枝源模型；`Pruned@20` 为均衡剪枝后直接评估，不做恢复训练。",
        "",
        "| Backbone | Full@20 | Balanced Pruned@20 | ΔPruned−Full |",
        "|---|---|---|---|",
    ]
    for method in BACKBONES:
        full = records.get((DATASET, method, "full_r20_ft"))
        pruned = records.get((DATASET, method, "pruned_pre_ft"))
        lines.append(
            f"| {method} | {_ft_tuple(full)} | {_ft_tuple(pruned)} | {_delta_tuple(pruned, full)} |"
        )

    lines += [
        "",
        "## 2. 结构预算",
        "",
        "| Backbone | Actual cost prune | Budget error | Retained slots | Slot prune | Branch deleted EU/CO/CC |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for method in BACKBONES:
        rec = records.get((DATASET, method, "prune"))
        if rec and rec.get("status") == "ok":
            deleted = rec.get("deleted_branch_totals") or {}
            branch_text = "/".join(str(deleted.get(key, "—")) for key in ("eu", "co", "cc"))
            lines.append(
                f"| {method} | {_fmt(rec.get('actual_prune_rate'))} | "
                f"{_fmt(rec.get('abs_budget_error'))} | "
                f"{rec.get('retained_slots')}/{rec.get('original_slots')} | "
                f"{_fmt(rec.get('actual_slot_prune_rate'))} | {branch_text} |"
            )
        else:
            lines.append(f"| {method} | — | — | — | — | — |")

    lines += ["", "## 3. 阶段状态", ""]
    for method in BACKBONES:
        states = []
        for stage in STAGES:
            rec = records.get((DATASET, method, stage))
            if rec and rec.get("status") == "ok":
                states.append(f"{stage}=ok")
            elif rec and rec.get("status") == "fail":
                states.append(f"{stage}=fail")
            else:
                states.append(f"{stage}=pending")
        lines.append(f"- `{method}`：{', '.join(states)}")

    lines += [
        "",
        "## 4. 产物",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总：`{_rel(OUT_ROOT / 'summary.md')}`",
        f"- 剪枝计划：`{_rel(OUT_ROOT / 'plans' / DATASET)}`",
        f"- 权重与日志：`{_rel(OUT_ROOT / 'checkpoints' / DATASET)}`、`{_rel(OUT_ROOT / 'logs' / DATASET)}`",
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
        "dataset": DATASET,
        "backbones": list(BACKBONES),
        "batch_size": BATCH_SIZE,
        "full_rounds": FULL_ROUNDS,
        "prune_rate": PRUNE_RATE,
        "allocation_mode": ALLOCATION_MODE,
        "records": [
            records[(DATASET, method, stage)]
            for method in BACKBONES
            for stage in STAGES
            if (DATASET, method, stage) in records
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
    knapsack_mod.DATASETS = (DATASET,)
    knapsack_mod.METHODS = BACKBONES
    knapsack_mod.NUM_CLIENTS = 10
    knapsack_mod.ALPHA = 0.1
    knapsack_mod.SEED = 42
    knapsack_mod.BATCH_SIZE = BATCH_SIZE
    knapsack_mod.CLIENT_WORKERS = 1
    knapsack_mod.SERVER_GPU = 0
    knapsack_mod.CLIENT_GPUS = "0"
    knapsack_mod.FULL_ROUNDS = FULL_ROUNDS
    knapsack_mod.PRUNE_RATE = PRUNE_RATE
    knapsack_mod.ALLOCATION_MODE = ALLOCATION_MODE
    knapsack_mod.MIN_SLOTS_PER_SCALE = 3
    knapsack_mod.BUDGET_MODE = "closest"
    knapsack_mod.IMPORTANCE_METHOD = "std"
    knapsack_mod.PROTOCOL_ID = PROTOCOL_ID
    knapsack_mod._write_summary = _write_summary

    original_training_cmd = knapsack_mod._training_cmd
    original_prune_cmd = knapsack_mod._prune_cmd

    def training_cmd(**kwargs: Any) -> list[str]:
        cmd = original_training_cmd(**kwargs)
        if "-c" not in cmd and "--checkpoint" not in cmd:
            cmd += ["-c", "True"]
        return cmd

    def prune_cmd(**kwargs: Any) -> list[str]:
        cmd = original_prune_cmd(**kwargs)
        index = cmd.index("--batch-size") + 1
        cmd[index] = str(PRUNE_BATCH_SIZE)
        return cmd

    knapsack_mod._training_cmd = training_cmd
    knapsack_mod._prune_cmd = prune_cmd


def _checkpoint_has_all_branches(path: Path) -> bool:
    import torch

    try:
        obj = torch.load(str(path), map_location="cpu")
    except TypeError:
        obj = torch.load(str(path), map_location="cpu")
    state = obj.get("encoder_state", obj) if isinstance(obj, dict) else {}
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        state = obj["state_dict"]
    keys = [str(key) for key in state.keys()] if isinstance(state, dict) else []
    return all(
        any(branch in key for key in keys)
        for branch in (
            "shapelets_euclidean",
            "shapelets_cosine",
            "shapelets_cross_correlation",
        )
    )


def _run_arm(
    method: str,
    records: dict[tuple[str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = knapsack_mod._paths(DATASET, method)
    paths["ckpt_dir"].mkdir(parents=True, exist_ok=True)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    knapsack_mod._write_configs(DATASET, method)

    if method == "fedavg":
        if not (
            args.resume
            and knapsack_mod._stage_ok(
                records, DATASET, method, "full_train", [paths["full_r20"]]
            )
        ):
            knapsack_mod._run_training_stage(
                stage="full_train",
                dataset=DATASET,
                method=method,
                paths=paths,
                records=records,
                rounds=FULL_ROUNDS,
                final_checkpoint=paths["full_r20"],
                description=f"pems_sf_{DATASET}_{method}_full_r{FULL_ROUNDS}_recheckpoint_fix",
                load_state=None,
                plan=None,
                args=args,
            )
        else:
            print(f"[{_now()}] SKIP {DATASET}/{method}/full_train", flush=True)
    else:
        existing = records.get((DATASET, method, "full_train"))
        if not paths["full_r20"].is_file() or paths["full_r20"].stat().st_size == 0:
            raise SystemExit(f"missing reused FedU2 full checkpoint: {paths['full_r20']}")
        if not _checkpoint_has_all_branches(paths["full_r20"]):
            raise SystemExit(f"FedU2 checkpoint lacks one or more branches: {paths['full_r20']}")
        if not (args.resume and existing and existing.get("status") == "ok"):
            rec = {
                "ts": _now(),
                "protocol_id": PROTOCOL_ID,
                "stage": "full_train",
                "dataset": DATASET,
                "method": method,
                "status": "ok",
                "returncode": 0,
                "wall_sec": 0.0,
                "checkpoint": _rel(paths["full_r20"]),
                "reused": True,
                "note": "reused valid pre-fix FedU2 full checkpoint (gradient checkpointing was not enabled for FedU2 before the fix)",
                "error": None,
            }
            knapsack_mod._append_record(records, rec)
            _write_summary(records)
            print(f"[{_now()}] REUSE {DATASET}/{method}/full_train", flush=True)
        else:
            print(f"[{_now()}] SKIP {DATASET}/{method}/full_train", flush=True)

    ft_required = [paths["stripped"] / "full_r20_ft.pt"]
    if not (
        args.resume
        and knapsack_mod._stage_ok(records, DATASET, method, "full_r20_ft", ft_required)
    ):
        knapsack_mod._run_ft_stage(
            stage="full_r20_ft",
            dataset=DATASET,
            method=method,
            paths=paths,
            records=records,
            source_checkpoint=paths["full_r20"],
            use_plan=False,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {DATASET}/{method}/full_r20_ft", flush=True)

    prune_required = [paths["plan"], paths["pruned_encoder"]]
    if method == "fedu2":
        prune_required.append(paths["pruned_full"])
    if not (
        args.resume
        and knapsack_mod._stage_ok(records, DATASET, method, "prune", prune_required)
    ):
        knapsack_mod._run_prune_stage(
            dataset=DATASET,
            method=method,
            paths=paths,
            records=records,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {DATASET}/{method}/prune", flush=True)

    pruned_ft_required = [paths["stripped"] / "pruned_pre_ft.pt"]
    if not (
        args.resume
        and knapsack_mod._stage_ok(
            records, DATASET, method, "pruned_pre_ft", pruned_ft_required
        )
    ):
        knapsack_mod._run_ft_stage(
            stage="pruned_pre_ft",
            dataset=DATASET,
            method=method,
            paths=paths,
            records=records,
            source_checkpoint=paths["pruned_encoder"],
            use_plan=True,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {DATASET}/{method}/pruned_pre_ft", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Skip stages already recorded as ok")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    args.prune_rate = PRUNE_RATE
    args.min_slots_per_scale = 3
    args.budget_mode = "closest"
    args.allocation_mode = ALLOCATION_MODE
    args.importance_method = "std"

    if args.estimate_only:
        print(
            json.dumps(
                {
                    "dataset": DATASET,
                    "backbones": list(BACKBONES),
                    "fedu2_full_train": "reuse valid existing full_r20",
                    "fedavg_full_train_rounds": FULL_ROUNDS,
                    "ft_ratios": "0.01,0.05,1.0",
                    "estimate_minutes": "30-40",
                    "stages_per_backbone": list(STAGES),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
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
        knapsack_mod._load_records(OUT_ROOT / "status.jsonl")
        if args.resume
        else {}
    )
    _write_summary(records)
    started = time.perf_counter()
    try:
        for method in BACKBONES:
            _run_arm(method, records, args)
        all_ok = all(
            records.get((DATASET, method, stage), {}).get("status") == "ok"
            for method in BACKBONES
            for stage in STAGES
        )
        if not all_ok:
            _write_summary(records)
            raise RuntimeError("not all PEMS-SF stages completed successfully")
        running_marker.unlink(missing_ok=True)
        done_marker.write_text(_now() + "\n", encoding="utf-8")
        _write_summary(records)
        print(
            f"[{_now()}] DONE PEMS-SF balanced pruning accuracy in "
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
