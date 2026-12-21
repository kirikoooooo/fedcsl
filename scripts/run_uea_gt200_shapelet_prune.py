#!/usr/bin/env python3
"""Run complete-Shapelet knapsack and scalar pruning on UEA datasets with n_train > 200.

The queue extends the active Demo 5 pruning protocol without changing it:
  - UEA datasets with n_train > 200 are ordered by ascending n_train.
  - SelfRegulationSCP1 and LSST are excluded because they are already in the
    current Demo 5 Shapelet knapsack protocol.
  - Backbones: pure FedAvg (``--sync-global-each-round``) and standard FedU2.
  - Training controls: wd=0, momentum=0; JointCL/JointKD/ScaleCL/ScaleKD/ACF
    and related weights are disabled.
  - Per dataset x backbone: 20-round full training -> full FT -> complete
    Shapelet global knapsack pruning at p=0.5 -> direct pruned FT, followed by
    magnitude and random scalar-parameter controls whose deleted scalar count
    exactly matches the knapsack plan's actual_deleted_cost.
  - No recovery or 25-round continuation is run.
  - Downstream evaluation: frozen encoder + linear probe at FT 1%/5%/100%
    (3 seeds, val_split=0.2, max_epoch=200).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_demo5_scalar_prune_compare as scalar_mod  # noqa: E402
import run_demo5_shapelet_knapsack as knapsack_mod  # noqa: E402


DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)
SPECS_CSV = ROOT / "data" / "uea_dataset_specs.csv"

MAIN_OUT_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune"
MAIN_KNAPSACK_ROOT = MAIN_OUT_ROOT / "knapsack"
MAIN_SCALAR_ROOT = MAIN_OUT_ROOT / "scalar"
MAIN_DATA_MD = ROOT / "data" / "uea_gt200_shapelet_prune.md"
MAIN_DOCS_MD = ROOT / "docs" / "uea_gt200_shapelet_prune.md"
MAIN_LOCK = ROOT / "result" / "queue_state" / "uea_gt200_shapelet_prune.lock"

SMOKE_OUT_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune_smoke"
SMOKE_KNAPSACK_ROOT = SMOKE_OUT_ROOT / "knapsack"
SMOKE_SCALAR_ROOT = SMOKE_OUT_ROOT / "scalar"
SMOKE_REPORT_MD = SMOKE_OUT_ROOT / "summary.md"
SMOKE_LOCK = ROOT / "result" / "queue_state" / "uea_gt200_shapelet_prune_smoke.lock"

DEMO5_UEA_DATASETS = ("SelfRegulationSCP1", "LSST")
BACKBONES = ("fedavg", "fedu2")
SCALAR_METHODS = ("magnitude", "random")

DEFAULT_SETTINGS = {
    "batch_size": 32,
    "workers": 1,
    "checkpoint": False,
    "prune_batch_size": 64,
}
DATASET_SETTINGS = {
    "Heartbeat": {"batch_size": 32, "workers": 1, "checkpoint": False, "prune_batch_size": 16},
    "EthanolConcentration": {"batch_size": 32, "workers": 1, "checkpoint": False, "prune_batch_size": 32},
    "PEMS-SF": {"batch_size": 16, "workers": 1, "checkpoint": True, "prune_batch_size": 8},
    "MotorImagery": {
        "batch_size": 4,
        "batch_size_fedu2": 2,
        "workers": 1,
        "checkpoint": True,
        "prune_batch_size": 2,
        "euclid_mm_fedu2": True,
    },
    "InsectWingbeat": {"batch_size": 32, "workers": 10, "checkpoint": False, "prune_batch_size": 16},
}

EST_FULL_MIN_ONE_ARM = {
    "Heartbeat": 7.5,
    "EthanolConcentration": 7.0,
    "PEMS-SF": 40.3,
    "JapaneseVowels": 3.9,
    "ArticularyWordRecognition": 1.4,
    "MotorImagery": 172.0,
    "FingerMovements": 2.1,
    "CharacterTrajectories": 4.9,
    "PhonemeSpectra": 14.3,
    "FaceDetection": 94.8,
    "SpokenArabicDigits": 30.1,
    "PenDigits": 21.6,
    "InsectWingbeat": 159.0,
}
EST_FT_SIX_RATIO_SEC = {
    "Heartbeat": 19.0,
    "EthanolConcentration": 16.0,
    "PEMS-SF": 40.4,
    "JapaneseVowels": 7.7,
    "ArticularyWordRecognition": 11.8,
    "MotorImagery": 131.6,
    "FingerMovements": 11.5,
    "CharacterTrajectories": 19.0,
    "PhonemeSpectra": 30.9,
    "FaceDetection": 103.7,
    "SpokenArabicDigits": 45.5,
    "PenDigits": 44.7,
    "InsectWingbeat": 241.8,
}
EST_PRUNE_MIN_ONE_ARM = {
    "Heartbeat": 2.0,
    "EthanolConcentration": 1.0,
    "PEMS-SF": 5.0,
    "JapaneseVowels": 0.5,
    "ArticularyWordRecognition": 0.5,
    "MotorImagery": 8.0,
    "FingerMovements": 0.5,
    "CharacterTrajectories": 1.0,
    "PhonemeSpectra": 3.0,
    "FaceDetection": 6.0,
    "SpokenArabicDigits": 3.0,
    "PenDigits": 1.0,
    "InsectWingbeat": 10.0,
}

FT_SOURCE_SCALE = 0.75
PROTOCOL_ID = "uea_gt200_shapelet_prune_v1"

ACTIVE_OUT_ROOT = MAIN_OUT_ROOT
ACTIVE_KNAP_ROOT = MAIN_KNAPSACK_ROOT
ACTIVE_SCALAR_ROOT = MAIN_SCALAR_ROOT
ACTIVE_DATA_MD = MAIN_DATA_MD
ACTIVE_DOCS_MD = MAIN_DOCS_MD
ACTIVE_DATASETS: list[str] = []
ACTIVE_SPECS: dict[str, dict[str, Any]] = {}
ACTIVE_SETTINGS: dict[str, dict[str, Any]] = {}
ACTIVE_METHODS: tuple[str, ...] = BACKBONES
ACTIVE_SCALAR_METHODS: tuple[str, ...] = SCALAR_METHODS
ACTIVE_FULL_ROUNDS = 20


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_specs() -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    with SPECS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = str(row.get("dataset", "")).strip()
            if not name:
                continue
            specs[name] = {
                "dataset": name,
                "n_train": int(float(row.get("n_train") or 0)),
                "n_test": int(float(row.get("n_test") or 0)),
                "n_channels": int(float(row.get("n_channels") or 0)),
                "series_length": str(row.get("series_length") or "").strip() or "var",
                "n_classes": int(float(row.get("n_classes") or 0)),
                "role": str(row.get("role") or "").strip(),
            }
    return specs


def _select_datasets(
    specs: dict[str, dict[str, Any]],
    *,
    min_train: int,
    exclude: set[str],
    requested: list[str] | None,
) -> list[str]:
    if requested:
        unknown = [name for name in requested if name not in specs]
        if unknown:
            raise SystemExit(f"unknown UEA dataset(s): {unknown}")
        chosen = [name for name in requested if name not in exclude]
        chosen.sort(key=lambda name: (int(specs[name]["n_train"]), name))
        return chosen
    candidates = [
        name
        for name, spec in specs.items()
        if int(spec["n_train"]) > int(min_train) and name not in exclude
    ]
    candidates.sort(key=lambda name: (int(specs[name]["n_train"]), name))
    return candidates


def _dataset_settings(dataset: str) -> dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)
    merged.update(DATASET_SETTINGS.get(dataset, {}))
    return merged


def _batch_size_for(settings: dict[str, Any], backbone: str) -> int:
    return int(settings.get(f"batch_size_{backbone}", settings["batch_size"]))


def _arm_env_overrides(dataset: str, backbone: str) -> dict[str, str]:
    settings = ACTIVE_SETTINGS.get(dataset, {})
    if backbone == "fedu2" and bool(settings.get("euclid_mm_fedu2")):
        return {"FEDCSL_EUCLID_MM": "1"}
    return {}


def _estimate_minutes(
    datasets: list[str],
    methods: tuple[str, ...],
    scalar_methods: tuple[str, ...],
) -> tuple[float, dict[str, float]]:
    detail: dict[str, float] = {}
    total = 0.0
    ft_runs_per_backbone = 2 + len(scalar_methods)
    for dataset in datasets:
        full = float(EST_FULL_MIN_ONE_ARM.get(dataset, 10.0)) * len(methods)
        ft = (
            float(EST_FT_SIX_RATIO_SEC.get(dataset, 30.0))
            * FT_SOURCE_SCALE
            * ft_runs_per_backbone
            * len(methods)
            / 60.0
        )
        prune = float(EST_PRUNE_MIN_ONE_ARM.get(dataset, 2.0)) * len(methods)
        subtotal = full + ft + prune
        detail[dataset] = round(subtotal, 1)
        total += subtotal
    return total, detail


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _load_knapsack_records() -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in _read_jsonl(ACTIVE_KNAP_ROOT / "status.jsonl"):
        records[(str(rec.get("dataset")), str(rec.get("method")), str(rec.get("stage")))] = rec
    return records


def _load_scalar_records() -> dict[tuple[str, str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for rec in _read_jsonl(ACTIVE_SCALAR_ROOT / "status.jsonl"):
        key = (
            str(rec.get("dataset")),
            str(rec.get("backbone")),
            str(rec.get("prune_method")),
            str(rec.get("stage")),
        )
        records[key] = rec
    return records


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
    return f"{_fmt(rec.get('ft1p_mean'))}/{_fmt(rec.get('ft5p_mean'))}/{_fmt(rec.get('ft100p_mean'))}"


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


def _state_text() -> str:
    if (ACTIVE_OUT_ROOT / "FAILED").is_file():
        return "FAILED"
    if (ACTIVE_OUT_ROOT / "WAITING").is_file():
        return "WAITING_REFERENCE"
    if (ACTIVE_OUT_ROOT / "RUNNING").is_file():
        return "RUNNING"
    if (ACTIVE_OUT_ROOT / "DONE").is_file():
        return "DONE"
    return "STOPPED/INCOMPLETE"


def _current_stage() -> dict[str, Any] | None:
    path = ACTIVE_OUT_ROOT / "CURRENT.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_current(dataset: str, backbone: str, stage: str) -> None:
    payload = {
        "ts": _now(),
        "dataset": dataset,
        "backbone": backbone,
        "stage": stage,
        "pid": os.getpid(),
    }
    _atomic_write(ACTIVE_OUT_ROOT / "CURRENT.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _arm_complete(
    dataset: str,
    backbone: str,
    kn_records: dict[tuple[str, str, str], dict[str, Any]],
    scalar_records: dict[tuple[str, str, str, str], dict[str, Any]],
) -> bool:
    kn_stages = ("full_train", "full_r20_ft", "prune", "pruned_pre_ft")
    if any(
        not (kn_records.get((dataset, backbone, stage), {}).get("status") == "ok")
        for stage in kn_stages
    ):
        return False
    for method in ACTIVE_SCALAR_METHODS:
        for stage in ("prepare", "pruned_pre_ft"):
            if scalar_records.get((dataset, backbone, method, stage), {}).get("status") != "ok":
                return False
    return True


def _render_summary(
    kn_records: dict[tuple[str, str, str], dict[str, Any]],
    scalar_records: dict[tuple[str, str, str, str], dict[str, Any]],
) -> str:
    total_arms = len(ACTIVE_DATASETS) * len(ACTIVE_METHODS)
    stages_per_arm = 4 + 2 * len(ACTIVE_SCALAR_METHODS)
    arm_done = 0
    stage_done = 0
    for dataset in ACTIVE_DATASETS:
        for backbone in ACTIVE_METHODS:
            if _arm_complete(dataset, backbone, kn_records, scalar_records):
                arm_done += 1
            for stage in ("full_train", "full_r20_ft", "prune", "pruned_pre_ft"):
                if kn_records.get((dataset, backbone, stage), {}).get("status") == "ok":
                    stage_done += 1
            for method in ACTIVE_SCALAR_METHODS:
                for stage in ("prepare", "pruned_pre_ft"):
                    if scalar_records.get((dataset, backbone, method, stage), {}).get("status") == "ok":
                        stage_done += 1

    current = _current_stage()
    current_text = "—"
    if current:
        current_text = f"{current.get('dataset')} / {current.get('backbone')} / {current.get('stage')}"

    estimate_line = None
    estimate_path = ACTIVE_OUT_ROOT / "estimate.json"
    if estimate_path.is_file():
        try:
            estimate = json.loads(estimate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            estimate = None
        if estimate:
            estimate_line = (
                f"- 预计运行：{estimate.get('estimate_hours', '—')}h"
                f"（{estimate.get('estimate_minutes', '—')} min；不含 Demo5 等待与冒烟）"
            )

    lines = [
        "# UEA n_train>200 完整 Shapelet Knapsack 剪枝实验",
        "",
        f"- 更新时间：{_now()}",
        f"- 状态：{_state_text()}",
        f"- 当前阶段：{current_text}",
        f"- 进度：arms {arm_done}/{total_arms}；stages {stage_done}/{total_arms * stages_per_arm}",
        *([estimate_line] if estimate_line else []),
        "- 协议：K=10，α=0.1，seed=42，batch=32（显存受限数据集使用既有安全批大小与梯度检查点）；20r 全量后直接剪枝评估，不做 5r 恢复或 25r 续训。",
        "- 对照训练侧：`wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；JointCL/JointKD/ScaleCL/ScaleKD/ACF 及其权重全部关闭/清零。",
        f"- 剪枝：完整 Shapelet Knapsack，目标实际参数量剪枝率 `p={knapsack_mod.PRUNE_RATE:.2f}`，`cost=D*L`，`min_slots_per_scale={knapsack_mod.MIN_SLOTS_PER_SCALE}`，预算模式 `{knapsack_mod.BUDGET_MODE}`，分配模式 `{knapsack_mod.ALLOCATION_MODE}`，重要性 `{knapsack_mod.IMPORTANCE_METHOD}`；不可精确达到目标时报告 `abs_budget_error`；标量对照删除数严格等于 Knapsack 计划 `actual_deleted_cost`，槽位保持不变。",
        "- 下游：冻结 encoder + 线性头，FT 1%/5%/100%，3 seeds，val_split=0.2，max_epoch=200。",
        "- 数据集规则：从 UEA 规格表选择 `n_train > 200` 且未纳入当前 Demo5 剪枝协议的数据集；按 `n_train` 升序串行执行。`SelfRegulationSCP1`、`LSST` 已在 Demo5 中完成，故排除。",
        f"- 实时进度：`tail -f {_rel(ACTIVE_OUT_ROOT / 'status.jsonl')}`；队列日志见 `{_rel(ACTIVE_OUT_ROOT / 'queue.log')}`。",
        "",
        "## 数据集顺序",
        "",
        "| # | Dataset | Train | Test | C | T | Classes |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for index, dataset in enumerate(ACTIVE_DATASETS, start=1):
        spec = ACTIVE_SPECS.get(dataset, {})
        lines.append(
            f"| {index} | {dataset} | {spec.get('n_train', '—')} | {spec.get('n_test', '—')} | "
            f"{spec.get('n_channels', '—')} | {spec.get('series_length', '—')} | {spec.get('n_classes', '—')} |"
        )

    lines += [
        "",
        "## 1. 精度对比",
        "",
        "每格顺序均为 `FT 1% /5% /100%`。`Full@20` 为剪枝源模型；`Knapsack@20` 为完整 Shapelet 剪枝后的直接结果；`Magnitude`、`Random` 为与 Knapsack 同删除标量数、但保留全部槽位的标量参数剪枝对照。",
        "",
        "| Dataset | Backbone | Full@20 | Knapsack@20 | Magnitude@20 | Random@20 | ΔKnapsack | ΔMagnitude | ΔRandom |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in ACTIVE_DATASETS:
        for backbone in ACTIVE_METHODS:
            full = kn_records.get((dataset, backbone, "full_r20_ft"))
            knap = kn_records.get((dataset, backbone, "pruned_pre_ft"))
            mag = scalar_records.get((dataset, backbone, "magnitude", "pruned_pre_ft"))
            rnd = scalar_records.get((dataset, backbone, "random", "pruned_pre_ft"))
            lines.append(
                f"| {dataset} | {backbone} | {_ft_tuple(full)} | {_ft_tuple(knap)} | "
                f"{_ft_tuple(mag)} | {_ft_tuple(rnd)} | {_delta_tuple(knap, full)} | "
                f"{_delta_tuple(mag, full)} | {_delta_tuple(rnd, full)} |"
            )

    lines += [
        "",
        "## 2. 结构预算",
        "",
        "| Dataset | Backbone | Original slots | Knapsack slots | Target cost prune | Actual cost prune | Budget error | Deleted scalars | Scalar retained slots |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ACTIVE_DATASETS:
        for backbone in ACTIVE_METHODS:
            plan = kn_records.get((dataset, backbone, "prune"))
            mag = scalar_records.get((dataset, backbone, "magnitude", "prepare"))
            rnd = scalar_records.get((dataset, backbone, "random", "prepare"))
            deleted = "—"
            if mag and mag.get("status") == "ok":
                deleted = str(mag.get("scalar_deleted_parameters"))
                if rnd and rnd.get("status") == "ok" and rnd.get("scalar_deleted_parameters") != mag.get("scalar_deleted_parameters"):
                    deleted = f"{deleted}/{rnd.get('scalar_deleted_parameters')}"
            retained = "—"
            if mag and mag.get("status") == "ok":
                retained = f"{mag.get('scalar_retained_slots')}/{mag.get('scalar_original_slots')}"
            lines.append(
                f"| {dataset} | {backbone} | {plan.get('original_slots', '—') if plan else '—'} | "
                f"{plan.get('retained_slots', '—') if plan else '—'} | 0.50 | "
                f"{_fmt(plan.get('actual_prune_rate')) if plan else '—'} | "
                f"{_fmt(plan.get('abs_budget_error')) if plan else '—'} | {deleted} | {retained} |"
            )

    lines.append("")
    return "\n".join(lines)


def _write_summary(*_args: Any, **_kwargs: Any) -> None:
    kn_records = _load_knapsack_records()
    scalar_records = _load_scalar_records()
    text = _render_summary(kn_records, scalar_records)
    _atomic_write(ACTIVE_OUT_ROOT / "summary.md", text)
    if ACTIVE_DATA_MD != ACTIVE_OUT_ROOT / "summary.md":
        _atomic_write(ACTIVE_DATA_MD, text)
        _atomic_write(ACTIVE_DOCS_MD, text)


def _append_unified(rec: dict[str, Any], suite: str) -> None:
    ACTIVE_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    payload = dict(rec)
    payload["suite"] = suite
    with (ACTIVE_OUT_ROOT / "status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_lock() -> None:
    lock_path = SMOKE_LOCK if ACTIVE_OUT_ROOT == SMOKE_OUT_ROOT else MAIN_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_file():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            old_pid = 0
        if old_pid and old_pid != os.getpid() and _pid_alive(old_pid):
            raise SystemExit(f"queue already running with PID {old_pid}: {lock_path}")
    lock_path.write_text(str(os.getpid()), encoding="utf-8")


def _release_lock() -> None:
    lock_path = SMOKE_LOCK if ACTIVE_OUT_ROOT == SMOKE_OUT_ROOT else MAIN_LOCK
    try:
        if lock_path.is_file() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink()
    except OSError:
        pass


def _wait_for_reference(args: argparse.Namespace) -> None:
    markers = [Path(args.reference_knapsack_done), Path(args.reference_scalar_done)]
    failed_markers = [path.parent / "FAILED" for path in markers]
    waiting_marker = ACTIVE_OUT_ROOT / "WAITING"
    waiting_marker.write_text(_now() + "\n", encoding="utf-8")
    _write_summary()
    started = time.time()
    print(
        f"[{_now()}] WAITING reference DONE markers: "
        + ", ".join(_rel(path) or str(path) for path in markers),
        flush=True,
    )
    try:
        while True:
            for path in failed_markers:
                if path.is_file():
                    raise RuntimeError(f"reference failed: {_rel(path)}: {path.read_text(errors='replace').strip()}")
            if all(path.is_file() for path in markers):
                return
            if args.reference_timeout_min > 0 and time.time() - started > args.reference_timeout_min * 60:
                raise TimeoutError("timed out waiting for reference DONE markers")
            time.sleep(max(1, int(args.poll_seconds)))
    finally:
        try:
            waiting_marker.unlink()
        except OSError:
            pass


def _configure_modules(args: argparse.Namespace, smoke: bool) -> None:
    global ACTIVE_OUT_ROOT, ACTIVE_KNAP_ROOT, ACTIVE_SCALAR_ROOT, ACTIVE_DATA_MD, ACTIVE_DOCS_MD
    global ACTIVE_DATASETS, ACTIVE_SPECS, ACTIVE_SETTINGS, ACTIVE_METHODS, ACTIVE_SCALAR_METHODS, ACTIVE_FULL_ROUNDS

    if smoke:
        ACTIVE_OUT_ROOT = SMOKE_OUT_ROOT
        ACTIVE_KNAP_ROOT = SMOKE_KNAPSACK_ROOT
        ACTIVE_SCALAR_ROOT = SMOKE_SCALAR_ROOT
        ACTIVE_DATA_MD = SMOKE_REPORT_MD
        ACTIVE_DOCS_MD = SMOKE_REPORT_MD
        ACTIVE_FULL_ROUNDS = 1
    else:
        ACTIVE_OUT_ROOT = MAIN_OUT_ROOT
        ACTIVE_KNAP_ROOT = MAIN_KNAPSACK_ROOT
        ACTIVE_SCALAR_ROOT = MAIN_SCALAR_ROOT
        ACTIVE_DATA_MD = MAIN_DATA_MD
        ACTIVE_DOCS_MD = MAIN_DOCS_MD
        ACTIVE_FULL_ROUNDS = 20

    ACTIVE_METHODS = tuple(args.methods)
    ACTIVE_SCALAR_METHODS = tuple(args.prune_methods)
    ACTIVE_SPECS = _load_specs()
    requested = [item.strip() for item in str(args.datasets).split(",") if item.strip()] if args.datasets else None
    exclude = set(DEMO5_UEA_DATASETS)
    if args.exclude:
        exclude.update(item.strip() for item in str(args.exclude).split(",") if item.strip())
    ACTIVE_DATASETS = _select_datasets(
        ACTIVE_SPECS,
        min_train=int(args.min_train),
        exclude=exclude,
        requested=requested,
    )
    if not ACTIVE_DATASETS:
        raise SystemExit("no datasets selected")
    ACTIVE_SETTINGS = {name: _dataset_settings(name) for name in ACTIVE_DATASETS}

    knapsack_mod.PY = PY
    knapsack_mod.OUT_ROOT = ACTIVE_KNAP_ROOT
    knapsack_mod.DATA_MD = ACTIVE_DATA_MD
    knapsack_mod.DOCS_MD = ACTIVE_DOCS_MD
    knapsack_mod.LOCK_PATH = ACTIVE_OUT_ROOT / "knapsack.lock"
    knapsack_mod.DATASETS = tuple(ACTIVE_DATASETS)
    knapsack_mod.METHODS = ACTIVE_METHODS
    knapsack_mod.FULL_ROUNDS = ACTIVE_FULL_ROUNDS
    knapsack_mod.PRUNE_RATE = float(args.prune_rate)
    knapsack_mod.MIN_SLOTS_PER_SCALE = int(args.min_slots_per_scale)
    knapsack_mod.BUDGET_MODE = str(args.budget_mode)
    knapsack_mod.ALLOCATION_MODE = str(getattr(args, "allocation_mode", "parameter_constrained"))
    knapsack_mod.IMPORTANCE_METHOD = str(args.importance_method)
    knapsack_mod.SERVER_GPU = int(args.gpu)
    knapsack_mod.CLIENT_GPUS = str(args.client_gpus)
    knapsack_mod.PROTOCOL_ID = PROTOCOL_ID

    scalar_mod.PY = PY
    scalar_mod.REF_ROOT = ACTIVE_KNAP_ROOT
    scalar_mod.OUT_ROOT = ACTIVE_SCALAR_ROOT
    scalar_mod.DATA_MD = ACTIVE_DATA_MD
    scalar_mod.DOCS_MD = ACTIVE_DOCS_MD
    scalar_mod.LOCK_PATH = ACTIVE_OUT_ROOT / "scalar.lock"
    scalar_mod.DATASETS = tuple(ACTIVE_DATASETS)
    scalar_mod.BACKBONES = ACTIVE_METHODS
    scalar_mod.PRUNE_METHODS = ACTIVE_SCALAR_METHODS
    scalar_mod.FULL_ROUNDS = ACTIVE_FULL_ROUNDS
    scalar_mod.SERVER_GPU = int(args.gpu)
    scalar_mod.CLIENT_GPUS = str(args.client_gpus)
    scalar_mod.PROTOCOL_ID = PROTOCOL_ID

    orig_kn_training = knapsack_mod._training_cmd
    orig_kn_prune = knapsack_mod._prune_cmd
    orig_kn_append = knapsack_mod._append_record
    orig_scalar_append = scalar_mod._append_scalar_record

    def patched_kn_training(**kwargs: Any) -> list[str]:
        cmd = orig_kn_training(**kwargs)
        settings = ACTIVE_SETTINGS[str(kwargs["dataset"])]
        if bool(settings.get("checkpoint")):
            cmd += ["-c", "True"]
        return cmd

    def patched_kn_prune(**kwargs: Any) -> list[str]:
        cmd = orig_kn_prune(**kwargs)
        settings = ACTIVE_SETTINGS[str(kwargs["dataset"])]
        method = str(kwargs["method"])
        batch = str(int(settings.get(f"prune_batch_size_{method}", settings.get("prune_batch_size", 64))))
        index = cmd.index("--batch-size") + 1
        cmd[index] = batch
        return cmd

    def patched_kn_append(records: dict[tuple[str, str, str], dict[str, Any]], rec: dict[str, Any]) -> None:
        orig_kn_append(records, rec)
        _append_unified(rec, "knapsack")

    def patched_scalar_append(records: dict[tuple[str, str, str, str], dict[str, Any]], rec: dict[str, Any]) -> None:
        orig_scalar_append(records, rec)
        _append_unified(rec, "scalar")

    knapsack_mod._training_cmd = patched_kn_training
    knapsack_mod._prune_cmd = patched_kn_prune
    knapsack_mod._append_record = patched_kn_append
    knapsack_mod._write_summary = _write_summary
    scalar_mod._append_scalar_record = patched_scalar_append
    scalar_mod._write_summary = _write_summary


def _run_arm(
    *,
    dataset: str,
    backbone: str,
    kn_records: dict[tuple[str, str, str], dict[str, Any]],
    scalar_records: dict[tuple[str, str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    settings = ACTIVE_SETTINGS[dataset]
    batch_size = _batch_size_for(settings, backbone)
    knapsack_mod.BATCH_SIZE = batch_size
    knapsack_mod.CLIENT_WORKERS = int(settings["workers"])
    scalar_mod.BATCH_SIZE = batch_size
    scalar_mod.CLIENT_WORKERS = int(settings["workers"])
    knapsack_mod._ensure_dirs()
    scalar_mod._ensure_dirs()

    kn_paths = knapsack_mod._paths(dataset, backbone)
    kn_paths["ckpt_dir"].mkdir(parents=True, exist_ok=True)
    kn_paths["log_dir"].mkdir(parents=True, exist_ok=True)
    knapsack_mod._write_configs(dataset, backbone)
    scalar_mod._write_configs(dataset, backbone)

    if not knapsack_mod._stage_ok(kn_records, dataset, backbone, "full_train", [kn_paths["full_r20"]]):
        _write_current(dataset, backbone, "full_train")
        knapsack_mod._run_training_stage(
            stage="full_train",
            dataset=dataset,
            method=backbone,
            paths=kn_paths,
            records=kn_records,
            rounds=ACTIVE_FULL_ROUNDS,
            final_checkpoint=kn_paths["full_r20"],
            description=f"uea_gt200_{dataset}_{backbone}_full_r{ACTIVE_FULL_ROUNDS}",
            load_state=None,
            plan=None,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{backbone}/full_train", flush=True)

    if not knapsack_mod._stage_ok(kn_records, dataset, backbone, "full_r20_ft", [kn_paths["stripped"] / "full_r20_ft.pt"]):
        _write_current(dataset, backbone, "full_r20_ft")
        knapsack_mod._run_ft_stage(
            stage="full_r20_ft",
            dataset=dataset,
            method=backbone,
            paths=kn_paths,
            records=kn_records,
            source_checkpoint=kn_paths["full_r20"],
            use_plan=False,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{backbone}/full_r20_ft", flush=True)

    prune_required = [kn_paths["plan"], kn_paths["pruned_encoder"]]
    if backbone == "fedu2":
        prune_required.append(kn_paths["pruned_full"])
    if not knapsack_mod._stage_ok(kn_records, dataset, backbone, "prune", prune_required):
        _write_current(dataset, backbone, "knapsack_prune")
        knapsack_mod._run_prune_stage(
            dataset=dataset,
            method=backbone,
            paths=kn_paths,
            records=kn_records,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{backbone}/prune", flush=True)

    if not knapsack_mod._stage_ok(
        kn_records,
        dataset,
        backbone,
        "pruned_pre_ft",
        [kn_paths["stripped"] / "pruned_pre_ft.pt"],
    ):
        _write_current(dataset, backbone, "knapsack_pruned_pre_ft")
        knapsack_mod._run_ft_stage(
            stage="pruned_pre_ft",
            dataset=dataset,
            method=backbone,
            paths=kn_paths,
            records=kn_records,
            source_checkpoint=kn_paths["pruned_encoder"],
            use_plan=True,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{backbone}/pruned_pre_ft", flush=True)

    for prune_method in ACTIVE_SCALAR_METHODS:
        _write_current(dataset, backbone, f"scalar_{prune_method}")
        scalar_mod._run_arm(
            dataset=dataset,
            backbone=backbone,
            prune_method=prune_method,
            records=scalar_records,
            args=args,
        )


def _verify_complete(
    kn_records: dict[tuple[str, str, str], dict[str, Any]],
    scalar_records: dict[tuple[str, str, str, str], dict[str, Any]],
) -> bool:
    return all(
        _arm_complete(dataset, backbone, kn_records, scalar_records)
        for dataset in ACTIVE_DATASETS
        for backbone in ACTIVE_METHODS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="", help="Comma-separated UEA datasets; default selects n_train > --min-train")
    parser.add_argument("--min-train", type=int, default=200)
    parser.add_argument("--exclude", default="", help="Additional comma-separated datasets to exclude")
    parser.add_argument("--methods", default=",".join(BACKBONES))
    parser.add_argument("--prune-methods", default=",".join(SCALAR_METHODS))
    parser.add_argument("--prune-rate", type=float, default=0.50)
    parser.add_argument("--min-slots-per-scale", type=int, default=3)
    parser.add_argument("--budget-mode", choices=["closest", "at_most"], default="closest")
    parser.add_argument(
        "--allocation-mode",
        choices=[
            "parameter_constrained",
            "slot_balanced",
            "balanced_branch",
            "global_importance",
        ],
        default="parameter_constrained",
    )
    parser.add_argument("--importance-method", choices=["std", "mean_abs"], default="std")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--wait-for-reference", action="store_true")
    parser.add_argument(
        "--reference-knapsack-done",
        default=str(ROOT / "result" / "demo5_shapelet_knapsack" / "DONE"),
    )
    parser.add_argument(
        "--reference-scalar-done",
        default=str(ROOT / "result" / "demo5_scalar_prune_compare" / "DONE"),
    )
    parser.add_argument("--reference-timeout-min", type=int, default=180)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--smoke-test", action="store_true", help="Run one dataset with 1 round in an isolated smoke directory")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    methods = tuple(item.strip() for item in str(args.methods).split(",") if item.strip())
    prune_methods = tuple(item.strip() for item in str(args.prune_methods).split(",") if item.strip())
    if not methods or any(method not in BACKBONES for method in methods):
        raise SystemExit(f"unsupported method in {methods}; expected subset of {BACKBONES}")
    if not prune_methods or any(method not in SCALAR_METHODS for method in prune_methods):
        raise SystemExit(f"unsupported prune method in {prune_methods}; expected subset of {SCALAR_METHODS}")
    if not 0.0 <= float(args.prune_rate) <= 1.0:
        raise SystemExit("--prune-rate must be in [0, 1]")
    args.methods = methods
    args.prune_methods = prune_methods

    if args.smoke_test:
        args.datasets = args.datasets or "Heartbeat"

    _configure_modules(args, smoke=bool(args.smoke_test))
    if args.smoke_test and not args.datasets:
        raise SystemExit("smoke test needs a dataset")

    total_min, detail = _estimate_minutes(ACTIVE_DATASETS, methods, prune_methods)
    estimate = {
        "estimate_minutes": round(total_min, 1),
        "estimate_hours": round(total_min / 60.0, 2),
        "detail_minutes": detail,
        "datasets": ACTIVE_DATASETS,
        "methods": list(methods),
        "prune_methods": list(prune_methods),
        "full_rounds": ACTIVE_FULL_ROUNDS,
        "prune_rate": float(args.prune_rate),
        "smoke_test": bool(args.smoke_test),
        "note": "Estimate uses historical 20-round UEA timings for the two-backbone full protocol, including 8 downstream FT runs per dataset. Waiting time for Demo 5 is excluded.",
    }
    print(json.dumps(estimate, ensure_ascii=False, indent=2), flush=True)
    if args.estimate_only:
        return 0

    ACTIVE_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ACTIVE_KNAP_ROOT.mkdir(parents=True, exist_ok=True)
    ACTIVE_SCALAR_ROOT.mkdir(parents=True, exist_ok=True)
    _acquire_lock()
    if not ACTIVE_DATA_MD.is_file() and ACTIVE_DATA_MD != ACTIVE_OUT_ROOT / "summary.md":
        ACTIVE_DATA_MD.parent.mkdir(parents=True, exist_ok=True)
        ACTIVE_DOCS_MD.parent.mkdir(parents=True, exist_ok=True)
    for marker in ("RUNNING", "WAITING", "DONE", "FAILED"):
        try:
            (ACTIVE_OUT_ROOT / marker).unlink()
        except OSError:
            pass
    _atomic_write(ACTIVE_OUT_ROOT / "estimate.json", json.dumps(estimate, ensure_ascii=False, indent=2) + "\n")

    try:
        if args.wait_for_reference:
            _wait_for_reference(args)
        (ACTIVE_OUT_ROOT / "RUNNING").write_text(_now() + "\n", encoding="utf-8")
        _write_summary()

        kn_records = {} if args.force else _load_knapsack_records()
        scalar_records = {} if args.force else _load_scalar_records()
        for dataset in ACTIVE_DATASETS:
            for backbone in ACTIVE_METHODS:
                print(f"[{_now()}] ARM START {dataset}/{backbone}", flush=True)
                env_overrides = _arm_env_overrides(dataset, backbone)
                previous_env = {key: os.environ.get(key) for key in env_overrides}
                os.environ.update(env_overrides)
                try:
                    _run_arm(
                        dataset=dataset,
                        backbone=backbone,
                        kn_records=kn_records,
                        scalar_records=scalar_records,
                        args=args,
                    )
                finally:
                    for key, value in previous_env.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                print(f"[{_now()}] ARM END {dataset}/{backbone}", flush=True)

        _write_summary()
        if not _verify_complete(kn_records, scalar_records):
            raise RuntimeError("queue ended with incomplete arms")
        (ACTIVE_OUT_ROOT / "DONE").write_text(_now() + "\n", encoding="utf-8")
        print(f"[{_now()}] ALL DONE", flush=True)
        return 0
    except Exception as exc:
        (ACTIVE_OUT_ROOT / "FAILED").write_text(
            f"{_now()} {type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        _write_summary()
        print(f"[{_now()}] FAILED: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        try:
            (ACTIVE_OUT_ROOT / "RUNNING").unlink()
        except OSError:
            pass
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
