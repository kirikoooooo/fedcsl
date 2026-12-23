#!/usr/bin/env python3
"""Run complete-Shapelet global knapsack pruning on the five demo datasets.

Protocol
  - Datasets: Epilepsy, UWaveGestureLibrary, SelfRegulationSCP1, LSST, HAR.
  - Backbones: FedAvg (pure baseline, --sync-global-each-round) and FedU2.
  - Controls: training wd=0, momentum=0; JointCL/JointKD/ScaleCL/ScaleKD/ACF off.
  - Each arm: 20-round full training -> prune at target cost rate -> direct
    frozen-encoder downstream evaluation.  No post-prune recovery or 25-round
    continuation is run.  Complete D x L Shapelets are retained or removed
    only as whole units by global knapsack DP.
  - Downstream: frozen-encoder linear probe at FT 1%/5%/100% (3 seeds,
    val_split=0.2, max_epoch=200).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

OUT_ROOT = ROOT / "result" / "demo5_shapelet_knapsack"
DATA_MD = ROOT / "data" / "demo5_shapelet_knapsack.md"
DOCS_MD = ROOT / "docs" / "demo5_shapelet_knapsack.md"
LOCK_PATH = ROOT / "result" / "queue_state" / "demo5_shapelet_knapsack.lock"

DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
    "HAR",
)
METHODS = ("fedavg", "fedu2")

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
CLIENT_WORKERS = 1
SERVER_GPU = 0
CLIENT_GPUS = "0"

FULL_ROUNDS = 20
PRUNE_RATE = 0.50
MIN_SLOTS_PER_SCALE = 3
BUDGET_MODE = "closest"
ALLOCATION_MODE = "parameter_constrained"
IMPORTANCE_METHOD = "std"

FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
PROTOCOL_ID = "demo5_shapelet_knapsack_v1"

STAGES = (
    "full_train",
    "full_r20_ft",
    "prune",
    "pruned_pre_ft",
)

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[^|]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?"
    r"n_train=(?P<n_train>[0-9]+)\s+n_classes=(?P<n_classes>[0-9]+).*?"
    r"subset_sizes=(?P<sizes>[0-9.:,]+)"
)
ABLATION_FLAGS = (
    "UseJointCL",
    "UseJointKD",
    "UseScaleCL",
    "UseScaleKD",
    "UseACF",
    "UseProdictor",
    "UseMTLHomo",
    "UseDistribution",
    "UseScaleDep",
    "UseGlobalDirectionDiversity",
)

# Rough wall-clock estimate for --estimate-only (minutes).
EST_FULL_MIN = {
    ("Epilepsy", "fedavg"): 1.0,
    ("Epilepsy", "fedu2"): 1.2,
    ("UWaveGestureLibrary", "fedavg"): 0.8,
    ("UWaveGestureLibrary", "fedu2"): 1.1,
    ("SelfRegulationSCP1", "fedavg"): 1.8,
    ("SelfRegulationSCP1", "fedu2"): 2.8,
    ("LSST", "fedavg"): 5.0,
    ("LSST", "fedu2"): 8.0,
    ("HAR", "fedavg"): 9.0,
    ("HAR", "fedu2"): 16.0,
}
EST_FT_MIN = {
    "Epilepsy": 0.2,
    "UWaveGestureLibrary": 0.2,
    "SelfRegulationSCP1": 0.3,
    "LSST": 0.8,
    "HAR": 1.2,
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _sanitize(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def _paths(dataset: str, method: str) -> dict[str, Path]:
    arm_root = OUT_ROOT / "checkpoints" / dataset / method
    return {
        "config": OUT_ROOT / "configs" / f"cfg_{dataset}_{method}.yml",
        "probe_config": OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml",
        "log_dir": OUT_ROOT / "logs" / dataset / method,
        "run_dir": OUT_ROOT / "runs" / dataset / method,
        "ckpt_dir": arm_root,
        "plan": OUT_ROOT / "plans" / dataset / method / "p50_knapsack_plan.json",
        "full_r20": arm_root / f"full_r{FULL_ROUNDS}.pt",
        "pruned_encoder": arm_root / "pruned_r20_encoder.pt",
        "pruned_full": arm_root / "pruned_r20_full.pt",
        "stripped": OUT_ROOT / "stripped" / dataset / method,
    }


def _ensure_dirs() -> None:
    for path in (
        OUT_ROOT,
        OUT_ROOT / "configs",
        OUT_ROOT / "logs",
        OUT_ROOT / "plans",
        OUT_ROOT / "runs",
        OUT_ROOT / "checkpoints",
        OUT_ROOT / "stripped",
        DATA_MD.parent,
        DOCS_MD.parent,
        LOCK_PATH.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _control_config(dataset: str, method: str, rounds: int, description: str) -> dict[str, Any]:
    source = ROOT / "config" / ("configAVG.yml" if method == "fedavg" else "configFedU2.yml")
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")) or {})
    cfg["dataset"] = dataset
    cfg["algo"] = method
    cfg["description"] = description
    params = cfg.setdefault("model", {}).setdefault("params", {})
    params["dist_measure"] = "mix"
    params["lr"] = 0.01
    params["batch_size"] = BATCH_SIZE
    params["wd"] = 0.0
    params["momentum"] = 0.0
    params["loss_base_weight"] = 1.0
    params["loss_joint_weight"] = 0.0
    params["loss_scale_local_weight"] = 0.0
    params["loss_scale_global_weight"] = 0.0
    fed = cfg.setdefault("federated", {})
    fed.update(
        {
            "numClient": NUM_CLIENTS,
            "numRound": int(rounds),
            "numEpoch": 1,
            "dirichlet_alpha": ALPHA,
            "use_client_selection": False,
            "client_selection_ratio": 0.6,
            "checkpoint_every": 0,
            "auto_resume": False,
        }
    )
    ablation = cfg.setdefault("ablation", {})
    for key in ABLATION_FLAGS:
        ablation[key] = False
    for key in ("scale_transfer", "scale_cl", "scale_reg", "scale_dep"):
        cfg.pop(key, None)
    ev = cfg.setdefault("evaluation", {})
    ev["protocol"] = "svm"
    ev["round_eval_interval"] = 10000
    lp = ev.setdefault("linear_probe", {})
    lp.update(
        {
            "lr": 0.001,
            "wd": 0.0001,
            "batch_size": 256,
            "max_epoch": 200,
            "eval_interval": 1,
            "seed": SEED,
        }
    )
    return cfg


def _write_configs(dataset: str, method: str) -> tuple[Path, Path]:
    paths = _paths(dataset, method)
    train_cfg = _control_config(
        dataset,
        method,
        FULL_ROUNDS,
        f"d5skn_{dataset}_{method}_train_protocol",
    )
    paths["config"].write_text(
        yaml.safe_dump(train_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    probe_cfg = _control_config(
        dataset,
        "fedavg",
        0,
        f"d5skn_{dataset}_probe_protocol",
    )
    paths["probe_config"].write_text(
        yaml.safe_dump(probe_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return paths["config"], paths["probe_config"]


def _base_env(run_id: str, gpu: int, client_gpus: str) -> dict[str, str]:
    run_root = OUT_ROOT / "runs" / run_id
    return {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu)),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        "FEDCSL_RESULT_ROOT": str(run_root / "result"),
        "FEDCSL_CHECKPOINT_ROOT": str(run_root / "checkpoint"),
        "FEDCSL_RESUME_DIR": str(run_root / "resume"),
    }


def _run_cmd(
    cmd: list[str],
    *,
    log_path: Path,
    run_id: str,
    gpu: int,
    client_gpus: str,
) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **_base_env(run_id, gpu, client_gpus)}
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
    return int(proc.returncode), float(time.perf_counter() - started)


def _training_cmd(
    *,
    dataset: str,
    method: str,
    config_path: Path,
    rounds: int,
    description: str,
    final_checkpoint: Path,
    load_state: Path | None = None,
    plan: Path | None = None,
    gpu: int = SERVER_GPU,
    client_gpus: str = CLIENT_GPUS,
) -> list[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        dataset,
        "--config",
        str(config_path),
        "--algo",
        method,
        "--num-client",
        str(NUM_CLIENTS),
        "--num-rounds",
        str(rounds),
        "--num-epoch",
        "1",
        "--dirichlet-alpha",
        str(ALPHA),
        "--seed",
        str(SEED),
        "--batch-size",
        str(BATCH_SIZE),
        "--server-gpu",
        str(gpu),
        "--client-gpus",
        str(client_gpus),
        "--client-workers",
        str(CLIENT_WORKERS),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--description",
        description,
        "--save-final-checkpoint",
        "--final-checkpoint-path",
        str(final_checkpoint),
        "--disable-joint-cl",
        "--disable-joint-kd",
        "--disable-scale-cl",
        "--disable-scale-kd",
        "--disable-acf",
        "--loss-joint-weight",
        "0",
        "--loss-scale-local-weight",
        "0",
        "--loss-scale-global-weight",
        "0",
    ]
    if method == "fedavg":
        cmd.append("--sync-global-each-round")
    if load_state is not None:
        cmd += ["--load-state", str(load_state)]
    if plan is not None:
        cmd += ["--shapelet-knapsack-plan", str(plan)]
    return cmd


def _prune_cmd(
    *,
    dataset: str,
    method: str,
    load_state: Path,
    paths: dict[str, Path],
    prune_rate: float,
    min_slots_per_scale: int,
    budget_mode: str,
    allocation_mode: str,
    importance_method: str,
) -> list[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "prune_shapelet_checkpoint.py"),
        "--dataset",
        dataset,
        "--load-state",
        str(load_state),
        "--prune-rate",
        str(prune_rate),
        "--min-slots-per-scale",
        str(min_slots_per_scale),
        "--budget-mode",
        budget_mode,
        "--allocation-mode",
        allocation_mode,
        "--importance-method",
        importance_method,
        "--batch-size",
        "128",
        "--seed",
        str(SEED),
        "--num-client",
        str(NUM_CLIENTS),
        "--dirichlet-alpha",
        str(ALPHA),
        "--plan-out",
        str(paths["plan"]),
        "--pruned-encoder-out",
        str(paths["pruned_encoder"]),
        "--force",
    ]
    if method == "fedu2":
        cmd += ["--pruned-full-out", str(paths["pruned_full"])]
    return cmd


def _strip_cmd(source: Path, destination: Path) -> list[str]:
    return [
        PY,
        str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
        str(source),
        str(destination),
    ]


def _ft_cmd(
    *,
    dataset: str,
    probe_config: Path,
    encoder_checkpoint: Path,
    description: str,
    plan: Path | None = None,
    gpu: int = SERVER_GPU,
    client_gpus: str = CLIENT_GPUS,
) -> list[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        dataset,
        "--config",
        str(probe_config),
        "--algo",
        "fedavg",
        "--num-client",
        str(NUM_CLIENTS),
        "--num-rounds",
        "0",
        "--num-epoch",
        "1",
        "--dirichlet-alpha",
        str(ALPHA),
        "--seed",
        str(SEED),
        "--batch-size",
        str(BATCH_SIZE),
        "--server-gpu",
        str(gpu),
        "--client-gpus",
        str(client_gpus),
        "--client-workers",
        str(CLIENT_WORKERS),
        "--sync-global-each-round",
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--load-state",
        str(encoder_checkpoint),
        "--ft-ratios",
        FT_RATIOS,
        "--ft-seeds",
        str(FT_SEEDS),
        "--ft-val-split",
        str(FT_VAL_SPLIT),
        "--ft-min-samples",
        str(FT_MIN_SAMPLES),
        "--description",
        description,
        "--disable-joint-cl",
        "--disable-joint-kd",
        "--disable-scale-cl",
        "--disable-scale-kd",
        "--disable-acf",
        "--loss-joint-weight",
        "0",
        "--loss-scale-local-weight",
        "0",
        "--loss-scale-global-weight",
        "0",
    ]
    if plan is not None:
        cmd += ["--shapelet-knapsack-plan", str(plan)]
    return cmd


def _parse_ft_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    ft: dict[float, dict[str, Any]] = {}
    for match in FT_RE.finditer(text):
        ratio = round(float(match.group("pct")) / 100.0, 4)
        seeds = [
            float(part.strip())
            for part in match.group("seeds").split(",")
            if part.strip()
        ]
        ft[ratio] = {
            "mean": float(match.group("mean")),
            "std": float(match.group("std")),
            "seeds": seeds,
        }
    sampling = FT_SAMPLING_RE.search(text)
    sampling_meta: dict[str, Any] = {}
    if sampling:
        sizes: dict[str, int] = {}
        for part in sampling.group("sizes").split(","):
            if ":" not in part:
                continue
            ratio, size = part.split(":", 1)
            try:
                sizes[str(float(ratio))] = int(size)
            except ValueError:
                pass
        sampling_meta = {
            "ft_sampling_mode": sampling.group("mode"),
            "ft_n_train": int(sampling.group("n_train")),
            "ft_n_classes": int(sampling.group("n_classes")),
            "ft_subset_sizes": sizes,
        }
    ft1, ft5, ft100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    return {
        "ft1p_mean": None if ft1 is None else ft1["mean"],
        "ft1p_std": None if ft1 is None else ft1["std"],
        "ft1p_seeds": None if ft1 is None else ft1["seeds"],
        "ft5p_mean": None if ft5 is None else ft5["mean"],
        "ft5p_std": None if ft5 is None else ft5["std"],
        "ft5p_seeds": None if ft5 is None else ft5["seeds"],
        "ft100p_mean": None if ft100 is None else ft100["mean"],
        "ft100p_std": None if ft100 is None else ft100["std"],
        "ft100p_seeds": None if ft100 is None else ft100["seeds"],
        **sampling_meta,
    }


def _load_plan_summary(plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    per_scale = []
    for entry in plan.get("per_scale", []):
        per_scale.append(
            {
                "length": int(entry["length"]),
                "original_slots": int(entry["original_slots"]),
                "retained_slots": int(entry["retained_slots"]),
                "original_branch_counts": entry.get("original_branch_counts"),
                "retained_branch_counts": entry.get("retained_branch_counts"),
                "deleted_branch_counts": entry.get("deleted_branch_counts"),
                "deleted_branch_imbalance": entry.get("deleted_branch_imbalance"),
                "retained_branch_imbalance": entry.get("retained_branch_imbalance"),
                "branch_balance_score": entry.get("branch_balance_score"),
                "original_cost": int(entry["original_cost"]),
                "retained_cost": int(entry["retained_cost"]),
                "deleted_cost": int(entry["deleted_cost"]),
            }
        )
        if int(entry["retained_slots"]) < int(entry["min_retained"]):
            raise RuntimeError(
                f"plan violates min retained at scale {entry['length']}: "
                f"{entry['retained_slots']} < {entry['min_retained']}"
            )
    retained_sum = sum(item["retained_slots"] for item in per_scale)
    if retained_sum != int(plan["retained_slots"]):
        raise RuntimeError(f"per-scale retained sum {retained_sum} != {plan['retained_slots']}")
    return {
        "plan_method": plan.get("method"),
        "method_label": plan.get("method_label"),
        "budget_metric": plan.get("budget_metric"),
        "budget_mode": plan.get("budget_mode"),
        "allocation_mode": plan.get("allocation_mode"),
        "cost_definition": plan.get("cost_definition"),
        "in_channels": int(plan["in_channels"]),
        "total_parameters": int(plan.get("total_parameters", plan["total_cost"])),
        "target_deleted_parameters": float(plan.get("target_deleted_parameters", plan["target_budget"])),
        "actual_deleted_parameters": int(plan.get("actual_deleted_parameters", plan["actual_deleted_cost"])),
        "target_prune_rate": float(plan["target_prune_rate"]),
        "actual_prune_rate": float(plan["actual_prune_rate"]),
        "total_cost": int(plan["total_cost"]),
        "target_budget": float(plan["target_budget"]),
        "actual_deleted_cost": int(plan["actual_deleted_cost"]),
        "abs_budget_error": float(plan["abs_budget_error"]),
        "abs_budget_error_rate": float(plan.get("abs_budget_error_rate", 0.0)),
        "exact_budget_feasible": bool(
            plan.get("exact_budget_feasible", float(plan["abs_budget_error"]) <= 1e-9)
        ),
        "original_slots": int(plan["original_slots"]),
        "retained_slots": int(plan["retained_slots"]),
        "deleted_slots": int(plan["deleted_slots"]),
        "actual_slot_prune_rate": float(plan["actual_slot_prune_rate"]),
        "shapelets_size_and_len": plan["shapelets_size_and_len"],
        "mix_branch_counts": plan["mix_branch_counts"],
        "deleted_branch_totals": plan.get("deleted_branch_totals"),
        "retained_branch_totals": plan.get("retained_branch_totals"),
        "deleted_branch_parameters": plan.get("deleted_branch_parameters"),
        "retained_branch_parameters": plan.get("retained_branch_parameters"),
        "branch_balance": plan.get("branch_balance"),
        "scale_balance": plan.get("scale_balance"),
        "parameter_constrained": plan.get("parameter_constrained"),
        "per_scale": per_scale,
        "importance": plan.get("importance"),
        "validation": plan.get("validation"),
    }


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_lock() -> None:
    _ensure_dirs()
    if LOCK_PATH.is_file():
        try:
            old_pid = int(LOCK_PATH.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            old_pid = 0
        if old_pid and old_pid != os.getpid() and _pid_alive(old_pid):
            raise SystemExit(f"queue already running with PID {old_pid}: {LOCK_PATH}")
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")


def _release_lock() -> None:
    try:
        if LOCK_PATH.is_file() and LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            LOCK_PATH.unlink()
    except OSError:
        pass


def _load_records(status_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not status_path.is_file():
        return records
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[(str(rec.get("dataset")), str(rec.get("method")), str(rec.get("stage")))] = rec
    return records


def _append_record(records: dict[tuple[str, str, str], dict[str, Any]], rec: dict[str, Any]) -> None:
    status_path = OUT_ROOT / "status.jsonl"
    with status_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    key = (str(rec.get("dataset")), str(rec.get("method")), str(rec.get("stage")))
    records[key] = rec


def _stage_ok(records: dict[tuple[str, str, str], dict[str, Any]], dataset: str, method: str, stage: str, required: list[Path]) -> bool:
    rec = records.get((dataset, method, stage))
    return bool(
        rec
        and rec.get("status") == "ok"
        and all(path.is_file() and path.stat().st_size > 0 for path in required)
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _delta(new: Any, base: Any) -> str:
    if new is None or base is None:
        return "—"
    return f"{(float(new) - float(base)) * 100:+.2f}pp"


def _record_ft_tuple(rec: dict[str, Any] | None) -> str:
    if not rec or rec.get("status") != "ok":
        return "—"
    return f"{_fmt(rec.get('ft1p_mean'))}/{_fmt(rec.get('ft5p_mean'))}/{_fmt(rec.get('ft100p_mean'))}"


def _render_summary(records: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    arm_done = 0
    stage_done = 0
    for dataset in DATASETS:
        for method in METHODS:
            if all((dataset, method, stage) in records and records[(dataset, method, stage)].get("status") == "ok" for stage in STAGES):
                arm_done += 1
            stage_done += sum(
                1 for stage in STAGES
                if (dataset, method, stage) in records and records[(dataset, method, stage)].get("status") == "ok"
            )
    total_arms = len(DATASETS) * len(METHODS)
    total_stages = total_arms * len(STAGES)
    running = (OUT_ROOT / "RUNNING").is_file()
    state_text = "RUNNING" if running else ("DONE" if arm_done == total_arms else "STOPPED/INCOMPLETE")

    lines = [
        "# Demo 5 数据集完整 Shapelet Knapsack 剪枝实验",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{state_text}",
        f"- 进度：arms {arm_done}/{total_arms}；stages {stage_done}/{total_stages}",
        f"- 协议：K={NUM_CLIENTS}，α={ALPHA}，seed={SEED}，batch={BATCH_SIZE}；初始 {FULL_ROUNDS}r 后剪枝并直接评估，不做剪枝恢复或 25r 续训；控制训练侧 `wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。",
        f"- 剪枝：目标实际参数量剪枝率 `p={PRUNE_RATE:.2f}`，`c_i=D*L_i`，完整 Shapelet 不可截断；`min_slots_per_scale={MIN_SLOTS_PER_SCALE}`，预算模式 `{BUDGET_MODE}`，分配模式 `{ALLOCATION_MODE}`，重要性 `{IMPORTANCE_METHOD}`。",
        "- 口径提示：**参数剪枝率 ≠ 槽位剪枝率**；`parameter_constrained` 按实际参数量预算剪枝，不可精确达到目标时报告 `abs_budget_error`，并在每个尺度均衡 EU/CO/CC 的删除数与保留数。",
        f"- 下游探针：冻结 encoder + 线性头，FT `{FT_RATIOS}`，`ft_seeds={FT_SEEDS}`，`val_split={FT_VAL_SPLIT}`，`max_epoch=200`。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`；本文件每阶段完成后自动更新。",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 是剪枝源模型；`Pruned@20` 是完整 Shapelet 剪枝后、未做任何恢复训练的直接结果。",
        "",
        "| Dataset | Backbone | Full@20 | Pruned@20 | ΔPruned−Full@20 |",
        "|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            r20 = records.get((dataset, method, "full_r20_ft"))
            pre = records.get((dataset, method, "pruned_pre_ft"))
            deltas = "—"
            if pre and pre.get("status") == "ok" and r20 and r20.get("status") == "ok":
                deltas = "/".join(
                    _delta(pre.get(key), r20.get(key))
                    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
                )
            lines.append(
                f"| {dataset} | {method} | {_record_ft_tuple(r20)} | {_record_ft_tuple(pre)} | {deltas} |"
            )

    lines += [
        "",
        "## 2. 结构预算",
        "",
        "| Dataset | Backbone | Target cost prune | Actual cost prune | Budget error | Retained slots | Slot prune | Feature dim |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            pr = records.get((dataset, method, "prune"))
            if pr and pr.get("status") == "ok":
                lines.append(
                    f"| {dataset} | {method} | {_fmt(pr.get('target_prune_rate'))} | "
                    f"{_fmt(pr.get('actual_prune_rate'))} | {_fmt(pr.get('abs_budget_error'))} | "
                    f"{pr.get('retained_slots')}/{pr.get('original_slots')} | "
                    f"{_fmt(pr.get('actual_slot_prune_rate'))} | {pr.get('feature_dim')} |"
                )
            else:
                lines.append(f"| {dataset} | {method} | — | — | — | — | — | — |")

    lines += [
        "",
        "## 3. 待完成阶段",
        "",
    ]
    pending = []
    for dataset in DATASETS:
        for method in METHODS:
            missing = [
                stage for stage in STAGES
                if not (
                    (dataset, method, stage) in records
                    and records[(dataset, method, stage)].get("status") == "ok"
                )
            ]
            if missing:
                pending.append(f"- `{dataset}` / `{method}`：{', '.join(missing)}")
    lines += pending if pending else ["- 无，全部阶段已完成。"]
    lines += [
        "",
        "## 4. 产物",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总 JSON：`{_rel(OUT_ROOT / 'summary.json')}`",
        f"- 剪枝计划与每尺度明细：`{_rel(OUT_ROOT / 'plans')}`",
        f"- 日志：`{_rel(OUT_ROOT / 'logs')}`",
        f"- Checkpoints：`{_rel(OUT_ROOT / 'checkpoints')}`",
        "",
    ]
    return "\n".join(lines)


def _write_summary(records: dict[tuple[str, str, str], dict[str, Any]]) -> None:
    text = _render_summary(records)
    DATA_MD.write_text(text, encoding="utf-8")
    DOCS_MD.write_text(text, encoding="utf-8")
    (OUT_ROOT / "summary.md").write_text(text, encoding="utf-8")
    summary_json = {
        "updated_at": _now(),
        "protocol_id": PROTOCOL_ID,
        "protocol": {
            "datasets": list(DATASETS),
            "methods": list(METHODS),
            "num_clients": NUM_CLIENTS,
            "alpha": ALPHA,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "full_rounds": FULL_ROUNDS,
            "recovery_rounds": 0,
            "prune_rate": PRUNE_RATE,
            "min_slots_per_scale": MIN_SLOTS_PER_SCALE,
            "budget_mode": BUDGET_MODE,
            "allocation_mode": ALLOCATION_MODE,
            "importance_method": IMPORTANCE_METHOD,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "ft_min_samples": FT_MIN_SAMPLES,
        },
        "records": [
            records[key]
            for key in sorted(
                (key for key in records if key[2] in STAGES),
                key=lambda item: (
                    DATASETS.index(item[0]) if item[0] in DATASETS else 99,
                    item[1],
                    STAGES.index(item[2]) if item[2] in STAGES else 99,
                ),
            )
        ],
    }
    (OUT_ROOT / "summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def estimate_minutes(datasets: list[str], methods: list[str]) -> tuple[float, dict[str, float]]:
    detail: dict[str, float] = {}
    total = 0.0
    for dataset in datasets:
        for method in methods:
            full = EST_FULL_MIN[(dataset, method)]
            ft = EST_FT_MIN[dataset]
            arm = full + ft * 2 + 0.3
            detail[f"{dataset}/{method}"] = arm
            total += arm
    return total, detail


def _run_training_stage(
    *,
    stage: str,
    dataset: str,
    method: str,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str], dict[str, Any]],
    rounds: int,
    final_checkpoint: Path,
    description: str,
    load_state: Path | None,
    plan: Path | None,
    args: argparse.Namespace,
) -> None:
    log_path = paths["log_dir"] / f"{stage}.log"
    cmd = _training_cmd(
        dataset=dataset,
        method=method,
        config_path=paths["config"],
        rounds=rounds,
        description=description,
        final_checkpoint=final_checkpoint,
        load_state=load_state,
        plan=plan,
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    print(f"[{_now()}] START {dataset}/{method}/{stage} rounds={rounds}", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{method}_{stage}_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    ok = rc == 0 and final_checkpoint.is_file() and final_checkpoint.stat().st_size > 0
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "dataset": dataset,
        "method": method,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "checkpoint": _rel(final_checkpoint),
        "load_state": _rel(load_state),
        "plan": _rel(plan),
        "description": description,
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{method}/{stage} status={rec['status']} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"stage failed: {dataset}/{method}/{stage}; see {log_path}")


def _run_ft_stage(
    *,
    stage: str,
    dataset: str,
    method: str,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str], dict[str, Any]],
    source_checkpoint: Path,
    use_plan: bool,
    args: argparse.Namespace,
) -> None:
    paths["stripped"].mkdir(parents=True, exist_ok=True)
    stripped = paths["stripped"] / f"{stage}.pt"
    strip_log = paths["log_dir"] / f"{stage}_strip.log"
    strip_cmd = _strip_cmd(source_checkpoint, stripped)
    rc_s, wall_s = _run_cmd(
        strip_cmd,
        log_path=strip_log,
        run_id=f"{dataset}_{method}_{stage}_strip_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    if rc_s != 0 or not stripped.is_file():
        rec = {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "stage": stage,
            "dataset": dataset,
            "method": method,
            "status": "fail",
            "returncode": int(rc_s),
            "wall_sec": round(wall_s, 1),
            "log": _rel(strip_log),
            "source_checkpoint": _rel(source_checkpoint),
            "error": f"strip failed rc={rc_s}",
        }
        _append_record(records, rec)
        _write_summary(records)
        raise RuntimeError(f"strip failed: {dataset}/{method}/{stage}")

    log_path = paths["log_dir"] / f"{stage}.log"
    plan_path = paths["plan"] if use_plan else None
    cmd = _ft_cmd(
        dataset=dataset,
        probe_config=paths["probe_config"],
        encoder_checkpoint=stripped,
        description=f"d5skn_{dataset}_{method}_{stage}",
        plan=plan_path,
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    print(f"[{_now()}] START {dataset}/{method}/{stage}", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{method}_{stage}_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    stats = _parse_ft_log(log_path)
    ok = (
        rc == 0
        and all(stats.get(key) is not None for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"))
    )
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "dataset": dataset,
        "method": method,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "source_checkpoint": _rel(source_checkpoint),
        "prepared_encoder_checkpoint": _rel(stripped),
        "plan": _rel(plan_path),
        "description": f"d5skn_{dataset}_{method}_{stage}",
        "cmd": cmd,
        **stats,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{method}/{stage} status={rec['status']} "
        f"ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')} ft100={rec.get('ft100p_mean')} "
        f"wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"FT failed: {dataset}/{method}/{stage}; see {log_path}")


def _run_prune_stage(
    *,
    dataset: str,
    method: str,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    log_path = paths["log_dir"] / "prune.log"
    cmd = _prune_cmd(
        dataset=dataset,
        method=method,
        load_state=paths["full_r20"],
        paths=paths,
        prune_rate=float(args.prune_rate),
        min_slots_per_scale=int(args.min_slots_per_scale),
        budget_mode=str(args.budget_mode),
        allocation_mode=str(getattr(args, "allocation_mode", ALLOCATION_MODE)),
        importance_method=str(args.importance_method),
    )
    print(f"[{_now()}] START {dataset}/{method}/prune", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{method}_prune_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    ok = rc == 0 and paths["plan"].is_file() and paths["pruned_encoder"].is_file()
    if ok and method == "fedu2":
        ok = paths["pruned_full"].is_file()
    plan_summary: dict[str, Any] = {}
    error = None
    if ok:
        try:
            plan_summary = _load_plan_summary(paths["plan"])
        except Exception as exc:
            ok = False
            error = f"plan validation failed: {exc}"
    else:
        error = f"rc={rc}"
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "stage": "prune",
        "dataset": dataset,
        "method": method,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "source_checkpoint": _rel(paths["full_r20"]),
        "plan": _rel(paths["plan"]),
        "pruned_encoder": _rel(paths["pruned_encoder"]),
        "pruned_full": _rel(paths["pruned_full"]) if method == "fedu2" else None,
        "cmd": cmd,
        "feature_dim": None if not plan_summary else int(plan_summary["retained_slots"]),
        **plan_summary,
        "error": error,
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{method}/prune status={rec['status']} "
        f"actual_rate={rec.get('actual_prune_rate')} budget_err={rec.get('abs_budget_error')} "
        f"slots={rec.get('retained_slots')}/{rec.get('original_slots')} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"prune failed: {dataset}/{method}; see {log_path}")


def _run_arm(
    dataset: str,
    method: str,
    records: dict[tuple[str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = _paths(dataset, method)
    paths["ckpt_dir"].mkdir(parents=True, exist_ok=True)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    _write_configs(dataset, method)

    if not _stage_ok(records, dataset, method, "full_train", [paths["full_r20"]]):
        _run_training_stage(
            stage="full_train",
            dataset=dataset,
            method=method,
            paths=paths,
            records=records,
            rounds=FULL_ROUNDS,
            final_checkpoint=paths["full_r20"],
            description=f"d5skn_{dataset}_{method}_full_r{FULL_ROUNDS}",
            load_state=None,
            plan=None,
            args=args,
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{method}/full_train", flush=True)

    if not _stage_ok(records, dataset, method, "full_r20_ft", [paths["stripped"] / "full_r20_ft.pt"]):
        _run_ft_stage(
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

    if not _stage_ok(
        records,
        dataset,
        method,
        "prune",
        [paths["plan"], paths["pruned_encoder"]]
        + ([paths["pruned_full"]] if method == "fedu2" else []),
    ):
        _run_prune_stage(dataset=dataset, method=method, paths=paths, records=records, args=args)
    else:
        print(f"[{_now()}] SKIP {dataset}/{method}/prune", flush=True)

    if not _stage_ok(records, dataset, method, "pruned_pre_ft", [paths["stripped"] / "pruned_pre_ft.pt"]):
        _run_ft_stage(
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
    global ALLOCATION_MODE, PRUNE_RATE, MIN_SLOTS_PER_SCALE, BUDGET_MODE, IMPORTANCE_METHOD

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
    parser.add_argument("--gpu", type=int, default=SERVER_GPU)
    parser.add_argument("--client-gpus", default=CLIENT_GPUS)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Ignore existing completed stage records")
    args = parser.parse_args()

    ALLOCATION_MODE = str(args.allocation_mode)
    PRUNE_RATE = float(args.prune_rate)
    MIN_SLOTS_PER_SCALE = int(args.min_slots_per_scale)
    BUDGET_MODE = str(args.budget_mode)
    IMPORTANCE_METHOD = str(args.importance_method)

    datasets = [item.strip() for item in str(args.datasets).split(",") if item.strip()]
    methods = [item.strip() for item in str(args.methods).split(",") if item.strip()]
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(f"unsupported dataset: {dataset}; expected one of {DATASETS}")
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"unsupported method: {method}; expected one of {METHODS}")
    if not 0.0 <= float(args.prune_rate) <= 1.0:
        raise SystemExit("--prune-rate must be in [0, 1]")
    if int(args.min_slots_per_scale) < 0:
        raise SystemExit("--min-slots-per-scale must be >= 0")

    total_min, detail = estimate_minutes(datasets, methods)
    print(
        json.dumps(
            {
                "estimate_minutes": round(total_min, 1),
                "estimate_hours": round(total_min / 60.0, 2),
                "detail": {key: round(value, 1) for key, value in detail.items()},
                "datasets": datasets,
                "methods": methods,
                "rounds": FULL_ROUNDS,
                "recovery_rounds": 0,
                "prune_rate": float(args.prune_rate),
                "min_slots_per_scale": int(args.min_slots_per_scale),
                "ft_ratios": FT_RATIOS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.estimate_only:
        return 0

    _ensure_dirs()
    _acquire_lock()
    running_marker = OUT_ROOT / "RUNNING"
    done_marker = OUT_ROOT / "DONE"
    fail_marker = OUT_ROOT / "FAILED"
    running_marker.write_text(_now() + "\n", encoding="utf-8")
    if done_marker.exists():
        done_marker.unlink()
    if fail_marker.exists():
        fail_marker.unlink()

    records = {} if args.force else _load_records(OUT_ROOT / "status.jsonl")
    _write_summary(records)
    try:
        for dataset in datasets:
            for method in methods:
                _run_arm(dataset, method, records, args)
        all_ok = all(
            (dataset, method, stage) in records
            and records[(dataset, method, stage)].get("status") == "ok"
            for dataset in datasets
            for method in methods
            for stage in STAGES
        )
        _write_summary(records)
        if not all_ok:
            raise RuntimeError("queue ended with incomplete stages")
        done_marker.write_text(_now() + "\n", encoding="utf-8")
        print(f"[{_now()}] ALL DONE", flush=True)
        return 0
    except Exception as exc:
        fail_marker.write_text(f"{_now()} {type(exc).__name__}: {exc}\n", encoding="utf-8")
        _write_summary(records)
        print(f"[{_now()}] FAILED: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        try:
            running_marker.unlink()
        except OSError:
            pass
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
