#!/usr/bin/env python3
"""Run full-data SleepEDF FedCSL SCALA and SCAP experiments (serial).

Fixed protocol:
  dataset=SleepEDF, K=50, full data (train=25612, test=8910), 20 rounds,
  alpha=0.1, seed=42, batch=32, local_epoch=1, client_workers=1.
  config/configACF.yml with wd=1e-4, momentum=0.9, ACF/JointKD/ScaleKD off,
  loss_scale_local_weight=0, FT 1%/5%/100% frozen-encoder linear probe.

Arms (all on FedCSL / configACF, no cross-baseline SCALA transfer):
  scala_baseline  : algo=fedcsl, JointCL off, ScaleCL off, w_j=0, w_sg=0
  scala_scale_only: algo=fedcsl, JointCL off, ScaleCL on,  w_j=0, w_sg=2
  fedcsl_full     : algo=fedcsl, JointCL on,  ScaleCL on,  w_j=1, w_sg=2
                    (also the full arm for the SCAP comparison)
  fedcsl_spread_r50: algo=spilter, JointCL+ScaleCL on, w_j=1, w_sg=2,
                    --capacity-csv SleepEDF_K50_alpha0.1/sax/spread_r50.csv

Acc100% is the frozen-encoder linear probe (ft100p_mean); SVM is auxiliary.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_pendigits_ft_compare as base  # noqa: E402


PY = base.PY
SOURCE_CONFIG = ROOT / "config" / "configACF.yml"
PLAN_DIR = ROOT / "result" / "discovery_plans" / "SleepEDF_K50_alpha0.1" / "sax"
CAPACITY_CSV = PLAN_DIR / "spread_r50.csv"
PLAN_MANIFEST = PLAN_DIR.parent / "manifest.json"
OUT_DEFAULT = ROOT / "result" / "sleepedf_fedcsl_full"

DATASET = "SleepEDF"
NUM_CLIENTS = 50
NUM_ROUNDS = 20
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
CLIENT_WORKERS = 1
EVAL_LAST_N = 1
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
LP_MAX_EPOCH = 200
EXPECTED_TRAIN = 25612
EXPECTED_TEST = 8910
EXPECTED_NUM_CLASSES = 5
EXPECTED_SLOTS = 160
MAX_SLOTS = 320

ARMS: dict[str, dict[str, Any]] = {
    "scala_baseline": {
        "group": "SCALA",
        "algo": "fedcsl",
        "use_joint": False,
        "use_scale": False,
        "w_j": 0.0,
        "w_sg": 0.0,
        "capacity_csv": None,
        "estimate_min": 180.0,
        "label": "FedCSL config baseline (Joint off, Scale off)",
    },
    "scala_scale_only": {
        "group": "SCALA",
        "algo": "fedcsl",
        "use_joint": False,
        "use_scale": True,
        "w_j": 0.0,
        "w_sg": 2.0,
        "capacity_csv": None,
        "estimate_min": 210.0,
        "label": "FedCSL + SCALA (ScaleCL only)",
    },
    "fedcsl_full": {
        "group": "SCALA/SCAP",
        "algo": "fedcsl",
        "use_joint": True,
        "use_scale": True,
        "w_j": 1.0,
        "w_sg": 2.0,
        "capacity_csv": None,
        "estimate_min": 240.0,
        "label": "FedCSL full (SCALA + JointCL; SCAP full)",
    },
    "fedcsl_spread_r50": {
        "group": "SCAP",
        "algo": "spilter",
        "use_joint": True,
        "use_scale": True,
        "w_j": 1.0,
        "w_sg": 2.0,
        "capacity_csv": CAPACITY_CSV,
        "estimate_min": 120.0,
        "label": "FedCSL + SCAP SAX-spread rho=0.50",
    },
}
ARM_ORDER = tuple(ARMS)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    return base._rel_or_abs(path)


def _paths(out_dir: Path) -> dict[str, Path]:
    return {
        "root": out_dir,
        "configs": out_dir / "configs",
        "logs": out_dir / "logs",
        "result": out_dir / "result",
        "checkpoints": out_dir / "checkpoints",
        "resume": out_dir / "resume",
        "status": out_dir / "status.jsonl",
        "summary_json": out_dir / "summary.json",
        "summary_md": out_dir / "summary.md",
        "running": out_dir / "RUNNING",
        "done": out_dir / "DONE",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in ("root", "configs", "logs", "result", "checkpoints", "resume"):
        paths[key].mkdir(parents=True, exist_ok=True)


def _validate_source_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    params = cfg.get("model", {}).get("params", {}) or {}
    wd = float(params.get("wd", -1.0))
    momentum = float(params.get("momentum", -1.0))
    if abs(wd - 1e-4) > 1e-12 or abs(momentum - 0.9) > 1e-12:
        raise SystemExit(
            "FedCSL full run requires config wd=1e-4 momentum=0.9; "
            f"got wd={wd} momentum={momentum} in {_rel(path)}"
        )
    return cfg


def _validate_plan() -> dict[str, Any]:
    if not CAPACITY_CSV.is_file():
        raise SystemExit(
            f"missing K=50 full SleepEDF capacity plan: {_rel(CAPACITY_CSV)}; "
            "generate it with export_discovery_plans.py using fractions 1.0/1.0"
        )
    if not PLAN_MANIFEST.is_file():
        raise SystemExit(f"missing plan manifest: {_rel(PLAN_MANIFEST)}")

    manifest = json.loads(PLAN_MANIFEST.read_text(encoding="utf-8"))
    matching = [
        row
        for row in manifest.get("rows", [])
        if row.get("dataset") == DATASET
        and int(row.get("K") or 0) == NUM_CLIENTS
        and abs(float(row.get("alpha") or 0.0) - ALPHA) < 1e-12
        and row.get("method") == "sax"
        and row.get("decode") == "spread_r50"
    ]
    if not matching:
        raise SystemExit(
            f"plan manifest has no SleepEDF K=50 alpha=0.1 sax/spread_r50 row: {_rel(PLAN_MANIFEST)}"
        )
    row = matching[0]
    if int(row.get("mean_slots") or 0) != EXPECTED_SLOTS:
        raise SystemExit(
            f"unexpected spread_r50 mean_slots={row.get('mean_slots')} (expected {EXPECTED_SLOTS})"
        )
    if int(row.get("max_slots") or 0) > MAX_SLOTS:
        raise SystemExit(
            f"unexpected spread_r50 max_slots={row.get('max_slots')} (max {MAX_SLOTS})"
        )

    with CAPACITY_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != NUM_CLIENTS + 1:
        raise SystemExit(
            f"capacity CSV must have {NUM_CLIENTS} clients, got {len(rows) - 1}: {_rel(CAPACITY_CSV)}"
        )
    header = [item.strip() for item in rows[0]]
    if header[0].lower() != "client" or len(header) != 9:
        raise SystemExit(f"unexpected capacity CSV header: {header}")
    totals: list[int] = []
    seen_clients: set[int] = set()
    for raw in rows[1:]:
        if not raw:
            continue
        cid = int(raw[0])
        seen_clients.add(cid)
        vals = [int(v) for v in raw[1:]]
        if any(v < 0 or v > 40 for v in vals):
            raise SystemExit(f"capacity out of range for client {cid}: {vals}")
        totals.append(sum(vals))
    if seen_clients != set(range(NUM_CLIENTS)):
        raise SystemExit(f"capacity CSV clients mismatch: got {len(seen_clients)}/{NUM_CLIENTS}")
    if any(total != EXPECTED_SLOTS for total in totals):
        raise SystemExit(
            f"capacity CSV rows must each total {EXPECTED_SLOTS} slots; "
            f"min={min(totals)} max={max(totals)}"
        )
    return {
        "csv": _rel(CAPACITY_CSV),
        "manifest": _rel(PLAN_MANIFEST),
        "clients": len(totals),
        "scales": len(header) - 1,
        "slots_per_client": sorted(set(totals)),
        "mean_slots": sum(totals) / float(len(totals)),
        "active_scales_mean": round(float(row.get("mean_active_scales") or 0.0), 4),
        "sha1": row.get("sha1"),
    }


def _write_config(
    *,
    paths: dict[str, Path],
    arm_id: str,
    arm: dict[str, Any],
    description: str,
) -> tuple[Path, dict[str, Any]]:
    cfg = copy.deepcopy(_validate_source_config(SOURCE_CONFIG))
    cfg["dataset"] = DATASET
    cfg["algo"] = arm["algo"]
    cfg["description"] = description

    params = cfg.setdefault("model", {}).setdefault("params", {})
    params["batch_size"] = int(BATCH_SIZE)
    params["wd"] = 0.0001
    params["momentum"] = 0.9
    params["loss_base_weight"] = 1.0
    params["loss_joint_weight"] = float(arm["w_j"])
    params["loss_scale_local_weight"] = 0.0
    params["loss_scale_global_weight"] = float(arm["w_sg"])

    fed = cfg.setdefault("federated", {})
    fed["numClient"] = int(NUM_CLIENTS)
    fed["numRound"] = int(NUM_ROUNDS)
    fed["numEpoch"] = 1
    fed["dirichlet_alpha"] = float(ALPHA)
    fed["use_client_selection"] = False
    fed["checkpoint_every"] = 0
    fed["auto_resume"] = False

    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    evaluation.setdefault("linear_probe", {})["max_epoch"] = int(LP_MAX_EPOCH)

    ablation = cfg.setdefault("ablation", {})
    for key in (
        "UseJointKD",
        "UseScaleKD",
        "UseACF",
        "UseProdictor",
        "UseMTLHomo",
        "UseDistribution",
    ):
        ablation[key] = False
    ablation["UseJointCL"] = bool(arm["use_joint"])
    ablation["UseScaleCL"] = bool(arm["use_scale"])
    cfg.pop("scale_transfer", None)

    out_path = paths["configs"] / (
        f"cfg_{arm_id}_{DATASET}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "source_config": _rel(SOURCE_CONFIG),
        "config": _rel(out_path),
        "algo": arm["algo"],
        "wd": 0.0001,
        "momentum": 0.9,
        "use_joint_cl": bool(arm["use_joint"]),
        "use_scale_cl": bool(arm["use_scale"]),
        "use_joint_kd": False,
        "use_scale_kd": False,
        "use_acf": False,
        "loss_base_weight": 1.0,
        "loss_joint_weight": float(arm["w_j"]),
        "loss_scale_local_weight": 0.0,
        "loss_scale_global_weight": float(arm["w_sg"]),
        "linear_probe_max_epoch": int(LP_MAX_EPOCH),
        "capacity_csv": None if arm["capacity_csv"] is None else _rel(arm["capacity_csv"]),
    }
    return out_path, effective


def _build_cmd(
    *,
    arm: dict[str, Any],
    config_path: Path,
    description: str,
) -> list[str]:
    joint_flag = "--enable-joint-cl" if arm["use_joint"] else "--disable-joint-cl"
    scale_flag = "--enable-scale-cl" if arm["use_scale"] else "--disable-scale-cl"
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(config_path),
        "--algo",
        str(arm["algo"]),
        "--num-client",
        str(NUM_CLIENTS),
        "--num-rounds",
        str(NUM_ROUNDS),
        "--num-epoch",
        "1",
        "--dirichlet-alpha",
        str(ALPHA),
        "--seed",
        str(SEED),
        "--batch-size",
        str(BATCH_SIZE),
        "--server-gpu",
        "0",
        "--client-gpus",
        "0",
        "--client-workers",
        str(CLIENT_WORKERS),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        str(EVAL_LAST_N),
        "--eval-skip-round0",
        "--ft-ratios",
        FT_RATIOS,
        "--ft-seeds",
        str(FT_SEEDS),
        "--ft-val-split",
        str(FT_VAL_SPLIT),
        "--ft-min-samples",
        str(FT_MIN_SAMPLES),
        "--sleepedf-train-fraction",
        "1.0",
        "--sleepedf-test-fraction",
        "1.0",
        "--sleepedf-subset-seed",
        str(SEED),
        "--description",
        description,
        "--scale-memory-cache",
        "--disable-joint-kd",
        "--disable-scale-kd",
        "--disable-acf",
        joint_flag,
        "--loss-joint-weight",
        str(arm["w_j"]),
        scale_flag,
        "--loss-scale-local-weight",
        "0",
        "--loss-scale-global-weight",
        str(arm["w_sg"]),
    ]
    if arm["capacity_csv"] is not None:
        cmd.extend(
            [
                "--capacity-csv",
                str(arm["capacity_csv"]),
                "--capacity-eval",
                "union",
                "--spilter-top-m",
                "4",
            ]
        )
    return cmd


def _run_cmd(cmd: list[str], log_path: Path, paths: dict[str, Path]) -> tuple[int, float]:
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "FEDCSL_RESULT_ROOT": str(paths["result"]),
        "FEDCSL_CHECKPOINT_ROOT": str(paths["checkpoints"]),
        "FEDCSL_RESUME_DIR": str(paths["resume"]),
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("=====", " ".join(cmd), flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
    return proc.returncode, time.perf_counter() - started


def _check_effective_log(text: str, arm: dict[str, Any]) -> str | None:
    if "[optimizer] model.params effective: wd=0.0001 momentum=0.9" not in text:
        return "effective_optimizer_not_wd1e-4_mom0.9"
    if "effective_ablation" in text or "effective_loss_weights" in text:
        pass
    for token in (
        f"'algo': '{arm['algo']}'",
        "'UseJointKD': False",
        "'UseScaleKD': False",
        "'UseACF': False",
        f"'UseJointCL': {'True' if arm['use_joint'] else 'False'}",
        f"'UseScaleCL': {'True' if arm['use_scale'] else 'False'}",
    ):
        if token not in text:
            return f"missing_effective_token:{token}"
    for token in (
        f"'loss_joint_weight': {float(arm['w_j'])}",
        "'loss_scale_local_weight': 0.0",
        f"'loss_scale_global_weight': {float(arm['w_sg'])}",
    ):
        if token not in text:
            return f"missing_loss_weight_token:{token}"
    if "[subset] SleepEDF" in text:
        return "unexpected_sleepedf_subset"
    if arm["capacity_csv"] is not None:
        if "[capacity] loaded" not in text:
            return "missing_capacity_loaded_log"
        if "planned scale coverage:" not in text:
            return "missing_capacity_coverage_log"
    return None


def _find_result_log(paths: dict[str, Path], description: str) -> Path | None:
    folder = paths["result"] / DATASET
    if not folder.is_dir():
        return None
    candidates = sorted(
        (p for p in folder.glob(f"*{description}*") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _check_result_header(text: str, arm: dict[str, Any]) -> str | None:
    required = (
        f"dataset: {DATASET}",
        f"round num: {NUM_ROUNDS}",
        f"batch size: {BATCH_SIZE}",
        f"client_workers: {CLIENT_WORKERS}",
        "effective_sleepedf_train_fraction: 1.0",
        "effective_sleepedf_test_fraction: 1.0",
        f"effective_algo: {arm['algo']}",
    )
    for token in required:
        if token not in text:
            return f"missing_result_header_token:{token}"
    if "[subset] SleepEDF" in text:
        return "unexpected_sleepedf_subset_in_result_log"
    return None


def _run_arm(
    *,
    paths: dict[str, Path],
    arm_id: str,
    arm: dict[str, Any],
    plan_info: dict[str, Any] | None,
) -> dict[str, Any]:
    description = f"sdf_full_{arm_id}_{DATASET}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}"
    config_path, effective = _write_config(
        paths=paths,
        arm_id=arm_id,
        arm=arm,
        description=description,
    )
    log_path = paths["logs"] / f"{description}.log"
    cmd = _build_cmd(arm=arm, config_path=config_path, description=description)
    rc, wall = _run_cmd(cmd, log_path, paths)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = base._parse_log(text)

    error: str | None = None
    if rc != 0:
        error = f"rc={rc}"
    else:
        error = _check_effective_log(text, arm)
    if error is None and int(stats.get("n_svm") or 0) < 1:
        error = "missing_svm_acc"
    if error is None:
        missing_ft = base._missing_requested_ft(stats, FT_RATIOS)
        if missing_ft:
            error = f"missing_ft_results:{','.join(missing_ft)}"
        elif not stats.get("ft_sampling_mode"):
            error = "missing_ft_sampling"
        elif not stats.get("ft_subset_sizes"):
            error = "missing_ft_subset_sizes"
        elif int(stats.get("ft_n_train") or 0) != EXPECTED_TRAIN:
            error = f"unexpected_ft_train_size:{stats.get('ft_n_train')}"
        elif int((stats.get("ft_subset_sizes") or {}).get("1.0") or 0) != EXPECTED_TRAIN:
            error = "unexpected_ft100p_subset_size"
        elif int(stats.get("ft_n_classes") or 0) != EXPECTED_NUM_CLASSES:
            error = f"unexpected_ft_classes:{stats.get('ft_n_classes')}"

    result_log = _find_result_log(paths, description)
    if error is None:
        if result_log is None:
            error = "missing_result_log"
        else:
            header_error = _check_result_header(
                result_log.read_text(encoding="utf-8", errors="replace"),
                arm,
            )
            if header_error is not None:
                error = header_error

    record: dict[str, Any] = {
        "ts": _now(),
        "dataset": DATASET,
        "arm_id": arm_id,
        "group": arm["group"],
        "label": arm["label"],
        "algo": arm["algo"],
        "k": int(NUM_CLIENTS),
        "rounds": int(NUM_ROUNDS),
        "seed": int(SEED),
        "alpha": float(ALPHA),
        "batch_size": int(BATCH_SIZE),
        "client_workers": int(CLIENT_WORKERS),
        "train_fraction": 1.0,
        "test_fraction": 1.0,
        "ft_ratios": FT_RATIOS,
        "ft_seeds": int(FT_SEEDS),
        "ft_val_split": float(FT_VAL_SPLIT),
        "eval_last_n": int(EVAL_LAST_N),
        "description": description,
        "config": _rel(config_path),
        "effective_config": effective,
        "capacity": plan_info if arm["capacity_csv"] is not None else None,
        "status": "ok" if error is None else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "result_log": None if result_log is None else _rel(result_log),
        "cmd": cmd,
        "error": error,
        **stats,
    }
    return record


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_latest(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        arm_id = str(rec.get("arm_id") or "")
        if arm_id:
            latest[arm_id] = rec
    return latest


def _record_matches(rec: dict[str, Any], arm_id: str, arm: dict[str, Any]) -> bool:
    if rec.get("status") != "ok":
        return False
    if (
        rec.get("dataset") != DATASET
        or rec.get("arm_id") != arm_id
        or int(rec.get("k") or 0) != NUM_CLIENTS
        or int(rec.get("rounds") or 0) != NUM_ROUNDS
        or int(rec.get("seed") or 0) != SEED
        or abs(float(rec.get("alpha") or 0.0) - ALPHA) > 1e-12
        or int(rec.get("batch_size") or 0) != BATCH_SIZE
        or int(rec.get("client_workers") or 0) != CLIENT_WORKERS
        or str(rec.get("ft_ratios")) != FT_RATIOS
        or abs(float(rec.get("train_fraction") or 0.0) - 1.0) > 1e-12
        or abs(float(rec.get("test_fraction") or 0.0) - 1.0) > 1e-12
    ):
        return False
    eff = rec.get("effective_config") or {}
    return (
        eff.get("algo") == arm["algo"]
        and abs(float(eff.get("wd", 0.0)) - 1e-4) < 1e-12
        and abs(float(eff.get("momentum", 0.0)) - 0.9) < 1e-12
        and bool(eff.get("use_joint_cl")) == bool(arm["use_joint"])
        and bool(eff.get("use_scale_cl")) == bool(arm["use_scale"])
        and not bool(eff.get("use_joint_kd"))
        and not bool(eff.get("use_scale_kd"))
        and not bool(eff.get("use_acf"))
        and abs(float(eff.get("loss_joint_weight", -1.0)) - float(arm["w_j"])) < 1e-12
        and abs(float(eff.get("loss_scale_local_weight", -1.0))) < 1e-12
        and abs(float(eff.get("loss_scale_global_weight", -1.0)) - float(arm["w_sg"])) < 1e-12
    )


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
    latest: dict[str, dict[str, Any]],
    plan_info: dict[str, Any] | None,
    selected_arms: list[str],
) -> None:
    lines = [
        "# SleepEDF FedCSL full SCALA/SCAP",
        "",
        f"- Updated: {_now()}",
        "- Dataset: `SleepEDF` full data (train=25,612; val=7,786; test=8,910; 5 classes).",
        f"- Protocol: K={NUM_CLIENTS}, rounds={NUM_ROUNDS}, alpha={ALPHA}, seed={SEED}, batch={BATCH_SIZE}, local_epoch=1, client_workers={CLIENT_WORKERS}.",
        f"- Fixed config: `{_rel(SOURCE_CONFIG)}`, `wd=1e-4`, `momentum=0.9`; JointKD/ScaleKD/ACF off; `loss_scale_local_weight=0`.",
        f"- FT: frozen encoder + linear head, ratios={FT_RATIOS}, seeds={FT_SEEDS}, val_split={FT_VAL_SPLIT}, max_epoch={LP_MAX_EPOCH}.",
        "- Acc100% is `ft100p_mean` linear probe only; SVM is auxiliary (final round).",
        "- Scope: FedCSL-only SCALA/SCAP optimization; no cross-baseline SCALA transfer.",
    ]
    if plan_info is not None:
        lines.append(
            "- SCAP plan: `"
            + plan_info["csv"]
            + f"` ({plan_info['clients']} clients, {plan_info['scales']} scales, "
            + f"{plan_info['mean_slots']:.1f} slots/client, sha1={plan_info['sha1']})."
        )
    lines.extend(
        [
            "- Isolated output: `result/sleepedf_fedcsl_full/`.",
            "",
            "| Arm | Group | Algo | JointCL | ScaleCL | w_j | w_sg | Capacity | FT 1% | FT 5% | Acc100% (LP) | SVM (aux) | wall_h | status |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for arm_id in selected_arms:
        arm = ARMS[arm_id]
        rec = latest.get(arm_id)
        capacity = "—"
        if arm["capacity_csv"] is not None:
            capacity = "SAX spread r50" if rec is None else "SAX spread r50 (160/320)"
        lines.append(
            f"| {arm_id} | {arm['group']} | {arm['algo']} | "
            f"{'on' if arm['use_joint'] else 'off'} | {'on' if arm['use_scale'] else 'off'} | "
            f"{arm['w_j']:g} | {arm['w_sg']:g} | {capacity} | "
            f"{_fmt_ft(rec, 'ft1p_mean', 'ft1p_std')} | {_fmt_ft(rec, 'ft5p_mean', 'ft5p_std')} | "
            f"{_fmt_ft(rec, 'ft100p_mean', 'ft100p_std')} | {_fmt(rec.get('svm_last') if rec else None)} | "
            f"{_fmt((rec or {}).get('wall_sec', 0.0) / 3600.0 if rec and rec.get('wall_sec') is not None else None, 2)} | "
            f"{(rec or {}).get('status', 'pending')} |"
        )

    baseline = latest.get("scala_baseline")
    if baseline and baseline.get("status") == "ok":
        lines.extend(["", "## Deltas vs scala_baseline", ""])
        for arm_id in selected_arms:
            if arm_id == "scala_baseline":
                continue
            rec = latest.get(arm_id)
            if not rec or rec.get("status") != "ok":
                continue
            parts: list[str] = []
            for label, key in (("FT 1%", "ft1p_mean"), ("FT 5%", "ft5p_mean"), ("Acc100%", "ft100p_mean")):
                if rec.get(key) is not None and baseline.get(key) is not None:
                    parts.append(f"{label} {float(rec[key]) - float(baseline[key]):+.4f}")
            if parts:
                lines.append(f"- `{arm_id}`: " + ", ".join(parts))

    full = latest.get("fedcsl_full")
    prune = latest.get("fedcsl_spread_r50")
    if full and prune and full.get("status") == "ok" and prune.get("status") == "ok":
        parts = []
        for label, key in (("FT 1%", "ft1p_mean"), ("FT 5%", "ft5p_mean"), ("Acc100%", "ft100p_mean")):
            if full.get(key) is not None and prune.get(key) is not None:
                parts.append(f"{label} {float(prune[key]) - float(full[key]):+.4f}")
        if parts:
            lines.extend(["", "## SCAP delta vs fedcsl_full", "", "- `fedcsl_spread_r50`: " + ", ".join(parts)])

    lines.extend(
        [
            "",
            "## Isolation note",
            "",
            "- `result/scale_loss_transfer_all` and `result/prune_baseline_ablation` SleepEDF rows are the earlier K=10 / train 10% / test 20% diagnostic-subset runs; they are not used as the FedCSL full-result conclusion.",
        ]
    )

    paths["summary_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    data_path = ROOT / "data" / "sleepedf_fedcsl_full.md"
    doc_path = ROOT / "docs" / "sleepedf_fedcsl_full.md"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "generated_at": _now(),
        "dataset": DATASET,
        "protocol": {
            "k": NUM_CLIENTS,
            "rounds": NUM_ROUNDS,
            "alpha": ALPHA,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "client_workers": CLIENT_WORKERS,
            "train_fraction": 1.0,
            "test_fraction": 1.0,
            "train_samples": EXPECTED_TRAIN,
            "test_samples": EXPECTED_TEST,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "linear_probe_max_epoch": LP_MAX_EPOCH,
            "source_config": _rel(SOURCE_CONFIG),
            "wd": 0.0001,
            "momentum": 0.9,
            "use_acf": False,
            "use_joint_kd": False,
            "use_scale_kd": False,
            "loss_scale_local_weight": 0.0,
        },
        "capacity_plan": plan_info,
        "arms": selected_arms,
        "results": {arm_id: latest.get(arm_id) for arm_id in selected_arms},
    }
    paths["summary_json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--allow-active", action="store_true")
    args = parser.parse_args()

    selected = [item.strip() for item in str(args.arms).split(",") if item.strip()]
    unknown = [item for item in selected if item not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {', '.join(unknown)}")
    if not selected:
        raise SystemExit("empty arms")

    source_cfg = _validate_source_config(SOURCE_CONFIG)
    params = source_cfg.get("model", {}).get("params", {}) or {}
    _validate_source_config(SOURCE_CONFIG)
    assert abs(float(params["wd"]) - 1e-4) < 1e-12
    assert abs(float(params["momentum"]) - 0.9) < 1e-12

    plan_info = _validate_plan() if any(ARMS[name]["capacity_csv"] is not None for name in selected) else None
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DEFAULT
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    print(
        f"===== SleepEDF FedCSL full SCALA/SCAP: arms={selected} "
        f"K={NUM_CLIENTS} full_data=1.0/1.0 rounds={NUM_ROUNDS} alpha={ALPHA} seed={SEED}",
        flush=True,
    )
    print(f"===== output root: {paths['root']}", flush=True)
    print(
        f"===== source_config={_rel(SOURCE_CONFIG)} wd={params['wd']} momentum={params['momentum']} "
        f"FT={FT_RATIOS} workers={CLIENT_WORKERS}",
        flush=True,
    )
    if plan_info is not None:
        print(
            f"[plan] {plan_info['csv']} clients={plan_info['clients']} "
            f"mean_slots={plan_info['mean_slots']} slots={plan_info['slots_per_client']} "
            f"sha1={plan_info['sha1']}",
            flush=True,
        )
    estimate_min = sum(float(ARMS[name]["estimate_min"]) for name in selected)
    estimate_parts = ", ".join(
        f"{name}={ARMS[name]['estimate_min']:.0f}m" for name in selected
    )
    print(
        f"[estimate] {len(selected)} serial arms (~{estimate_min:.0f} min = "
        f"~{estimate_min / 60.0:.1f} h single-GPU): {estimate_parts}",
        flush=True,
    )
    if args.estimate_only:
        print("===== dry-run: no training launched", flush=True)
        return 0

    if paths["running"].is_file():
        try:
            old = json.loads(paths["running"].read_text(encoding="utf-8"))
            old_pid = int(old.get("pid") or 0)
        except (OSError, ValueError, json.JSONDecodeError):
            old_pid = 0
        if old_pid and old_pid != os.getpid() and _pid_alive(old_pid) and not args.allow_active:
            raise SystemExit(f"another runner appears active (PID {old_pid}): {paths['running']}")

    active = base._active_trainers()
    if active and not args.allow_active:
        raise SystemExit(
            "active FedCSL_All.py process(es) found; stop them or pass --allow-active:\n"
            + "\n".join(active)
        )

    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _now(),
                "dataset": DATASET,
                "arms": selected,
                "estimate_min": estimate_min,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if paths["done"].exists():
        paths["done"].unlink()

    latest = {} if args.force else _load_latest(paths["status"])
    _write_summary(paths=paths, latest=latest, plan_info=plan_info, selected_arms=selected)
    try:
        for arm_id in selected:
            arm = ARMS[arm_id]
            previous = latest.get(arm_id)
            if previous and not args.force and _record_matches(previous, arm_id, arm):
                print(f"SKIP ok {arm_id}", flush=True)
                continue
            if previous and previous.get("status") == "fail":
                print(f"RETRY failed {arm_id}: {previous.get('error')}", flush=True)
            print(
                f"RUN {arm_id} ({arm['label']}) estimate~{arm['estimate_min']:.0f}m",
                flush=True,
            )
            try:
                record = _run_arm(
                    paths=paths,
                    arm_id=arm_id,
                    arm=arm,
                    plan_info=plan_info,
                )
            except Exception as exc:
                record = {
                    "ts": _now(),
                    "dataset": DATASET,
                    "arm_id": arm_id,
                    "group": arm["group"],
                    "label": arm["label"],
                    "algo": arm["algo"],
                    "status": "fail",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            _append_status(paths["status"], record)
            latest[arm_id] = record
            _write_summary(paths=paths, latest=latest, plan_info=plan_info, selected_arms=selected)
            print(
                f"DONE {arm_id} status={record.get('status')} "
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

    missing = [
        arm_id
        for arm_id in selected
        if not (latest.get(arm_id) and latest[arm_id].get("status") == "ok")
    ]
    complete = not missing
    if complete:
        paths["done"].write_text(f"{_now()}\n", encoding="utf-8")
    print(
        f"===== summary: {paths['summary_md']} complete={complete} missing={missing}",
        flush=True,
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
