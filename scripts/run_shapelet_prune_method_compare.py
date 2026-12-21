#!/usr/bin/env python3
"""Serial comparison of eight Shapelet pruning methods.

Methods (one at a time, strictly serial):
  1. parameter_constrained      complete Shapelets, exact actual-parameter budget
  2. slot_balanced              complete Shapelets, exact slot budget (160/320)
  3. magnitude_zero_fill        scalar magnitude, zero-fill
  4. random_zero_fill           scalar random, zero-fill
  5. magnitude_skipmask         scalar magnitude, true skipped coordinates
  6. random_skipmask            scalar random, true skipped coordinates
  7. block_magnitude_skipmask   whole-block magnitude budget + residual skipmask
  8. block_random_skipmask      whole-block random budget + residual skipmask

All methods prune exactly half of the Shapelet template parameters
(``p=0.5``).  Complete-Shapelet methods keep EU/CO/CC branch counts balanced
at every scale length.  Scalar methods delete the same scalar count as the
``parameter_constrained`` reference plan while keeping all 320 slots.

Existing ``full_r20`` checkpoints are reused when available.  Downstream
evaluation is frozen encoder + linear head at FT 1%/5%/100% (3 seeds,
val_split=0.2, min_samples=50).  No post-prune recovery or 25-round
continuation is run.
"""

from __future__ import annotations

import argparse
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

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_demo5_scalar_prune_compare as scalar_mod  # noqa: E402

DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

OUT_ROOT = ROOT / "result" / "shapelet_prune_method_compare"
DATA_MD = ROOT / "data" / "shapelet_prune_method_compare.md"
DOCS_MD = ROOT / "docs" / "shapelet_prune_method_compare.md"
LOCK_PATH = ROOT / "result" / "queue_state" / "shapelet_prune_method_compare.lock"

DEMO_DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
)
UEA_DATASETS = (
    "Heartbeat",
    "EthanolConcentration",
    "PEMS-SF",
    "JapaneseVowels",
    "ArticularyWordRecognition",
    "FingerMovements",
    "CharacterTrajectories",
    "PhonemeSpectra",
    "FaceDetection",
    "SpokenArabicDigits",
    "PenDigits",
    "InsectWingbeat",
)
DATASETS = DEMO_DATASETS + UEA_DATASETS + ("HAR", "SleepEDF")
BACKBONES = ("fedavg", "fedu2")
METHODS = (
    "parameter_constrained",
    "slot_balanced",
    "magnitude_zero_fill",
    "random_zero_fill",
    "magnitude_skipmask",
    "random_skipmask",
    "block_magnitude_skipmask",
    "block_random_skipmask",
)
SCALAR_METHODS = {
    "magnitude_zero_fill": ("magnitude", "zero_fill"),
    "random_zero_fill": ("random", "zero_fill"),
    "magnitude_skipmask": ("magnitude", "skipmask"),
    "random_skipmask": ("random", "skipmask"),
}
BLOCK_METHODS = {
    "block_magnitude_skipmask": "magnitude",
    "block_random_skipmask": "random",
}
COMPLETE_METHODS = {
    "parameter_constrained": "parameter_constrained",
    "slot_balanced": "slot_balanced",
}
STAGES = ("full_ft", "prepare", "pruned_ft")

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 42
PRUNE_RATE = 0.50
MIN_SLOTS_PER_SCALE = 3
BUDGET_MODE = "closest"
IMPORTANCE_METHOD = "std"
FULL_ROUNDS = 20
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
PROTOCOL_ID = "shapelet_prune_method_compare_v1"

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

DEFAULT_SETTINGS = {
    "batch_size": 32,
    "workers": 1,
    "checkpoint": False,
    "prune_batch_size": 64,
}
DATASET_SETTINGS = {
    "PEMS-SF": {"batch_size": 16, "workers": 1, "checkpoint": True, "prune_batch_size": 8},
    "FaceDetection": {"batch_size": 16, "workers": 2, "checkpoint": False, "prune_batch_size": 8},
    "InsectWingbeat": {"batch_size": 32, "workers": 10, "checkpoint": False, "prune_batch_size": 16},
}

# Rough minute estimates for --estimate-only when no completed stage timing exists.
EST_METHOD_MIN = {
    "Epilepsy": 0.5,
    "UWaveGestureLibrary": 0.5,
    "SelfRegulationSCP1": 0.8,
    "LSST": 1.5,
    "Heartbeat": 1.5,
    "EthanolConcentration": 1.5,
    "PEMS-SF": 3.0,
    "JapaneseVowels": 1.0,
    "ArticularyWordRecognition": 0.8,
    "FingerMovements": 0.8,
    "CharacterTrajectories": 1.2,
    "PhonemeSpectra": 3.0,
    "FaceDetection": 4.0,
    "SpokenArabicDigits": 2.0,
    "PenDigits": 2.0,
    "InsectWingbeat": 8.0,
    "HAR": 4.0,
    "SleepEDF": 5.0,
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


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _ensure_dirs() -> None:
    for path in (
        OUT_ROOT,
        OUT_ROOT / "configs",
        OUT_ROOT / "logs",
        OUT_ROOT / "plans",
        OUT_ROOT / "masks",
        OUT_ROOT / "checkpoints",
        OUT_ROOT / "stripped",
        DATA_MD.parent,
        DOCS_MD.parent,
        LOCK_PATH.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _settings_for(dataset: str) -> dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)
    merged.update(DATASET_SETTINGS.get(dataset, {}))
    return merged


def _full_source_checkpoint(dataset: str, backbone: str) -> Path:
    if dataset in DEMO_DATASETS or dataset == "HAR":
        return ROOT / "result" / "demo5_shapelet_knapsack" / "checkpoints" / dataset / backbone / "full_r20.pt"
    if dataset == "SleepEDF":
        if backbone == "fedavg":
            return (
                ROOT
                / "result"
                / "scale_loss_transfer_all"
                / "checkpoints"
                / "SleepEDF"
                / "2026-12-19-11slt_fedavg_baseline_SleepEDF_k10_r20_s42_SleepEDF_model_final_round.pt"
            )
        return (
            ROOT
            / "result"
            / "scale_loss_transfer_all"
            / "checkpoints"
            / "SleepEDF"
            / "2026-12-19-13slt_fedu2_baseline_SleepEDF_k10_r20_s42_SleepEDF_model.pt"
        )
    return ROOT / "result" / "uea_gt200_shapelet_prune" / "knapsack" / "checkpoints" / dataset / backbone / "full_r20.pt"


def _paths(dataset: str, backbone: str, method: str) -> dict[str, Path]:
    plan_dir = OUT_ROOT / "plans" / dataset / backbone
    mask_dir = OUT_ROOT / "masks" / dataset / backbone
    arm_dir = OUT_ROOT / "checkpoints" / dataset / backbone / method
    return {
        "config": OUT_ROOT / "configs" / f"cfg_{dataset}_{backbone}.yml",
        "probe_config": OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml",
        "log_dir": OUT_ROOT / "logs" / dataset / backbone / method,
        "arm_dir": arm_dir,
        "ref_plan": plan_dir / "parameter_constrained_plan.json",
        "ref_encoder": plan_dir / "parameter_constrained_encoder.pt",
        "ref_full": plan_dir / "parameter_constrained_full.pt",
        "plan": plan_dir / f"{method}_plan.json",
        "pruned_encoder": arm_dir / f"{method}_encoder.pt",
        "pruned_full": arm_dir / f"{method}_full.pt",
        "mask": mask_dir / f"{method}.pt",
        "mask_meta": mask_dir / f"{method}.json",
        "masked_encoder": arm_dir / f"{method}_masked_encoder.pt",
        "masked_full": arm_dir / f"{method}_masked_full.pt",
        "stripped_ft": arm_dir / f"{method}_ft_encoder.pt",
        "full_ft_stripped": OUT_ROOT / "stripped" / dataset / backbone / "full_r20_ft.pt",
        "full_trained": OUT_ROOT / "checkpoints" / dataset / backbone / "full" / f"full_r{FULL_ROUNDS}.pt",
    }


def _write_configs(dataset: str, backbone: str, settings: dict[str, Any]) -> None:
    train_path = OUT_ROOT / "configs" / f"cfg_{dataset}_{backbone}.yml"
    probe_path = OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml"
    batch_size = int(settings["batch_size"])
    if not train_path.is_file():
        cfg = scalar_mod._control_config(
            dataset,
            backbone,
            FULL_ROUNDS,
            f"spmc_{dataset}_{backbone}_train_protocol",
        )
        cfg.setdefault("model", {}).setdefault("params", {})["batch_size"] = batch_size
        train_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    if not probe_path.is_file():
        cfg = scalar_mod._control_config(
            dataset,
            "fedavg",
            0,
            f"spmc_{dataset}_probe_protocol",
        )
        cfg.setdefault("model", {}).setdefault("params", {})["batch_size"] = batch_size
        probe_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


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
    extra_env: dict[str, str] | None = None,
) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **_base_env(run_id, gpu, client_gpus)}
    if extra_env:
        env.update(extra_env)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT, env=env)
    return int(proc.returncode), float(time.perf_counter() - started)


def _common_disable_args() -> list[str]:
    return [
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


def _sleepedf_args(dataset: str) -> list[str]:
    if dataset != "SleepEDF":
        return []
    return [
        "--sleepedf-train-fraction",
        "0.1",
        "--sleepedf-test-fraction",
        "0.2",
        "--sleepedf-subset-seed",
        "42",
    ]


def _train_full_cmd(
    *,
    dataset: str,
    backbone: str,
    config_path: Path,
    checkpoint: Path,
    settings: dict[str, Any],
    gpu: int,
    client_gpus: str,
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
        backbone,
        "--num-client",
        str(NUM_CLIENTS),
        "--num-rounds",
        str(FULL_ROUNDS),
        "--num-epoch",
        "1",
        "--dirichlet-alpha",
        str(ALPHA),
        "--seed",
        str(SEED),
        "--batch-size",
        str(int(settings["batch_size"])),
        "--server-gpu",
        str(gpu),
        "--client-gpus",
        str(client_gpus),
        "--client-workers",
        str(int(settings["workers"])),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--description",
        f"spmc_{dataset}_{backbone}_full_r{FULL_ROUNDS}",
        "--save-final-checkpoint",
        "--final-checkpoint-path",
        str(checkpoint),
        *_common_disable_args(),
        *_sleepedf_args(dataset),
    ]
    if backbone == "fedavg":
        cmd.append("--sync-global-each-round")
    if bool(settings.get("checkpoint")):
        cmd += ["-c", "True"]
    return cmd


def _ft_cmd(
    *,
    dataset: str,
    probe_config: Path,
    load_state: Path,
    description: str,
    settings: dict[str, Any],
    gpu: int,
    client_gpus: str,
    plan: Path | None = None,
    scalar_mask: Path | None = None,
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
        str(int(settings["batch_size"])),
        "--server-gpu",
        str(gpu),
        "--client-gpus",
        str(client_gpus),
        "--client-workers",
        str(int(settings["workers"])),
        "--sync-global-each-round",
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--load-state",
        str(load_state),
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
        *_common_disable_args(),
        *_sleepedf_args(dataset),
    ]
    if plan is not None:
        cmd += ["--shapelet-knapsack-plan", str(plan)]
    if scalar_mask is not None:
        cmd += ["--shapelet-scalar-mask", str(scalar_mask)]
    if bool(settings.get("checkpoint")):
        cmd += ["-c", "True"]
    return cmd


def _strip_cmd(source: Path, destination: Path) -> list[str]:
    return [PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"), str(source), str(destination)]


def _prune_cmd(
    *,
    dataset: str,
    full_checkpoint: Path,
    plan_out: Path,
    encoder_out: Path,
    full_out: Path,
    allocation_mode: str,
    settings: dict[str, Any],
    include_full_out: bool,
) -> list[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "prune_shapelet_checkpoint.py"),
        "--dataset",
        dataset,
        "--load-state",
        str(full_checkpoint),
        "--prune-rate",
        str(PRUNE_RATE),
        "--min-slots-per-scale",
        str(MIN_SLOTS_PER_SCALE),
        "--budget-mode",
        BUDGET_MODE,
        "--allocation-mode",
        allocation_mode,
        "--importance-method",
        IMPORTANCE_METHOD,
        "--batch-size",
        str(int(settings.get("prune_batch_size", 64))),
        "--seed",
        str(SEED),
        "--num-client",
        str(NUM_CLIENTS),
        "--dirichlet-alpha",
        str(ALPHA),
        "--plan-out",
        str(plan_out),
        "--pruned-encoder-out",
        str(encoder_out),
        "--force",
        *_sleepedf_args(dataset),
    ]
    if include_full_out:
        cmd += ["--pruned-full-out", str(full_out)]
    return cmd


def _block_cmd(
    *,
    dataset: str,
    full_checkpoint: Path,
    reference_plan: Path,
    method: str,
    plan_out: Path,
    encoder_out: Path,
    full_out: Path,
    partial_mask_out: Path,
    include_full_out: bool,
) -> list[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "prune_shapelet_block_budget.py"),
        "--load-state",
        str(full_checkpoint),
        "--reference-plan",
        str(reference_plan),
        "--method",
        str(method),
        "--plan-out",
        str(plan_out),
        "--pruned-encoder-out",
        str(encoder_out),
        "--partial-mask-out",
        str(partial_mask_out),
        "--min-slots-per-scale",
        str(MIN_SLOTS_PER_SCALE),
        "--seed",
        str(SEED),
        "--force",
    ]
    if include_full_out:
        cmd += ["--pruned-full-out", str(full_out)]
    return cmd


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_records() -> dict[tuple[str, str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if not (OUT_ROOT / "status.jsonl").is_file():
        return records
    for line in (OUT_ROOT / "status.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            str(rec.get("dataset")),
            str(rec.get("backbone")),
            str(rec.get("method")),
            str(rec.get("stage")),
        )
        records[key] = rec
    return records


def _append_record(records: dict[tuple[str, str, str, str], dict[str, Any]], rec: dict[str, Any]) -> None:
    with (OUT_ROOT / "status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    key = (
        str(rec.get("dataset")),
        str(rec.get("backbone")),
        str(rec.get("method")),
        str(rec.get("stage")),
    )
    records[key] = rec
    _write_summary(records)


def _stage_ok(
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    dataset: str,
    backbone: str,
    method: str,
    stage: str,
    required: list[Path],
) -> bool:
    rec = records.get((dataset, backbone, method, stage))
    return bool(
        rec
        and rec.get("status") == "ok"
        and all(path.is_file() and path.stat().st_size > 0 for path in required)
    )


def _ensure_full_checkpoint(
    dataset: str,
    backbone: str,
    paths: dict[str, Path],
    settings: dict[str, Any],
    args: argparse.Namespace,
) -> Path:
    source = _full_source_checkpoint(dataset, backbone)
    if source.is_file() and source.stat().st_size > 0:
        return source
    if paths["full_trained"].is_file() and paths["full_trained"].stat().st_size > 0:
        return paths["full_trained"]
    log_path = OUT_ROOT / "logs" / dataset / backbone / "full_train.log"
    cmd = _train_full_cmd(
        dataset=dataset,
        backbone=backbone,
        config_path=paths["config"],
        checkpoint=paths["full_trained"],
        settings=settings,
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    print(f"[{_now()}] START {dataset}/{backbone}/full_train", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{backbone}_full_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    if rc != 0 or not paths["full_trained"].is_file():
        raise RuntimeError(f"full training failed for {dataset}/{backbone}: rc={rc}, see {log_path}")
    print(f"[{_now()}] END {dataset}/{backbone}/full_train wall={wall:.1f}s", flush=True)
    return paths["full_trained"]


def _strip_checkpoint(source: Path, destination: Path, log_path: Path, args: argparse.Namespace) -> None:
    if destination.is_file() and destination.stat().st_size > 0 and destination.stat().st_mtime >= source.stat().st_mtime:
        return
    rc, _ = _run_cmd(
        _strip_cmd(source, destination),
        log_path=log_path,
        run_id=f"strip_{destination.stem}_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    if rc != 0 or not destination.is_file():
        raise RuntimeError(f"strip failed: {source} -> {destination}; see {log_path}")


def _run_ft_stage(
    *,
    dataset: str,
    backbone: str,
    method: str,
    stage: str,
    source_checkpoint: Path,
    stripped_checkpoint: Path,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    settings: dict[str, Any],
    args: argparse.Namespace,
    plan: Path | None,
    scalar_mask: Path | None,
    required_inputs: list[Path],
) -> None:
    if _stage_ok(records, dataset, backbone, method, stage, [stripped_checkpoint]):
        print(f"[{_now()}] SKIP {dataset}/{backbone}/{method}/{stage}", flush=True)
        return
    if not source_checkpoint.is_file() or not all(p.is_file() for p in required_inputs):
        raise FileNotFoundError(
            f"missing inputs for {dataset}/{backbone}/{method}/{stage}: "
            f"source={source_checkpoint.is_file()} required={[str(p) for p in required_inputs]}"
        )
    _strip_checkpoint(
        source_checkpoint,
        stripped_checkpoint,
        paths["log_dir"] / f"{stage}_strip.log",
        args,
    )
    log_path = paths["log_dir"] / f"{stage}.log"
    cmd = _ft_cmd(
        dataset=dataset,
        probe_config=paths["probe_config"],
        load_state=stripped_checkpoint,
        description=f"spmc_{dataset}_{backbone}_{method}_{stage}",
        settings=settings,
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
        plan=plan,
        scalar_mask=scalar_mask,
    )
    print(f"[{_now()}] START {dataset}/{backbone}/{method}/{stage}", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{backbone}_{method}_{stage}_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    stats = scalar_mod._parse_ft_log(log_path)
    ok = rc == 0 and all(
        stats.get(key) is not None for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "dataset": dataset,
        "backbone": backbone,
        "method": method,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "source_checkpoint": _rel(source_checkpoint),
        "load_state": _rel(stripped_checkpoint),
        "plan": _rel(plan),
        "scalar_mask": _rel(scalar_mask),
        "description": f"spmc_{dataset}_{backbone}_{method}_{stage}",
        "cmd": cmd,
        **stats,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    print(
        f"[{_now()}] END {dataset}/{backbone}/{method}/{stage} status={rec['status']} "
        f"ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')} ft100={rec.get('ft100p_mean')} "
        f"wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"FT failed: {dataset}/{backbone}/{method}/{stage}; see {log_path}")


def _ensure_parameter_constrained(
    dataset: str,
    backbone: str,
    full_checkpoint: Path,
    paths: dict[str, Path],
    settings: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[Path, Path, Path]:
    need_full = backbone == "fedu2"
    ready = (
        paths["ref_plan"].is_file()
        and paths["ref_encoder"].is_file()
        and (not need_full or paths["ref_full"].is_file())
    )
    if not ready:
        log_path = OUT_ROOT / "logs" / dataset / backbone / "prepare_parameter_constrained.log"
        cmd = _prune_cmd(
            dataset=dataset,
            full_checkpoint=full_checkpoint,
            plan_out=paths["ref_plan"],
            encoder_out=paths["ref_encoder"],
            full_out=paths["ref_full"],
            allocation_mode="parameter_constrained",
            settings=settings,
            include_full_out=need_full,
        )
        rc, wall = _run_cmd(
            cmd,
            log_path=log_path,
            run_id=f"{dataset}_{backbone}_parameter_constrained_{int(time.time())}",
            gpu=int(args.gpu),
            client_gpus=str(args.client_gpus),
        )
        if rc != 0:
            raise RuntimeError(f"parameter_constrained prepare failed: rc={rc}, see {log_path}")
    return paths["ref_plan"], paths["ref_encoder"], paths["ref_full"]


def _ensure_slot_balanced(
    dataset: str,
    backbone: str,
    full_checkpoint: Path,
    paths: dict[str, Path],
    settings: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[Path, Path, Path]:
    need_full = backbone == "fedu2"
    if paths["plan"].is_file() and paths["pruned_encoder"].is_file() and (not need_full or paths["pruned_full"].is_file()):
        return paths["plan"], paths["pruned_encoder"], paths["pruned_full"]
    log_path = paths["log_dir"] / "prepare.log"
    cmd = _prune_cmd(
        dataset=dataset,
        full_checkpoint=full_checkpoint,
        plan_out=paths["plan"],
        encoder_out=paths["pruned_encoder"],
        full_out=paths["pruned_full"],
        allocation_mode="slot_balanced",
        settings=settings,
        include_full_out=need_full,
    )
    rc, _ = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{backbone}_slot_balanced_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    if rc != 0:
        raise RuntimeError(f"slot_balanced prepare failed: rc={rc}, see {log_path}")
    return paths["plan"], paths["pruned_encoder"], paths["pruned_full"]


def _ensure_scalar(
    dataset: str,
    backbone: str,
    method: str,
    full_checkpoint: Path,
    paths: dict[str, Path],
) -> tuple[Path, Path, Path]:
    from algo.shapelet_knapsack import torch_load
    from algo.shapelet_scalar_mask import (
        apply_scalar_masks_to_state_dict,
        build_scalar_prune_masks,
        save_scalar_mask,
    )

    need_full = backbone == "fedu2"
    mask_outputs = [paths["mask"], paths["mask_meta"], paths["masked_encoder"]]
    if need_full:
        mask_outputs.append(paths["masked_full"])
    if all(p.is_file() and p.stat().st_size > 0 for p in mask_outputs):
        return paths["mask"], paths["masked_encoder"], paths["masked_full"]

    ref_plan = _load_json(paths["ref_plan"])
    target = int(ref_plan["actual_deleted_parameters"])
    source_obj = torch_load(str(full_checkpoint))
    encoder, is_wrapper = scalar_mod._extract_encoder_obj(source_obj)
    if backbone == "fedu2" and not is_wrapper:
        raise RuntimeError("FedU2 source checkpoint is not an SSL wrapper")
    if backbone == "fedavg" and is_wrapper:
        raise RuntimeError("FedAvg source checkpoint unexpectedly has SSL wrapper")
    scalar_method, mask_mode = SCALAR_METHODS[method]
    info = build_scalar_prune_masks(
        encoder,
        target,
        method=scalar_method,
        seed=SEED,
        mask_mode=mask_mode,
    )
    masks = info["masks"]
    stats = info["stats"]
    if int(stats["deleted_parameters"]) != target:
        raise RuntimeError("scalar mask deleted count mismatch")
    layout = info["layout"]
    original_slots = int(sum(int(v) for v in layout["shapelets_size_and_len"].values()))
    stats = {
        **stats,
        "target_deleted_parameters": target,
        "actual_deleted_parameters": int(stats["deleted_parameters"]),
        "abs_budget_error": 0.0,
        "original_slots": original_slots,
        "retained_slots": original_slots,
    }
    save_scalar_mask(
        masks,
        str(paths["mask"]),
        dataset=dataset,
        backbone=backbone,
        method=method,
        mask_mode=mask_mode,
        target_deleted_parameters=target,
        source_checkpoint=_rel(full_checkpoint),
    )
    masked_state = apply_scalar_masks_to_state_dict(source_obj, masks, clone=True)
    if is_wrapper:
        masked_encoder, masked_is_wrapper = scalar_mod._extract_encoder_obj(masked_state)
        if not masked_is_wrapper:
            raise RuntimeError("masked FedU2 state lost encoder wrapper")
        paths["masked_full"].parent.mkdir(parents=True, exist_ok=True)
        torch.save(masked_state, paths["masked_full"])
        scalar_mod._save_encoder_state(masked_encoder, paths["masked_encoder"])
    else:
        scalar_mod._save_encoder_state(masked_state, paths["masked_encoder"])
    paths["mask_meta"].parent.mkdir(parents=True, exist_ok=True)
    paths["mask_meta"].write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths["mask"], paths["masked_encoder"], paths["masked_full"]


def _ensure_block(
    dataset: str,
    backbone: str,
    method: str,
    full_checkpoint: Path,
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, Path | None]:
    need_full = backbone == "fedu2"
    partial_mask = paths["mask"]
    ready = (
        paths["plan"].is_file()
        and paths["pruned_encoder"].is_file()
        and (not need_full or paths["pruned_full"].is_file())
    )
    if not ready:
        log_path = paths["log_dir"] / "prepare.log"
        cmd = _block_cmd(
            dataset=dataset,
            full_checkpoint=full_checkpoint,
            reference_plan=paths["ref_plan"],
            method=BLOCK_METHODS[method],
            plan_out=paths["plan"],
            encoder_out=paths["pruned_encoder"],
            full_out=paths["pruned_full"],
            partial_mask_out=partial_mask,
            include_full_out=need_full,
        )
        rc, _ = _run_cmd(
            cmd,
            log_path=log_path,
            run_id=f"{dataset}_{backbone}_{method}_{int(time.time())}",
            gpu=int(args.gpu),
            client_gpus=str(args.client_gpus),
        )
        if rc != 0:
            raise RuntimeError(f"block prepare failed: rc={rc}, see {log_path}")
    plan = _load_json(paths["plan"])
    bp = plan.get("block_prune", {})
    partial_count = int(bp.get("partial_deleted_parameters", 0))
    if partial_count > 0:
        if not partial_mask.is_file():
            raise RuntimeError(f"block plan expects partial mask but missing: {partial_mask}")
        return paths["plan"], paths["pruned_encoder"], paths["pruned_full"], partial_mask
    return paths["plan"], paths["pruned_encoder"], paths["pruned_full"], None


def _prepare_method(
    dataset: str,
    backbone: str,
    method: str,
    full_checkpoint: Path,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    settings: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[Path, Path, Path | None, dict[str, Any]]:
    from algo.shapelet_knapsack import torch_load

    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    paths["arm_dir"].mkdir(parents=True, exist_ok=True)

    # The parameter-constrained plan is the reference scalar budget for every arm.
    _ensure_parameter_constrained(dataset, backbone, full_checkpoint, paths, settings, args)

    if method == "parameter_constrained":
        source_encoder = paths["ref_encoder"]
        source_full = paths["ref_full"] if backbone == "fedu2" else None
        plan = paths["ref_plan"]
        scalar_mask = None
        meta = _load_json(plan)
    elif method == "slot_balanced":
        plan, source_encoder, source_full = _ensure_slot_balanced(
            dataset, backbone, full_checkpoint, paths, settings, args
        )
        scalar_mask = None
        meta = _load_json(plan)
    elif method in SCALAR_METHODS:
        scalar_mask, source_encoder, source_full = _ensure_scalar(
            dataset, backbone, method, full_checkpoint, paths
        )
        plan = None
        meta = _load_json(paths["mask_meta"])
    elif method in BLOCK_METHODS:
        plan, source_encoder, source_full, scalar_mask = _ensure_block(
            dataset, backbone, method, full_checkpoint, paths, args
        )
        meta = _load_json(plan)
    else:
        raise ValueError(f"unsupported method: {method}")

    # For FedU2, strip the masked/pruned wrapper full checkpoint when available.
    source_for_ft = source_full if (backbone == "fedu2" and source_full and source_full.is_file()) else source_encoder
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "stage": "prepare",
        "dataset": dataset,
        "backbone": backbone,
        "method": method,
        "status": "ok",
        "plan": _rel(plan),
        "scalar_mask": _rel(scalar_mask),
        "source_for_ft": _rel(source_for_ft),
        "actual_deleted_parameters": meta.get("actual_deleted_parameters", meta.get("deleted_parameters")),
        "target_deleted_parameters": meta.get("target_deleted_parameters", PRUNE_RATE * meta.get("total_cost", 0)),
        "abs_budget_error": meta.get("abs_budget_error", 0.0),
        "retained_slots": meta.get("retained_slots", meta.get("scalar_original_slots")),
        "original_slots": meta.get("original_slots", meta.get("scalar_original_slots")),
        "partial_deleted_parameters": meta.get("block_prune", {}).get("partial_deleted_parameters"),
        "mask_mode": meta.get("mask_mode", meta.get("block_prune", {}).get("mask_mode")),
        "error": None,
    }
    _append_record(records, rec)
    return source_for_ft, source_for_ft, scalar_mask, meta


def _run_arm(
    dataset: str,
    backbone: str,
    method: str,
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    settings = _settings_for(dataset)
    paths = _paths(dataset, backbone, method)
    _write_configs(dataset, backbone, settings)
    full_checkpoint = _ensure_full_checkpoint(dataset, backbone, paths, settings, args)

    # Full@20 reference FT (once per dataset x backbone).
    if not _stage_ok(records, dataset, backbone, "full", "full_ft", [paths["full_ft_stripped"]]):
        _run_ft_stage(
            dataset=dataset,
            backbone=backbone,
            method="full",
            stage="full_ft",
            source_checkpoint=full_checkpoint,
            stripped_checkpoint=paths["full_ft_stripped"],
            paths=paths,
            records=records,
            settings=settings,
            args=args,
            plan=None,
            scalar_mask=None,
            required_inputs=[],
        )
    else:
        print(f"[{_now()}] SKIP {dataset}/{backbone}/full/full_ft", flush=True)

    if _stage_ok(records, dataset, backbone, method, "pruned_ft", [paths["stripped_ft"]]):
        print(f"[{_now()}] SKIP {dataset}/{backbone}/{method}/pruned_ft", flush=True)
        return

    source_for_ft, _, scalar_mask, meta = _prepare_method(
        dataset, backbone, method, full_checkpoint, paths, records, settings, args
    )
    plan = paths["ref_plan"] if method == "parameter_constrained" else (
        None if method in SCALAR_METHODS else paths["plan"]
    )
    required_inputs = [source_for_ft]
    if scalar_mask is not None:
        required_inputs.append(scalar_mask)
    if plan is not None:
        required_inputs.append(plan)
    _run_ft_stage(
        dataset=dataset,
        backbone=backbone,
        method=method,
        stage="pruned_ft",
        source_checkpoint=source_for_ft,
        stripped_checkpoint=paths["stripped_ft"],
        paths=paths,
        records=records,
        settings=settings,
        args=args,
        plan=plan,
        scalar_mask=scalar_mask,
        required_inputs=required_inputs,
    )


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


def _delta(a: Any, b: Any) -> str:
    if a is None or b is None:
        return "—"
    return f"{(float(a) - float(b)) * 100:+.2f}pp"


def _write_summary(records: dict[tuple[str, str, str, str], dict[str, Any]]) -> None:
    arm_total = 0
    arm_done = 0
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for method in METHODS:
                arm_total += 1
                if (
                    _stage_ok(records, dataset, backbone, method, "prepare", [])
                    and _stage_ok(records, dataset, backbone, method, "pruned_ft", [])
                ):
                    arm_done += 1
    running = (OUT_ROOT / "RUNNING").is_file()
    state = "RUNNING" if running else ("DONE" if arm_done == arm_total else "INCOMPLETE")
    lines = [
        "# Shapelet 剪枝 8 方法对比",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{state}",
        f"- 进度：arms {arm_done}/{arm_total}",
        f"- 协议：K={NUM_CLIENTS}，α={ALPHA}，seed={SEED}；初始 {FULL_ROUNDS}r 后直接剪枝评估，无恢复/续训；wd=0、momentum=0；FedAvg 开启 `--sync-global-each-round`；下游为冻结 encoder + 线性头 FT 1%/5%/100%（3 seeds）。",
        f"- 剪枝：p={PRUNE_RATE:.2f}；完整槽位方法保持每尺度 EU/CO/CC 均衡；标量方法删除数严格对齐 `parameter_constrained` 参考计划。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`",
        "",
        "## 结果",
        "",
        "| Dataset | Backbone | Method | Full@20 | FT 1%/5%/100% | Δ vs Full | Deleted params | Error | Retained slots | Partial |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            full = records.get((dataset, backbone, "full", "full_ft"))
            for method in METHODS:
                prep = records.get((dataset, backbone, method, "prepare"))
                ft = records.get((dataset, backbone, method, "pruned_ft"))
                if not ft and not prep:
                    continue
                deltas = "—"
                if full and ft and full.get("status") == "ok" and ft.get("status") == "ok":
                    deltas = "/".join(
                        _delta(ft.get(k), full.get(k))
                        for k in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
                    )
                lines.append(
                    f"| {dataset} | {backbone} | {method} | {_ft_tuple(full)} | {_ft_tuple(ft)} | {deltas} | "
                    f"{_fmt((prep or {}).get('actual_deleted_parameters'))} | "
                    f"{_fmt((prep or {}).get('abs_budget_error'))} | "
                    f"{_fmt((prep or {}).get('retained_slots'))} | "
                    f"{_fmt((prep or {}).get('partial_deleted_parameters'))} |"
                )
    text = "\n".join(lines) + "\n"
    _atomic_write(DATA_MD, text)
    _atomic_write(DOCS_MD, text)


def _estimate_minutes(datasets: list[str], backbones: list[str], methods: list[str]) -> dict[str, float]:
    detail: dict[str, float] = {}
    for dataset in datasets:
        per_method = float(EST_METHOD_MIN.get(dataset, 2.0))
        detail[dataset] = round(per_method * len(backbones) * len(methods), 1)
    return detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Ignore existing completed stage records")
    args = parser.parse_args()

    datasets = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    backbones = [x.strip() for x in str(args.backbones).split(",") if x.strip()]
    methods = [x.strip() for x in str(args.methods).split(",") if x.strip()]
    for ds in datasets:
        if ds not in DATASETS:
            raise SystemExit(f"unsupported dataset: {ds}; expected one of {DATASETS}")
    for bb in backbones:
        if bb not in BACKBONES:
            raise SystemExit(f"unsupported backbone: {bb}; expected one of {BACKBONES}")
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"unsupported method: {method}; expected one of {METHODS}")

    detail = _estimate_minutes(datasets, backbones, methods)
    print(
        json.dumps(
            {
                "estimate_minutes": round(sum(detail.values()), 1),
                "estimate_hours": round(sum(detail.values()) / 60.0, 2),
                "detail_minutes": detail,
                "datasets": datasets,
                "backbones": backbones,
                "methods": methods,
                "note": "Estimate assumes existing full_r20 checkpoints are reused.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.estimate_only:
        return 0

    _ensure_dirs()
    running_marker = OUT_ROOT / "RUNNING"
    running_marker.write_text(_now() + "\n", encoding="utf-8")
    records = {} if args.force else _read_records()
    _write_summary(records)
    try:
        for dataset in datasets:
            for backbone in backbones:
                for method in methods:
                    _run_arm(dataset, backbone, method, records, args)
        _write_summary(records)
        print(f"[{_now()}] QUEUE FINISHED", flush=True)
        return 0
    finally:
        try:
            running_marker.unlink()
        except OSError:
            pass
        _write_summary(records)


if __name__ == "__main__":
    raise SystemExit(main())
