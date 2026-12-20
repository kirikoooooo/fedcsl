#!/usr/bin/env python3
"""Validate cross-scale positives and global-direction regularization on HAR.

Protocol
  - Dataset: HAR, K=10, alpha=0.1, seed=42, batch=32, workers=1.
  - FedCSL protocol derived from config/configACF.yml:
    wd=1e-4, momentum=0.9, JointCL+ScaleCL on, ACF/JointKD/ScaleKD off,
    w_joint=1.0, w_scale_local=0.0, w_scale_global=2.0.
  - Each arm trains once for 200 rounds and saves checkpoints at 20/50/100/200.
  - Every checkpoint is evaluated with a frozen-encoder linear probe at
    1%/5%/100% (3 seeds, val_split=0.2).
  - Only the target mechanism changes between arms:

Arms
  baseline             : original same-scale SCALA negatives.
  cross_scale_negative : other-scale features added to the SCALA negative pool.
  cross_scale_positive : all scales of the same sample treated as positives
                         (experiment A).
  scale_reg            : global scale-direction diversity regularizer on
                         local-vs-teacher feature-mean update directions
                         (experiment B).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else "python")
SOURCE_CONFIG = ROOT / "config" / "configACF.yml"
OUT_DEFAULT = ROOT / "result" / "har_scale_idea_validation"
DATA_MD_DEFAULT = ROOT / "data" / "har_scale_idea_validation.md"

DATASET = "HAR"
NUM_CLIENTS = 10
NUM_ROUNDS = 200
SAVE_ROUNDS = (20, 50, 100, 200)
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
CLIENT_WORKERS = 1
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
TRAIN_ESTIMATE_MIN = 180.0
PROBE_ESTIMATE_MIN = 1.5

ARMS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "FedCSL baseline (same-scale SCALA)",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
    },
    "cross_scale_negative": {
        "label": "SCALA cross-scale negative pool",
        "scale_cl": {"cross_scale_mode": "negative", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
    },
    "cross_scale_positive": {
        "label": "Experiment A: cross-scale positive pairs",
        "scale_cl": {"cross_scale_mode": "positive", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
    },
    "scale_reg": {
        "label": "Experiment B: global direction diversity regularizer",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": True, "weight": 0.1},
    },
    "scale_dep_kernel": {
        "label": "Experiment C: dependency-matrix spherical uniformity (kernel)",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
        "scale_dep": {
            "enabled": True,
            "weight": 0.1,
            "mode": "kernel",
            "temperature": 2.0,
            "include_diagonal": False,
            "center": False,
        },
        "cli": [
            "--enable-scale-dep",
            "--loss-scale-dep-weight", "0.1",
            "--scale-dep-mode", "kernel",
            "--scale-dep-temperature", "2.0",
        ],
    },
    "scale_dep_moment": {
        "label": "Experiment C: dependency-matrix spherical Gaussian moments",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
        "scale_dep": {
            "enabled": True,
            "weight": 0.1,
            "mode": "moment",
            "temperature": 2.0,
            "include_diagonal": False,
            "center": False,
        },
        "cli": [
            "--enable-scale-dep",
            "--loss-scale-dep-weight", "0.1",
            "--scale-dep-mode", "moment",
        ],
    },
    "scale_dep_cos2": {
        "label": "Experiment C: dependency-matrix pairwise cosine repulsion",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
        "scale_dep": {
            "enabled": True,
            "weight": 0.1,
            "mode": "cos2",
            "temperature": 2.0,
            "include_diagonal": False,
            "center": False,
        },
        "cli": [
            "--enable-scale-dep",
            "--loss-scale-dep-weight", "0.1",
            "--scale-dep-mode", "cos2",
        ],
    },
}
ARM_ORDER = tuple(ARMS)
AB_ARM_ORDER = ("baseline", "cross_scale_negative", "cross_scale_positive", "scale_reg")
SCALE_DEP_ARMS = ("scale_dep_kernel", "scale_dep_moment", "scale_dep_cos2")

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?"
    r"n_train=(?P<n_train>[0-9]+)\s+n_classes=(?P<n_classes>[0-9]+).*?"
    r"subset_sizes=(?P<sizes>[0-9.:,]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _paths(out_dir: Path) -> dict[str, Path]:
    return {
        "root": out_dir,
        "configs": out_dir / "configs",
        "logs": out_dir / "logs",
        "checkpoints": out_dir / "checkpoints",
        "probe_checkpoints": out_dir / "probe_checkpoints",
        "result": out_dir / "result",
        "resume": out_dir / "resume",
        "status": out_dir / "status.jsonl",
        "summary_md": out_dir / "summary.md",
        "summary_json": out_dir / "summary.json",
        "running": out_dir / "RUNNING",
        "done": out_dir / "DONE",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in (
        "root",
        "configs",
        "logs",
        "checkpoints",
        "probe_checkpoints",
        "result",
        "resume",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)


def _write_config(
    *,
    paths: dict[str, Path],
    arm: str,
    description: str,
) -> tuple[Path, dict[str, Any]]:
    cfg = copy.deepcopy(yaml.safe_load(SOURCE_CONFIG.read_text(encoding="utf-8")) or {})
    params = cfg.setdefault("model", {}).setdefault("params", {})
    if abs(float(params.get("wd", -1.0)) - 1e-4) > 1e-12:
        raise SystemExit("configACF.yml must have model.params.wd=1e-4 for FedCSL")
    if abs(float(params.get("momentum", -1.0)) - 0.9) > 1e-12:
        raise SystemExit("configACF.yml must have model.params.momentum=0.9 for FedCSL")

    cfg["dataset"] = DATASET
    cfg["algo"] = "fedcsl"
    cfg["description"] = description
    params.update(
        {
            "batch_size": int(BATCH_SIZE),
            "wd": 0.0001,
            "momentum": 0.9,
            "loss_base_weight": 1.0,
            "loss_joint_weight": 1.0,
            "loss_scale_local_weight": 0.0,
            "loss_scale_global_weight": 2.0,
        }
    )
    federated = cfg.setdefault("federated", {})
    federated.update(
        {
            "numClient": int(NUM_CLIENTS),
            "numRound": int(NUM_ROUNDS),
            "numEpoch": 1,
            "dirichlet_alpha": float(ALPHA),
            "use_client_selection": False,
            "checkpoint_every": 0,
            "auto_resume": False,
        }
    )
    ablation = cfg.setdefault("ablation", {})
    ablation.update(
        {
            "UseJointCL": True,
            "UseJointKD": False,
            "UseScaleCL": True,
            "UseScaleKD": False,
            "UseACF": False,
            "UseProdictor": False,
            "UseMTLHomo": False,
            "UseDistribution": False,
        }
    )
    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    evaluation.setdefault("linear_probe", {})["max_epoch"] = 200
    cfg.pop("scale_transfer", None)

    arm_cfg = ARMS[arm]
    cfg["scale_cl"] = dict(arm_cfg["scale_cl"])
    cfg["scale_reg"] = dict(arm_cfg["scale_reg"])
    if "scale_dep" in arm_cfg:
        cfg["scale_dep"] = dict(arm_cfg["scale_dep"])
        ablation["UseScaleDep"] = bool(arm_cfg["scale_dep"].get("enabled", False))

    out_path = paths["configs"] / (
        f"cfg_har_scale_idea_{arm}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "source_config": _rel(SOURCE_CONFIG),
        "config": _rel(out_path),
        "dataset": DATASET,
        "algo": "fedcsl",
        "k": NUM_CLIENTS,
        "rounds": NUM_ROUNDS,
        "save_rounds": list(SAVE_ROUNDS),
        "alpha": ALPHA,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "wd": 0.0001,
        "momentum": 0.9,
        "use_joint_cl": True,
        "use_scale_cl": True,
        "use_joint_kd": False,
        "use_scale_kd": False,
        "use_acf": False,
        "loss_joint_weight": 1.0,
        "loss_scale_local_weight": 0.0,
        "loss_scale_global_weight": 2.0,
        "linear_probe_max_epoch": 200,
        "scale_cl": dict(cfg["scale_cl"]),
        "scale_reg": dict(cfg["scale_reg"]),
        "scale_dep": dict(cfg.get("scale_dep", {})),
    }
    return out_path, effective


def _run_cmd(cmd: list[str], log_path: Path, paths: dict[str, Path]) -> tuple[int, float]:
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "FEDCSL_RESULT_ROOT": str(paths["result"]),
        "FEDCSL_CHECKPOINT_ROOT": str(paths["checkpoints"]),
        "FEDCSL_RESUME_DIR": str(paths["resume"]),
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "0"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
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


def _parse_ft_log(text: str) -> dict[str, Any]:
    ft_map: dict[float, dict[str, Any]] = {}
    for match in FT_RE.finditer(text):
        ratio = round(float(match.group("pct")) / 100.0, 4)
        seeds = [
            float(part.strip())
            for part in match.group("seeds").split(",")
            if part.strip()
        ]
        ft_map[ratio] = {
            "mean": float(match.group("mean")),
            "std": float(match.group("std")),
            "seeds": seeds,
        }

    sampling_mode = None
    n_train = None
    n_classes = None
    subset_sizes: dict[str, int] = {}
    sampling_match = FT_SAMPLING_RE.search(text)
    if sampling_match:
        sampling_mode = sampling_match.group("mode")
        n_train = int(sampling_match.group("n_train"))
        n_classes = int(sampling_match.group("n_classes"))
        for part in sampling_match.group("sizes").split(","):
            if ":" not in part:
                continue
            ratio_text, size_text = part.split(":", 1)
            try:
                subset_sizes[str(float(ratio_text))] = int(size_text)
            except ValueError:
                continue

    ft1 = ft_map.get(0.01)
    ft5 = ft_map.get(0.05)
    ft100 = ft_map.get(1.0)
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
        "ft_sampling_mode": sampling_mode,
        "ft_n_train": n_train,
        "ft_n_classes": n_classes,
        "ft_subset_sizes": subset_sizes or None,
    }


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_latest(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (str(record.get("arm")), int(record.get("round") or 0))
        latest[key] = record
    return latest


def _record_complete(record: dict[str, Any] | None, arm: str) -> bool:
    if not record or record.get("status") != "ok":
        return False
    if any(
        record.get(key) is None
        for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    ):
        return False
    effective = record.get("effective_config") or {}
    expected = ARMS[arm]
    if (
        effective.get("scale_cl") == expected["scale_cl"]
        and effective.get("scale_reg") == expected["scale_reg"]
        and (
            "scale_dep" not in expected
            or effective.get("scale_dep") == expected["scale_dep"]
        )
    ):
        return True
    return False


def _checkpoint_path(paths: dict[str, Path], arm: str, round_number: int) -> Path:
    description = f"har_scale_idea_{arm}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}"
    return paths["checkpoints"] / arm / f"{description}_round{int(round_number)}.pt"


def _train_arm(
    *,
    paths: dict[str, Path],
    arm: str,
    config_path: Path,
    effective: dict[str, Any],
) -> dict[str, Any]:
    description = f"har_scale_idea_{arm}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}"
    train_log = paths["logs"] / f"train_{description}.log"
    arm_ckpt_dir = paths["checkpoints"] / arm
    arm_ckpt_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(config_path),
        "--algo",
        "fedcsl",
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
        "0",
        "--eval-skip-round0",
        "--description",
        description,
        "--scale-memory-cache",
        "--disable-joint-kd",
        "--disable-scale-kd",
        "--disable-acf",
        "--save-rounds",
        ",".join(str(r) for r in SAVE_ROUNDS),
        "--round-checkpoint-dir",
        str(arm_ckpt_dir),
    ]
    cmd.extend(str(item) for item in ARMS.get(arm, {}).get("cli", []))
    rc, wall = _run_cmd(cmd, train_log, paths)
    missing_ckpts = [
        str(round_number)
        for round_number in SAVE_ROUNDS
        if not _checkpoint_path(paths, arm, round_number).is_file()
    ]
    return {
        "status": "ok" if rc == 0 and not missing_ckpts else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(train_log),
        "cmd": cmd,
        "effective_config": effective,
        "missing_checkpoints": missing_ckpts,
        "error": None
        if rc == 0 and not missing_ckpts
        else f"rc={rc}; missing_checkpoints={missing_ckpts}",
    }


def _probe_checkpoint(
    *,
    paths: dict[str, Path],
    arm: str,
    round_number: int,
    config_path: Path,
    effective: dict[str, Any],
    checkpoint: Path,
) -> dict[str, Any]:
    description = f"har_scale_idea_{arm}_round{round_number}_ft"
    probe_log = paths["logs"] / f"probe_{description}.log"
    probe_out = paths["probe_checkpoints"] / f"{description}_loaded.pt"
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(config_path),
        "--algo",
        "fedcsl",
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
        "0",
        "--eval-skip-round0",
        "--load-state",
        str(checkpoint),
        "--final-checkpoint-path",
        str(probe_out),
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
        "--disable-joint-kd",
        "--disable-scale-kd",
        "--disable-acf",
    ]
    rc, wall = _run_cmd(cmd, probe_log, paths)
    stats = _parse_ft_log(probe_log.read_text(encoding="utf-8", errors="replace"))
    complete = rc == 0 and all(
        stats.get(key) is not None
        for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )
    return {
        "ts": _now(),
        "dataset": DATASET,
        "arm": arm,
        "round": int(round_number),
        "status": "ok" if complete else "fail",
        "returncode": int(rc),
        "probe_wall_sec": round(wall, 1),
        "checkpoint": _rel(checkpoint),
        "log": _rel(probe_log),
        "cmd": cmd,
        "effective_config": effective,
        **stats,
        "error": None if complete else f"rc={rc}",
    }


def _wait_for_done(paths_to_wait: list[Path], poll_sec: int) -> None:
    if not paths_to_wait:
        return
    print(
        "[wait] queued behind: "
        + ", ".join(_rel(path) for path in paths_to_wait),
        flush=True,
    )
    pending = list(paths_to_wait)
    last_heartbeat = 0.0
    while pending:
        pending = [path for path in pending if not path.exists()]
        if not pending:
            break
        now = time.time()
        if now - last_heartbeat >= 300.0:
            print(
                f"[wait] {_now()} still waiting for: "
                + ", ".join(str(path) for path in pending),
                flush=True,
            )
            last_heartbeat = now
        time.sleep(max(1, int(poll_sec)))
    print(f"[wait] upstream queue completed at {_now()}", flush=True)


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _fmt_delta(baseline: Any, value: Any) -> str:
    if baseline is None or value is None:
        return "—"
    return f"{float(value) - float(baseline):+.4f}"


def _load_baseline_reference(path: Path) -> dict[int, dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("arm") != "baseline" or record.get("status") != "ok":
            continue
        round_number = int(record.get("round") or 0)
        if round_number in SAVE_ROUNDS:
            latest[round_number] = record
    return latest


def _write_summary(
    *,
    paths: dict[str, Path],
    data_md: Path | None,
    arms: list[str],
    latest: dict[tuple[str, int], dict[str, Any]],
    baseline_ref: dict[int, dict[str, Any]] | None = None,
) -> None:
    baseline_ref = baseline_ref or {}
    scale_dep_only = bool(arms) and all(arm in SCALE_DEP_ARMS for arm in arms)
    title = (
        "# HAR scale-dep validation (Experiment C)"
        if scale_dep_only
        else "# HAR scale-idea validation (A/B/C)"
    )
    lines = [
        title,
        "",
        f"- Updated: {_now()}",
        "- Protocol: HAR, FedCSL (`configACF` derived: wd=1e-4, momentum=0.9), "
        "JointCL+ScaleCL on, ACF/JointKD/ScaleKD off, w_joint=1.0, w_scale_global=2.0.",
        f"- Federation: K={NUM_CLIENTS}, alpha={ALPHA}, seed={SEED}, batch={BATCH_SIZE}, "
        f"{NUM_ROUNDS} rounds; checkpoints at {list(SAVE_ROUNDS)}.",
        "- Evaluation: frozen encoder linear probe, FT 1%/5%/100%, "
        f"{FT_SEEDS} seeds, val_split={FT_VAL_SPLIT}, min_samples={FT_MIN_SAMPLES}.",
    ]
    if scale_dep_only:
        lines += [
            "- Experiment C: per-sample cross-scale dependency matrix `G_i(r,s)=cos(z_i^r,z_i^s)`; "
            "off-diagonal upper triangle normalized to the unit sphere; weight=0.1.",
            "- Arms: `scale_dep_kernel` (spherical Gaussian-kernel uniformity, t=2.0); "
            "`scale_dep_moment` (isotropic spherical Gaussian moment matching); "
            "`scale_dep_cos2` (pairwise squared-cosine repulsion).",
            "- Baseline rows are reused from `result/har_scale_idea_validation/status.jsonl` when available.",
        ]
    else:
        lines += [
            "- Arms: `baseline` = same-scale SCALA; `cross_scale_negative` = other-scale negatives; "
            "`cross_scale_positive` = experiment A cross-scale positives; "
            "`scale_reg` = experiment B global direction diversity regularizer (weight=0.1).",
        ]
    lines.append("")
    summary_rows = []
    show_baseline_ref = bool(scale_dep_only and "baseline" not in arms)
    table_arms = (["baseline"] if show_baseline_ref else []) + arms
    for arm in table_arms:
        if arm == "baseline" and show_baseline_ref:
            label = "Reference baseline (same-scale SCALA; reused from HAR A/B/C run)"
            reference_records: dict[int, dict[str, Any]] | None = baseline_ref
        else:
            label = ARMS[arm]["label"]
            reference_records = None
        lines += [f"## {arm}", "", label, ""]
        lines += [
            "| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for round_number in SAVE_ROUNDS:
            if reference_records is not None:
                rec = reference_records.get(int(round_number)) or {}
                base = {}
            else:
                rec = latest.get((arm, int(round_number))) or {}
                base = baseline_ref.get(int(round_number)) or latest.get(("baseline", int(round_number))) or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(round_number),
                        _fmt(rec.get("ft1p_mean")),
                        _fmt_delta(base.get("ft1p_mean"), rec.get("ft1p_mean")),
                        _fmt(rec.get("ft5p_mean")),
                        _fmt_delta(base.get("ft5p_mean"), rec.get("ft5p_mean")),
                        _fmt(rec.get("ft100p_mean")),
                        _fmt_delta(base.get("ft100p_mean"), rec.get("ft100p_mean")),
                        "—" if rec.get("probe_wall_sec") is None else f"{float(rec['probe_wall_sec']):.1f}",
                        str(rec.get("status") or "pending"),
                    ]
                )
                + " |"
            )
            summary_rows.append(
                {
                    "arm": arm,
                    "round": int(round_number),
                    "source": "reference" if reference_records is not None else "run",
                    "ft1p_mean": rec.get("ft1p_mean"),
                    "ft1p_std": rec.get("ft1p_std"),
                    "ft5p_mean": rec.get("ft5p_mean"),
                    "ft5p_std": rec.get("ft5p_std"),
                    "ft100p_mean": rec.get("ft100p_mean"),
                    "ft100p_std": rec.get("ft100p_std"),
                    "probe_wall_sec": rec.get("probe_wall_sec"),
                    "status": rec.get("status") or "pending",
                }
            )
        lines.append("")

    text = "\n".join(lines)
    paths["summary_md"].write_text(text, encoding="utf-8")
    paths["summary_json"].write_text(
        json.dumps({"updated_at": _now(), "rows": summary_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if data_md is not None:
        data_md.parent.mkdir(parents=True, exist_ok=True)
        data_md.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(AB_ARM_ORDER))
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--data-md", default=str(DATA_MD_DEFAULT))
    parser.add_argument("--baseline-ref-dir", default=None,
                        help="Directory containing an existing HAR baseline status.jsonl to reuse")
    parser.add_argument("--wait-for-done", action="append", default=[],
                        help="Absolute/relative file to wait for before starting (repeatable)")
    parser.add_argument("--wait-poll-sec", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    arms = [item.strip() for item in str(args.arms).split(",") if item.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {', '.join(unknown)}")
    if not arms:
        raise SystemExit("empty arms")
    baseline_ref_dir = None
    if args.baseline_ref_dir:
        baseline_ref_dir = Path(args.baseline_ref_dir)
        if not baseline_ref_dir.is_absolute():
            baseline_ref_dir = ROOT / baseline_ref_dir
    if "baseline" not in arms and baseline_ref_dir is None:
        arms = ["baseline", *arms]

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    data_md = Path(args.data_md) if args.data_md else None
    if data_md is not None and not data_md.is_absolute():
        data_md = ROOT / data_md
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    wait_paths = []
    for raw in args.wait_for_done:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        wait_paths.append(path)

    estimate_min = len(arms) * (
        TRAIN_ESTIMATE_MIN + PROBE_ESTIMATE_MIN * len(SAVE_ROUNDS)
    )
    print(
        f"===== HAR scale-idea validation: arms={arms} rounds={NUM_ROUNDS} "
        f"checkpoints={list(SAVE_ROUNDS)} K={NUM_CLIENTS} alpha={ALPHA} seed={SEED}",
        flush=True,
    )
    print(
        f"===== output root: {_rel(paths['root'])}; "
        f"estimate≈{estimate_min:.0f} min ({estimate_min / 60.0:.1f} h), serial",
        flush=True,
    )
    if args.estimate_only:
        print(f"train_jobs={len(arms)} probe_jobs={len(arms) * len(SAVE_ROUNDS)}", flush=True)
        return 0

    if paths["done"].exists():
        paths["done"].unlink()
    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _now(),
                "dataset": DATASET,
                "arms": arms,
                "rounds": NUM_ROUNDS,
                "save_rounds": list(SAVE_ROUNDS),
                "wait_for_done": [str(path) for path in wait_paths],
                "estimate_min": estimate_min,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    def _write_summary_from_latest(latest: dict[tuple[str, int], dict[str, Any]]) -> None:
        baseline_ref = (
            _load_baseline_reference(baseline_ref_dir / "status.jsonl")
            if baseline_ref_dir is not None
            else {}
        )
        _write_summary(
            paths=paths,
            data_md=data_md,
            arms=arms,
            latest=latest,
            baseline_ref=baseline_ref,
        )

    latest = {} if args.force else _load_latest(paths["status"])
    _write_summary_from_latest(latest)
    try:
        _wait_for_done(wait_paths, args.wait_poll_sec)
        for arm in arms:
            arm_cfg = ARMS[arm]
            description = f"har_scale_idea_{arm}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}"
            config_path, effective = _write_config(
                paths=paths,
                arm=arm,
                description=description,
            )

            all_complete = all(
                _record_complete(latest.get((arm, int(round_number))), arm)
                for round_number in SAVE_ROUNDS
            )
            if all_complete and not args.force:
                print(f"SKIP complete arm {arm}", flush=True)
                continue

            all_ckpts_exist = all(
                _checkpoint_path(paths, arm, round_number).is_file()
                for round_number in SAVE_ROUNDS
            )
            train_info: dict[str, Any] = {}
            if all_ckpts_exist and not args.force:
                print(f"SKIP training {arm}: all round checkpoints already exist", flush=True)
                train_info = {
                    "status": "ok",
                    "wall_sec": None,
                    "log": None,
                    "effective_config": effective,
                }
            else:
                print(
                    f"TRAIN {arm} ({arm_cfg['label']}) estimate≈{TRAIN_ESTIMATE_MIN:.0f}m "
                    f"rounds={NUM_ROUNDS} save={list(SAVE_ROUNDS)}",
                    flush=True,
                )
                try:
                    train_info = _train_arm(
                        paths=paths,
                        arm=arm,
                        config_path=config_path,
                        effective=effective,
                    )
                except Exception as exc:
                    train_info = {
                        "status": "fail",
                        "returncode": None,
                        "wall_sec": None,
                        "log": None,
                        "effective_config": effective,
                        "error": f"{type(exc).__name__}:{exc}",
                    }
                print(
                    f"DONE training {arm} status={train_info.get('status')} "
                    f"wall={train_info.get('wall_sec')}s error={train_info.get('error')}",
                    flush=True,
                )

            if train_info.get("status") != "ok":
                for round_number in SAVE_ROUNDS:
                    rec = {
                        "ts": _now(),
                        "dataset": DATASET,
                        "arm": arm,
                        "round": int(round_number),
                        "status": "fail",
                        "effective_config": effective,
                        "training": train_info,
                        "error": train_info.get("error"),
                    }
                    _append_status(paths["status"], rec)
                    latest[(arm, int(round_number))] = rec
                _write_summary_from_latest(latest)
                continue

            for round_number in SAVE_ROUNDS:
                key = (arm, int(round_number))
                previous = latest.get(key)
                if not args.force and _record_complete(previous, arm):
                    print(f"SKIP probe {arm} round={round_number}", flush=True)
                    continue
                checkpoint = _checkpoint_path(paths, arm, round_number)
                print(
                    f"PROBE {arm} round={round_number} estimate≈{PROBE_ESTIMATE_MIN:.1f}m",
                    flush=True,
                )
                try:
                    record = _probe_checkpoint(
                        paths=paths,
                        arm=arm,
                        round_number=round_number,
                        config_path=config_path,
                        effective=effective,
                        checkpoint=checkpoint,
                    )
                except Exception as exc:
                    record = {
                        "ts": _now(),
                        "dataset": DATASET,
                        "arm": arm,
                        "round": int(round_number),
                        "status": "fail",
                        "effective_config": effective,
                        "error": f"{type(exc).__name__}:{exc}",
                    }
                record["training"] = {
                    "status": train_info.get("status"),
                    "wall_sec": train_info.get("wall_sec"),
                    "log": train_info.get("log"),
                }
                _append_status(paths["status"], record)
                latest[key] = record
                _write_summary_from_latest(latest)
                print(
                    f"DONE probe {arm} round={round_number} status={record.get('status')} "
                    f"ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
                    f"ft100={record.get('ft100p_mean')} wall={record.get('probe_wall_sec')}s",
                    flush=True,
                )
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    missing = [
        f"{arm}@{round_number}"
        for arm in arms
        for round_number in SAVE_ROUNDS
        if not _record_complete(latest.get((arm, int(round_number))), arm)
    ]
    complete = not missing
    if complete:
        paths["done"].write_text(f"{_now()}\n", encoding="utf-8")
    print(
        f"===== summary: {_rel(paths['summary_md'])} complete={complete} missing={missing}",
        flush=True,
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
