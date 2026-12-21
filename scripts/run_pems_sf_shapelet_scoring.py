#!/usr/bin/env python3
"""Serial, isolated PEMS-SF Shapelet scoring experiments.

This runner compares three opt-in Shapelet scoring mechanisms against the
completed response-std + balanced_branch baseline:

  * sax_ig           SAX word-motif bank + information-gain motif weights
  * sax_freq         SAX word-motif bank + word-frequency motif weights
  * dynamic_activity per-round RMS Shapelet parameter update activity

SAX scoring is explicitly branch-agnostic: the same SAX motif bank scores every
EU/CO/CC Shapelet slot.  Dynamic scoring uses isolated 20-round training runs
with existing ``--save-rounds`` checkpoints and measures CUDA scoring cost per
round.  No default training/pruning code path is modified.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_demo5_shapelet_knapsack as d5  # noqa: E402


DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

DATASET = "PEMS-SF"
OUT_ROOT = ROOT / "result" / "pems_sf_shapelet_scoring"
DATA_MD = ROOT / "data" / "pems_sf_shapelet_scoring.md"
DOCS_MD = ROOT / "docs" / "pems_sf_shapelet_scoring.md"
LOCK_PATH = ROOT / "result" / "queue_state" / "pems_sf_shapelet_scoring.lock"

BASELINE_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune_balanced" / "knapsack"
OLD_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune" / "knapsack"
BASELINE_STATUS = BASELINE_ROOT / "status.jsonl"
BASELINE_FULL = {
    "fedavg": BASELINE_ROOT / "checkpoints" / DATASET / "fedavg" / "full_r20.pt",
    "fedu2": BASELINE_ROOT / "checkpoints" / DATASET / "fedu2" / "full_r20.pt",
}
BASELINE_TRAIN_LOG = {
    "fedavg": BASELINE_ROOT / "logs" / DATASET / "fedavg" / "full_train.log",
    "fedu2": OLD_ROOT / "logs" / DATASET / "fedu2" / "full_train.log",
}
BASELINE_CONFIG = {
    "fedavg": BASELINE_ROOT / "configs" / f"cfg_{DATASET}_fedavg.yml",
    "fedu2": BASELINE_ROOT / "configs" / f"cfg_{DATASET}_fedu2.yml",
}
BASELINE_PROBE_CONFIG = BASELINE_ROOT / "configs" / f"cfg_{DATASET}_probe.yml"

BACKBONES = ("fedavg", "fedu2")
SAX_VARIANTS = ("sax_ig", "sax_freq")
DYNAMIC_VARIANT = "dynamic_activity"
VARIANTS = SAX_VARIANTS + (DYNAMIC_VARIANT,)

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 16
FULL_ROUNDS = 20
PRUNE_RATE = 0.50
MIN_SLOTS_PER_SCALE = 3
BUDGET_MODE = "closest"
ALLOCATION_MODE = "balanced_branch"
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
PROTOCOL_ID = "pems_sf_shapelet_scoring_v1"

SAX_MAX_WINDOWS = 4096
SAX_ALPHABET = 4
SAX_MAX_MOTIFS = 64
SAX_MIN_WORD_COUNT = 4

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

TRAIN_TIMING_RE = re.compile(
    r"\[round\s+\d+\]\s+timing\s+train=([0-9.]+)s\s+distribution=([0-9.]+)s\s+"
    r"agg=([0-9.]+)s\s+eval=([0-9.]+)s\s+total=([0-9.]+)s"
)
GPU_MAX_RE = re.compile(r"最大=([0-9.]+)MB")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _ensure_dirs() -> None:
    for path in (
        OUT_ROOT,
        OUT_ROOT / "configs",
        OUT_ROOT / "sax_bank",
        OUT_ROOT / "scores",
        OUT_ROOT / "plans",
        OUT_ROOT / "checkpoints",
        OUT_ROOT / "stripped",
        OUT_ROOT / "logs",
        OUT_ROOT / "runs",
        OUT_ROOT / "dynamic_training" / "checkpoints",
        OUT_ROOT / "dynamic_training" / "logs",
        OUT_ROOT / "dynamic_training" / "runs",
        OUT_ROOT / "dynamic_training" / "scores",
        DATA_MD.parent,
        DOCS_MD.parent,
        LOCK_PATH.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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


def _load_records(status_path: Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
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
        key = (str(rec.get("variant")), str(rec.get("method")), str(rec.get("stage")))
        records[key] = rec
    return records


def _append_record(
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    rec: Dict[str, Any],
) -> None:
    key = (str(rec.get("variant")), str(rec.get("method")), str(rec.get("stage")))
    records[key] = rec
    status_path = OUT_ROOT / "status.jsonl"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _stage_ok(
    records: Mapping[Tuple[str, str, str], Dict[str, Any]],
    variant: str,
    method: str,
    stage: str,
    required: List[Path],
) -> bool:
    rec = records.get((variant, method, stage))
    if not rec or rec.get("status") != "ok":
        return False
    for path in required:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
    return True


def _base_env(run_id: str, gpu: int) -> Dict[str, str]:
    run_root = OUT_ROOT / "runs" / run_id
    return {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu)),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
        "FEDCSL_RESULT_ROOT": str(run_root / "result"),
        "FEDCSL_CHECKPOINT_ROOT": str(run_root / "checkpoint"),
        "FEDCSL_RESUME_DIR": str(run_root / "resume"),
    }


def _run_cmd(cmd: List[str], *, log_path: Path, run_id: str, gpu: int) -> Tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **_base_env(run_id, gpu)}
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
    return int(proc.returncode), float(time.perf_counter() - t0)


def _arm_paths(method: str, variant: str) -> Dict[str, Path]:
    arm_root = OUT_ROOT / "checkpoints" / DATASET / method
    return {
        "score": OUT_ROOT / "scores" / DATASET / method / f"{variant}.json",
        "cost": OUT_ROOT / "scores" / DATASET / method / f"{variant}_cost.json",
        "plan": OUT_ROOT / "plans" / DATASET / method / f"{variant}_p50_plan.json",
        "pruned_encoder": arm_root / f"{variant}_pruned_r20_encoder.pt",
        "pruned_full": arm_root / f"{variant}_pruned_r20_full.pt",
        "stripped": OUT_ROOT / "stripped" / DATASET / method / f"{variant}_pre_ft.pt",
        "log_dir": OUT_ROOT / "logs" / DATASET / method,
    }


def _dynamic_paths(method: str) -> Dict[str, Path]:
    root = OUT_ROOT / "dynamic_training"
    return {
        "config": OUT_ROOT / "configs" / f"cfg_{DATASET}_{method}_scoring_train.yml",
        "final": root / "checkpoints" / DATASET / method / "full_r20.pt",
        "log_dir": root / "logs" / DATASET / method,
        "run_dir": root / "runs",
    }


def _prepare_configs() -> None:
    for method in BACKBONES:
        cfg = yaml.safe_load(BASELINE_CONFIG[method].read_text(encoding="utf-8"))
        cfg["dataset"] = DATASET
        cfg["algo"] = method
        params = cfg.setdefault("model", {}).setdefault("params", {})
        params["wd"] = 0.0
        params["momentum"] = 0.0
        params["batch_size"] = BATCH_SIZE
        params["dist_measure"] = "mix"
        params["loss_base_weight"] = 1.0
        params["loss_joint_weight"] = 0.0
        params["loss_scale_local_weight"] = 0.0
        params["loss_scale_global_weight"] = 0.0
        fed = cfg.setdefault("federated", {})
        fed.update(
            {
                "numClient": NUM_CLIENTS,
                "numRound": FULL_ROUNDS,
                "numEpoch": 1,
                "dirichlet_alpha": ALPHA,
                "use_client_selection": False,
                "checkpoint_every": 0,
                "auto_resume": False,
            }
        )
        ablation = cfg.setdefault("ablation", {})
        for key in ABLATION_FLAGS:
            ablation[key] = False
        for key in ("scale_transfer", "scale_cl", "scale_reg", "scale_dep"):
            cfg.pop(key, None)
        cfg["description"] = f"pems_sf_scoring_{method}_train"
        path = OUT_ROOT / "configs" / f"cfg_{DATASET}_{method}_scoring_train.yml"
        _write_text(path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    probe = yaml.safe_load(BASELINE_PROBE_CONFIG.read_text(encoding="utf-8"))
    probe["dataset"] = DATASET
    probe["description"] = f"pems_sf_scoring_probe"
    _write_text(
        OUT_ROOT / "configs" / f"cfg_{DATASET}_probe.yml",
        yaml.safe_dump(probe, sort_keys=False, allow_unicode=True),
    )


def _parse_training_log(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    train_secs: List[float] = []
    total_secs: List[float] = []
    agg_secs: List[float] = []
    for match in TRAIN_TIMING_RE.finditer(text):
        train_secs.append(float(match.group(1)))
        agg_secs.append(float(match.group(3)))
        total_secs.append(float(match.group(5)))
    gpu_max = [float(v) for v in GPU_MAX_RE.findall(text)]

    def _stats(values: List[float]) -> Dict[str, Any]:
        if not values:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "train_sec": _stats(train_secs),
        "total_sec": _stats(total_secs),
        "agg_sec": _stats(agg_secs),
        "gpu_peak_max_mb": _stats(gpu_max),
    }


def _run_bank(records: Dict[Tuple[str, str, str], Dict[str, Any]], args: argparse.Namespace) -> None:
    bank_dir = OUT_ROOT / "sax_bank"
    required = [
        bank_dir / "motif_bank_sax_ig.json",
        bank_dir / "motif_bank_sax_freq.json",
        bank_dir / "motif_bank_meta.json",
    ]
    if args.resume and _stage_ok(records, "shared", "sax_bank", "build", required):
        print(f"[{_now()}] SKIP shared/sax_bank/build", flush=True)
        return
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "compute_shapelet_scores.py"),
        "sax-bank",
        "--dataset",
        DATASET,
        "--load-state",
        str(BASELINE_FULL["fedavg"]),
        "--out-dir",
        str(bank_dir),
        "--methods",
        ",".join(SAX_VARIANTS),
        "--num-client",
        str(NUM_CLIENTS),
        "--dirichlet-alpha",
        str(ALPHA),
        "--max-windows",
        str(SAX_MAX_WINDOWS),
        "--alphabet",
        str(SAX_ALPHABET),
        "--max-motifs",
        str(SAX_MAX_MOTIFS),
        "--min-word-count",
        str(SAX_MIN_WORD_COUNT),
        "--seed",
        str(SEED),
    ]
    log_path = OUT_ROOT / "logs" / "sax_bank_build.log"
    print(f"[{_now()}] START shared/sax_bank/build", flush=True)
    rc, wall = _run_cmd(
        cmd, log_path=log_path, run_id=f"sax_bank_{int(time.time())}", gpu=args.gpu
    )
    ok = rc == 0 and all(path.is_file() for path in required)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": "shared",
        "method": "sax_bank",
        "stage": "build",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    if ok:
        meta = json.loads((bank_dir / "motif_bank_meta.json").read_text(encoding="utf-8"))
        rec["meta"] = meta
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END shared/sax_bank/build status={rec['status']} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"sax bank build failed; see {log_path}")


def _run_sax_score(
    method: str,
    variant: str,
    paths: Dict[str, Path],
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    bank = OUT_ROOT / "sax_bank" / f"motif_bank_{variant}.json"
    if args.resume and _stage_ok(records, variant, method, "score", [paths["score"]]):
        print(f"[{_now()}] SKIP {variant}/{method}/score", flush=True)
        return
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "compute_shapelet_scores.py"),
        "sax",
        "--dataset",
        DATASET,
        "--load-state",
        str(BASELINE_FULL[method]),
        "--motif-bank",
        str(bank),
        "--method",
        variant,
        "--out",
        str(paths["score"]),
    ]
    log_path = paths["log_dir"] / "score.log"
    print(f"[{_now()}] START {variant}/{method}/score", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{variant}_{method}_score_{int(time.time())}",
        gpu=args.gpu,
    )
    ok = rc == 0 and paths["score"].is_file() and paths["score"].stat().st_size > 0
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": variant,
        "method": method,
        "stage": "score",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "score_json": _rel(paths["score"]),
        "source_checkpoint": _rel(BASELINE_FULL[method]),
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    if ok:
        payload = json.loads(paths["score"].read_text(encoding="utf-8"))
        rec["score_meta"] = payload.get("meta", {})
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {variant}/{method}/score status={rec['status']} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"score stage failed: {variant}/{method}; see {log_path}")


def _run_prune(
    method: str,
    variant: str,
    source_checkpoint: Path,
    paths: Dict[str, Path],
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    required = [paths["plan"], paths["pruned_encoder"]]
    if method == "fedu2":
        required.append(paths["pruned_full"])
    if args.resume and _stage_ok(records, variant, method, "prune", required):
        print(f"[{_now()}] SKIP {variant}/{method}/prune", flush=True)
        return
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "prune_shapelet_scored.py"),
        "--dataset",
        DATASET,
        "--load-state",
        str(source_checkpoint),
        "--score-json",
        str(paths["score"]),
        "--prune-rate",
        str(PRUNE_RATE),
        "--min-slots-per-scale",
        str(MIN_SLOTS_PER_SCALE),
        "--budget-mode",
        BUDGET_MODE,
        "--allocation-mode",
        ALLOCATION_MODE,
        "--plan-out",
        str(paths["plan"]),
        "--pruned-encoder-out",
        str(paths["pruned_encoder"]),
        "--force",
    ]
    if method == "fedu2":
        cmd += ["--pruned-full-out", str(paths["pruned_full"])]
    log_path = paths["log_dir"] / "prune.log"
    print(f"[{_now()}] START {variant}/{method}/prune", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{variant}_{method}_prune_{int(time.time())}",
        gpu=args.gpu,
    )
    ok = rc == 0 and all(path.is_file() and path.stat().st_size > 0 for path in required)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": variant,
        "method": method,
        "stage": "prune",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "source_checkpoint": _rel(source_checkpoint),
        "score_json": _rel(paths["score"]),
        "plan": _rel(paths["plan"]),
        "pruned_encoder": _rel(paths["pruned_encoder"]),
        "pruned_full": _rel(paths["pruned_full"]) if method == "fedu2" else None,
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    if ok:
        rec.update(d5._load_plan_summary(paths["plan"]))
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {variant}/{method}/prune status={rec['status']} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"prune stage failed: {variant}/{method}; see {log_path}")


def _run_ft(
    method: str,
    variant: str,
    paths: Dict[str, Path],
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    if args.resume and _stage_ok(records, variant, method, "ft", [paths["stripped"]]):
        print(f"[{_now()}] SKIP {variant}/{method}/ft", flush=True)
        return
    paths["stripped"].parent.mkdir(parents=True, exist_ok=True)
    strip_log = paths["log_dir"] / "ft_strip.log"
    strip_cmd = [
        PY,
        str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
        str(paths["pruned_encoder"]),
        str(paths["stripped"]),
    ]
    rc_s, wall_s = _run_cmd(
        strip_cmd,
        log_path=strip_log,
        run_id=f"{variant}_{method}_ft_strip_{int(time.time())}",
        gpu=args.gpu,
    )
    if rc_s != 0 or not paths["stripped"].is_file():
        rec = {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "variant": variant,
            "method": method,
            "stage": "ft",
            "status": "fail",
            "returncode": int(rc_s),
            "wall_sec": round(wall_s, 1),
            "strip_log": _rel(strip_log),
            "error": f"strip rc={rc_s}",
        }
        _append_record(records, rec)
        _write_summary(records)
        raise RuntimeError(f"strip failed for {variant}/{method}")

    probe_cfg = OUT_ROOT / "configs" / f"cfg_{DATASET}_probe.yml"
    desc = f"psf_score_{method}_{variant}_ft"
    log_path = paths["log_dir"] / "ft.log"
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(probe_cfg),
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
        str(args.gpu),
        "--client-gpus",
        str(args.client_gpus),
        "--client-workers",
        "1",
        "--sync-global-each-round",
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--load-state",
        str(paths["stripped"]),
        "--ft-ratios",
        FT_RATIOS,
        "--ft-seeds",
        str(FT_SEEDS),
        "--ft-val-split",
        str(FT_VAL_SPLIT),
        "--ft-min-samples",
        str(FT_MIN_SAMPLES),
        "--description",
        desc,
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
        "--shapelet-knapsack-plan",
        str(paths["plan"]),
    ]
    print(f"[{_now()}] START {variant}/{method}/ft", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{variant}_{method}_ft_{int(time.time())}",
        gpu=args.gpu,
    )
    parsed = d5._parse_ft_log(log_path) if log_path.is_file() else {}
    ok = (
        rc == 0
        and parsed.get("ft1p_mean") is not None
        and parsed.get("ft5p_mean") is not None
        and parsed.get("ft100p_mean") is not None
    )
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": variant,
        "method": method,
        "stage": "ft",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall + wall_s, 1),
        "strip_wall_sec": round(wall_s, 1),
        "ft_wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "strip_log": _rel(strip_log),
        "source_checkpoint": _rel(paths["pruned_encoder"]),
        "prepared_encoder_checkpoint": _rel(paths["stripped"]),
        "plan": _rel(paths["plan"]),
        "description": desc,
        "cmd": cmd,
        **parsed,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {variant}/{method}/ft status={rec['status']} wall={rec['wall_sec']}s "
        f"ft={rec.get('ft1p_mean')}/{rec.get('ft5p_mean')}/{rec.get('ft100p_mean')}",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"ft stage failed: {variant}/{method}; see {log_path}")


def _dynamic_train_cmd(
    method: str,
    config: Path,
    final_checkpoint: Path,
    round_dir: Path,
) -> List[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(config),
        "--algo",
        method,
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
        str(BATCH_SIZE),
        "--server-gpu",
        "0",
        "--client-gpus",
        "0",
        "--client-workers",
        "1",
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--eval-skip-round0",
        "--description",
        f"pems_sf_scoring_{method}_dynamic_r20",
        "--save-final-checkpoint",
        "--final-checkpoint-path",
        str(final_checkpoint),
        "--save-rounds",
        ",".join(str(i) for i in range(1, FULL_ROUNDS + 1)),
        "--round-checkpoint-dir",
        str(round_dir),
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
        cmd += ["-c", "True"]
    return cmd


def _run_dynamic_train(
    method: str,
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    paths = _dynamic_paths(method)
    required = [paths["final"]]
    previous = records.get((DYNAMIC_VARIANT, method, "train"))
    if args.resume and _stage_ok(records, DYNAMIC_VARIANT, method, "train", required):
        round_dir_text = previous.get("round_dir") if previous else None
        if round_dir_text and Path(round_dir_text).is_dir():
            print(f"[{_now()}] SKIP {DYNAMIC_VARIANT}/{method}/train", flush=True)
            return Path(round_dir_text)
        if records.get((DYNAMIC_VARIANT, method, "score"), {}).get("status") == "ok":
            print(f"[{_now()}] SKIP {DYNAMIC_VARIANT}/{method}/train (already scored)", flush=True)
            return Path(round_dir_text or "")
        print(
            f"[{_now()}] {DYNAMIC_VARIANT}/{method}/train ok but round_dir missing; retraining",
            flush=True,
        )

    if args.round_root:
        round_root = Path(args.round_root)
    else:
        round_root = Path("/dev/shm")
    round_root = round_root.resolve()
    round_root.mkdir(parents=True, exist_ok=True)
    round_dir = round_root / f"pems_sf_scoring_rounds_{method}_{int(time.time())}"
    if round_dir.exists():
        shutil.rmtree(round_dir, ignore_errors=True)
    round_dir.mkdir(parents=True, exist_ok=True)

    paths["final"].parent.mkdir(parents=True, exist_ok=True)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    cmd = _dynamic_train_cmd(method, paths["config"], paths["final"], round_dir)
    log_path = paths["log_dir"] / "full_train.log"
    print(
        f"[{_now()}] START {DYNAMIC_VARIANT}/{method}/train rounds={FULL_ROUNDS} "
        f"round_dir={round_dir} gradient_checkpointing={method == 'fedavg'}",
        flush=True,
    )
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{DYNAMIC_VARIANT}_{method}_train_{int(time.time())}",
        gpu=args.gpu,
    )
    round_files = [p for p in round_dir.glob("*_round*.pt") if p.stat().st_size > 0]
    ok = (
        rc == 0
        and paths["final"].is_file()
        and paths["final"].stat().st_size > 0
        and len(round_files) == FULL_ROUNDS
    )
    training_stats = _parse_training_log(log_path)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": DYNAMIC_VARIANT,
        "method": method,
        "stage": "train",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "final_checkpoint": _rel(paths["final"]),
        "round_dir": str(round_dir),
        "n_round_checkpoints": len(round_files),
        "gradient_checkpointing": method == "fedavg",
        "training_stats": training_stats,
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {DYNAMIC_VARIANT}/{method}/train status={rec['status']} "
        f"wall={rec['wall_sec']}s rounds={len(round_files)}",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"dynamic train failed: {method}; see {log_path}")
    return round_dir


def _run_dynamic_score(
    method: str,
    round_dir: Path,
    paths: Dict[str, Path],
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    required = [paths["score"], paths["cost"]]
    if args.resume and _stage_ok(records, DYNAMIC_VARIANT, method, "score", required):
        print(f"[{_now()}] SKIP {DYNAMIC_VARIANT}/{method}/score", flush=True)
        return
    dynamic = _dynamic_paths(method)
    if not round_dir or not round_dir.is_dir():
        raise RuntimeError(
            f"round checkpoint directory missing for {method}: {round_dir}; "
            "cannot recompute dynamic scores without retraining"
        )
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "compute_shapelet_scores.py"),
        "dynamic",
        "--dataset",
        DATASET,
        "--round-dir",
        str(round_dir),
        "--load-state",
        str(dynamic["final"]),
        "--out",
        str(paths["score"]),
        "--cost-out",
        str(paths["cost"]),
        "--device",
        f"cuda:{int(args.gpu)}",
    ]
    log_path = paths["log_dir"] / "score.log"
    print(f"[{_now()}] START {DYNAMIC_VARIANT}/{method}/score", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{DYNAMIC_VARIANT}_{method}_score_{int(time.time())}",
        gpu=args.gpu,
    )
    ok = rc == 0 and all(path.is_file() and path.stat().st_size > 0 for path in required)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "variant": DYNAMIC_VARIANT,
        "method": method,
        "stage": "score",
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "score_json": _rel(paths["score"]),
        "cost_json": _rel(paths["cost"]),
        "round_dir": str(round_dir),
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    if ok:
        payload = json.loads(paths["score"].read_text(encoding="utf-8"))
        rec["score_meta"] = payload.get("meta", {})
        rec["scoring_cost"] = payload.get("scoring_cost", {})
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {DYNAMIC_VARIANT}/{method}/score status={rec['status']} "
        f"wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"dynamic score failed: {method}; see {log_path}")


def _run_sax_arm(
    method: str,
    variant: str,
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = _arm_paths(method, variant)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    _run_sax_score(method, variant, paths, records, args)
    _run_prune(method, variant, BASELINE_FULL[method], paths, records, args)
    _run_ft(method, variant, paths, records, args)


def _run_dynamic_arm(
    method: str,
    records: Dict[Tuple[str, str, str], Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = _arm_paths(method, DYNAMIC_VARIANT)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    round_dir = _run_dynamic_train(method, records, args)
    _run_dynamic_score(method, round_dir, paths, records, args)
    dynamic = _dynamic_paths(method)
    _run_prune(method, DYNAMIC_VARIANT, dynamic["final"], paths, records, args)
    _run_ft(method, DYNAMIC_VARIANT, paths, records, args)


def _latest_baseline_records() -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not BASELINE_STATUS.is_file():
        return out
    for line in BASELINE_STATUS.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("dataset") != DATASET:
            continue
        out[(str(rec.get("method")), str(rec.get("stage")))] = rec
    return out


def _ft_tuple(rec: Mapping[str, Any] | None) -> str:
    if not rec or rec.get("status") != "ok":
        return "—"
    return "/".join(
        d5._fmt(rec.get(key)) for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )


def _delta_tuple(new: Mapping[str, Any] | None, base: Mapping[str, Any] | None) -> str:
    if not new or not base or new.get("status") != "ok" or base.get("status") != "ok":
        return "—"
    parts = []
    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"):
        if new.get(key) is None or base.get(key) is None:
            parts.append("—")
        else:
            parts.append(f"{(float(new[key]) - float(base[key])) * 100:+.2f}pp")
    return "/".join(parts)


def _deleted_set(plan: Mapping[str, Any]) -> set:
    return {
        (int(item["scale_length"]), str(item["branch"]), int(item["slot_index"]))
        for item in plan.get("deleted_slots_detail", [])
    }


def _plan_overlap(base_plan: Mapping[str, Any], new_plan: Mapping[str, Any]) -> Dict[str, Any]:
    a = _deleted_set(base_plan)
    b = _deleted_set(new_plan)
    inter = a & b
    union = a | b
    return {
        "std_deleted": len(a),
        "new_deleted": len(b),
        "overlap": len(inter),
        "frac_of_std_overlap": len(inter) / len(a) if a else None,
        "frac_of_new_overlap": len(inter) / len(b) if b else None,
        "jaccard": len(inter) / len(union) if union else None,
    }


def _score_deleted_stats(score_payload: Mapping[str, Any], plan: Mapping[str, Any]) -> Dict[str, Any]:
    scores = score_payload.get("scores", {})
    deleted = _deleted_set(plan)
    by_branch: Dict[str, Dict[str, Any]] = {}
    for branch in ("eu", "co", "cc"):
        del_vals: List[float] = []
        ret_vals: List[float] = []
        for length_key, branch_map in scores.items():
            length = int(length_key)
            values = branch_map.get(branch, [])
            for idx, value in enumerate(values):
                if (length, branch, idx) in deleted:
                    del_vals.append(float(value))
                else:
                    ret_vals.append(float(value))
        by_branch[branch] = {
            "deleted_mean": float(np.mean(del_vals)) if del_vals else None,
            "deleted_median": float(np.median(del_vals)) if del_vals else None,
            "retained_mean": float(np.mean(ret_vals)) if ret_vals else None,
            "retained_median": float(np.median(ret_vals)) if ret_vals else None,
        }
    return by_branch


def _collect_analysis(records: Mapping[Tuple[str, str, str], Dict[str, Any]]) -> Dict[str, Any]:
    analysis: Dict[str, Any] = {"baseline": {}, "arms": {}, "training_overhead": {}}
    baseline = _latest_baseline_records()
    for method in BACKBONES:
        analysis["baseline"][method] = {
            "full_ft": baseline.get((method, "full_r20_ft")),
            "std_pruned_ft": baseline.get((method, "pruned_pre_ft")),
        }
        base_plan_path = BASELINE_ROOT / "plans" / DATASET / method / "p50_knapsack_plan.json"
        base_plan = (
            json.loads(base_plan_path.read_text(encoding="utf-8"))
            if base_plan_path.is_file()
            else {}
        )
        for variant in VARIANTS:
            paths = _arm_paths(method, variant)
            if not paths["plan"].is_file() or not paths["score"].is_file():
                continue
            new_plan = json.loads(paths["plan"].read_text(encoding="utf-8"))
            score_payload = json.loads(paths["score"].read_text(encoding="utf-8"))
            analysis["arms"][f"{method}/{variant}"] = {
                "ft": records.get((variant, method, "ft")),
                "plan": {
                    "actual_prune_rate": new_plan.get("actual_prune_rate"),
                    "abs_budget_error": new_plan.get("abs_budget_error"),
                    "retained_slots": new_plan.get("retained_slots"),
                    "original_slots": new_plan.get("original_slots"),
                    "deleted_branch_totals": new_plan.get("deleted_branch_totals"),
                    "retained_branch_totals": new_plan.get("retained_branch_totals"),
                },
                "deleted_overlap_vs_std": _plan_overlap(base_plan, new_plan),
                "deleted_score_stats": _score_deleted_stats(score_payload, new_plan),
                "score_meta": score_payload.get("meta"),
            }
        base_log_stats = _parse_training_log(BASELINE_TRAIN_LOG[method])
        dyn_rec = records.get((DYNAMIC_VARIANT, method, "train"), {})
        dyn_stats = dyn_rec.get("training_stats") or {}
        analysis["training_overhead"][method] = {
            "baseline_round_train_sec": base_log_stats.get("train_sec"),
            "dynamic_round_train_sec": dyn_stats.get("train_sec"),
            "baseline_total_sec": base_log_stats.get("total_sec"),
            "dynamic_total_sec": dyn_stats.get("total_sec"),
            "baseline_gpu_peak_max_mb": base_log_stats.get("gpu_peak_max_mb"),
            "dynamic_gpu_peak_max_mb": dyn_stats.get("gpu_peak_max_mb"),
        }
    return analysis


def _fmt_stat(stat: Mapping[str, Any] | None, key: str = "mean", digits: int = 4) -> str:
    if not stat or stat.get(key) is None:
        return "—"
    return f"{float(stat[key]):.{digits}f}"


def _render_summary(
    records: Mapping[Tuple[str, str, str], Dict[str, Any]],
    analysis: Mapping[str, Any],
) -> str:
    baseline = _latest_baseline_records()
    total_stages = len(BACKBONES) * (len(SAX_VARIANTS) * 3 + 4)
    done_stages = 0
    for method in BACKBONES:
        for variant in SAX_VARIANTS:
            for stage in ("score", "prune", "ft"):
                if records.get((variant, method, stage), {}).get("status") == "ok":
                    done_stages += 1
        for stage in ("train", "score", "prune", "ft"):
            if records.get((DYNAMIC_VARIANT, method, stage), {}).get("status") == "ok":
                done_stages += 1
    state = (
        "FAILED"
        if (OUT_ROOT / "FAILED").is_file()
        else "RUNNING"
        if (OUT_ROOT / "RUNNING").is_file()
        else "DONE"
        if done_stages == total_stages
        else "STOPPED/INCOMPLETE"
    )
    lines = [
        "# PEMS-SF Shapelet 剪枝评分机制实验（SAX / 动态活跃度）",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{state}",
        f"- 进度：{done_stages}/{total_stages} stages（不含共享 SAX bank）",
        f"- 协议：K={NUM_CLIENTS}，α={ALPHA}，seed={SEED}，batch={BATCH_SIZE}；20r 全量；训练侧 `wd=0`、`momentum=0`；JointCL/JointKD/ScaleCL/ScaleKD/ACF 全部关闭；纯 FedAvg 开启 `--sync-global-each-round`。",
        f"- 剪枝：完整 Shapelet，目标成本剪枝率 `p={PRUNE_RATE:.2f}`，`allocation_mode={ALLOCATION_MODE}`，`min_slots_per_scale={MIN_SLOTS_PER_SCALE}`。",
        "- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。",
        "- 隔离说明：本实验不修改默认 `std` 剪枝或主训练路径；动态评分使用独立 20r 训练 + 现有 `--save-rounds`，临时 round checkpoint 存于 `/dev/shm`。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`std+balanced` 为上一轮已完成的默认响应 `std` 评分基线。",
        "",
        "| Backbone | Scoring | FT 1/5/100% | Δ vs Full | Δ vs std |",
        "|---|---|---|---|---|",
    ]
    for method in BACKBONES:
        full = baseline.get((method, "full_r20_ft"))
        std_pruned = baseline.get((method, "pruned_pre_ft"))
        lines.append(
            f"| {method} | Full@20 | {_ft_tuple(full)} | — | — |"
        )
        lines.append(
            f"| {method} | std + balanced | {_ft_tuple(std_pruned)} | "
            f"{_delta_tuple(std_pruned, full)} | — |"
        )
        for variant in VARIANTS:
            rec = records.get((variant, method, "ft"))
            lines.append(
                f"| {method} | {variant} | {_ft_tuple(rec)} | "
                f"{_delta_tuple(rec, full)} | {_delta_tuple(rec, std_pruned)} |"
            )

    lines += [
        "",
        "## 2. 结构预算与分支分配",
        "",
        "| Backbone | Scoring | Actual cost prune | Budget error | Retained slots | Deleted EU/CO/CC | Overlap with std |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for method in BACKBONES:
        base_plan_path = BASELINE_ROOT / "plans" / DATASET / method / "p50_knapsack_plan.json"
        if base_plan_path.is_file():
            bp = json.loads(base_plan_path.read_text(encoding="utf-8"))
            deleted = bp.get("deleted_branch_totals") or {}
            lines.append(
                f"| {method} | std + balanced | {d5._fmt(bp.get('actual_prune_rate'))} | "
                f"{d5._fmt(bp.get('abs_budget_error'))} | "
                f"{bp.get('retained_slots')}/{bp.get('original_slots')} | "
                f"{deleted.get('eu', '—')}/{deleted.get('co', '—')}/{deleted.get('cc', '—')} | — |"
            )
        for variant in VARIANTS:
            rec = records.get((variant, method, "prune"))
            if rec and rec.get("status") == "ok":
                deleted = rec.get("deleted_branch_totals") or {}
                arm = analysis.get("arms", {}).get(f"{method}/{variant}", {})
                overlap = arm.get("deleted_overlap_vs_std") or {}
                overlap_text = (
                    f"{overlap.get('frac_of_std_overlap', 0) * 100:.1f}%"
                    if overlap.get("frac_of_std_overlap") is not None
                    else "—"
                )
                lines.append(
                    f"| {method} | {variant} | {d5._fmt(rec.get('actual_prune_rate'))} | "
                    f"{d5._fmt(rec.get('abs_budget_error'))} | "
                    f"{rec.get('retained_slots')}/{rec.get('original_slots')} | "
                    f"{deleted.get('eu', '—')}/{deleted.get('co', '—')}/{deleted.get('cc', '—')} | "
                    f"{overlap_text} |"
                )
            else:
                lines.append(f"| {method} | {variant} | — | — | — | — | — |")

    bank_meta = {}
    bank_meta_path = OUT_ROOT / "sax_bank" / "motif_bank_meta.json"
    if bank_meta_path.is_file():
        bank_meta = json.loads(bank_meta_path.read_text(encoding="utf-8"))

    lines += [
        "",
        "## 3. 评分计算代价",
        "",
        "### 3.1 SAX 评分（一次性 motif bank + 每 checkpoint 槽位匹配）",
        "",
    ]
    if bank_meta:
        lines.append(
            f"- SAX bank：训练数据读取 `{bank_meta.get('data_load_sec')}s`，"
            f"motif 构建 `{bank_meta.get('build_sec')}s`；窗口上限 `{bank_meta.get('max_windows')}`，"
            f"alphabet `{bank_meta.get('alphabet')}`，max motifs `{bank_meta.get('max_motifs')}`。"
        )
    for method in BACKBONES:
        for variant in SAX_VARIANTS:
            rec = records.get((variant, method, "score"))
            if rec and rec.get("status") == "ok":
                meta = rec.get("score_meta") or {}
                branch_agnostic = not bool(meta.get("branch_aware", False))
                lines.append(
                    f"- `{method}/{variant}`：槽位匹配 `{meta.get('scoring_sec')}s`，"
                    f"branch-agnostic=`{branch_agnostic}`（EU/CO/CC 共用同一 SAX 先验）。"
                )
    lines += [
        "",
        "### 3.2 动态活跃度评分（CUDA 实测，逐轮增量）",
        "",
        "| Backbone | Rounds→Transitions | Score CUDA mean s | Extract→Device mean s | Load mean s | Total mean s | CUDA peak total MB | CUDA peak extra MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    dynamic_cost_notes: List[str] = []
    for method in BACKBONES:
        rec = records.get((DYNAMIC_VARIANT, method, "score"))
        cost = (rec or {}).get("scoring_cost") or {}
        if not cost:
            lines.append(f"| {method} | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {method} | {cost.get('n_round_checkpoints')}→{cost.get('n_transitions')} | "
            f"{_fmt_stat(cost.get('score_cuda_sec'))} | "
            f"{_fmt_stat(cost.get('extract_to_device_sec'))} | "
            f"{_fmt_stat(cost.get('checkpoint_load_sec'))} | "
            f"{_fmt_stat(cost.get('total_per_transition_sec'))} | "
            f"{_fmt_stat(cost.get('cuda_peak_total_mb'), 'mean', 1)} | "
            f"{_fmt_stat(cost.get('cuda_peak_extra_mb'), 'mean', 1)} |"
        )
        score_cost = cost.get("score_cuda_sec") or {}
        total_cost = cost.get("total_per_transition_sec") or {}
        dynamic_cost_notes.append(
            f"- `{method}` 逐轮评分开销：score CUDA min/median/max = "
            f"{_fmt_stat(score_cost, 'min', 4)}/{_fmt_stat(score_cost, 'median', 4)}/{_fmt_stat(score_cost, 'max', 4)} s；"
            f"单轮总开销 min/median/max = "
            f"{_fmt_stat(total_cost, 'min', 4)}/{_fmt_stat(total_cost, 'median', 4)}/{_fmt_stat(total_cost, 'max', 4)} s；"
            f"逐轮明细见 `{_rel(OUT_ROOT / 'scores' / DATASET / method / (DYNAMIC_VARIANT + '_cost.json'))}` 的 `per_transition`。"
        )
    if dynamic_cost_notes:
        lines.append("")
        lines.extend(dynamic_cost_notes)

    lines += [
        "",
        "### 3.3 训练轮次开销对照（动态训练 vs 原全量训练日志）",
        "",
        "| Backbone | Baseline mean train s/round | Dynamic mean train s/round | Baseline mean total s/round | Dynamic mean total s/round |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in BACKBONES:
        ov = analysis.get("training_overhead", {}).get(method, {})
        lines.append(
            f"| {method} | {_fmt_stat(ov.get('baseline_round_train_sec'), 'mean', 2)} | "
            f"{_fmt_stat(ov.get('dynamic_round_train_sec'), 'mean', 2)} | "
            f"{_fmt_stat(ov.get('baseline_total_sec'), 'mean', 2)} | "
            f"{_fmt_stat(ov.get('dynamic_total_sec'), 'mean', 2)} |"
        )

    lines += [
        "",
        "## 4. 删除槽位与评分分布",
        "",
        "| Backbone | Scoring | Deleted/Retained mean (EU) | Deleted/Retained mean (CO) | Deleted/Retained mean (CC) |",
        "|---|---|---|---|---|",
    ]
    for method in BACKBONES:
        for variant in VARIANTS:
            stats = analysis.get("arms", {}).get(f"{method}/{variant}", {}).get("deleted_score_stats")
            if not stats:
                continue
            cells = []
            for branch in ("eu", "co", "cc"):
                entry = stats.get(branch, {})
                deleted_mean = entry.get("deleted_mean")
                retained_mean = entry.get("retained_mean")
                if variant == DYNAMIC_VARIANT:
                    deleted_text = "—" if deleted_mean is None else f"{float(deleted_mean):.3e}"
                    retained_text = "—" if retained_mean is None else f"{float(retained_mean):.3e}"
                else:
                    deleted_text = d5._fmt(deleted_mean)
                    retained_text = d5._fmt(retained_mean)
                cells.append(f"{deleted_text} / {retained_text}")
            lines.append(f"| {method} | {variant} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 5. 阶段状态",
        "",
    ]
    for method in BACKBONES:
        states = []
        for variant in SAX_VARIANTS:
            for stage in ("score", "prune", "ft"):
                rec = records.get((variant, method, stage))
                states.append(f"{variant}/{stage}={(rec or {}).get('status', 'pending')}")
        for stage in ("train", "score", "prune", "ft"):
            rec = records.get((DYNAMIC_VARIANT, method, stage))
            states.append(f"{DYNAMIC_VARIANT}/{stage}={(rec or {}).get('status', 'pending')}")
        lines.append(f"- `{method}`：" + ", ".join(states))

    lines += [
        "",
        "## 6. 产物",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总：`{_rel(OUT_ROOT / 'summary.md')}` / `{_rel(OUT_ROOT / 'summary.json')}`",
        f"- SAX motif bank：`{_rel(OUT_ROOT / 'sax_bank')}`",
        f"- 评分 JSON：`{_rel(OUT_ROOT / 'scores' / DATASET)}`",
        f"- 剪枝计划：`{_rel(OUT_ROOT / 'plans' / DATASET)}`",
        f"- 权重与日志：`{_rel(OUT_ROOT / 'checkpoints' / DATASET)}`、`{_rel(OUT_ROOT / 'logs' / DATASET)}`",
        f"- 动态训练：`{_rel(OUT_ROOT / 'dynamic_training')}`",
        "",
    ]
    return "\n".join(lines)


def _write_summary(records: Mapping[Tuple[str, str, str], Dict[str, Any]]) -> None:
    analysis = _collect_analysis(records)
    text = _render_summary(records, analysis)
    _write_text(DATA_MD, text)
    _write_text(DOCS_MD, text)
    _write_text(OUT_ROOT / "summary.md", text)
    payload = {
        "updated_at": _now(),
        "protocol_id": PROTOCOL_ID,
        "dataset": DATASET,
        "backbones": list(BACKBONES),
        "variants": list(VARIANTS),
        "protocol": {
            "num_clients": NUM_CLIENTS,
            "alpha": ALPHA,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "full_rounds": FULL_ROUNDS,
            "prune_rate": PRUNE_RATE,
            "allocation_mode": ALLOCATION_MODE,
            "min_slots_per_scale": MIN_SLOTS_PER_SCALE,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "sax_max_windows": SAX_MAX_WINDOWS,
            "sax_alphabet": SAX_ALPHABET,
            "sax_max_motifs": SAX_MAX_MOTIFS,
        },
        "records": list(records.values()),
        "analysis": analysis,
    }
    _atomic_write_json(payload, OUT_ROOT / "summary.json")


def _estimate() -> Dict[str, Any]:
    return {
        "dataset": DATASET,
        "sax_bank_minutes": 2.5,
        "sax_arms": 4,
        "sax_minutes_per_arm": 3.0,
        "sax_total_minutes": 14.5,
        "dynamic_backbones": list(BACKBONES),
        "dynamic_train_minutes": {"fedavg": 18.0, "fedu2": 26.0},
        "dynamic_score_prune_ft_minutes_per_arm": 3.5,
        "dynamic_total_minutes": 51.0,
        "total_estimated_minutes": 65.5,
        "note": "Serial GPU execution; temporary round snapshots stored in /dev/shm and cleaned manually or by caller.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--only", choices=["all", "sax", "dynamic"], default="all")
    parser.add_argument("--round-root", default=None, help="Directory for temporary round checkpoints (default /dev/shm)")
    parser.add_argument("--keep-round-checkpoints", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    if args.estimate_only:
        print(json.dumps(_estimate(), ensure_ascii=False, indent=2), flush=True)
        return 0

    _acquire_lock()
    try:
        _ensure_dirs()
        _prepare_configs()
        estimate = _estimate()
        _atomic_write_json(estimate, OUT_ROOT / "estimate.json")
        print(
            f"[{_now()}] estimated serial runtime ~{estimate['total_estimated_minutes']} min "
            f"(SAX ~{estimate['sax_total_minutes']} min, dynamic ~{estimate['dynamic_total_minutes']} min)",
            flush=True,
        )
        (OUT_ROOT / "RUNNING").write_text(_now() + "\n", encoding="utf-8")
        (OUT_ROOT / "DONE").unlink(missing_ok=True)
        (OUT_ROOT / "FAILED").unlink(missing_ok=True)

        records = _load_records(OUT_ROOT / "status.jsonl") if args.resume else {}
        _write_summary(records)
        started = time.perf_counter()
        try:
            if args.only in ("all", "sax"):
                _run_bank(records, args)
                for method in BACKBONES:
                    for variant in SAX_VARIANTS:
                        _run_sax_arm(method, variant, records, args)
            if args.only in ("all", "dynamic"):
                for method in BACKBONES:
                    _run_dynamic_arm(method, records, args)

            all_ok = True
            for method in BACKBONES:
                for variant in SAX_VARIANTS:
                    for stage in ("score", "prune", "ft"):
                        if records.get((variant, method, stage), {}).get("status") != "ok":
                            all_ok = False
                for stage in ("train", "score", "prune", "ft"):
                    if records.get((DYNAMIC_VARIANT, method, stage), {}).get("status") != "ok":
                        all_ok = False
            if not args.keep_round_checkpoints:
                for method in BACKBONES:
                    rec = records.get((DYNAMIC_VARIANT, method, "train"), {})
                    round_dir = rec.get("round_dir")
                    if round_dir and records.get((DYNAMIC_VARIANT, method, "score"), {}).get("status") == "ok":
                        shutil.rmtree(round_dir, ignore_errors=True)
            if not all_ok:
                _write_summary(records)
                raise RuntimeError("not all scoring stages completed successfully")
            (OUT_ROOT / "RUNNING").unlink(missing_ok=True)
            (OUT_ROOT / "DONE").write_text(_now() + "\n", encoding="utf-8")
            _write_summary(records)
            print(
                f"[{_now()}] DONE PEMS-SF Shapelet scoring in "
                f"{time.perf_counter() - started:.1f}s",
                flush=True,
            )
            return 0
        except Exception as exc:
            (OUT_ROOT / "RUNNING").unlink(missing_ok=True)
            (OUT_ROOT / "FAILED").write_text(f"{_now()}\n{exc}\n", encoding="utf-8")
            _write_summary(records)
            print(f"[{_now()}] FAILED: {exc}", flush=True)
            raise
    finally:
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
