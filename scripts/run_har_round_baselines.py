#!/usr/bin/env python3
"""Run HAR standard baselines with 20/50/100/200-round linear-probe checks.

Protocol
  - Dataset: HAR; K=10, alpha=0.1, seed=42, batch=32, 200 rounds.
  - Control baselines: FedAvg / FedBYOL / FedU2 with wd=0 and momentum=0.
  - All federated CL/KD/ACF/Scale losses are disabled; FedAvg additionally
    uses --sync-global-each-round to represent standard FedAvg.
  - Each method trains once for 200 rounds and saves checkpoints at
    20/50/100/200; every checkpoint is evaluated with frozen-encoder linear
    probes at FT 1%/5%/100% (3 seeds, val_split=0.2, max_epoch=200).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else "python")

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
PROTOCOL_ID = "har_round_baselines_v1"

OUT_DEFAULT = ROOT / "result" / "har_round_baselines"
DATA_MD_DEFAULT = ROOT / "data" / "har_round_baselines.md"
DOCS_MD_DEFAULT = ROOT / "docs" / "har_round_baselines.md"
FEDCSL_REF_STATUS = ROOT / "result" / "har_scale_idea_validation" / "status.jsonl"

PROBE_EST_MIN = 2.0
TRAIN_EST_MIN = {
    "fedavg": 120.0,
    "fedbyol": 240.0,
    "fedu2": 210.0,
}

METHOD_ORDER = ("fedavg", "fedbyol", "fedu2")
METHODS: dict[str, dict[str, Any]] = {
    "fedavg": {
        "label": "FedAvg (pure baseline; --sync-global-each-round)",
        "algo": "fedavg",
        "kind": "main",
        "config": ROOT / "config" / "configAVG.yml",
        "extra_cli": ["--sync-global-each-round"],
    },
    "fedbyol": {
        "label": "FedBYOL (BYOL over FedAvg)",
        "algo": "byol",
        "kind": "ssl",
        "config": ROOT / "config" / "configBYOL.yml",
        "extra_cli": [],
    },
    "fedu2": {
        "label": "FedU2 (EUA aggregation)",
        "algo": "fedu2",
        "kind": "ssl",
        "config": ROOT / "config" / "configFedU2.yml",
        "extra_cli": [],
    },
}

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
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
        "stripped": out_dir / "stripped",
        "probe_checkpoints": out_dir / "probe_checkpoints",
        "train_result": out_dir / "train_result",
        "probe_result": out_dir / "probe_result",
        "final_checkpoints": out_dir / "final_checkpoints",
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
        "stripped",
        "probe_checkpoints",
        "train_result",
        "probe_result",
        "final_checkpoints",
        "resume",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)


def _apply_control_protocol(
    cfg: dict[str, Any],
    *,
    algo: str,
    description: str,
    num_rounds: int,
) -> dict[str, Any]:
    cfg["dataset"] = DATASET
    cfg["algo"] = algo
    cfg["description"] = description

    params = cfg.setdefault("model", {}).setdefault("params", {})
    params.setdefault("dist_measure", "mix")
    params.update(
        {
            "lr": 0.01,
            "batch_size": int(BATCH_SIZE),
            "wd": 0.0,
            "momentum": 0.0,
        }
    )

    federated = cfg.setdefault("federated", {})
    federated.update(
        {
            "numClient": int(NUM_CLIENTS),
            "numRound": int(num_rounds),
            "numEpoch": 1,
            "dirichlet_alpha": float(ALPHA),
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

    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    linear_probe = evaluation.setdefault("linear_probe", {})
    linear_probe.update(
        {
            "lr": 0.001,
            "wd": 0.0001,
            "batch_size": 256,
            "max_epoch": 200,
            "eval_interval": 1,
            "seed": 42,
        }
    )
    return cfg


def _write_method_config(
    *,
    paths: dict[str, Path],
    method: str,
    description: str,
) -> tuple[Path, dict[str, Any]]:
    spec = METHODS[method]
    source_config = Path(spec["config"])
    cfg = copy.deepcopy(yaml.safe_load(source_config.read_text(encoding="utf-8")) or {})
    cfg = _apply_control_protocol(
        cfg,
        algo=str(spec["algo"]),
        description=description,
        num_rounds=NUM_ROUNDS,
    )

    out_path = paths["configs"] / (
        f"cfg_har_round_{method}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "protocol_id": PROTOCOL_ID,
        "source_config": _rel(source_config),
        "config": _rel(out_path),
        "dataset": DATASET,
        "method": method,
        "algo": str(spec["algo"]),
        "kind": str(spec["kind"]),
        "k": NUM_CLIENTS,
        "rounds": NUM_ROUNDS,
        "save_rounds": list(SAVE_ROUNDS),
        "alpha": ALPHA,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "wd": 0.0,
        "momentum": 0.0,
        "use_joint_cl": False,
        "use_joint_kd": False,
        "use_scale_cl": False,
        "use_scale_kd": False,
        "use_acf": False,
        "loss_joint_weight": 0.0,
        "loss_scale_local_weight": 0.0,
        "loss_scale_global_weight": 0.0,
        "linear_probe_max_epoch": 200,
        "sync_global_each_round": method == "fedavg",
    }
    return out_path, effective


def _write_probe_config(paths: dict[str, Path]) -> tuple[Path, dict[str, Any]]:
    source_config = ROOT / "config" / "configAVG.yml"
    cfg = copy.deepcopy(yaml.safe_load(source_config.read_text(encoding="utf-8")) or {})
    cfg = _apply_control_protocol(
        cfg,
        algo="fedavg",
        description="har_round_baseline_ft_probe",
        num_rounds=0,
    )
    out_path = paths["configs"] / "cfg_har_round_probe_k10_r0_s42.yml"
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "protocol_id": PROTOCOL_ID,
        "source_config": _rel(source_config),
        "config": _rel(out_path),
        "dataset": DATASET,
        "algo": "fedavg",
        "wd": 0.0,
        "momentum": 0.0,
        "linear_probe_max_epoch": 200,
        "ft_ratios": FT_RATIOS,
        "ft_seeds": FT_SEEDS,
        "ft_val_split": FT_VAL_SPLIT,
        "ft_min_samples": FT_MIN_SAMPLES,
    }
    return out_path, effective


def _run_command(
    cmd: list[str],
    *,
    log_path: Path,
    env_overrides: dict[str, str],
) -> tuple[int, float]:
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
        "FEDCSL_BATCHED_SCALE": "0",
        **env_overrides,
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


def _train_description(method: str) -> str:
    return f"har_round_{method}_k{NUM_CLIENTS}_r{NUM_ROUNDS}_s{SEED}"


def _probe_description(method: str, round_number: int) -> str:
    return f"har_round_{method}_round{round_number}_ft"


def _train_command(
    *,
    method: str,
    config_path: Path,
    description: str,
    round_dir: Path,
) -> list[str]:
    spec = METHODS[method]
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
        "--config",
        str(config_path),
        "--algo",
        str(spec["algo"]),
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
        "--save-rounds",
        ",".join(str(value) for value in SAVE_ROUNDS),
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
        *[str(item) for item in spec.get("extra_cli", [])],
    ]
    return cmd


def _probe_command(
    *,
    probe_config: Path,
    checkpoint: Path,
    description: str,
    final_checkpoint: Path,
) -> list[str]:
    return [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        DATASET,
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
        str(final_checkpoint),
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


def _find_round_checkpoint(
    round_dir: Path,
    description: str,
    round_number: int,
) -> Path | None:
    exact = round_dir / f"{description}_round{round_number}.pt"
    if exact.is_file():
        return exact
    matches = sorted(
        round_dir.glob(f"*round{round_number}.pt"),
        key=lambda path: path.stat().st_mtime,
    )
    return matches[-1] if matches else None


def _unwrap_state(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj
    for key in (
        "state_dict",
        "model_state_dict",
        "encoder_state",
        "encoder_state_dict",
        "server_state",
        "server_model_state",
    ):
        value = obj.get(key)
        if isinstance(value, dict):
            return value
    return obj


def _checkpoint_needs_strip(checkpoint: Path) -> bool:
    try:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(checkpoint, map_location="cpu")
    except Exception:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = _unwrap_state(obj)
    if not isinstance(state, dict):
        return False
    for key, value in state.items():
        if not hasattr(value, "shape"):
            continue
        if key.startswith(("encoder.", "target_encoder.", "projector.", "predictor.")):
            return True
    return False


def _prepare_probe_checkpoint(
    *,
    paths: dict[str, Path],
    method: str,
    round_number: int,
    checkpoint: Path,
) -> Path:
    if not _checkpoint_needs_strip(checkpoint):
        return checkpoint
    stripped = paths["stripped"] / f"{method}_round{round_number}.pt"
    cmd = [
        PY,
        str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
        str(checkpoint),
        str(stripped),
    ]
    print("=====", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"strip_ssl_ckpt failed rc={proc.returncode}")
    return stripped


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = stat_text.rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except Exception:
        return True


def _gpu_free_mib(gpu_index: int = 0) -> int | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    for line in output.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def _wait_for_gpu_memory(min_free_mib: int, *, poll_sec: float = 5.0) -> int | None:
    last_warn = 0.0
    while True:
        free_mib = _gpu_free_mib()
        if free_mib is None or min_free_mib <= 0 or free_mib >= min_free_mib:
            return free_mib
        now = time.monotonic()
        if now - last_warn >= 30.0:
            print(
                f"WAIT gpu memory free={free_mib}MiB < min_free_mib={min_free_mib}",
                flush=True,
            )
            last_warn = now
        time.sleep(poll_sec)


def _checkpoint_ready(
    checkpoint: Path,
    observed: dict[Path, tuple[int, int]],
    *,
    settle_sec: float = 1.5,
) -> bool:
    try:
        stat = checkpoint.stat()
    except FileNotFoundError:
        return False
    if stat.st_size <= 0:
        return False
    signature = (stat.st_size, stat.st_mtime_ns)
    previous = observed.get(checkpoint)
    observed[checkpoint] = signature
    return previous == signature and (time.time() - stat.st_mtime) >= settle_sec


def _probe_training_info(
    training_record: dict[str, Any] | None,
    training_log: Path | None,
) -> dict[str, Any]:
    if training_record is not None:
        return {
            "status": training_record.get("status"),
            "wall_sec": training_record.get("wall_sec"),
            "log": training_record.get("log"),
        }
    return {
        "status": "running",
        "wall_sec": None,
        "log": None if training_log is None else _rel(training_log),
    }


def _run_probe_once(
    *,
    paths: dict[str, Path],
    method: str,
    round_number: int,
    checkpoint: Path,
    probe_config: Path,
    probe_effective: dict[str, Any],
    training_record: dict[str, Any] | None,
    training_log: Path | None,
) -> dict[str, Any]:
    probe_desc = _probe_description(method, int(round_number))
    probe_log = paths["logs"] / f"probe_{probe_desc}.log"
    final_checkpoint = paths["probe_checkpoints"] / method / f"{probe_desc}_loaded.pt"
    print(
        f"PROBE {method} round={round_number} estimate≈{PROBE_EST_MIN:.1f}m",
        flush=True,
    )
    try:
        prepared_checkpoint = _prepare_probe_checkpoint(
            paths=paths,
            method=method,
            round_number=int(round_number),
            checkpoint=checkpoint,
        )
        cmd = _probe_command(
            probe_config=probe_config,
            checkpoint=prepared_checkpoint,
            description=probe_desc,
            final_checkpoint=final_checkpoint,
        )
        returncode, probe_wall = _run_command(
            cmd,
            log_path=probe_log,
            env_overrides={
                "FEDCSL_RESULT_ROOT": str(
                    paths["probe_result"] / method / f"round{round_number}"
                ),
                "FEDCSL_CHECKPOINT_ROOT": str(
                    paths["probe_checkpoints"] / method / f"round{round_number}"
                ),
                "FEDCSL_RESUME_DIR": str(
                    paths["resume"] / method / f"probe_round{round_number}"
                ),
            },
        )
        stats = _parse_ft_log(
            probe_log.read_text(encoding="utf-8", errors="replace")
        )
        complete = returncode == 0 and all(
            stats.get(metric) is not None
            for metric in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
        )
        return {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "stage": "probe",
            "dataset": DATASET,
            "method": method,
            "round": int(round_number),
            "status": "ok" if complete else "fail",
            "returncode": int(returncode),
            "probe_wall_sec": round(probe_wall, 1),
            "checkpoint": _rel(checkpoint),
            "prepared_checkpoint": _rel(prepared_checkpoint),
            "log": _rel(probe_log),
            "cmd": cmd,
            "effective_config": probe_effective,
            "training": _probe_training_info(training_record, training_log),
            **stats,
            "error": None if complete else f"rc={returncode}",
        }
    except Exception as exc:
        return {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "stage": "probe",
            "dataset": DATASET,
            "method": method,
            "round": int(round_number),
            "status": "fail",
            "checkpoint": _rel(checkpoint),
            "log": _rel(probe_log),
            "training": _probe_training_info(training_record, training_log),
            "error": f"{type(exc).__name__}:{exc}",
        }


def _record_probe_result(
    *,
    paths: dict[str, Path],
    data_md: Path | None,
    docs_md: Path | None,
    methods: list[str],
    probe_records: dict[tuple[str, int], dict[str, Any]],
    method: str,
    round_number: int,
    record: dict[str, Any],
) -> None:
    _append_status(paths["status"], record)
    probe_records[(method, int(round_number))] = record
    _write_summary(
        paths=paths,
        data_md=data_md,
        docs_md=docs_md,
        methods=methods,
        probe_records=probe_records,
    )
    print(
        f"DONE probe {method} round={round_number} "
        f"status={record.get('status')} ft1={record.get('ft1p_mean')} "
        f"ft5={record.get('ft5p_mean')} ft100={record.get('ft100p_mean')} "
        f"wall={record.get('probe_wall_sec')}s",
        flush=True,
    )


class _ProbeWatcher:
    def __init__(
        self,
        *,
        paths: dict[str, Path],
        data_md: Path | None,
        docs_md: Path | None,
        methods: list[str],
        probe_records: dict[tuple[str, int], dict[str, Any]],
        method: str,
        description: str,
        round_dir: Path,
        probe_config: Path,
        probe_effective: dict[str, Any],
        training_log: Path | None,
        training_record: dict[str, Any] | None,
        probe_workers: int,
        min_free_mib: int,
        force: bool,
    ) -> None:
        self.paths = paths
        self.data_md = data_md
        self.docs_md = docs_md
        self.methods = methods
        self.probe_records = probe_records
        self.method = method
        self.description = description
        self.round_dir = round_dir
        self.probe_config = probe_config
        self.probe_effective = probe_effective
        self.training_log = training_log
        self.training_record = training_record
        self.probe_workers = max(1, int(probe_workers))
        self.min_free_mib = int(min_free_mib)
        self.force = force
        self.attempted: set[tuple[str, int]] = set()
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"har-probe-watcher-{method}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def set_training_record(self, record: dict[str, Any] | None) -> None:
        self.training_record = record

    def stop_and_join(self) -> None:
        self._stop.set()
        self._thread.join()

    def _handle_future(
        self,
        future: Future[dict[str, Any]],
        round_number: int,
    ) -> None:
        try:
            record = future.result()
        except Exception as exc:
            record = {
                "ts": _now(),
                "protocol_id": PROTOCOL_ID,
                "stage": "probe",
                "dataset": DATASET,
                "method": self.method,
                "round": int(round_number),
                "status": "fail",
                "error": f"{type(exc).__name__}:{exc}",
            }
        _record_probe_result(
            paths=self.paths,
            data_md=self.data_md,
            docs_md=self.docs_md,
            methods=self.methods,
            probe_records=self.probe_records,
            method=self.method,
            round_number=round_number,
            record=record,
        )

    def _run(self) -> None:
        executor = ThreadPoolExecutor(
            max_workers=self.probe_workers,
            thread_name_prefix=f"har-probe-{self.method}",
        )
        inflight: dict[Future[dict[str, Any]], tuple[int, Path]] = {}
        inflight_keys: set[tuple[str, int]] = set()
        observed: dict[Path, tuple[int, int]] = {}
        last_mem_warn = 0.0
        try:
            while not self._stop.is_set():
                for future in [item for item in inflight if item.done()]:
                    round_number, _ = inflight.pop(future)
                    inflight_keys.discard((self.method, round_number))
                    self._handle_future(future, round_number)

                while not self._stop.is_set() and len(inflight) < self.probe_workers:
                    candidate: tuple[int, Path] | None = None
                    for round_number in SAVE_ROUNDS:
                        key = (self.method, int(round_number))
                        if key in self.attempted or key in inflight_keys:
                            continue
                        if not self.force and _probe_complete(
                            self.probe_records.get(key)
                        ):
                            continue
                        checkpoint = _find_round_checkpoint(
                            self.round_dir,
                            self.description,
                            int(round_number),
                        )
                        if checkpoint is None or not _checkpoint_ready(
                            checkpoint, observed
                        ):
                            continue
                        candidate = (int(round_number), checkpoint)
                        break
                    if candidate is None:
                        break

                    free_mib = _gpu_free_mib()
                    if (
                        free_mib is not None
                        and self.min_free_mib > 0
                        and free_mib < self.min_free_mib
                    ):
                        now = time.monotonic()
                        if now - last_mem_warn >= 30.0:
                            print(
                                f"WAIT background probe {self.method}: "
                                f"gpu_free={free_mib}MiB < "
                                f"min_free_mib={self.min_free_mib}",
                                flush=True,
                            )
                            last_mem_warn = now
                        break

                    round_number, checkpoint = candidate
                    key = (self.method, round_number)
                    self.attempted.add(key)
                    print(
                        f"START background probe {self.method} round={round_number} "
                        f"gpu_free={free_mib if free_mib is not None else 'unknown'}MiB",
                        flush=True,
                    )
                    future = executor.submit(
                        _run_probe_once,
                        paths=self.paths,
                        method=self.method,
                        round_number=round_number,
                        checkpoint=checkpoint,
                        probe_config=self.probe_config,
                        probe_effective=self.probe_effective,
                        training_record=self.training_record,
                        training_log=self.training_log,
                    )
                    inflight[future] = (round_number, checkpoint)
                    inflight_keys.add(key)

                if inflight:
                    wait(
                        list(inflight.keys()),
                        timeout=1.0,
                        return_when=FIRST_COMPLETED,
                    )
                else:
                    self._stop.wait(1.0)
        except Exception as exc:
            self.error = f"{type(exc).__name__}:{exc}"
            traceback.print_exc()
        finally:
            if inflight:
                print(
                    f"WAIT background probes {self.method}: draining {len(inflight)}",
                    flush=True,
                )
            for future, (round_number, _) in list(inflight.items()):
                self._handle_future(future, round_number)
            executor.shutdown(wait=True)


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_status(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    train_records: dict[str, dict[str, Any]] = {}
    probe_records: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return train_records, probe_records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = str(record.get("method") or "")
        if not method:
            continue
        if record.get("stage") == "train":
            train_records[method] = record
        elif record.get("stage") == "probe":
            probe_records[(method, int(record.get("round") or 0))] = record
    return train_records, probe_records


def _probe_complete(record: dict[str, Any] | None) -> bool:
    if not record or record.get("status") != "ok":
        return False
    if record.get("protocol_id") != PROTOCOL_ID:
        return False
    return all(
        record.get(key) is not None
        for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )


def _training_complete(
    record: dict[str, Any] | None,
    *,
    round_dir: Path,
    description: str,
) -> bool:
    if not record or record.get("status") != "ok":
        return False
    if record.get("protocol_id") != PROTOCOL_ID:
        return False
    return all(
        _find_round_checkpoint(round_dir, description, round_number) is not None
        for round_number in SAVE_ROUNDS
    )


def _load_fedcsl_reference(path: Path) -> dict[int, dict[str, Any]]:
    reference: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return reference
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
            reference[round_number] = record
    return reference


def _fmt_value(record: dict[str, Any] | None, key: str, *, with_std: bool = False) -> str:
    if not record or record.get(key) is None:
        return "—"
    mean = float(record[key])
    if with_std:
        std = record.get(key.replace("_mean", "_std"))
        if std is not None:
            return f"{mean:.4f} ± {float(std):.4f}"
    return f"{mean:.4f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    data_md: Path | None,
    docs_md: Path | None,
    methods: list[str],
    probe_records: dict[tuple[str, int], dict[str, Any]],
) -> None:
    reference = _load_fedcsl_reference(FEDCSL_REF_STATUS)
    lines = [
        "# HAR round baselines (FedAvg / FedBYOL / FedU2)",
        "",
        f"- Updated: {_now()}",
        "- Dataset: HAR; K=10, alpha=0.1, seed=42, batch=32, 200 rounds.",
        "- Training controls: wd=0, momentum=0; JointCL / ScaleCL / JointKD / ScaleKD / ACF all off.",
        "- FedAvg: `--sync-global-each-round`; FedBYOL: BYOL over FedAvg; FedU2: EUA aggregation.",
        "- Checkpoints: 20 / 50 / 100 / 200 rounds; evaluation: frozen-encoder linear probe at FT 1% / 5% / 100%, "
        "3 seeds, val_split=0.2, max_epoch=200.",
        "",
        "## Overview (FT 1% / FT 5% / Acc100% LP)",
        "",
        "| Round | " + " | ".join(METHODS[method]["label"] for method in methods) + " | FedCSL ref |",
        "|---:|" + "---:|" * (len(methods) + 1),
    ]
    for round_number in SAVE_ROUNDS:
        row = [str(round_number)]
        for method in methods:
            record = probe_records.get((method, round_number))
            row.append(
                f"{_fmt_value(record, 'ft1p_mean')} / {_fmt_value(record, 'ft5p_mean')} / "
                f"{_fmt_value(record, 'ft100p_mean')}"
            )
        ref_record = reference.get(round_number)
        row.append(
            f"{_fmt_value(ref_record, 'ft1p_mean')} / {_fmt_value(ref_record, 'ft5p_mean')} / "
            f"{_fmt_value(ref_record, 'ft100p_mean')}"
        )
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    for method in methods:
        lines += [
            f"## {method}",
            "",
            METHODS[method]["label"],
            "",
            "| Round | FT 1% | FT 5% | Acc100% (LP) | probe_s | status |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for round_number in SAVE_ROUNDS:
            record = probe_records.get((method, round_number)) or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(round_number),
                        _fmt_value(record, "ft1p_mean", with_std=True),
                        _fmt_value(record, "ft5p_mean", with_std=True),
                        _fmt_value(record, "ft100p_mean", with_std=True),
                        "—"
                        if record.get("probe_wall_sec") is None
                        else f"{float(record['probe_wall_sec']):.1f}",
                        str(record.get("status") or "pending"),
                    ]
                )
                + " |"
            )
        lines.append("")

    lines += [
        "## FedCSL reference (existing HAR run)",
        "",
        "Source: `result/har_scale_idea_validation/status.jsonl` arm=`baseline` "
        "(FedCSL same-scale SCALA; wd=1e-4, momentum=0.9).",
        "",
        "| Round | FT 1% | FT 5% | Acc100% (LP) | status |",
        "|---:|---:|---:|---:|---|",
    ]
    for round_number in SAVE_ROUNDS:
        record = reference.get(round_number) or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    str(round_number),
                    _fmt_value(record, "ft1p_mean"),
                    _fmt_value(record, "ft5p_mean"),
                    _fmt_value(record, "ft100p_mean"),
                    str(record.get("status") or "pending"),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Acc100% is the FT100% linear probe only; training-time SVM is not used in this table.",
        "",
    ]

    text = "\n".join(lines)
    paths["summary_md"].write_text(text, encoding="utf-8")
    if data_md is not None:
        data_md.parent.mkdir(parents=True, exist_ok=True)
        data_md.write_text(text, encoding="utf-8")
    if docs_md is not None:
        docs_md.parent.mkdir(parents=True, exist_ok=True)
        docs_md.write_text(text, encoding="utf-8")

    rows = []
    for method in methods:
        for round_number in SAVE_ROUNDS:
            record = probe_records.get((method, round_number)) or {}
            rows.append(
                {
                    "method": method,
                    "round": int(round_number),
                    "ft1p_mean": record.get("ft1p_mean"),
                    "ft1p_std": record.get("ft1p_std"),
                    "ft5p_mean": record.get("ft5p_mean"),
                    "ft5p_std": record.get("ft5p_std"),
                    "ft100p_mean": record.get("ft100p_mean"),
                    "ft100p_std": record.get("ft100p_std"),
                    "probe_wall_sec": record.get("probe_wall_sec"),
                    "status": record.get("status") or "pending",
                }
            )
    paths["summary_json"].write_text(
        json.dumps(
            {
                "updated_at": _now(),
                "protocol_id": PROTOCOL_ID,
                "methods": methods,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default=",".join(METHOD_ORDER))
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--data-md", default=str(DATA_MD_DEFAULT))
    parser.add_argument("--docs-md", default=str(DOCS_MD_DEFAULT))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--probe-workers", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=2048)
    parser.add_argument("--adopt-training-pid", type=int, default=0)
    parser.add_argument("--adopt-training-method", default="")
    args = parser.parse_args()

    methods = [item.strip() for item in str(args.methods).split(",") if item.strip()]
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise SystemExit(f"unknown methods: {', '.join(unknown)}")
    if not methods:
        raise SystemExit("empty methods")
    if args.probe_workers < 1:
        raise SystemExit("--probe-workers must be >= 1")
    if args.adopt_training_pid and args.adopt_training_method not in methods:
        raise SystemExit(
            "--adopt-training-method must be one of --methods when adopting a PID"
        )

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    data_md = Path(args.data_md) if args.data_md else None
    if data_md is not None and not data_md.is_absolute():
        data_md = ROOT / data_md
    docs_md = Path(args.docs_md) if args.docs_md else None
    if docs_md is not None and not docs_md.is_absolute():
        docs_md = ROOT / docs_md

    paths = _paths(out_dir)
    total_min = sum(TRAIN_EST_MIN[method] for method in methods) + (
        len(methods) * len(SAVE_ROUNDS) * PROBE_EST_MIN
    )
    print(
        f"===== HAR round baselines: methods={methods} rounds={NUM_ROUNDS} "
        f"checkpoints={list(SAVE_ROUNDS)} K={NUM_CLIENTS} alpha={ALPHA} seed={SEED}",
        flush=True,
    )
    print(
        f"===== output root: {_rel(out_dir)}; estimate≈{total_min:.0f} min "
        f"({total_min / 60.0:.1f} h), serial; shared GPU may be slower",
        flush=True,
    )
    if args.estimate_only:
        print(
            f"train_jobs={len(methods)} probe_jobs={len(methods) * len(SAVE_ROUNDS)}",
            flush=True,
        )
        return 0

    previous_started_at: str | None = None
    if args.adopt_training_pid and paths["running"].is_file():
        try:
            previous_started_at = json.loads(
                paths["running"].read_text(encoding="utf-8")
            ).get("started_at")
        except Exception:
            previous_started_at = None
    adopted_start_dt: datetime | None = None
    if previous_started_at:
        try:
            adopted_start_dt = datetime.fromisoformat(
                str(previous_started_at).replace("Z", "+00:00")
            )
        except ValueError:
            adopted_start_dt = None

    _ensure_dirs(paths)
    if paths["done"].exists():
        paths["done"].unlink()
    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _now(),
                "dataset": DATASET,
                "methods": methods,
                "rounds": NUM_ROUNDS,
                "save_rounds": list(SAVE_ROUNDS),
                "estimate_min": round(total_min, 1),
                "probe_workers": args.probe_workers,
                "min_free_mib": args.min_free_mib,
                "adopted_training_pid": args.adopt_training_pid or None,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    train_records, probe_records = _load_status(paths["status"])
    probe_config, probe_effective = _write_probe_config(paths)
    _write_summary(
        paths=paths,
        data_md=data_md,
        docs_md=docs_md,
        methods=methods,
        probe_records=probe_records,
    )

    try:
        for method in methods:
            description = _train_description(method)
            config_path, effective = _write_method_config(
                paths=paths,
                method=method,
                description=description,
            )
            round_dir = paths["checkpoints"] / method
            round_dir.mkdir(parents=True, exist_ok=True)

            if not args.force and all(
                _probe_complete(probe_records.get((method, round_number)))
                for round_number in SAVE_ROUNDS
            ):
                print(f"SKIP complete method {method}", flush=True)
                continue

            training_record = train_records.get(method)
            all_checkpoints_exist = all(
                _find_round_checkpoint(round_dir, description, round_number) is not None
                for round_number in SAVE_ROUNDS
            )
            already_trained = (
                not args.force
                and _training_complete(
                    training_record,
                    round_dir=round_dir,
                    description=description,
                )
                and all_checkpoints_exist
            )
            adopt_this = bool(
                args.adopt_training_pid
                and args.adopt_training_method == method
                and not already_trained
            )
            train_log = paths["logs"] / f"train_{method}_{description}.log"
            watcher: _ProbeWatcher | None = None
            if not already_trained:
                watcher = _ProbeWatcher(
                    paths=paths,
                    data_md=data_md,
                    docs_md=docs_md,
                    methods=methods,
                    probe_records=probe_records,
                    method=method,
                    description=description,
                    round_dir=round_dir,
                    probe_config=probe_config,
                    probe_effective=probe_effective,
                    training_log=train_log,
                    training_record=training_record,
                    probe_workers=args.probe_workers,
                    min_free_mib=args.min_free_mib,
                    force=args.force,
                )
                watcher.start()
                print(
                    f"BACKGROUND probes for {method}: workers={args.probe_workers} "
                    f"min_free_mib={args.min_free_mib}",
                    flush=True,
                )
            try:
                if already_trained:
                    print(
                        f"SKIP training {method}: round checkpoints already exist",
                        flush=True,
                    )
                    training_ok = True
                else:
                    adopted_pid = 0
                    if adopt_this:
                        adopted_pid = int(args.adopt_training_pid)
                        print(
                            f"ADOPT running training {method} pid={adopted_pid}",
                            flush=True,
                        )
                        adopt_started_perf = time.perf_counter()
                        while _pid_alive(adopted_pid):
                            time.sleep(1.0)
                        if adopted_start_dt is not None:
                            train_wall = max(
                                0.0,
                                (
                                    datetime.now(timezone.utc) - adopted_start_dt
                                ).total_seconds(),
                            )
                        else:
                            train_wall = time.perf_counter() - adopt_started_perf
                        returncode: int | None = 0
                    else:
                        cmd = _train_command(
                            method=method,
                            config_path=config_path,
                            description=description,
                            round_dir=round_dir,
                        )
                        print(
                            f"TRAIN {method} ({METHODS[method]['label']}) "
                            f"estimate≈{TRAIN_EST_MIN[method]:.0f}m rounds={NUM_ROUNDS} "
                            f"save={list(SAVE_ROUNDS)}",
                            flush=True,
                        )
                        returncode, train_wall = _run_command(
                            cmd,
                            log_path=train_log,
                            env_overrides={
                                "FEDCSL_RESULT_ROOT": str(
                                    paths["train_result"] / method
                                ),
                                "FEDCSL_CHECKPOINT_ROOT": str(
                                    paths["final_checkpoints"] / method
                                ),
                                "FEDCSL_RESUME_DIR": str(paths["resume"] / method),
                            },
                        )
                    checkpoints = {
                        str(round_number): _find_round_checkpoint(
                            round_dir, description, round_number
                        )
                        for round_number in SAVE_ROUNDS
                    }
                    missing_checkpoints = [
                        round_number
                        for round_number, checkpoint in (
                            (int(key), value) for key, value in checkpoints.items()
                        )
                        if checkpoint is None
                    ]
                    if adopted_pid:
                        training_ok = not missing_checkpoints
                    else:
                        training_ok = returncode == 0 and not missing_checkpoints
                    training_record = {
                        "ts": _now(),
                        "protocol_id": PROTOCOL_ID,
                        "stage": "train",
                        "dataset": DATASET,
                        "method": method,
                        "algo": METHODS[method]["algo"],
                        "rounds": NUM_ROUNDS,
                        "status": "ok" if training_ok else "fail",
                        "returncode": (
                            None if returncode is None else int(returncode)
                        ),
                        "wall_sec": round(train_wall, 1),
                        "log": _rel(train_log),
                        "config": _rel(config_path),
                        "effective_config": effective,
                        "checkpoints": {
                            key: None if value is None else _rel(value)
                            for key, value in checkpoints.items()
                        },
                        "missing_checkpoints": missing_checkpoints,
                        "error": None
                        if training_ok
                        else f"rc={returncode}; missing_checkpoints={missing_checkpoints}",
                    }
                    if adopted_pid:
                        training_record["adopted_pid"] = adopted_pid
                    _append_status(paths["status"], training_record)
                    train_records[method] = training_record
                    if watcher is not None:
                        watcher.set_training_record(training_record)
                    print(
                        f"DONE training {method} status={training_record['status']} "
                        f"wall={training_record['wall_sec']}s "
                        f"missing={missing_checkpoints}",
                        flush=True,
                    )
            finally:
                if watcher is not None:
                    watcher.stop_and_join()
                    if watcher.error:
                        print(
                            f"WARN background probe watcher {method} error={watcher.error}",
                            flush=True,
                        )
            watched_attempted = (
                set() if watcher is None else set(watcher.attempted)
            )

            if not training_ok:
                for round_number in SAVE_ROUNDS:
                    record = {
                        "ts": _now(),
                        "protocol_id": PROTOCOL_ID,
                        "stage": "probe",
                        "dataset": DATASET,
                        "method": method,
                        "round": int(round_number),
                        "status": "fail",
                        "error": "training_failed",
                    }
                    _append_status(paths["status"], record)
                    probe_records[(method, int(round_number))] = record
                _write_summary(
                    paths=paths,
                    data_md=data_md,
                    docs_md=docs_md,
                    methods=methods,
                    probe_records=probe_records,
                )
                continue

            for round_number in SAVE_ROUNDS:
                key = (method, int(round_number))
                if not args.force and _probe_complete(probe_records.get(key)):
                    print(f"SKIP probe {method} round={round_number}", flush=True)
                    continue
                if key in watched_attempted:
                    record = probe_records.get(key) or {}
                    print(
                        f"SKIP probe {method} round={round_number}: "
                        f"background status={record.get('status', 'unknown')}",
                        flush=True,
                    )
                    continue
                checkpoint = _find_round_checkpoint(
                    round_dir, description, round_number
                )
                if checkpoint is None:
                    record = {
                        "ts": _now(),
                        "protocol_id": PROTOCOL_ID,
                        "stage": "probe",
                        "dataset": DATASET,
                        "method": method,
                        "round": int(round_number),
                        "status": "fail",
                        "error": "missing_checkpoint",
                    }
                    _record_probe_result(
                        paths=paths,
                        data_md=data_md,
                        docs_md=docs_md,
                        methods=methods,
                        probe_records=probe_records,
                        method=method,
                        round_number=int(round_number),
                        record=record,
                    )
                    continue

                free_mib = _wait_for_gpu_memory(args.min_free_mib)
                print(
                    f"FOREGROUND probe {method} round={round_number} "
                    f"gpu_free={free_mib if free_mib is not None else 'unknown'}MiB",
                    flush=True,
                )
                record = _run_probe_once(
                    paths=paths,
                    method=method,
                    round_number=int(round_number),
                    checkpoint=checkpoint,
                    probe_config=probe_config,
                    probe_effective=probe_effective,
                    training_record=training_record,
                    training_log=train_log,
                )
                _record_probe_result(
                    paths=paths,
                    data_md=data_md,
                    docs_md=docs_md,
                    methods=methods,
                    probe_records=probe_records,
                    method=method,
                    round_number=int(round_number),
                    record=record,
                )
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    missing = [
        f"{method}@{round_number}"
        for method in methods
        for round_number in SAVE_ROUNDS
        if not _probe_complete(probe_records.get((method, int(round_number))))
    ]
    complete = not missing
    if complete:
        paths["done"].write_text(f"{_now()}\n", encoding="utf-8")
    _write_summary(
        paths=paths,
        data_md=data_md,
        docs_md=docs_md,
        methods=methods,
        probe_records=probe_records,
    )
    print(
        f"===== summary: {_rel(paths['summary_md'])} complete={complete} missing={missing}",
        flush=True,
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
