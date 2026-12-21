#!/usr/bin/env python3
"""Run the PenDigits-scale fine-tuning comparison for FedCSL and baselines.

Protocol defaults:
  dataset=PenDigits, K=10, rounds=20, alpha=0.1, seed=42, batch=32, epoch=1
  FT: frozen encoder + linear head, ratios=0.01,0.05,1.0, seeds=3, val_split=0.2
  SVM: auxiliary last-10-rounds metric, never used as Acc100%.

FedCSL (strict +SCALA+Joint):
  config/configACF.yml, algo=fedcsl, wd=1e-4, momentum=0.9
  JointCL + ScaleCL on; ACF/JointKD/ScaleKD off
  loss_joint_weight=1.0, loss_scale_local_weight=0, loss_scale_global_weight=2.0

Comparison baselines:
  wd=0, momentum=0; JointCL/ScaleCL/JointKD/ScaleKD/ACF all off.

Main-path methods (fedavg/fedprox/fedcsl/moon) run FT in-process on the
final-round global model. SSL/FL-bench methods (fedbyol/fedu2/orchestra/
scaffold/fedproto/fedavg_sup) run pretraining, strip the encoder checkpoint,
then run standalone frozen-encoder FT with the same 200-epoch linear probe.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

DEFAULT_DATASET = "PenDigits"
DEFAULT_METHODS = [
    "fedavg",
    "fedprox",
    "fedbyol",
    "fedu2",
    "orchestra",
    "fedcsl",
    "scaffold",
    "fedproto",
    "moon",
    "fedavg_sup",
]

METHODS: dict[str, dict[str, str]] = {
    "fedavg": {"algo": "fedavg", "config": "config/configAVG_FT20.yml", "kind": "main"},
    "fedprox": {"algo": "fedprox", "config": "config/configFedProx.yml", "kind": "main"},
    "fedbyol": {"algo": "byol", "config": "config/configBYOL.yml", "kind": "ssl"},
    "fedu2": {"algo": "fedu2", "config": "config/configFedU2.yml", "kind": "ssl"},
    "orchestra": {"algo": "orchestra", "config": "config/configOrchestra.yml", "kind": "ssl"},
    "fedcsl": {"algo": "fedcsl", "config": "config/configACF.yml", "kind": "main"},
    "scaffold": {"algo": "scaffold", "config": "config/configSCAFFOLD.yml", "kind": "flbench"},
    "fedproto": {"algo": "fedproto", "config": "config/configFedProto.yml", "kind": "flbench"},
    "moon": {"algo": "moon", "config": "config/configMOON.yml", "kind": "main"},
    "fedavg_sup": {"algo": "fedavg_sup", "config": "config/configAVG.yml", "kind": "flbench"},
}

FT_CONFIG_SOURCE = ROOT / "config" / "configAVG_FT20.yml"

FEDCSL_FLAGS = [
    "--disable-joint-kd",
    "--disable-scale-kd",
    "--disable-acf",
    "--enable-joint-cl",
    "--enable-scale-cl",
    "--loss-joint-weight",
    "1.0",
    "--loss-scale-local-weight",
    "0",
    "--loss-scale-global-weight",
    "2.0",
]

BASELINE_FLAGS = [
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

TESTACC_RE = re.compile(r"testACC:([0-9.eE+-]+)")
CLASS_RE = re.compile(r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)")
SSL_RE = re.compile(r"\btest_acc=([0-9.eE+-]+)")
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?"
    r"n_train=(?P<n_train>[0-9]+)\s+n_classes=(?P<n_classes>[0-9]+).*?"
    r"subset_sizes=(?P<sizes>[0-9.:,]+)"
)

ESTIMATE_MIN: dict[str, dict[str, float]] = {
    "PenDigits": {
        "fedavg": 13,
        "fedprox": 15,
        "fedbyol": 17,
        "fedu2": 19,
        "orchestra": 22,
        "fedcsl": 18,
        "scaffold": 11,
        "fedproto": 11,
        "moon": 17,
        "fedavg_sup": 12,
    },
    "SpokenArabicDigits": {
        "fedavg": 22,
        "fedprox": 34,
        "fedbyol": 32,
        "fedu2": 33,
        "orchestra": 35,
        "fedcsl": 33,
        "scaffold": 22,
        "fedproto": 22,
        "moon": 32,
        "fedavg_sup": 24,
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sanitize(value: str) -> str:
    text = str(value or "run").strip()
    for ch in "/\\\x00":
        text = text.replace(ch, "_")
    return text or "run"


def _rel_or_abs(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _parse_methods(raw: str) -> list[str]:
    names = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not names:
        names = list(DEFAULT_METHODS)
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        raise SystemExit(f"unknown methods: {', '.join(unknown)}")
    return names


def _paths(out_dir: Path) -> dict[str, Path]:
    return {
        "root": out_dir,
        "configs": out_dir / "configs",
        "logs": out_dir / "logs",
        "result": out_dir / "result",
        "checkpoints": out_dir / "checkpoints",
        "resume": out_dir / "resume",
        "stripped": out_dir / "stripped",
        "status": out_dir / "status.jsonl",
        "summary_json": out_dir / "summary.json",
        "summary_md": out_dir / "summary.md",
        "done": out_dir / "DONE",
        "running": out_dir / "RUNNING",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in (
        "root",
        "configs",
        "logs",
        "result",
        "checkpoints",
        "resume",
        "stripped",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)


def _method_flags(method: str) -> list[str]:
    if method == "fedcsl":
        return list(FEDCSL_FLAGS)
    flags = list(BASELINE_FLAGS)
    if METHODS[method]["algo"] == "fedavg":
        flags.append("--sync-global-each-round")
    return flags


def _source_config_path(method: str) -> Path:
    path = ROOT / METHODS[method]["config"]
    if not path.is_file():
        raise SystemExit(f"config not found: {path}")
    return path


def _write_training_config(
    *,
    paths: dict[str, Path],
    method: str,
    dataset: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    description: str,
) -> tuple[Path, dict[str, Any]]:
    source = _source_config_path(method)
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")) or {})
    spec = METHODS[method]
    algo = spec["algo"]

    cfg["dataset"] = dataset
    cfg["algo"] = algo
    cfg["description"] = description

    model = cfg.setdefault("model", {})
    params = model.setdefault("params", {})
    params["batch_size"] = int(batch_size)

    fed = cfg.setdefault("federated", {})
    fed["numClient"] = int(num_clients)
    fed["numRound"] = int(num_rounds)
    fed["numEpoch"] = 1
    fed["dirichlet_alpha"] = float(alpha)
    fed["use_client_selection"] = False
    fed["checkpoint_every"] = 0
    fed["auto_resume"] = False

    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    lp = evaluation.setdefault("linear_probe", {})
    lp["max_epoch"] = 200

    ablation = cfg.setdefault("ablation", {})
    for key in (
        "UseJointKD",
        "UseJointCL",
        "UseScaleKD",
        "UseScaleCL",
        "UseACF",
        "UseProdictor",
        "UseMTLHomo",
        "UseDistribution",
    ):
        ablation[key] = False

    if method == "fedcsl":
        wd = float(params.get("wd", -1.0))
        momentum = float(params.get("momentum", -1.0))
        if abs(wd - 1e-4) > 1e-12 or abs(momentum - 0.9) > 1e-12:
            raise SystemExit(
                "FedCSL requires configACF.yml with wd=1e-4 and momentum=0.9; "
                f"got wd={wd} momentum={momentum}"
            )
        params["wd"] = 0.0001
        params["momentum"] = 0.9
        params["loss_base_weight"] = 1.0
        params["loss_joint_weight"] = 1.0
        params["loss_scale_local_weight"] = 0.0
        params["loss_scale_global_weight"] = 2.0
        ablation["UseJointCL"] = True
        ablation["UseScaleCL"] = True
    else:
        params["wd"] = 0
        params["momentum"] = 0
        params["loss_base_weight"] = 1.0
        params["loss_joint_weight"] = 0.0
        params["loss_scale_local_weight"] = 0.0
        params["loss_scale_global_weight"] = 0.0

    cfg.pop("scale_transfer", None)
    out_path = paths["configs"] / (
        f"cfg_{method}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "source_config": _rel_or_abs(source),
        "config": _rel_or_abs(out_path),
        "algo": algo,
        "wd": float(params["wd"]),
        "momentum": float(params["momentum"]),
        "use_joint_cl": bool(ablation.get("UseJointCL")),
        "use_scale_cl": bool(ablation.get("UseScaleCL")),
        "use_joint_kd": bool(ablation.get("UseJointKD")),
        "use_scale_kd": bool(ablation.get("UseScaleKD")),
        "use_acf": bool(ablation.get("UseACF")),
        "loss_joint_weight": float(params.get("loss_joint_weight", 0.0)),
        "loss_scale_local_weight": float(params.get("loss_scale_local_weight", 0.0)),
        "loss_scale_global_weight": float(params.get("loss_scale_global_weight", 0.0)),
        "linear_probe_max_epoch": int(lp.get("max_epoch", 0)),
    }
    return out_path, effective


def _write_ft_config(
    *,
    paths: dict[str, Path],
    dataset: str,
    num_clients: int,
    seed: int,
    alpha: float,
    batch_size: int,
) -> Path:
    if not FT_CONFIG_SOURCE.is_file():
        raise SystemExit(f"FT config source not found: {FT_CONFIG_SOURCE}")
    cfg = copy.deepcopy(yaml.safe_load(FT_CONFIG_SOURCE.read_text(encoding="utf-8")) or {})
    cfg["dataset"] = dataset
    cfg["algo"] = "fedcsl"
    cfg["description"] = f"pdc_ft_protocol_{dataset}_s{seed}"
    params = cfg.setdefault("model", {}).setdefault("params", {})
    params["batch_size"] = int(batch_size)
    params["wd"] = 0
    params["momentum"] = 0
    params["loss_base_weight"] = 1.0
    params["loss_joint_weight"] = 0.0
    params["loss_scale_local_weight"] = 0.0
    params["loss_scale_global_weight"] = 0.0
    fed = cfg.setdefault("federated", {})
    fed["numClient"] = int(num_clients)
    fed["numEpoch"] = 1
    fed["dirichlet_alpha"] = float(alpha)
    fed["use_client_selection"] = False
    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    evaluation.setdefault("linear_probe", {})["max_epoch"] = 200
    ablation = cfg.setdefault("ablation", {})
    for key in (
        "UseJointKD",
        "UseJointCL",
        "UseScaleKD",
        "UseScaleCL",
        "UseACF",
        "UseProdictor",
        "UseMTLHomo",
        "UseDistribution",
    ):
        ablation[key] = False
    cfg.pop("scale_transfer", None)
    out_path = paths["configs"] / f"cfg_ft_protocol_{dataset}_k{num_clients}_s{seed}.yml"
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out_path


def _run_cmd(
    cmd: list[str],
    log_path: Path,
    paths: dict[str, Path],
) -> tuple[int, float]:
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "FEDCSL_RESULT_ROOT": str(paths["result"]),
        "FEDCSL_CHECKPOINT_ROOT": str(paths["checkpoints"]),
        "FEDCSL_RESUME_DIR": str(paths["resume"]),
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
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


def _parse_svm_accs(text: str) -> list[float]:
    accs = [float(match.group(1)) for match in TESTACC_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(2)) for match in CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(1)) for match in SSL_RE.finditer(text)]
    return accs


def _parse_ft(text: str) -> dict[str, Any]:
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
    ft1 = ft_map.get(0.01)
    ft5 = ft_map.get(0.05)
    ft100 = ft_map.get(1.0)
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


def _parse_log(text: str) -> dict[str, Any]:
    accs = _parse_svm_accs(text)
    stats = {
        "svm_last": accs[-1] if accs else None,
        "svm_last10": statistics.mean(accs[-10:]) if accs else None,
        "n_svm": len(accs),
    }
    stats.update(_parse_ft(text))
    return stats


def _expected_svm_count(num_rounds: int, eval_last_n: int) -> int:
    if eval_last_n <= 0:
        return 1
    return max(1, min(int(num_rounds), int(eval_last_n)))


def _find_checkpoint(
    checkpoint_root: Path,
    dataset: str,
    description: str,
    min_mtime: float,
) -> Path | None:
    folder = checkpoint_root / dataset
    if not folder.is_dir():
        return None
    candidates: list[Path] = []
    for pattern in (
        f"*{_sanitize(description)}*_model.pt",
        f"*_{_sanitize(dataset)}_model.pt",
    ):
        for path in folder.glob(pattern):
            if (
                path.is_file()
                and "final_round" not in path.name
                and path.stat().st_mtime >= min_mtime - 2.0
            ):
                candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _run_standalone_ft(
    *,
    paths: dict[str, Path],
    dataset: str,
    method: str,
    description: str,
    checkpoint: Path,
    num_clients: int,
    seed: int,
    alpha: float,
    batch_size: int,
    client_workers: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    ft_config: Path,
) -> tuple[int, float, Path, Path, dict[str, Any]]:
    stripped = paths["stripped"] / f"{method}_{dataset}_k{num_clients}_s{seed}.pt"
    strip_cmd = [
        PY,
        str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
        str(checkpoint),
        str(stripped),
    ]
    print("=====", " ".join(strip_cmd), flush=True)
    strip_proc = subprocess.run(
        strip_cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(strip_proc.stdout, end="", flush=True)
    ft_log = paths["logs"] / f"ft_{method}_{dataset}.log"
    if strip_proc.returncode != 0:
        return strip_proc.returncode, 0.0, checkpoint, ft_log, {}

    ft_cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        dataset,
        "--config",
        str(ft_config),
        "--algo",
        "fedcsl",
        "--num-client",
        str(num_clients),
        "--num-rounds",
        "0",
        "--dirichlet-alpha",
        str(alpha),
        "--seed",
        str(seed),
        "--batch-size",
        str(batch_size),
        "--server-gpu",
        "0",
        "--client-gpus",
        "0",
        "--client-workers",
        str(client_workers),
        "--load-state",
        str(stripped),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        "0",
        "--ft-ratios",
        str(ft_ratios),
        "--ft-seeds",
        str(ft_seeds),
        "--ft-val-split",
        str(ft_val_split),
        "--description",
        f"{description}_ft",
    ]
    rc, wall = _run_cmd(ft_cmd, ft_log, paths)
    stats = _parse_log(ft_log.read_text(encoding="utf-8", errors="replace"))
    return rc, wall, stripped, ft_log, stats


def _check_effective_log(method: str, text: str) -> str | None:
    if method == "fedcsl":
        if "wd=0.0001 momentum=0.9" not in text:
            return "fedcsl_effective_optimizer_not_wd1e-4_mom0.9"
        for token in (
            "'UseJointCL': True",
            "'UseScaleCL': True",
            "'UseJointKD': False",
            "'UseScaleKD': False",
            "'UseACF': False",
        ):
            if token not in text:
                return f"fedcsl_missing_effective_token:{token}"
        for token in (
            "'loss_joint_weight': 1.0",
            "'loss_scale_local_weight': 0.0",
            "'loss_scale_global_weight': 2.0",
        ):
            if token not in text:
                return f"fedcsl_missing_loss_weight_token:{token}"
        return None
    if "wd=0 momentum=0" not in text:
        return "baseline_effective_optimizer_not_wd0_mom0"
    for token in (
        "'UseJointCL': False",
        "'UseScaleCL': False",
        "'UseJointKD': False",
        "'UseScaleKD': False",
        "'UseACF': False",
    ):
        if token not in text:
            return f"baseline_missing_effective_token:{token}"
    for token in (
        "'loss_joint_weight': 0.0",
        "'loss_scale_local_weight': 0.0",
        "'loss_scale_global_weight': 0.0",
    ):
        if token not in text:
            return f"baseline_missing_loss_weight_token:{token}"
    return None


def _missing_requested_ft(stats: dict[str, Any], ft_ratios: str) -> list[str]:
    missing: list[str] = []
    for part in str(ft_ratios).split(","):
        text = part.strip()
        if not text:
            continue
        ratio = round(float(text), 4)
        if ratio == 0.01 and stats.get("ft1p_mean") is None:
            missing.append("1%")
        elif ratio == 0.05 and stats.get("ft5p_mean") is None:
            missing.append("5%")
        elif ratio == 1.0 and stats.get("ft100p_mean") is None:
            missing.append("100%")
    return missing


def _run_job(
    *,
    paths: dict[str, Path],
    dataset: str,
    method: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    eval_last_n: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    client_workers: int,
    ft_config: Path,
) -> dict[str, Any]:
    spec = METHODS[method]
    algo = spec["algo"]
    kind = spec["kind"]
    flags = _method_flags(method)
    description = f"pdc_{method}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}"

    config_path, effective_cfg = _write_training_config(
        paths=paths,
        method=method,
        dataset=dataset,
        num_clients=num_clients,
        num_rounds=num_rounds,
        seed=seed,
        alpha=alpha,
        batch_size=batch_size,
        description=description,
    )

    pretrain_log = paths["logs"] / f"pretrain_{method}_{dataset}.log"
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        dataset,
        "--config",
        str(config_path),
        "--algo",
        algo,
        "--num-client",
        str(num_clients),
        "--num-rounds",
        str(num_rounds),
        "--num-epoch",
        "1",
        "--dirichlet-alpha",
        str(alpha),
        "--seed",
        str(seed),
        "--batch-size",
        str(batch_size),
        "--server-gpu",
        "0",
        "--client-gpus",
        "0",
        "--client-workers",
        str(client_workers),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-last-n-rounds",
        str(eval_last_n),
        "--eval-skip-round0",
        "--description",
        description,
    ]
    if kind == "main":
        cmd.extend(
            [
                "--ft-ratios",
                str(ft_ratios),
                "--ft-seeds",
                str(ft_seeds),
                "--ft-val-split",
                str(ft_val_split),
            ]
        )
    cmd.extend(flags)

    started_wall = time.time()
    rc, wall = _run_cmd(cmd, pretrain_log, paths)
    pretrain_text = pretrain_log.read_text(encoding="utf-8", errors="replace")
    stats = _parse_log(pretrain_text)
    checkpoint: Path | None = None
    stripped: Path | None = None
    ft_log: Path | None = pretrain_log if kind == "main" else None
    ft_mode = "in_process" if kind == "main" else "strip+standalone"
    error: str | None = None

    if rc == 0 and kind in {"ssl", "flbench"}:
        checkpoint = _find_checkpoint(
            paths["checkpoints"], dataset, description, started_wall
        )
        if checkpoint is None:
            error = "missing_checkpoint"
        else:
            ft_rc, ft_wall, stripped, ft_log, ft_stats = _run_standalone_ft(
                paths=paths,
                dataset=dataset,
                method=method,
                description=description,
                checkpoint=checkpoint,
                num_clients=num_clients,
                seed=seed,
                alpha=alpha,
                batch_size=batch_size,
                client_workers=client_workers,
                ft_ratios=ft_ratios,
                ft_seeds=ft_seeds,
                ft_val_split=ft_val_split,
                ft_config=ft_config,
            )
            wall += ft_wall
            if ft_rc != 0:
                rc = ft_rc
                error = f"ft_rc={ft_rc}"
            else:
                for key in (
                    "ft1p_mean",
                    "ft1p_std",
                    "ft1p_seeds",
                    "ft5p_mean",
                    "ft5p_std",
                    "ft5p_seeds",
                    "ft100p_mean",
                    "ft100p_std",
                    "ft100p_seeds",
                    "ft_sampling_mode",
                    "ft_n_train",
                    "ft_n_classes",
                    "ft_subset_sizes",
                ):
                    stats[key] = ft_stats.get(key)

    log_text = pretrain_text
    if ft_log is not None and ft_log != pretrain_log and ft_log.is_file():
        ft_text = ft_log.read_text(encoding="utf-8", errors="replace")
        log_text = pretrain_text + "\n" + ft_text

    if error is None:
        effective_error = _check_effective_log(method, pretrain_text)
        if effective_error is not None:
            error = effective_error
        elif rc != 0:
            error = f"rc={rc}"
        elif stats.get("svm_last10") is None:
            error = "missing_svm_acc"
        elif int(stats.get("n_svm") or 0) < _expected_svm_count(num_rounds, eval_last_n):
            error = (
                f"incomplete_svm_evals:{stats.get('n_svm')}/"
                f"{_expected_svm_count(num_rounds, eval_last_n)}"
            )
        else:
            missing_ft = _missing_requested_ft(stats, ft_ratios)
            if missing_ft:
                error = f"missing_ft_results:{','.join(missing_ft)}"
            elif not stats.get("ft_sampling_mode"):
                error = "missing_ft_sampling"
            elif not stats.get("ft_subset_sizes"):
                error = "missing_ft_subset_sizes"

    record: dict[str, Any] = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "algo": algo,
        "kind": kind,
        "k": int(num_clients),
        "rounds": int(num_rounds),
        "seed": int(seed),
        "alpha": float(alpha),
        "batch_size": int(batch_size),
        "eval_last_n": int(eval_last_n),
        "ft_ratios": str(ft_ratios),
        "ft_seeds": int(ft_seeds),
        "ft_val_split": float(ft_val_split),
        "client_workers": int(client_workers),
        "ft_mode": ft_mode,
        "status": "ok" if error is None else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "description": description,
        "config": _rel_or_abs(config_path),
        "effective_config": effective_cfg,
        "flags": flags,
        "pretrain_log": _rel_or_abs(pretrain_log),
        "ft_log": (
            None
            if ft_log is None
            else _rel_or_abs(ft_log)
        ),
        "checkpoint": (
            None
            if checkpoint is None
            else _rel_or_abs(checkpoint)
        ),
        "stripped": (
            None
            if stripped is None
            else _rel_or_abs(stripped)
        ),
        "cmd": cmd,
        **stats,
        "error": error,
    }
    return record


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_latest(path: Path) -> dict[tuple[str, str, int, int, int, str], dict[str, Any]]:
    latest: dict[tuple[str, str, int, int, int, str], dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            str(record.get("dataset")),
            str(record.get("method")),
            int(record.get("k") or 0),
            int(record.get("rounds") or 0),
            int(record.get("seed") or 0),
            str(record.get("ft_ratios") or ""),
        )
        latest[key] = record
    return latest


def _record_matches(
    record: dict[str, Any],
    *,
    dataset: str,
    method: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    eval_last_n: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    client_workers: int,
) -> bool:
    if record.get("status") != "ok":
        return False
    checks = {
        "dataset": dataset,
        "method": method,
        "k": int(num_clients),
        "rounds": int(num_rounds),
        "seed": int(seed),
        "alpha": float(alpha),
        "batch_size": int(batch_size),
        "eval_last_n": int(eval_last_n),
        "ft_ratios": str(ft_ratios),
        "ft_seeds": int(ft_seeds),
        "ft_val_split": float(ft_val_split),
        "client_workers": int(client_workers),
    }
    for key, expected in checks.items():
        if record.get(key) != expected:
            return False
    if record.get("ft1p_mean") is None or record.get("ft5p_mean") is None or record.get("ft100p_mean") is None:
        return False
    if not record.get("ft_sampling_mode") or not record.get("ft_subset_sizes"):
        return False
    cfg = record.get("effective_config") or {}
    if method == "fedcsl":
        return (
            abs(float(cfg.get("wd", 0.0)) - 1e-4) < 1e-12
            and abs(float(cfg.get("momentum", 0.0)) - 0.9) < 1e-12
            and bool(cfg.get("use_joint_cl"))
            and bool(cfg.get("use_scale_cl"))
            and not bool(cfg.get("use_acf"))
            and not bool(cfg.get("use_joint_kd"))
            and not bool(cfg.get("use_scale_kd"))
        )
    return (
        abs(float(cfg.get("wd", 1.0))) < 1e-12
        and abs(float(cfg.get("momentum", 1.0))) < 1e-12
        and not bool(cfg.get("use_joint_cl"))
        and not bool(cfg.get("use_scale_cl"))
        and not bool(cfg.get("use_acf"))
    )


def _fmt_ft(record: dict[str, Any] | None, mean_key: str, std_key: str) -> str:
    if not record:
        return "—"
    mean = record.get(mean_key)
    std = record.get(std_key)
    if mean is None:
        return "—"
    if std is None:
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} ± {float(std):.4f}"


def _fmt_acc(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    dataset: str,
    methods: list[str],
    latest: dict[tuple[str, str, int, int, int, str], dict[str, Any]],
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    eval_last_n: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    client_workers: int,
) -> None:
    rows: list[dict[str, Any]] = []
    for method in methods:
        key = (dataset, method, int(num_clients), int(num_rounds), int(seed), str(ft_ratios))
        row = latest.get(key)
        rows.append({"method": method, "record": row})

    ok_rows = [r for r in rows if r["record"] and r["record"].get("status") == "ok"]
    ranked = {
        metric: sorted(
            [
                (r["method"], float(r["record"].get(metric)))
                for r in ok_rows
                if r["record"].get(metric) is not None
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        for metric in ("ft1p_mean", "ft5p_mean", "ft100p_mean", "svm_last10")
    }
    complete = len(ok_rows) == len(methods)

    lines = [
        f"# PenDigits-scale fine-tuning comparison ({dataset})",
        "",
        f"- Generated: {_now()}",
        f"- Dataset: `{dataset}`; K={num_clients}, rounds={num_rounds}, α={alpha}, seed={seed}, batch={batch_size}, local_epoch=1, workers={client_workers}",
        f"- FT protocol: frozen encoder + linear head, ratios={ft_ratios}, seeds={ft_seeds}, val_split={ft_val_split}, max_epoch=200",
        "- SVM: auxiliary last-10-rounds metric only; **Acc100% is `ft100p_mean` linear probe, never SVM**.",
        "- FedCSL: `config/configACF.yml`, `algo=fedcsl`, `wd=1e-4`, `momentum=0.9`, JointCL+ScaleCL (SCALA) on, ACF/JointKD/ScaleKD off, `w_joint=1.0`, `w_scale_local=0`, `w_scale_global=2.0`.",
        "- Comparison methods: `wd=0`, `momentum=0`; JointCL/ScaleCL/JointKD/ScaleKD/ACF all off.",
        "",
        "| Method | Kind | FT 1% | FT 5% | Acc100% (LP) | SVM last-10 (aux) | wall_s | status | log |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in rows:
        method = item["method"]
        rec = item["record"] or {}
        log = rec.get("ft_log") or rec.get("pretrain_log") or "—"
        label = f"**{method}** (+SCALA+Joint)" if method == "fedcsl" else method
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(rec.get("kind") or METHODS[method]["kind"]),
                    _fmt_ft(rec, "ft1p_mean", "ft1p_std"),
                    _fmt_ft(rec, "ft5p_mean", "ft5p_std"),
                    _fmt_ft(rec, "ft100p_mean", "ft100p_std"),
                    _fmt_acc(rec.get("svm_last10")),
                    "—" if rec.get("wall_sec") is None else f"{float(rec['wall_sec']):.1f}",
                    str(rec.get("status") or "pending"),
                    f"`{log}`" if log != "—" else "—",
                ]
            )
            + " |"
        )

    lines.extend(["", "## Best by metric", ""])
    for metric, title in (
        ("ft1p_mean", "FT 1%"),
        ("ft5p_mean", "FT 5%"),
        ("ft100p_mean", "Acc100% (LP)"),
        ("svm_last10", "SVM last-10 (aux)"),
    ):
        ranking = ranked.get(metric) or []
        if not ranking:
            lines.append(f"- {title}: —")
            continue
        top = ", ".join(f"{name} {value:.4f}" for name, value in ranking[:3])
        lines.append(f"- {title}: {top}")

    fedcsl_row = next((r["record"] for r in rows if r["method"] == "fedcsl"), None)
    lines.extend(["", "## FedCSL check", ""])
    if not fedcsl_row or fedcsl_row.get("status") != "ok":
        lines.append("- FedCSL has not completed yet or failed; do not tune SCALA/Joint weights before all runs finish.")
    else:
        for metric, title in (("ft1p_mean", "FT 1%"), ("ft5p_mean", "FT 5%"), ("ft100p_mean", "Acc100%")):
            ranking = ranked.get(metric) or []
            if not ranking:
                continue
            rank = next((i + 1 for i, (name, _) in enumerate(ranking) if name == "fedcsl"), None)
            fed_val = fedcsl_row.get(metric)
            best_name, best_val = ranking[0]
            lines.append(
                f"- {title}: FedCSL={float(fed_val):.4f}, best={best_name} {best_val:.4f}, rank={rank}/{len(ranking)}"
            )
        lines.append("- Weight tuning (SCALA vs Joint) is allowed only after all requested methods are complete.")

    summary = {
        "generated_at": _now(),
        "dataset": dataset,
        "complete": complete,
        "protocol": {
            "num_clients": int(num_clients),
            "num_rounds": int(num_rounds),
            "seed": int(seed),
            "dirichlet_alpha": float(alpha),
            "batch_size": int(batch_size),
            "eval_protocol": "svm",
            "eval_last_n_rounds": int(eval_last_n),
            "ft_ratios": str(ft_ratios),
            "ft_seeds": int(ft_seeds),
            "ft_val_split": float(ft_val_split),
            "client_workers": int(client_workers),
        },
        "methods": methods,
        "rankings": {
            metric: [{"method": name, "value": value} for name, value in ranking]
            for metric, ranking in ranked.items()
        },
        "results": {
            item["method"]: item["record"] for item in rows
        },
    }
    paths["summary_json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    paths["summary_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    if complete:
        paths["done"].write_text(f"{_now()}\n", encoding="utf-8")


def _estimate_minutes(dataset: str, methods: list[str]) -> list[tuple[str, float]]:
    table = ESTIMATE_MIN.get(dataset, {})
    defaults = {
        "fedavg": 15,
        "fedprox": 20,
        "fedbyol": 20,
        "fedu2": 22,
        "orchestra": 24,
        "fedcsl": 22,
        "scaffold": 13,
        "fedproto": 13,
        "moon": 20,
        "fedavg_sup": 14,
    }
    return [(method, float(table.get(method, defaults[method]))) for method in methods]


def _active_trainers() -> list[str]:
    found: list[str] = []
    own_pid = str(os.getpid())
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == own_pid:
            continue
        try:
            raw = (proc / "cmdline").read_bytes()
        except OSError:
            continue
        parts = [
            part.decode("utf-8", "replace")
            for part in raw.split(b"\x00")
            if part
        ]
        if not parts:
            continue
        exe_name = Path(parts[0]).name
        if not exe_name.startswith("python"):
            continue
        if any(Path(part).name == "FedCSL_All.py" for part in parts[1:]):
            cmdline = " ".join(parts)
            found.append(f"{proc.name}:{cmdline[:180]}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--num-rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-last-n-rounds", type=int, default=10)
    parser.add_argument("--ft-ratios", default="0.01,0.05,1.0")
    parser.add_argument("--ft-seeds", type=int, default=3)
    parser.add_argument("--ft-val-split", type=float, default=0.2)
    parser.add_argument("--client-workers", type=int, default=1)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--allow-active", action="store_true")
    args = parser.parse_args()

    methods = _parse_methods(args.methods)
    dataset = str(args.dataset).strip()
    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / "result" / f"{dataset.lower()}_ft_compare"
    )
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    print(
        f"===== FT comparison plan: dataset={dataset} methods={methods} "
        f"K={args.num_clients} R={args.num_rounds} alpha={args.dirichlet_alpha} "
        f"seed={args.seed} batch={args.batch_size}",
        flush=True,
    )
    print(f"===== output root: {paths['root']}", flush=True)

    estimates = _estimate_minutes(dataset, methods)
    total_min = sum(value for _, value in estimates)
    print(
        "[estimate] per method (minutes): "
        + ", ".join(f"{method}={mins:.0f}" for method, mins in estimates),
        flush=True,
    )
    print(
        f"[estimate] total ~{total_min:.0f} min ({total_min / 60.0:.1f} h) "
        "single-GPU serial; FT includes 1%/5%/100% × 3 seeds, SVM last-10.",
        flush=True,
    )
    if args.estimate_only:
        print(f"===== dry-run: jobs={len(methods)} (no training launched)", flush=True)
        return

    active = _active_trainers()
    if active and not args.allow_active:
        raise SystemExit(
            "active FedCSL_All.py process(es) found; stop them or pass --allow-active:\n"
            + "\n".join(active)
        )

    ft_config = _write_ft_config(
        paths=paths,
        dataset=dataset,
        num_clients=args.num_clients,
        seed=args.seed,
        alpha=args.dirichlet_alpha,
        batch_size=args.batch_size,
    )

    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _now(),
                "dataset": dataset,
                "methods": methods,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    latest = {} if args.force else _load_latest(paths["status"])
    try:
        for method in methods:
            key = (
                dataset,
                method,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
            )
            previous = latest.get(key)
            if previous and not args.force and _record_matches(
                previous,
                dataset=dataset,
                method=method,
                num_clients=args.num_clients,
                num_rounds=args.num_rounds,
                seed=args.seed,
                alpha=args.dirichlet_alpha,
                batch_size=args.batch_size,
                eval_last_n=args.eval_last_n_rounds,
                ft_ratios=args.ft_ratios,
                ft_seeds=args.ft_seeds,
                ft_val_split=args.ft_val_split,
                client_workers=args.client_workers,
            ):
                print(f"SKIP ok {method} ({previous.get('pretrain_log')})", flush=True)
                continue

            print(f"RUN {method}", flush=True)
            try:
                record = _run_job(
                    paths=paths,
                    dataset=dataset,
                    method=method,
                    num_clients=args.num_clients,
                    num_rounds=args.num_rounds,
                    seed=args.seed,
                    alpha=args.dirichlet_alpha,
                    batch_size=args.batch_size,
                    eval_last_n=args.eval_last_n_rounds,
                    ft_ratios=args.ft_ratios,
                    ft_seeds=args.ft_seeds,
                    ft_val_split=args.ft_val_split,
                    client_workers=args.client_workers,
                    ft_config=ft_config,
                )
            except Exception as exc:
                record = {
                    "ts": _now(),
                    "dataset": dataset,
                    "method": method,
                    "kind": METHODS[method]["kind"],
                    "k": int(args.num_clients),
                    "rounds": int(args.num_rounds),
                    "seed": int(args.seed),
                    "alpha": float(args.dirichlet_alpha),
                    "batch_size": int(args.batch_size),
                    "eval_last_n": int(args.eval_last_n_rounds),
                    "ft_ratios": str(args.ft_ratios),
                    "ft_seeds": int(args.ft_seeds),
                    "ft_val_split": float(args.ft_val_split),
                    "client_workers": int(args.client_workers),
                    "status": "fail",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            _append_status(paths["status"], record)
            latest[key] = record
            _write_summary(
                paths=paths,
                dataset=dataset,
                methods=methods,
                latest=latest,
                num_clients=args.num_clients,
                num_rounds=args.num_rounds,
                seed=args.seed,
                alpha=args.dirichlet_alpha,
                batch_size=args.batch_size,
                eval_last_n=args.eval_last_n_rounds,
                ft_ratios=args.ft_ratios,
                ft_seeds=args.ft_seeds,
                ft_val_split=args.ft_val_split,
                client_workers=args.client_workers,
            )
            print(
                f"DONE {method} status={record.get('status')} "
                f"ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
                f"ft100={record.get('ft100p_mean')} svm_last10={record.get('svm_last10')} "
                f"wall={record.get('wall_sec')}s error={record.get('error')}",
                flush=True,
            )
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    ok_count = sum(
        1
        for method in methods
        if latest.get(
            (
                dataset,
                method,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
            )
        )
        and latest[
            (
                dataset,
                method,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
            )
        ].get("status")
        == "ok"
    )
    print(
        f"===== summary: {paths['summary_md']} "
        f"(ok={ok_count}/{len(methods)}, complete={ok_count == len(methods)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
