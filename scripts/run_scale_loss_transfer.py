#!/usr/bin/env python3
"""Run paired baseline vs +ScaleCL transfer experiments under an isolated root."""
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
PY = os.environ.get("PY_BIN", sys.executable)
OUT_DEFAULT = ROOT / "result" / "scale_loss_transfer"
GPU_TURN_LOCK = Path(
    os.environ.get(
        "FEDCSL_GPU_TURN_LOCK",
        str(ROOT / "result" / "queue_state" / "prune_baseline_ablation.lock"),
    )
)

METHODS: dict[str, dict[str, Any]] = {
    "fedavg": {"algo": "fedavg", "config": "config/configAVG.yml", "kind": "main"},
    "fedprox": {"algo": "fedprox", "config": "config/configFedProx.yml", "kind": "main"},
    "fedbyol": {"algo": "byol", "config": "config/configBYOL.yml", "kind": "ssl"},
    "fedu2": {"algo": "fedu2", "config": "config/configFedU2.yml", "kind": "ssl"},
    "orchestra": {"algo": "orchestra", "config": "config/configOrchestra.yml", "kind": "ssl"},
    "fedcsl": {"algo": "fedcsl", "config": "config/uea30_fedcsl_tuned/LSST.yml", "kind": "main"},
    "scaffold": {"algo": "scaffold", "config": "config/configSCAFFOLD.yml", "kind": "flbench"},
    "fedproto": {"algo": "fedproto", "config": "config/configFedProto.yml", "kind": "flbench"},
    "moon": {"algo": "moon", "config": "config/configMOON.yml", "kind": "main"},
    "fedavg_sup": {"algo": "fedavg_sup", "config": "config/configAVG.yml", "kind": "flbench"},
}

CORE_METHODS = ["fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"]
EXTRA_METHODS = ["scaffold", "fedproto", "moon", "fedavg_sup"]
DEFAULT_METHODS = [*CORE_METHODS, *EXTRA_METHODS]

TESTACC_RE = re.compile(r"testACC:([0-9.eE+-]+)")
CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
SSL_RE = re.compile(r"\btest_acc=([0-9.eE+-]+)")
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?subset_sizes=(?P<sizes>[0-9.:,]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sanitize(value: str) -> str:
    text = str(value or "run").strip()
    for ch in "/\\\x00":
        text = text.replace(ch, "_")
    return text or "run"


def _pid_matches(pid: int, needle: str) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", "replace"
        )
    except OSError:
        return False
    return needle in raw


def _wait_for_gpu_turn_lock(poll_sec: int = 15) -> None:
    """Hold off jobs whose launcher should yield to an external GPU turn."""
    last_log = 0.0
    while True:
        if not GPU_TURN_LOCK.is_file():
            return
        try:
            owner = int(GPU_TURN_LOCK.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            owner = -1
        if not _pid_matches(owner, "run_prune_baseline_ablation.py"):
            try:
                GPU_TURN_LOCK.unlink()
            except OSError:
                pass
            return
        now = time.monotonic()
        if now - last_log >= 60.0:
            try:
                lock_label = GPU_TURN_LOCK.relative_to(ROOT).as_posix()
            except ValueError:
                lock_label = str(GPU_TURN_LOCK)
            print(
                f"[gpu-turn] waiting for prune ablation process PID {owner} "
                f"({lock_label})",
                flush=True,
            )
            last_log = now
        time.sleep(max(1, int(poll_sec)))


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
        "summary_dir": out_dir / "datasets",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in (
        "root", "configs", "logs", "result", "checkpoints", "resume", "stripped", "summary_dir"
    ):
        paths[key].mkdir(parents=True, exist_ok=True)


def _parse_methods(raw: str) -> list[str]:
    if not raw.strip():
        return list(DEFAULT_METHODS)
    names = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        raise SystemExit(f"unknown methods: {', '.join(unknown)}")
    return names


def _parse_variants(raw: str) -> list[str]:
    names = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not names:
        names = ["baseline", "scalecl"]
    invalid = [name for name in names if name not in {"baseline", "scalecl"}]
    if invalid:
        raise SystemExit(f"unknown variants: {', '.join(invalid)}")
    return names


def _parse_scale_weights(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    weights = [float(item.strip()) for item in text.split(",") if item.strip()]
    if any(weight < 0.0 for weight in weights):
        raise SystemExit("scale weights must be non-negative")
    return weights


def _method_config_path(
    method: str,
    dataset: str,
    config_override: str | Path | None = None,
) -> Path:
    if config_override is not None:
        path = Path(config_override)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise SystemExit(f"config not found: {path}")
        return path
    if method == "fedcsl":
        for candidate in (
            ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml",
            ROOT / "config" / "har_sleepedf_tuned" / f"{dataset}.yml",
        ):
            if candidate.is_file():
                return candidate
        return ROOT / "config" / "configUEA30Hetero.yml"
    return ROOT / METHODS[method]["config"]


def _write_config(
    *,
    paths: dict[str, Path],
    method: str,
    variant: str,
    dataset: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    description: str,
    transfer_weight: float,
    transfer_reduction: str,
    transfer_temperature: float,
    transfer_normalize_full: bool = True,
    transfer_scale_weights: list[float] | None = None,
    transfer_symmetric: bool = False,
    transfer_replace_existing: bool = True,
    config_override: str | Path | None = None,
) -> Path:
    source = _method_config_path(method, dataset, config_override)
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")) or {})
    algo = METHODS[method]["algo"]
    cfg["dataset"] = dataset
    cfg["algo"] = algo
    cfg.setdefault("model", {}).setdefault("params", {})["batch_size"] = int(batch_size)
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
    cfg["description"] = description

    ablation = cfg.setdefault("ablation", {})
    ablation["UseACF"] = False
    ablation["UseJointKD"] = False
    ablation["UseScaleKD"] = False

    if variant == "scalecl":
        cfg["scale_transfer"] = {
            "enabled": True,
            "weight": float(transfer_weight),
            "reduction": str(transfer_reduction),
            "temperature": float(transfer_temperature),
            "normalize_full": bool(transfer_normalize_full),
            "scale_weights": None if transfer_scale_weights is None else [float(w) for w in transfer_scale_weights],
            "symmetric": bool(transfer_symmetric),
            "replace_existing": bool(transfer_replace_existing),
        }
        if transfer_replace_existing:
            for key in ("UseJointCL", "UseJointKD", "UseScaleCL", "UseScaleKD"):
                ablation[key] = False
    else:
        cfg.pop("scale_transfer", None)

    filename = f"cfg_{method}_{variant}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}.yml"
    out_path = paths["configs"] / filename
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
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - started


def _parse_log(text: str) -> dict[str, Any]:
    accs = [float(match.group(1)) for match in TESTACC_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(2)) for match in CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(1)) for match in SSL_RE.finditer(text)]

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
    subset_sizes: dict[str, int] = {}
    sampling_match = FT_SAMPLING_RE.search(text)
    if sampling_match:
        sampling_mode = sampling_match.group("mode")
        for part in sampling_match.group("sizes").split(","):
            if ":" not in part:
                continue
            ratio_text, size_text = part.split(":", 1)
            try:
                subset_sizes[str(float(ratio_text))] = int(size_text)
            except ValueError:
                continue
    return {
        "svm_last": accs[-1] if accs else None,
        "svm_last10": statistics.mean(accs[-10:]) if accs else None,
        "n_svm": len(accs),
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
        "ft_subset_sizes": subset_sizes or None,
    }


def _ft_sampling_collapsed(record: dict[str, Any] | None) -> bool:
    if not record or record.get("ft_sampling_mode") is not None:
        return False
    ft1 = record.get("ft1p_seeds")
    ft5 = record.get("ft5p_seeds")
    if not isinstance(ft1, list) or not isinstance(ft5, list) or not ft1 or len(ft1) != len(ft5):
        return False
    if record.get("ft1p_mean") != record.get("ft5p_mean"):
        return False
    if record.get("ft1p_std") != record.get("ft5p_std"):
        return False
    return all(abs(float(a) - float(b)) <= 1e-12 for a, b in zip(ft1, ft5))


def _expected_svm_count(num_rounds: int, eval_last_n: int) -> int:
    if eval_last_n <= 0:
        return 1
    return max(1, min(int(num_rounds), int(eval_last_n)))


def _missing_requested_ft(record: dict[str, Any], ft_ratios: str) -> list[str]:
    requested: list[float] = []
    for part in str(ft_ratios).split(","):
        text = part.strip()
        if text:
            requested.append(round(float(text), 4))
    missing: list[str] = []
    for ratio in requested:
        if ratio == 0.01 and record.get("ft1p_mean") is None:
            missing.append("1%")
        elif ratio == 0.05 and record.get("ft5p_mean") is None:
            missing.append("5%")
        elif ratio == 1.0 and record.get("ft100p_mean") is None:
            missing.append("100%")
    return missing


def _find_checkpoint(
    checkpoint_root: Path,
    dataset: str,
    description: str,
    min_mtime: float,
) -> Path | None:
    folder = checkpoint_root / dataset
    if not folder.is_dir():
        return None
    pattern = f"*{_sanitize(description)}*_model.pt"
    candidates = [
        path
        for path in folder.glob(pattern)
        if path.is_file()
        and "final_round" not in path.name
        and path.stat().st_mtime >= min_mtime - 2.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _run_standalone_ft(
    *,
    paths: dict[str, Path],
    dataset: str,
    method: str,
    variant: str,
    description: str,
    checkpoint: Path,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    client_workers: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    tag: str = "",
    capacity_csv: Path | None = None,
    capacity_arch_plug: bool = False,
    extra_args: list[str] | None = None,
) -> tuple[int, float, Path, Path, dict[str, Any]]:
    suffix = f"_{_sanitize(tag)}" if tag else ""
    stripped = paths["stripped"] / f"{method}_{variant}_{dataset}{suffix}.pt"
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
    ft_log = paths["logs"] / f"ft_{method}_{variant}_{dataset}{suffix}.log"
    if strip_proc.returncode != 0:
        return strip_proc.returncode, 0.0, checkpoint, ft_log, {}

    ft_config = _method_config_path("fedcsl", dataset)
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
        "--ft-ratios",
        str(ft_ratios),
        "--ft-seeds",
        str(ft_seeds),
        "--ft-val-split",
        str(ft_val_split),
        "--description",
        f"{description}_ft",
    ]
    if capacity_csv is not None:
        ft_cmd.extend(["--capacity-csv", str(capacity_csv)])
        if capacity_arch_plug:
            ft_cmd.append("--capacity-arch-plug")
    if extra_args:
        ft_cmd.extend(str(arg) for arg in extra_args)
    rc, wall = _run_cmd(ft_cmd, ft_log, paths)
    stats = _parse_log(ft_log.read_text(encoding="utf-8", errors="replace"))
    return rc, wall, stripped, ft_log, stats


def _run_job(
    *,
    paths: dict[str, Path],
    dataset: str,
    method: str,
    variant: str,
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
    transfer_weight: float,
    transfer_reduction: str,
    transfer_temperature: float,
    transfer_normalize_full: bool = True,
    transfer_scale_weights: list[float] | None = None,
    transfer_symmetric: bool = False,
    transfer_replace_existing: bool = True,
    tag: str = "",
    force: bool = False,
    capacity_csv: Path | None = None,
    capacity_arch_plug: bool = False,
    respect_gpu_lock: bool = True,
    extra_args: list[str] | None = None,
    config_override: str | Path | None = None,
) -> dict[str, Any]:
    if respect_gpu_lock:
        _wait_for_gpu_turn_lock()
    spec = METHODS[method]
    algo = spec["algo"]
    kind = spec["kind"]
    effective_extra_args = [str(item) for item in (extra_args or [])]
    if algo == "fedavg" and "--sync-global-each-round" not in effective_extra_args:
        effective_extra_args.append("--sync-global-each-round")
    suffix = f"_{_sanitize(tag)}" if tag else ""
    desc = f"slt_{method}_{variant}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}{suffix}"
    config_path = _write_config(
        paths=paths,
        method=method,
        variant=variant,
        dataset=dataset,
        num_clients=num_clients,
        num_rounds=num_rounds,
        seed=seed,
        alpha=alpha,
        batch_size=batch_size,
        description=desc,
        transfer_weight=transfer_weight,
        transfer_reduction=transfer_reduction,
        transfer_temperature=transfer_temperature,
        transfer_normalize_full=transfer_normalize_full,
        transfer_scale_weights=transfer_scale_weights,
        transfer_symmetric=transfer_symmetric,
        transfer_replace_existing=transfer_replace_existing,
        config_override=config_override,
    )

    pretrain_log = paths["logs"] / f"pretrain_{method}_{variant}_{dataset}{suffix}.log"
    if force and pretrain_log.exists():
        pretrain_log.unlink()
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
        "--seed",
        str(seed),
        "--dirichlet-alpha",
        str(alpha),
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
        desc,
    ]
    if variant == "scalecl":
        cmd.extend(
            [
                "--enable-scale-cl-transfer",
                "--scale-transfer-weight",
                str(transfer_weight),
                "--scale-transfer-reduction",
                str(transfer_reduction),
                "--scale-transfer-temperature",
                str(transfer_temperature),
            ]
        )
        if transfer_symmetric:
            cmd.append("--scale-transfer-symmetric")
        if not transfer_replace_existing:
            cmd.append("--scale-transfer-coexist")
        if not transfer_normalize_full:
            cmd.append("--no-scale-transfer-normalize-full")
        if transfer_scale_weights is not None:
            cmd.extend(
                [
                    "--scale-transfer-scale-weights",
                    ",".join(str(float(w)) for w in transfer_scale_weights),
                ]
            )
    if capacity_csv is not None:
        cmd.extend(["--capacity-csv", str(capacity_csv)])
        if capacity_arch_plug:
            cmd.append("--capacity-arch-plug")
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
    if effective_extra_args:
        cmd.extend(effective_extra_args)

    pretrain_started = time.time()
    rc, wall = _run_cmd(cmd, pretrain_log, paths)
    stats = _parse_log(pretrain_log.read_text(encoding="utf-8", errors="replace"))
    checkpoint: Path | None = None
    stripped: Path | None = None
    ft_log: Path | None = pretrain_log if kind == "main" else None
    ft_mode = "in_process" if kind == "main" else "strip+standalone"
    error = None

    if rc == 0 and kind in {"ssl", "flbench"}:
        checkpoint = _find_checkpoint(paths["checkpoints"], dataset, desc, pretrain_started)
        if checkpoint is None:
            error = "missing_checkpoint"
        else:
            ft_rc, ft_wall, stripped, ft_log, ft_stats = _run_standalone_ft(
                paths=paths,
                dataset=dataset,
                method=method,
                variant=variant,
                description=desc,
                checkpoint=checkpoint,
                num_clients=num_clients,
                num_rounds=num_rounds,
                seed=seed,
                alpha=alpha,
                batch_size=batch_size,
                client_workers=client_workers,
                ft_ratios=ft_ratios,
                ft_seeds=ft_seeds,
                ft_val_split=ft_val_split,
                tag=tag,
                capacity_csv=capacity_csv,
                capacity_arch_plug=capacity_arch_plug,
                extra_args=effective_extra_args,
            )
            wall += ft_wall
            rc = ft_rc if ft_rc != 0 else rc
            if ft_rc == 0:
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
                    "ft_subset_sizes",
                ):
                    stats[key] = ft_stats.get(key)
            else:
                error = f"ft_rc={ft_rc}"

    expected_svm = _expected_svm_count(num_rounds, eval_last_n)
    if error is None:
        if rc != 0:
            error = f"rc={rc}"
        elif stats.get("svm_last10") is None:
            error = "missing_svm_acc"
        elif int(stats.get("n_svm") or 0) < expected_svm:
            error = f"incomplete_svm_evals:{stats.get('n_svm')}/{expected_svm}"
        else:
            missing_ft = _missing_requested_ft(stats, ft_ratios)
            if missing_ft:
                error = f"missing_ft_results:{','.join(missing_ft)}"

    record = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "algo": algo,
        "variant": variant,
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
        "ft_mode": ft_mode,
        "status": "ok" if error is None else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "description": desc,
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "pretrain_log": str(pretrain_log.relative_to(ROOT)).replace("\\", "/"),
        "ft_log": (
            None
            if ft_log is None
            else str(ft_log.relative_to(ROOT)).replace("\\", "/")
        ),
        "checkpoint": (
            None if checkpoint is None else str(checkpoint.relative_to(ROOT)).replace("\\", "/")
        ),
        "stripped": (
            None if stripped is None else str(stripped.relative_to(ROOT)).replace("\\", "/")
        ),
        "scale_transfer": (
            {
                "enabled": True,
                "weight": float(transfer_weight),
                "reduction": transfer_reduction,
                "temperature": float(transfer_temperature),
                "normalize_full": bool(transfer_normalize_full),
                "scale_weights": (
                    None
                    if transfer_scale_weights is None
                    else [float(w) for w in transfer_scale_weights]
                ),
                "symmetric": bool(transfer_symmetric),
                "replace_existing": bool(transfer_replace_existing),
            }
            if variant == "scalecl"
            else {"enabled": False}
        ),
        **stats,
        "error": error,
    }
    if effective_extra_args:
        record["extra_args"] = effective_extra_args
    if capacity_csv is not None:
        csv_path = Path(capacity_csv)
        try:
            csv_label = csv_path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            csv_label = str(csv_path)
        record["capacity_csv"] = csv_label
        record["capacity_arch_plug"] = bool(capacity_arch_plug)
    return record


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_latest_status(path: Path) -> dict[tuple, dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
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
            record.get("dataset"),
            record.get("method"),
            record.get("variant"),
            record.get("k"),
            record.get("rounds"),
            record.get("seed"),
        )
        latest[key] = record
    return latest


def _transfer_params_from_record(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not record:
        return None
    cfg = record.get("scale_transfer") or {}
    if not cfg.get("enabled", False):
        return None
    raw_weights = cfg.get("scale_weights")
    return {
        "weight": float(cfg.get("weight", 0.2)),
        "reduction": str(cfg.get("reduction", "mean")),
        "temperature": float(cfg.get("temperature", 0.1)),
        "normalize_full": bool(cfg.get("normalize_full", True)),
        "scale_weights": (
            None if raw_weights is None else [float(w) for w in raw_weights]
        ),
        "symmetric": bool(cfg.get("symmetric", False)),
        "replace_existing": bool(cfg.get("replace_existing", True)),
    }


def _transfer_params_match(
    record: dict[str, Any] | None,
    *,
    weight: float,
    reduction: str,
    temperature: float,
    normalize_full: bool,
    scale_weights: list[float] | None,
    symmetric: bool,
    replace_existing: bool = True,
) -> bool:
    previous = _transfer_params_from_record(record)
    current = {
        "weight": float(weight),
        "reduction": str(reduction),
        "temperature": float(temperature),
        "normalize_full": bool(normalize_full),
        "scale_weights": None if scale_weights is None else [float(w) for w in scale_weights],
        "symmetric": bool(symmetric),
        "replace_existing": bool(replace_existing),
    }
    return previous == current


def _delta(after: Any, before: Any) -> float | None:
    if after is None or before is None:
        return None
    return round(float(after) - float(before), 6)


def _fmt_acc(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def _fmt_ft(mean: Any, std: Any) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} ± {float(std):.4f}"


def _fmt_delta(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):+.4f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    dataset: str,
    methods: list[str],
    variants: list[str],
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    eval_last_n: int,
    ft_ratios: str,
    ft_seeds: int,
    ft_val_split: float,
    transfer_weight: float,
    transfer_reduction: str,
    transfer_temperature: float,
    transfer_normalize_full: bool = True,
    transfer_scale_weights: list[float] | None = None,
    transfer_symmetric: bool = False,
    transfer_replace_existing: bool = True,
) -> None:
    latest = _load_latest_status(paths["status"])
    protocol_keys = [
        key
        for key in latest
        if len(key) >= 6
        and key[0] == dataset
        and key[3] == int(num_clients)
        and key[4] == int(num_rounds)
        and key[5] == int(seed)
    ]
    methods = list(methods) + sorted(
        {key[1] for key in protocol_keys if key[1] not in methods}
    )
    variants = list(variants) + sorted(
        {key[2] for key in protocol_keys if key[2] not in variants}
    )
    results: dict[str, dict[str, Any]] = {}
    failed: list[dict[str, Any]] = []
    for method in methods:
        pair: dict[str, Any] = {}
        for variant in variants:
            key = (dataset, method, variant, int(num_clients), int(num_rounds), int(seed))
            record = latest.get(key)
            pair[variant] = record
            if record is not None and record.get("status") != "ok":
                failed.append(
                    {
                        "method": method,
                        "variant": variant,
                        "error": record.get("error"),
                        "pretrain_log": record.get("pretrain_log"),
                        "ft_log": record.get("ft_log"),
                    }
                )
        baseline = pair.get("baseline") or {}
        scalecl = pair.get("scalecl") or {}
        pair["delta"] = {
            "svm_last10": _delta(scalecl.get("svm_last10"), baseline.get("svm_last10")),
            "ft1p_mean": _delta(scalecl.get("ft1p_mean"), baseline.get("ft1p_mean")),
            "ft5p_mean": _delta(scalecl.get("ft5p_mean"), baseline.get("ft5p_mean")),
            "ft100p_mean": _delta(scalecl.get("ft100p_mean"), baseline.get("ft100p_mean")),
        }
        results[method] = pair

    summary = {
        "generated_at": _now(),
        "dataset": dataset,
        "protocol": {
            "num_clients": int(num_clients),
            "num_rounds": int(num_rounds),
            "seed": int(seed),
            "dirichlet_alpha": float(alpha),
            "batch_size": int(batch_size),
            "eval_protocol": "svm",
            "eval_last_n_rounds": int(eval_last_n),
            "eval_skip_round0": True,
            "ft_ratios": str(ft_ratios),
            "ft_seeds": int(ft_seeds),
            "ft_val_split": float(ft_val_split),
        },
        "scale_transfer": {
            "enabled_for_variant": "scalecl",
            "weight": float(transfer_weight),
            "reduction": transfer_reduction,
            "temperature": float(transfer_temperature),
            "normalize_full": bool(transfer_normalize_full),
            "scale_weights": (
                None
                if transfer_scale_weights is None
                else [float(w) for w in transfer_scale_weights]
            ),
            "symmetric": bool(transfer_symmetric),
            "replace_existing": bool(transfer_replace_existing),
            "kd": False,
        },
        "notes": [
            "Baseline configs are unchanged; FedCSL uses the dataset-matched tuned config when available.",
            (
                "+ScaleCL disables joint/scale CL+KD switches and adds generic per-scale InfoNCE only (no KD)."
                if transfer_replace_existing
                else "+ScaleCL keeps existing joint/scale losses and adds generic per-scale InfoNCE on top (no KD)."
            ),
            "All +ScaleCL runs compare a frozen global encoder teacher with the local online encoder.",
            "Main-path methods run FT in-process on the final-round global model.",
            "SSL and FL-bench methods use strip_ssl_ckpt.py plus standalone frozen-encoder FT.",
        ],
        "results": results,
        "failed": failed,
    }
    summary_json_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    paths["summary_json"].write_text(summary_json_text, encoding="utf-8")
    dataset_slug = _sanitize(dataset)
    (paths["summary_dir"] / f"{dataset_slug}.json").write_text(
        summary_json_text, encoding="utf-8"
    )

    lines = [
        f"# ScaleCL transfer summary ({dataset})",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Protocol: K={num_clients}, rounds={num_rounds}, α={alpha}, seed={seed}, batch={batch_size}, SVM last-{eval_last_n}, FT ratios={ft_ratios} ({ft_seeds} seeds, val_split={ft_val_split})",
        f"- ScaleCL: weight={transfer_weight}, reduction={transfer_reduction}, temperature={transfer_temperature}, "
        f"normalize_full={str(bool(transfer_normalize_full)).lower()}, symmetric={str(bool(transfer_symmetric)).lower()}, "
        f"scale_weights={transfer_scale_weights}, replace_existing={str(bool(transfer_replace_existing)).lower()}, KD=False",
        "",
        "| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% | Baseline FT 100% | +ScaleCL FT 100% | ΔFT 100% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        pair = results.get(method, {})
        baseline = pair.get("baseline") or {}
        scalecl = pair.get("scalecl") or {}
        delta = pair.get("delta") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    method,
                    _fmt_acc(baseline.get("svm_last10")),
                    _fmt_acc(scalecl.get("svm_last10")),
                    _fmt_delta(delta.get("svm_last10")),
                    _fmt_ft(baseline.get("ft1p_mean"), baseline.get("ft1p_std")),
                    _fmt_ft(scalecl.get("ft1p_mean"), scalecl.get("ft1p_std")),
                    _fmt_delta(delta.get("ft1p_mean")),
                    _fmt_ft(baseline.get("ft5p_mean"), baseline.get("ft5p_std")),
                    _fmt_ft(scalecl.get("ft5p_mean"), scalecl.get("ft5p_std")),
                    _fmt_delta(delta.get("ft5p_mean")),
                    _fmt_ft(baseline.get("ft100p_mean"), baseline.get("ft100p_std")),
                    _fmt_ft(scalecl.get("ft100p_mean"), scalecl.get("ft100p_std")),
                    _fmt_delta(delta.get("ft100p_mean")),
                ]
            )
            + " |"
        )
    if failed:
        lines.extend(["", "## Failed jobs", ""])
        for item in failed:
            lines.append(
                f"- `{item['method']}` / `{item['variant']}`: {item.get('error')} "
                f"({item.get('pretrain_log')})"
            )
    lines.append("")
    summary_md_text = "\n".join(lines)
    paths["summary_md"].write_text(summary_md_text, encoding="utf-8")
    (paths["summary_dir"] / f"{dataset_slug}.md").write_text(
        summary_md_text, encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="LSST")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--variants", default="baseline,scalecl")
    parser.add_argument("--num-clients", type=int, default=50)
    parser.add_argument("--num-rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-last-n-rounds", type=int, default=10)
    parser.add_argument("--ft-ratios", default="0.01,0.05")
    parser.add_argument("--ft-seeds", type=int, default=3)
    parser.add_argument("--ft-val-split", type=float, default=0.2)
    parser.add_argument("--client-workers", type=int, default=2)
    parser.add_argument("--scale-transfer-weight", type=float, default=0.2)
    parser.add_argument("--scale-transfer-reduction", default="mean", choices=["mean", "sum"])
    parser.add_argument("--scale-transfer-temperature", type=float, default=0.1)
    parser.add_argument("--scale-transfer-symmetric", action="store_true", default=False)
    parser.add_argument("--scale-transfer-scale-weights", default=None,
                        help="Comma-separated non-negative weights per scale; use none for uniform")
    parser.add_argument("--no-scale-transfer-normalize-full", dest="scale_transfer_normalize_full",
                        action="store_false", default=True)
    parser.add_argument("--scale-transfer-coexist", action="store_true", default=False,
                        help="Keep existing joint/scale losses and add scale transfer on top")
    parser.add_argument("--extra-arg", dest="extra_args", action="append", default=None,
                        help="Extra CLI argument forwarded to FedCSL_All.py (repeatable)")
    parser.add_argument("--config", default=None,
                        help="Optional base config template overriding the method default")
    parser.add_argument("--tag", default="")
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    methods = _parse_methods(args.methods)
    variants = _parse_variants(args.variants)
    scale_weights = _parse_scale_weights(args.scale_transfer_scale_weights)
    transfer_replace_existing = not args.scale_transfer_coexist
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    print(
        f"===== scale transfer plan: dataset={args.dataset} methods={methods} "
        f"variants={variants} K={args.num_clients} R={args.num_rounds} seed={args.seed}",
        flush=True,
    )
    print(f"===== output root: {paths['root']}", flush=True)
    if args.estimate_only:
        print(f"jobs={len(methods) * len(variants)}", flush=True)
        return

    latest = {} if args.force else _load_latest_status(paths["status"])
    for method in methods:
        for variant in variants:
            key = (args.dataset, method, variant, int(args.num_clients), int(args.num_rounds), int(args.seed))
            previous = latest.get(key)
            can_skip = previous is not None and previous.get("status") == "ok" and not args.force
            if can_skip and _ft_sampling_collapsed(previous):
                can_skip = False
            if can_skip and variant == "scalecl":
                can_skip = _transfer_params_match(
                    previous,
                    weight=args.scale_transfer_weight,
                    reduction=args.scale_transfer_reduction,
                    temperature=args.scale_transfer_temperature,
                    normalize_full=args.scale_transfer_normalize_full,
                    scale_weights=scale_weights,
                    symmetric=args.scale_transfer_symmetric,
                    replace_existing=transfer_replace_existing,
                )
            if can_skip:
                previous_extra = [str(item) for item in (previous.get("extra_args") or [])]
                current_extra = [str(item) for item in (args.extra_args or [])]
                if (
                    METHODS[method]["algo"] == "fedavg"
                    and "--sync-global-each-round" not in current_extra
                ):
                    current_extra.append("--sync-global-each-round")
                if previous_extra != current_extra:
                    can_skip = False
            if can_skip:
                print(f"SKIP ok {method}/{variant} ({previous.get('pretrain_log')})", flush=True)
                continue
            print(f"RUN {method}/{variant}", flush=True)
            try:
                record = _run_job(
                    paths=paths,
                    dataset=args.dataset,
                    method=method,
                    variant=variant,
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
                    transfer_weight=args.scale_transfer_weight,
                    transfer_reduction=args.scale_transfer_reduction,
                    transfer_temperature=args.scale_transfer_temperature,
                    transfer_normalize_full=args.scale_transfer_normalize_full,
                    transfer_scale_weights=scale_weights,
                    transfer_symmetric=args.scale_transfer_symmetric,
                    transfer_replace_existing=transfer_replace_existing,
                    tag=args.tag,
                    force=args.force,
                    extra_args=args.extra_args,
                    config_override=args.config,
                )
            except Exception as exc:
                record = {
                    "ts": _now(),
                    "dataset": args.dataset,
                    "method": method,
                    "variant": variant,
                    "k": int(args.num_clients),
                    "rounds": int(args.num_rounds),
                    "seed": int(args.seed),
                    "status": "fail",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            _append_status(paths["status"], record)
            latest[key] = record
            _write_summary(
                paths=paths,
                dataset=args.dataset,
                methods=methods,
                variants=variants,
                num_clients=args.num_clients,
                num_rounds=args.num_rounds,
                seed=args.seed,
                alpha=args.dirichlet_alpha,
                batch_size=args.batch_size,
                eval_last_n=args.eval_last_n_rounds,
                ft_ratios=args.ft_ratios,
                ft_seeds=args.ft_seeds,
                ft_val_split=args.ft_val_split,
                transfer_weight=args.scale_transfer_weight,
                transfer_reduction=args.scale_transfer_reduction,
                transfer_temperature=args.scale_transfer_temperature,
                transfer_normalize_full=args.scale_transfer_normalize_full,
                transfer_scale_weights=scale_weights,
                transfer_symmetric=args.scale_transfer_symmetric,
                transfer_replace_existing=transfer_replace_existing,
            )
            print(
                f"DONE {method}/{variant} status={record.get('status')} "
                f"svm_last10={record.get('svm_last10')} n_svm={record.get('n_svm')} "
                f"ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
                f"wall={record.get('wall_sec')}s error={record.get('error')}",
                flush=True,
            )

    print(f"===== summary: {paths['summary_md']}", flush=True)


if __name__ == "__main__":
    main()
