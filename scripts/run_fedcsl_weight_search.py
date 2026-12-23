#!/usr/bin/env python3
"""Search FedCSL SCALA (scale-global) and Joint weights after a full FT comparison.

Fixed protocol:
  config/configACF.yml, algo=fedcsl, wd=1e-4, momentum=0.9
  JointCL + ScaleCL on; ACF/JointKD/ScaleKD off; loss_scale_local_weight=0
  K=10, 20 rounds, alpha=0.1, seed=42, frozen-encoder linear-probe FT 1%/5%/100%.

Only loss_joint_weight (w_j) and loss_scale_global_weight (w_sg) vary. Output is
isolated under result/<dataset>_fedcsl_weight_search/.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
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
DEFAULT_CELLS = (
    (0.5, 0.02),
    (0.5, 0.1),
    (0.5, 0.5),
    (0.25, 0.1),
    (1.0, 0.1),
    (0.25, 0.5),
)
ESTIMATE_MIN = {
    "PenDigits": 17.0,
    "SpokenArabicDigits": 34.0,
    "SleepEDF": 22.0,
}


def _tag(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def _parse_cells(raw: str | None) -> list[tuple[float, float]]:
    if not raw:
        return list(DEFAULT_CELLS)
    cells: list[tuple[float, float]] = []
    for item in str(raw).split(","):
        text = item.strip()
        if not text:
            continue
        if ":" not in text:
            raise SystemExit(f"bad cell {text!r}; expected w_j:w_sg")
        wj_text, wsg_text = text.split(":", 1)
        wj = float(wj_text)
        wsg = float(wsg_text)
        if wj < 0.0 or wsg < 0.0:
            raise SystemExit("weights must be non-negative")
        cells.append((wj, wsg))
    if not cells:
        raise SystemExit("empty cell grid")
    return cells


def _paths(out_dir: Path) -> dict[str, Path]:
    return {
        "root": out_dir,
        "configs": out_dir / "configs",
        "logs": out_dir / "logs",
        "result": out_dir / "result",
        "checkpoints": out_dir / "checkpoints",
        "resume": out_dir / "resume",
        "status": out_dir / "status.jsonl",
        "summary_md": out_dir / "summary.md",
        "summary_json": out_dir / "summary.json",
        "done": out_dir / "DONE",
        "running": out_dir / "RUNNING",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in ("root", "configs", "logs", "result", "checkpoints", "resume"):
        paths[key].mkdir(parents=True, exist_ok=True)


def _resolve_source_config(raw: str | Path | None) -> Path:
    path = SOURCE_CONFIG if raw is None else Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise SystemExit(f"config not found: {path}")
    return path


def _resolved_source_defaults(
    source_config: Path,
    scale_local_weight: float | None,
    linear_probe_max_epoch: int | None,
) -> tuple[float, int]:
    cfg = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    params = cfg.setdefault("model", {}).setdefault("params", {})
    wd = float(params.get("wd", -1.0))
    momentum = float(params.get("momentum", -1.0))
    if abs(wd - 1e-4) > 1e-12 or abs(momentum - 0.9) > 1e-12:
        raise SystemExit(
            "FedCSL weight search requires source config wd=1e-4 momentum=0.9; "
            f"got wd={wd} momentum={momentum}"
        )
    scale_local = (
        float(scale_local_weight)
        if scale_local_weight is not None
        else float(params.get("loss_scale_local_weight", 0.0))
    )
    lp = cfg.setdefault("evaluation", {}).setdefault("linear_probe", {})
    max_epoch = (
        int(linear_probe_max_epoch)
        if linear_probe_max_epoch is not None
        else int(lp.get("max_epoch", 200))
    )
    return scale_local, max_epoch


def _write_config(
    *,
    paths: dict[str, Path],
    source_config: Path,
    dataset: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    description: str,
    w_j: float,
    w_sg: float,
    scale_local_weight: float | None,
    linear_probe_max_epoch: int | None,
) -> tuple[Path, dict[str, Any]]:
    cfg = copy.deepcopy(yaml.safe_load(source_config.read_text(encoding="utf-8")) or {})
    cfg["dataset"] = dataset
    cfg["algo"] = "fedcsl"
    cfg["description"] = description
    params = cfg.setdefault("model", {}).setdefault("params", {})
    resolved_scale_local, resolved_max_epoch = _resolved_source_defaults(
        source_config, scale_local_weight, linear_probe_max_epoch
    )
    params["batch_size"] = int(batch_size)
    params["wd"] = 0.0001
    params["momentum"] = 0.9
    params["loss_base_weight"] = 1.0
    params["loss_joint_weight"] = float(w_j)
    params["loss_scale_local_weight"] = float(resolved_scale_local)
    params["loss_scale_global_weight"] = float(w_sg)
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
    evaluation.setdefault("linear_probe", {})["max_epoch"] = int(resolved_max_epoch)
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
    ablation["UseJointCL"] = True
    ablation["UseScaleCL"] = True
    cfg.pop("scale_transfer", None)

    out_path = paths["configs"] / (
        f"cfg_fedcsl_{dataset}_k{num_clients}_r{num_rounds}_s{seed}"
        f"_wj{_tag(w_j)}_wsg{_tag(w_sg)}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "source_config": base._rel_or_abs(source_config),
        "config": base._rel_or_abs(out_path),
        "algo": "fedcsl",
        "wd": 0.0001,
        "momentum": 0.9,
        "use_joint_cl": True,
        "use_scale_cl": True,
        "use_joint_kd": False,
        "use_scale_kd": False,
        "use_acf": False,
        "loss_joint_weight": float(w_j),
        "loss_scale_local_weight": float(resolved_scale_local),
        "loss_scale_global_weight": float(w_sg),
        "linear_probe_max_epoch": int(resolved_max_epoch),
    }
    return out_path, effective


def _check_weight_log(
    text: str,
    w_j: float,
    w_sg: float,
    scale_local_weight: float,
) -> str | None:
    if "wd=0.0001 momentum=0.9" not in text:
        return "effective_optimizer_not_wd1e-4_mom0.9"
    for token in (
        "'UseJointCL': True",
        "'UseScaleCL': True",
        "'UseJointKD': False",
        "'UseScaleKD': False",
        "'UseACF': False",
    ):
        if token not in text:
            return f"missing_effective_token:{token}"
    for token in (
        f"'loss_joint_weight': {float(w_j)}",
        f"'loss_scale_local_weight': {float(scale_local_weight)}",
        f"'loss_scale_global_weight': {float(w_sg)}",
    ):
        if token not in text:
            return f"missing_loss_weight_token:{token}"
    return None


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


def _run_cell(
    *,
    paths: dict[str, Path],
    source_config: Path,
    dataset: str,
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
    w_j: float,
    w_sg: float,
    scale_local_weight: float | None,
    linear_probe_max_epoch: int | None,
    extra_args: list[str],
) -> dict[str, Any]:
    desc = (
        f"ws_fedcsl_{dataset}_k{num_clients}_r{num_rounds}_s{seed}"
        f"_wj{_tag(w_j)}_wsg{_tag(w_sg)}"
    )
    config_path, effective = _write_config(
        paths=paths,
        source_config=source_config,
        dataset=dataset,
        num_clients=num_clients,
        num_rounds=num_rounds,
        seed=seed,
        alpha=alpha,
        batch_size=batch_size,
        description=desc,
        w_j=w_j,
        w_sg=w_sg,
        scale_local_weight=scale_local_weight,
        linear_probe_max_epoch=linear_probe_max_epoch,
    )
    log_path = paths["logs"] / f"{desc}.log"
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        dataset,
        "--config",
        str(config_path),
        "--algo",
        "fedcsl",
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
        desc,
        "--ft-ratios",
        str(ft_ratios),
        "--ft-seeds",
        str(ft_seeds),
        "--ft-val-split",
        str(ft_val_split),
        "--disable-joint-kd",
        "--disable-scale-kd",
        "--disable-acf",
        "--enable-joint-cl",
        "--enable-scale-cl",
        "--loss-joint-weight",
        str(w_j),
        "--loss-scale-local-weight",
        str(effective["loss_scale_local_weight"]),
        "--loss-scale-global-weight",
        str(w_sg),
    ]
    if extra_args:
        cmd.extend(str(arg) for arg in extra_args)
    rc, wall = _run_cmd(cmd, log_path, paths)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = base._parse_log(text)
    error = None
    if rc != 0:
        error = f"rc={rc}"
    else:
        error = _check_weight_log(
            text,
            w_j,
            w_sg,
            float(effective["loss_scale_local_weight"]),
        )
        if error is None and stats.get("svm_last10") is None:
            error = "missing_svm_acc"
        if error is None and int(stats.get("n_svm") or 0) < base._expected_svm_count(
            num_rounds, eval_last_n
        ):
            error = f"incomplete_svm_evals:{stats.get('n_svm')}/{base._expected_svm_count(num_rounds, eval_last_n)}"
        if error is None:
            missing_ft = base._missing_requested_ft(stats, ft_ratios)
            if missing_ft:
                error = f"missing_ft_results:{','.join(missing_ft)}"
            elif not stats.get("ft_sampling_mode"):
                error = "missing_ft_sampling"
            elif not stats.get("ft_subset_sizes"):
                error = "missing_ft_subset_sizes"
    record: dict[str, Any] = {
        "ts": base._now(),
        "dataset": dataset,
        "method": "fedcsl",
        "w_j": float(w_j),
        "w_sg": float(w_sg),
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
        "status": "ok" if error is None else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "description": desc,
        "config": base._rel_or_abs(config_path),
        "effective_config": effective,
        "extra_args": [str(arg) for arg in extra_args],
        "cmd": cmd,
        "log": base._rel_or_abs(log_path),
        "error": error,
        **stats,
    }
    return record


def _load_latest(path: Path) -> dict[tuple[str, int, int, int, str, float, float], dict[str, Any]]:
    latest: dict[tuple[str, int, int, int, str, float, float], dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            str(rec.get("dataset")),
            int(rec.get("k") or 0),
            int(rec.get("rounds") or 0),
            int(rec.get("seed") or 0),
            str(rec.get("ft_ratios") or ""),
            round(float(rec.get("w_j") or 0.0), 8),
            round(float(rec.get("w_sg") or 0.0), 8),
        )
        latest[key] = rec
    return latest


def _record_matches(
    rec: dict[str, Any],
    *,
    dataset: str,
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
    w_j: float,
    w_sg: float,
    extra_args: list[str] | None = None,
    scale_local_weight: float | None = None,
    linear_probe_max_epoch: int | None = None,
) -> bool:
    if rec.get("status") != "ok":
        return False
    checks = {
        "dataset": dataset,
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
    if any(rec.get(key) != expected for key, expected in checks.items()):
        return False
    if abs(float(rec.get("w_j", -1.0)) - float(w_j)) > 1e-12:
        return False
    if abs(float(rec.get("w_sg", -1.0)) - float(w_sg)) > 1e-12:
        return False
    if extra_args is not None:
        expected_extra = [str(arg) for arg in extra_args]
        observed_extra = [str(arg) for arg in (rec.get("extra_args") or [])]
        if observed_extra != expected_extra:
            return False
    cfg = rec.get("effective_config") or {}
    if scale_local_weight is not None and (
        abs(float(cfg.get("loss_scale_local_weight", 0.0)) - float(scale_local_weight))
        > 1e-12
    ):
        return False
    if linear_probe_max_epoch is not None and int(
        cfg.get("linear_probe_max_epoch", 0)
    ) != int(linear_probe_max_epoch):
        return False
    return (
        abs(float(cfg.get("wd", 0.0)) - 1e-4) < 1e-12
        and abs(float(cfg.get("momentum", 0.0)) - 0.9) < 1e-12
        and bool(cfg.get("use_joint_cl"))
        and bool(cfg.get("use_scale_cl"))
        and not bool(cfg.get("use_acf"))
        and not bool(cfg.get("use_joint_kd"))
        and not bool(cfg.get("use_scale_kd"))
    )


def _reference_default(dataset: str, ft_ratios: str) -> dict[str, Any] | None:
    path = ROOT / "result" / f"{dataset.lower()}_ft_compare" / "status.jsonl"
    if not path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            rec.get("dataset") == dataset
            and rec.get("method") == "fedcsl"
            and rec.get("status") == "ok"
            and str(rec.get("ft_ratios")) == str(ft_ratios)
        ):
            rows.append(rec)
    if not rows:
        return None
    rec = dict(rows[-1])
    rec["w_j"] = float((rec.get("effective_config") or {}).get("loss_joint_weight", 1.0))
    rec["w_sg"] = float((rec.get("effective_config") or {}).get("loss_scale_global_weight", 2.0))
    rec["reference"] = True
    rec["log"] = rec.get("ft_log") or rec.get("pretrain_log")
    return rec


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    source_config: Path,
    dataset: str,
    cells: list[tuple[float, float]],
    latest: dict[tuple[str, int, int, int, str, float, float], dict[str, Any]],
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
    scale_local_weight: float,
    linear_probe_max_epoch: int,
    extra_args: list[str],
) -> None:
    rows: list[dict[str, Any]] = []
    for wj, wsg in cells:
        key = (
            dataset,
            int(num_clients),
            int(num_rounds),
            int(seed),
            str(ft_ratios),
            round(float(wj), 8),
            round(float(wsg), 8),
        )
        rec = latest.get(key)
        if rec:
            rec = dict(rec)
            rec["reference"] = False
        rows.append({"w_j": wj, "w_sg": wsg, "record": rec})

    reference = _reference_default(dataset, ft_ratios)
    if reference is not None:
        rows.insert(0, {
            "w_j": reference["w_j"],
            "w_sg": reference["w_sg"],
            "record": reference,
        })

    ok_rows = [r for r in rows if r["record"] and r["record"].get("status") == "ok"]
    complete = all(
        r["record"] and r["record"].get("status") == "ok"
        for r in rows
        if not (r["record"] or {}).get("reference")
    )
    rankings: dict[str, list[tuple[str, float]]] = {}
    for metric in ("ft1p_mean", "ft5p_mean", "ft100p_mean", "svm_last10", "balanced"):
        pairs: list[tuple[str, float]] = []
        for row in ok_rows:
            rec = row["record"]
            if metric == "balanced":
                vals = [rec.get("ft1p_mean"), rec.get("ft5p_mean"), rec.get("ft100p_mean")]
                if any(v is None for v in vals):
                    continue
                value = sum(float(v) for v in vals) / 3.0
            else:
                if rec.get(metric) is None:
                    continue
                value = float(rec[metric])
            name = f"wj{row['w_j']:g}_wsg{row['w_sg']:g}"
            pairs.append((name, value))
        rankings[metric] = sorted(pairs, key=lambda item: item[1], reverse=True)

    baseline_rows: list[dict[str, Any]] = []
    base_path = ROOT / "result" / f"{dataset.lower()}_ft_compare" / "status.jsonl"
    if not base_path.is_file():
        base_path = ROOT / "result" / "scale_loss_transfer_all" / "status.jsonl"
    if base_path.is_file():
        for line in base_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                rec.get("dataset") == dataset
                and rec.get("method") != "fedcsl"
                and rec.get("status") == "ok"
                and str(rec.get("variant") or "baseline") == "baseline"
            ):
                baseline_rows.append(rec)
    baseline_best = {
        metric: max(
            (float(r[metric]) for r in baseline_rows if r.get(metric) is not None),
            default=None,
        )
        for metric in ("ft1p_mean", "ft5p_mean", "ft100p_mean", "svm_last10")
    }

    lines = [
        f"# FedCSL SCALA/Joint weight search ({dataset})",
        "",
        f"- Generated: {base._now()}",
        f"- Protocol: K={num_clients}, rounds={num_rounds}, alpha={alpha}, seed={seed}, batch={batch_size}, local_epoch=1, workers={client_workers}",
        f"- FT: frozen encoder + linear head, ratios={ft_ratios}, seeds={ft_seeds}, val_split={ft_val_split}, max_epoch={linear_probe_max_epoch}",
        f"- Fixed: `{base._rel_or_abs(source_config)}`, `algo=fedcsl`, `wd=1e-4`, `momentum=0.9`, JointCL+ScaleCL on, ACF/JointKD/ScaleKD off, `loss_scale_local_weight={scale_local_weight:g}`.",
        "- Swept only `loss_joint_weight` (w_j) and `loss_scale_global_weight` (w_sg).",
        "- Acc100% is linear probe only; SVM last-10 is auxiliary.",
    ]
    if extra_args:
        lines.append("- Extra args: `" + " ".join(str(arg) for arg in extra_args) + "`.")
    lines += [
        "",
        "| w_j | w_sg | Source | FT 1% | FT 5% | Acc100% (LP) | SVM last-10 | Balanced | wall_s | status |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        rec = row["record"] or {}
        vals = [rec.get("ft1p_mean"), rec.get("ft5p_mean"), rec.get("ft100p_mean")]
        balanced = None if any(v is None for v in vals) else sum(float(v) for v in vals) / 3.0
        source = "reference" if rec.get("reference") else "search"
        lines.append(
            f"| {row['w_j']:g} | {row['w_sg']:g} | {source} | "
            f"{_fmt(rec.get('ft1p_mean'))} | {_fmt(rec.get('ft5p_mean'))} | "
            f"{_fmt(rec.get('ft100p_mean'))} | {_fmt(rec.get('svm_last10'))} | "
            f"{_fmt(balanced)} | {_fmt(rec.get('wall_sec'), 1)} | "
            f"{rec.get('status') or 'pending'} |"
        )

    lines.extend(["", "## Best by metric", ""])
    for metric, title in (
        ("ft1p_mean", "FT 1%"),
        ("ft5p_mean", "FT 5%"),
        ("ft100p_mean", "Acc100% (LP)"),
        ("svm_last10", "SVM last-10 (aux)"),
        ("balanced", "Balanced mean"),
    ):
        ranking = rankings.get(metric) or []
        if not ranking:
            lines.append(f"- {title}: —")
        else:
            top = ", ".join(f"{name} {value:.4f}" for name, value in ranking[:3])
            lines.append(f"- {title}: {top}")

    lines.extend(["", "## Baseline reference (non-FedCSL, from full comparison)", ""])
    for metric, title in (
        ("ft1p_mean", "FT 1%"),
        ("ft5p_mean", "FT 5%"),
        ("ft100p_mean", "Acc100% (LP)"),
        ("svm_last10", "SVM last-10 (aux)"),
    ):
        value = baseline_best.get(metric)
        lines.append(f"- Best baseline {title}: {_fmt(value)}")

    summary = {
        "generated_at": base._now(),
        "dataset": dataset,
        "complete": complete,
        "protocol": {
            "fixed_config": base._rel_or_abs(source_config),
            "wd": 0.0001,
            "momentum": 0.9,
            "use_joint_cl": True,
            "use_scale_cl": True,
            "use_acf": False,
            "use_joint_kd": False,
            "use_scale_kd": False,
            "loss_scale_local_weight": float(scale_local_weight),
            "linear_probe_max_epoch": int(linear_probe_max_epoch),
            "extra_args": [str(arg) for arg in extra_args],
            "num_clients": int(num_clients),
            "num_rounds": int(num_rounds),
            "seed": int(seed),
            "dirichlet_alpha": float(alpha),
            "batch_size": int(batch_size),
            "eval_last_n_rounds": int(eval_last_n),
            "ft_ratios": str(ft_ratios),
            "ft_seeds": int(ft_seeds),
            "ft_val_split": float(ft_val_split),
            "client_workers": int(client_workers),
        },
        "cells": [{"w_j": float(wj), "w_sg": float(wsg)} for wj, wsg in cells],
        "rankings": {
            metric: [{"cell": name, "value": value} for name, value in ranking]
            for metric, ranking in rankings.items()
        },
        "baseline_best": baseline_best,
        "results": [row for row in rows],
    }
    paths["summary_json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    paths["summary_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = ROOT / "data" / f"{dataset.lower()}_fedcsl_weight_search.md"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    doc = ROOT / "docs" / table.name
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if complete:
        paths["done"].write_text(f"{base._now()}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="PenDigits")
    parser.add_argument("--cells", default=None, help="Comma-separated w_j:w_sg pairs")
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
    parser.add_argument("--source-config", default=None, help="Base YAML template; defaults to configACF.yml")
    parser.add_argument("--scale-local-weight", type=float, default=None,
                        help="Override loss_scale_local_weight; default preserves source config (0 if absent)")
    parser.add_argument("--linear-probe-max-epoch", type=int, default=None,
                        help="Override linear probe max_epoch; default preserves source config")
    parser.add_argument("--extra-arg", dest="extra_args", action="append", default=None,
                        help="Extra CLI argument forwarded to FedCSL_All.py (repeatable)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--allow-active", action="store_true")
    args = parser.parse_args()

    dataset = str(args.dataset).strip()
    cells = _parse_cells(args.cells)
    source_config = _resolve_source_config(args.source_config)
    resolved_scale_local, resolved_max_epoch = _resolved_source_defaults(
        source_config, args.scale_local_weight, args.linear_probe_max_epoch
    )
    extra_args = [str(arg) for arg in (args.extra_args or [])]
    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / "result" / f"{dataset.lower()}_fedcsl_weight_search"
    )
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    print(
        f"===== FedCSL weight search: dataset={dataset} cells={cells} "
        f"K={args.num_clients} R={args.num_rounds} alpha={args.dirichlet_alpha} seed={args.seed}",
        flush=True,
    )
    print(f"===== output root: {paths['root']}", flush=True)
    print(
        f"===== source_config={base._rel_or_abs(source_config)} "
        f"scale_local={resolved_scale_local:g} lp_max_epoch={resolved_max_epoch} "
        f"extra_args={extra_args}",
        flush=True,
    )
    per_cell = float(ESTIMATE_MIN.get(dataset, 17.0))
    total_min = per_cell * len(cells)
    print(
        f"[estimate] {len(cells)} cells x ~{per_cell:.0f} min = ~{total_min:.0f} min "
        f"({total_min / 60.0:.1f} h) single-GPU serial",
        flush=True,
    )
    if args.estimate_only:
        print(f"===== dry-run: cells={len(cells)} (no training launched)", flush=True)
        return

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
                "started_at": base._now(),
                "dataset": dataset,
                "cells": cells,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    latest = {} if args.force else _load_latest(paths["status"])
    try:
        for wj, wsg in cells:
            key = (
                dataset,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
                round(float(wj), 8),
                round(float(wsg), 8),
            )
            previous = latest.get(key)
            if previous and not args.force and _record_matches(
                previous,
                dataset=dataset,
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
                w_j=wj,
                w_sg=wsg,
                extra_args=extra_args,
                scale_local_weight=resolved_scale_local,
                linear_probe_max_epoch=resolved_max_epoch,
            ):
                print(f"SKIP ok w_j={wj:g} w_sg={wsg:g}", flush=True)
                continue
            print(f"RUN w_j={wj:g} w_sg={wsg:g}", flush=True)
            try:
                rec = _run_cell(
                    paths=paths,
                    source_config=source_config,
                    dataset=dataset,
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
                    w_j=wj,
                    w_sg=wsg,
                    scale_local_weight=args.scale_local_weight,
                    linear_probe_max_epoch=args.linear_probe_max_epoch,
                    extra_args=extra_args,
                )
            except Exception as exc:
                rec = {
                    "ts": base._now(),
                    "dataset": dataset,
                    "method": "fedcsl",
                    "w_j": float(wj),
                    "w_sg": float(wsg),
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
                    "extra_args": extra_args,
                    "status": "fail",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            with paths["status"].open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            latest[key] = rec
            _write_summary(
                paths=paths,
                source_config=source_config,
                dataset=dataset,
                cells=cells,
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
                scale_local_weight=resolved_scale_local,
                linear_probe_max_epoch=resolved_max_epoch,
                extra_args=extra_args,
            )
            print(
                f"DONE w_j={wj:g} w_sg={wsg:g} status={rec.get('status')} "
                f"ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')} "
                f"ft100={rec.get('ft100p_mean')} svm_last10={rec.get('svm_last10')} "
                f"wall={rec.get('wall_sec')}s error={rec.get('error')}",
                flush=True,
            )
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    _write_summary(
        paths=paths,
        source_config=source_config,
        dataset=dataset,
        cells=cells,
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
        scale_local_weight=resolved_scale_local,
        linear_probe_max_epoch=resolved_max_epoch,
        extra_args=extra_args,
    )
    ok_count = sum(
        1
        for wj, wsg in cells
        if latest.get(
            (
                dataset,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
                round(float(wj), 8),
                round(float(wsg), 8),
            )
        )
        and latest[
            (
                dataset,
                int(args.num_clients),
                int(args.num_rounds),
                int(args.seed),
                str(args.ft_ratios),
                round(float(wj), 8),
                round(float(wsg), 8),
            )
        ].get("status")
        == "ok"
    )
    print(
        f"===== summary: {paths['summary_md']} "
        f"(ok={ok_count}/{len(cells)}, complete={ok_count == len(cells)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
