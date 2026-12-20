#!/usr/bin/env python3
"""Run experiments A and B on the paper's four main datasets.

Paper Exp1 datasets (same as ``run_scala_cross_scale_negatives.py``):
  UWaveGestureLibrary, SelfRegulationSCP1, Epilepsy (K=10), LSST (K=50)

Protocol matches the completed cross-scale-negative run:
  FedCSL full (configACF: wd=1e-4, momentum=0.9), JointCL+ScaleCL,
  ACF/JointKD/ScaleKD off, w_joint=1.0, w_scale_global=2.0, 20 rounds,
  alpha=0.1, seed=42, batch=32, client_workers=1; FT 1%/5%/100% linear probe
  with 3 seeds and val_split=0.2.

Arms
  cross_scale_positive : Experiment A, all scales of the same sample are positives
  scale_reg            : Experiment B, global scale-direction diversity regularizer
                         (local vs global-teacher feature-mean directions, weight 0.1)

Reference rows ``baseline`` and ``cross_scale_negative`` are reused from
``result/scala_cross_scale_negatives/status.jsonl`` when present; if missing,
the runner falls back to running ``baseline`` with the same protocol.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import statistics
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
OUT_DEFAULT = ROOT / "result" / "paper_four_scale_idea_ab"
DATA_MD_DEFAULT = ROOT / "data" / "paper_four_scale_idea_ab.md"
REFERENCE_DIR_DEFAULT = ROOT / "result" / "scala_cross_scale_negatives"

DATASET_SPECS = {
    "UWaveGestureLibrary": {"k": 10, "estimate_min": 3.0},
    "SelfRegulationSCP1": {"k": 10, "estimate_min": 6.0},
    "Epilepsy": {"k": 10, "estimate_min": 3.0},
    "LSST": {"k": 50, "estimate_min": 20.0},
}
DEFAULT_DATASETS = tuple(DATASET_SPECS)

ARMS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "FedCSL baseline (same-scale SCALA)",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
        "cli": [],
    },
    "cross_scale_positive": {
        "label": "Experiment A: cross-scale positive pairs",
        "scale_cl": {"cross_scale_mode": "positive", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": False, "weight": 0.1},
        "cli": ["--enable-cross-scale-positives"],
    },
    "scale_reg": {
        "label": "Experiment B: global direction diversity regularizer",
        "scale_cl": {"cross_scale_mode": "none", "include_same_sample": True},
        "scale_reg": {"global_direction_diversity": True, "weight": 0.1},
        "cli": ["--enable-scale-reg", "--loss-scale-reg-weight", "0.1"],
    },
}
DEFAULT_ARMS = ("cross_scale_positive", "scale_reg")
SUMMARY_ARMS = ("baseline", "cross_scale_negative", "cross_scale_positive", "scale_reg")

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


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _parse_csv(raw: str, allowed: set[str], label: str) -> list[str]:
    values = [item.strip() for item in str(raw).split(",") if item.strip()]
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise SystemExit(f"unknown {label}: {', '.join(unknown)}")
    return values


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
        "running": out_dir / "RUNNING",
        "done": out_dir / "DONE",
    }


def _ensure_dirs(paths: dict[str, Path]) -> None:
    for key in ("root", "configs", "logs", "result", "checkpoints", "resume"):
        paths[key].mkdir(parents=True, exist_ok=True)


def _write_config(
    *,
    paths: dict[str, Path],
    dataset: str,
    arm: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    description: str,
) -> tuple[Path, dict[str, Any]]:
    cfg = copy.deepcopy(yaml.safe_load(SOURCE_CONFIG.read_text(encoding="utf-8")) or {})
    params = cfg.setdefault("model", {}).setdefault("params", {})
    if abs(float(params.get("wd", -1.0)) - 1e-4) > 1e-12:
        raise SystemExit("configACF.yml must have model.params.wd=1e-4 for FedCSL")
    if abs(float(params.get("momentum", -1.0)) - 0.9) > 1e-12:
        raise SystemExit("configACF.yml must have model.params.momentum=0.9 for FedCSL")

    cfg["dataset"] = dataset
    cfg["algo"] = "fedcsl"
    cfg["description"] = description
    params.update(
        {
            "batch_size": int(batch_size),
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
            "numClient": int(num_clients),
            "numRound": int(num_rounds),
            "numEpoch": 1,
            "dirichlet_alpha": float(alpha),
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
            "UseCrossScaleNegatives": False,
            "UseCrossScalePositives": arm == "cross_scale_positive",
            "UseGlobalDirectionDiversity": arm == "scale_reg",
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

    out_path = paths["configs"] / (
        f"cfg_p4ab_{arm}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}.yml"
    )
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    effective = {
        "source_config": _rel(SOURCE_CONFIG),
        "config": _rel(out_path),
        "algo": "fedcsl",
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


def _parse_log(text: str) -> dict[str, Any]:
    accs = [float(match.group(1)) for match in TESTACC_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(2)) for match in CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(match.group(1)) for match in SSL_RE.finditer(text)]

    ft_map: dict[float, dict[str, Any]] = {}
    for match in FT_RE.finditer(text):
        ratio = round(float(match.group("pct")) / 100.0, 4)
        seeds = [float(part.strip()) for part in match.group("seeds").split(",") if part.strip()]
        ft_map[ratio] = {
            "mean": float(match.group("mean")),
            "std": float(match.group("std")),
            "seeds": seeds,
        }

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

    ft1 = ft_map.get(0.01)
    ft5 = ft_map.get(0.05)
    ft100 = ft_map.get(1.0)
    return {
        "svm_last": accs[-1] if accs else None,
        "svm_last_n": statistics.mean(accs[-10:]) if accs else None,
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


def _append_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_latest(path: Path) -> dict[tuple[str, str, int, int, int], dict[str, Any]]:
    latest: dict[tuple[str, str, int, int, int], dict[str, Any]] = {}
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
            str(record.get("arm")),
            int(record.get("k") or 0),
            int(record.get("rounds") or 0),
            int(record.get("seed") or 0),
        )
        latest[key] = record
    return latest


def _load_reference(
    ref_dir: Path,
    *,
    num_rounds: int,
    seed: int,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load completed baseline/cross_scale rows from the negative-pool run."""
    refs: dict[tuple[str, str], dict[str, Any]] = {}
    status = ref_dir / "status.jsonl"
    if not status.is_file():
        return refs
    label_map = {"baseline": "baseline", "cross_scale": "cross_scale_negative"}
    for line in status.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") != "ok":
            continue
        if int(record.get("rounds") or 0) != int(num_rounds):
            continue
        if int(record.get("seed") or 0) != int(seed):
            continue
        arm = label_map.get(str(record.get("arm")))
        if arm is None:
            continue
        dataset = str(record.get("dataset"))
        expected_k = int(DATASET_SPECS.get(dataset, {}).get("k", -1))
        if int(record.get("k") or 0) != expected_k:
            continue
        refs[(dataset, arm)] = record
    return refs


def _record_complete(record: dict[str, Any] | None, arm: str) -> bool:
    if not record or record.get("status") != "ok":
        return False
    if any(record.get(key) is None for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")):
        return False
    effective = record.get("effective_config") or {}
    expected = ARMS[arm]
    return (
        effective.get("scale_cl") == expected["scale_cl"]
        and effective.get("scale_reg") == expected["scale_reg"]
    )


def _run_job(
    *,
    paths: dict[str, Path],
    dataset: str,
    arm: str,
    num_clients: int,
    num_rounds: int,
    seed: int,
    alpha: float,
    batch_size: int,
    client_workers: int,
) -> dict[str, Any]:
    description = f"p4ab_{arm}_{dataset}_k{num_clients}_r{num_rounds}_s{seed}"
    config_path, effective = _write_config(
        paths=paths,
        dataset=dataset,
        arm=arm,
        num_clients=num_clients,
        num_rounds=num_rounds,
        seed=seed,
        alpha=alpha,
        batch_size=batch_size,
        description=description,
    )
    log_path = paths["logs"] / f"{description}.log"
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
        "1",
        "--eval-skip-round0",
        "--ft-ratios",
        "0.01,0.05,1.0",
        "--ft-seeds",
        "3",
        "--ft-val-split",
        "0.2",
        "--ft-min-samples",
        "50",
        "--description",
        description,
        "--scale-memory-cache",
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
        *list(ARMS[arm]["cli"]),
    ]
    rc, wall = _run_cmd(cmd, log_path, paths)
    stats = _parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
    complete = rc == 0 and all(
        stats.get(key) is not None for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )
    return {
        "ts": _now(),
        "dataset": dataset,
        "arm": arm,
        "method": "fedcsl",
        "algo": "fedcsl",
        "k": int(num_clients),
        "rounds": int(num_rounds),
        "seed": int(seed),
        "alpha": float(alpha),
        "batch_size": int(batch_size),
        "client_workers": int(client_workers),
        "status": "ok" if complete else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "description": description,
        "config": _rel(config_path),
        "log": _rel(log_path),
        "effective_config": effective,
        **stats,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _fmt_delta(baseline: Any, value: Any) -> str:
    if baseline is None or value is None:
        return "—"
    return f"{float(value) - float(baseline):+.4f}"


def _write_summary(
    *,
    paths: dict[str, Path],
    data_md: Path | None,
    datasets: list[str],
    latest: dict[tuple[str, str, int, int, int], dict[str, Any]],
    references: dict[tuple[str, str], dict[str, Any]],
    num_rounds: int,
    seed: int,
    alpha: float,
) -> None:
    lines = [
        "# Paper four-dataset SCALA scale-idea experiments (A/B)",
        "",
        f"- Updated: {_now()}",
        "- Datasets: UWaveGestureLibrary, SelfRegulationSCP1, Epilepsy (K=10), LSST (K=50).",
        "- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL, ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds, val_split=0.2).",
        "- Arms: `baseline` = same-scale SCALA; `cross_scale_negative` = other-scale negatives; `cross_scale_positive` = Experiment A cross-scale positive pairs; `scale_reg` = Experiment B global direction diversity regularizer (weight=0.1).",
        "- `baseline` and `cross_scale_negative` rows are reused from `result/scala_cross_scale_negatives/` (identical protocol).",
        "",
    ]
    summary_rows = []
    for dataset in datasets:
        k = int(DATASET_SPECS[dataset]["k"])
        records: dict[str, dict[str, Any] | None] = {}
        for arm in SUMMARY_ARMS:
            if arm in ("baseline", "cross_scale_negative"):
                records[arm] = references.get((dataset, arm))
            else:
                records[arm] = latest.get((dataset, arm, k, num_rounds, seed))
        baseline = records.get("baseline")
        lines += [
            f"## {dataset}",
            "",
            f"K={k}, rounds={num_rounds}, α={alpha}, seed={seed}",
            "",
            "| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for arm in SUMMARY_ARMS:
            rec = records.get(arm) or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        arm,
                        _fmt(rec.get("ft1p_mean")),
                        _fmt_delta((baseline or {}).get("ft1p_mean"), rec.get("ft1p_mean")),
                        _fmt(rec.get("ft5p_mean")),
                        _fmt_delta((baseline or {}).get("ft5p_mean"), rec.get("ft5p_mean")),
                        _fmt(rec.get("ft100p_mean")),
                        _fmt_delta((baseline or {}).get("ft100p_mean"), rec.get("ft100p_mean")),
                        _fmt(rec.get("svm_last")),
                        "—" if rec.get("wall_sec") is None else f"{float(rec['wall_sec']):.1f}",
                        str(rec.get("status") or "pending"),
                    ]
                )
                + " |"
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "ft1p_mean": rec.get("ft1p_mean"),
                    "ft5p_mean": rec.get("ft5p_mean"),
                    "ft100p_mean": rec.get("ft100p_mean"),
                    "svm_last": rec.get("svm_last"),
                    "wall_sec": rec.get("wall_sec"),
                    "status": rec.get("status") or "pending",
                    "source": "reference" if arm in ("baseline", "cross_scale_negative") else "run",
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
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--num-rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--client-workers", type=int, default=1)
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--data-md", default=str(DATA_MD_DEFAULT))
    parser.add_argument("--reference-dir", default=str(REFERENCE_DIR_DEFAULT))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    datasets = _parse_csv(args.datasets, set(DATASET_SPECS), "datasets")
    arms = _parse_csv(args.arms, set(ARMS), "arms")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    data_md = Path(args.data_md) if args.data_md else None
    if data_md is not None and not data_md.is_absolute():
        data_md = ROOT / data_md
    ref_dir = Path(args.reference_dir)
    if not ref_dir.is_absolute():
        ref_dir = ROOT / ref_dir
    paths = _paths(out_dir)
    _ensure_dirs(paths)

    references = {} if args.force else _load_reference(
        ref_dir, num_rounds=args.num_rounds, seed=args.seed
    )
    # If a reference baseline is missing, fall back to running it in this queue.
    planned_arms = list(arms)
    for dataset in datasets:
        if (dataset, "baseline") not in references and "baseline" not in planned_arms:
            planned_arms.append("baseline")
            break

    estimate_min = sum(
        DATASET_SPECS[dataset]["estimate_min"] * len(planned_arms)
        for dataset in datasets
    )
    print(
        f"===== paper four-dataset A/B: datasets={datasets} arms={planned_arms} "
        f"rounds={args.num_rounds} seed={args.seed}",
        flush=True,
    )
    print(
        f"===== output root: {_rel(paths['root'])}; estimate≈{estimate_min:.0f} min (serial)",
        flush=True,
    )
    if args.estimate_only:
        print(f"jobs={len(datasets) * len(planned_arms)}", flush=True)
        return 0

    paths["running"].write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _now(),
                "datasets": datasets,
                "arms": planned_arms,
                "rounds": args.num_rounds,
                "seed": args.seed,
                "reference_dir": _rel(ref_dir),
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
    _write_summary(
        paths=paths,
        data_md=data_md,
        datasets=datasets,
        latest=latest,
        references=references,
        num_rounds=args.num_rounds,
        seed=args.seed,
        alpha=args.dirichlet_alpha,
    )

    failed: list[str] = []
    try:
        for dataset in datasets:
            spec = DATASET_SPECS[dataset]
            num_clients = int(spec["k"])
            for arm in planned_arms:
                key = (dataset, arm, num_clients, args.num_rounds, args.seed)
                if not args.force and _record_complete(latest.get(key), arm):
                    print(f"SKIP ok {dataset}/{arm}", flush=True)
                    continue
                if (
                    arm == "baseline"
                    and not args.force
                    and (dataset, "baseline") in references
                ):
                    print(f"SKIP ref {dataset}/baseline", flush=True)
                    continue
                print(
                    f"RUN {dataset}/{arm} K={num_clients} rounds={args.num_rounds} "
                    f"scale_cl={ARMS[arm]['scale_cl']} scale_reg={ARMS[arm]['scale_reg']}",
                    flush=True,
                )
                try:
                    record = _run_job(
                        paths=paths,
                        dataset=dataset,
                        arm=arm,
                        num_clients=num_clients,
                        num_rounds=args.num_rounds,
                        seed=args.seed,
                        alpha=args.dirichlet_alpha,
                        batch_size=args.batch_size,
                        client_workers=args.client_workers,
                    )
                except Exception as exc:
                    record = {
                        "ts": _now(),
                        "dataset": dataset,
                        "arm": arm,
                        "k": num_clients,
                        "rounds": args.num_rounds,
                        "seed": args.seed,
                        "status": "fail",
                        "error": f"{type(exc).__name__}:{exc}",
                    }
                _append_status(paths["status"], record)
                latest[key] = record
                _write_summary(
                    paths=paths,
                    data_md=data_md,
                    datasets=datasets,
                    latest=latest,
                    references=references,
                    num_rounds=args.num_rounds,
                    seed=args.seed,
                    alpha=args.dirichlet_alpha,
                )
                print(
                    f"DONE {dataset}/{arm} status={record.get('status')} "
                    f"ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
                    f"ft100={record.get('ft100p_mean')} wall={record.get('wall_sec')}s",
                    flush=True,
                )
                if record.get("status") != "ok":
                    failed.append(f"{dataset}/{arm}")
    finally:
        try:
            paths["running"].unlink()
        except OSError:
            pass

    missing = []
    for dataset in datasets:
        spec = DATASET_SPECS[dataset]
        num_clients = int(spec["k"])
        for arm in planned_arms:
            key = (dataset, arm, num_clients, args.num_rounds, args.seed)
            if arm == "baseline" and (dataset, "baseline") in references and not args.force:
                continue
            if not _record_complete(latest.get(key), arm):
                missing.append(f"{dataset}/{arm}")
    complete = not missing and not failed
    if complete:
        paths["done"].write_text(f"{_now()}\n", encoding="utf-8")
    print(
        f"===== summary: {_rel(paths['summary_md'])} complete={complete} missing={missing}",
        flush=True,
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
