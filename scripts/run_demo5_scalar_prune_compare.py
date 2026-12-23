#!/usr/bin/env python3
"""Compare scalar-parameter pruning with complete-Shapelet knapsack pruning.

The reference runs in ``result/demo5_shapelet_knapsack`` prune complete
``D x L`` Shapelet slots with an exact-cost global knapsack plan.  This queue
adds two scalar-parameter controls on the same full-shapelet checkpoints:

  * ``magnitude``: delete the globally smallest absolute Shapelet-template
    scalar weights.
  * ``random``: delete a uniformly random subset of Shapelet-template scalar
    weights (fixed seed).

Both controls delete exactly the reference plan's ``actual_deleted_cost``
number of scalar parameters.  They do **not** choose or remove slots: tensor
shapes and all 320 Shapelet slots remain unchanged.  Only the ``D * L``
Shapelet template weights are eligible (cross-correlation bias is excluded so
the scalar budget matches the knapsack cost definition exactly).

For every dataset x backbone x scalar method, the queue runs:
  prepare -> pruned_pre_ft

No post-prune recovery or 25-round continuation is run.  Full@20 and the
complete-Shapelet Knapsack direct Pruned@20 reference numbers are reused from
``result/demo5_shapelet_knapsack`` and are not retrained.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

REF_ROOT = ROOT / "result" / "demo5_shapelet_knapsack"
OUT_ROOT = ROOT / "result" / "demo5_scalar_prune_compare"
DATA_MD = ROOT / "data" / "demo5_scalar_prune_compare.md"
DOCS_MD = ROOT / "docs" / "demo5_scalar_prune_compare.md"
LOCK_PATH = ROOT / "result" / "queue_state" / "demo5_scalar_prune_compare.lock"

DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
    "HAR",
)
BACKBONES = ("fedavg", "fedu2")
PRUNE_METHODS = ("magnitude", "random")

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
CLIENT_WORKERS = 1
SERVER_GPU = 0
CLIENT_GPUS = "0"

FULL_ROUNDS = 20
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
PROTOCOL_ID = "demo5_scalar_prune_compare_v1"
STAGES = ("prepare", "pruned_pre_ft")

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

# Fallback wall-clock estimate (minutes for 20 full training rounds) used
# only before all reference timings are available.
EST_FULL_MIN = {
    ("Epilepsy", "fedavg"): 0.8,
    ("Epilepsy", "fedu2"): 1.2,
    ("UWaveGestureLibrary", "fedavg"): 0.8,
    ("UWaveGestureLibrary", "fedu2"): 1.3,
    ("SelfRegulationSCP1", "fedavg"): 1.5,
    ("SelfRegulationSCP1", "fedu2"): 2.7,
    ("LSST", "fedavg"): 4.5,
    ("LSST", "fedu2"): 8.0,
    ("HAR", "fedavg"): 9.0,
    ("HAR", "fedu2"): 16.0,
}
EST_FT_MIN = {
    "Epilepsy": 0.25,
    "UWaveGestureLibrary": 0.25,
    "SelfRegulationSCP1": 0.3,
    "LSST": 0.7,
    "HAR": 1.2,
}

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[^|]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?"
    r"n_train=(?P<n_train>[0-9]+)\s+n_classes=(?P<n_classes>[0-9]+).*?"
    r"subset_sizes=(?P<sizes>[0-9.:,]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _paths(dataset: str, backbone: str, prune_method: str) -> dict[str, Path]:
    arm_root = OUT_ROOT / "checkpoints" / dataset / backbone / prune_method
    ref_ckpt = REF_ROOT / "checkpoints" / dataset / backbone
    mask_dir = OUT_ROOT / "masks" / dataset / backbone
    stripped_dir = OUT_ROOT / "stripped" / dataset / backbone / prune_method
    return {
        "config": OUT_ROOT / "configs" / f"cfg_{dataset}_{backbone}.yml",
        "probe_config": OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml",
        "log_dir": OUT_ROOT / "logs" / dataset / backbone / prune_method,
        "ckpt_dir": arm_root,
        "stripped_dir": stripped_dir,
        "ref_full_r20": ref_ckpt / f"full_r{FULL_ROUNDS}.pt",
        "ref_plan": REF_ROOT / "plans" / dataset / backbone / "p50_knapsack_plan.json",
        "mask": mask_dir / f"{prune_method}_p50_seed{SEED}.pt",
        "mask_meta": mask_dir / f"{prune_method}_p50_seed{SEED}.json",
        "masked_encoder": arm_root / f"masked_r{FULL_ROUNDS}_encoder.pt",
        "masked_full": arm_root / f"masked_r{FULL_ROUNDS}_full.pt",
    }


def _ensure_dirs() -> None:
    for path in (
        OUT_ROOT,
        OUT_ROOT / "configs",
        OUT_ROOT / "logs",
        OUT_ROOT / "masks",
        OUT_ROOT / "checkpoints",
        OUT_ROOT / "stripped",
        DATA_MD.parent,
        DOCS_MD.parent,
        LOCK_PATH.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _control_config(dataset: str, backbone: str, rounds: int, description: str) -> dict[str, Any]:
    source = ROOT / "config" / ("configAVG.yml" if backbone == "fedavg" else "configFedU2.yml")
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")) or {})
    cfg["dataset"] = dataset
    cfg["algo"] = backbone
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


def _write_configs(dataset: str, backbone: str) -> None:
    train_path = OUT_ROOT / "configs" / f"cfg_{dataset}_{backbone}.yml"
    probe_path = OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml"
    if not train_path.is_file():
        train_cfg = _control_config(
            dataset,
            backbone,
            FULL_ROUNDS,
            f"d5scalar_{dataset}_{backbone}_train_protocol",
        )
        train_path.write_text(
            yaml.safe_dump(train_cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    if not probe_path.is_file():
        probe_cfg = _control_config(
            dataset,
            "fedavg",
            0,
            f"d5scalar_{dataset}_probe_protocol",
        )
        probe_path.write_text(
            yaml.safe_dump(probe_cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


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
    backbone: str,
    config_path: Path,
    rounds: int,
    description: str,
    final_checkpoint: Path,
    load_state: Path,
    scalar_mask: Path,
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
        backbone,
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
        "--load-state",
        str(load_state),
        "--shapelet-scalar-mask",
        str(scalar_mask),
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
    if backbone == "fedavg":
        cmd.append("--sync-global-each-round")
    return cmd


def _ft_cmd(
    *,
    dataset: str,
    probe_config: Path,
    encoder_checkpoint: Path,
    scalar_mask: Path,
    description: str,
    gpu: int = SERVER_GPU,
    client_gpus: str = CLIENT_GPUS,
) -> list[str]:
    return [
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
        "--shapelet-scalar-mask",
        str(scalar_mask),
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


def _load_jsonl_records(status_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not status_path.is_file():
        return records
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _load_scalar_records(status_path: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for rec in _load_jsonl_records(status_path):
        key = (
            str(rec.get("dataset")),
            str(rec.get("backbone")),
            str(rec.get("prune_method")),
            str(rec.get("stage")),
        )
        records[key] = rec
    return records


def _load_ref_records() -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in _load_jsonl_records(REF_ROOT / "status.jsonl"):
        key = (str(rec.get("dataset")), str(rec.get("method")), str(rec.get("stage")))
        records[key] = rec
    return records


def _append_scalar_record(
    records: dict[tuple[str, str, str, str], dict[str, Any]], rec: dict[str, Any]
) -> None:
    with (OUT_ROOT / "status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    key = (
        str(rec.get("dataset")),
        str(rec.get("backbone")),
        str(rec.get("prune_method")),
        str(rec.get("stage")),
    )
    records[key] = rec


def _stage_ok(
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    dataset: str,
    backbone: str,
    prune_method: str,
    stage: str,
    required: list[Path],
) -> bool:
    rec = records.get((dataset, backbone, prune_method, stage))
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


def _record_ft_tuple(rec: dict[str, Any] | None) -> str:
    if not rec or rec.get("status") != "ok":
        return "—"
    return f"{_fmt(rec.get('ft1p_mean'))}/{_fmt(rec.get('ft5p_mean'))}/{_fmt(rec.get('ft100p_mean'))}"


def _extract_encoder_obj(obj: Any) -> tuple[dict[str, Any], bool]:
    from algo.shapelet_knapsack import extract_encoder_state, unwrap_state_dict

    raw = unwrap_state_dict(dict(obj)) if isinstance(obj, dict) else obj
    return extract_encoder_state(raw)


def _save_encoder_state(encoder_state: dict[str, Any], path: Path) -> None:
    out: dict[str, Any] = {}
    for key, value in encoder_state.items():
        if torch.is_tensor(value):
            out[str(key)] = value.detach().cpu().clone()
        else:
            out[str(key)] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)


def _assert_mask_shape_and_zeros(
    state_obj: Any,
    masks: dict[str, torch.Tensor],
    expected_deleted: int,
    *,
    require_wrapper: bool = False,
) -> dict[str, Any]:
    from algo.shapelet_knapsack import extract_target_encoder_state, unwrap_state_dict

    raw = unwrap_state_dict(dict(state_obj))
    encoder, is_wrapper = _extract_encoder_obj(raw)
    if require_wrapper and not is_wrapper:
        raise RuntimeError("expected an SSL wrapper checkpoint with encoder.* keys")
    if not is_wrapper and any(str(key).startswith("target_encoder.") for key in raw):
        raise RuntimeError("target_encoder found without encoder wrapper prefix")

    total_deleted = sum(int((~mask).sum().item()) for mask in masks.values())
    if total_deleted != int(expected_deleted):
        raise RuntimeError(
            f"mask deletes {total_deleted} scalar parameters, expected {expected_deleted}"
        )

    def _check_state(state: dict[str, Any], label: str) -> int:
        deleted_checked = 0
        for key, mask in masks.items():
            if key not in state or not torch.is_tensor(state[key]):
                raise KeyError(f"{label} missing masked parameter key: {key}")
            value = state[key].detach().cpu()
            if tuple(value.shape) != tuple(mask.shape):
                raise RuntimeError(
                    f"{label} shape mismatch for {key}: {tuple(value.shape)} != {tuple(mask.shape)}"
                )
            pruned_values = value[~mask]
            n_nonzero = int((pruned_values != 0).sum().item())
            if n_nonzero:
                raise RuntimeError(
                    f"{label} has {n_nonzero} non-zero values at pruned positions in {key}"
                )
            deleted_checked += int((~mask).sum().item())
        if deleted_checked != int(expected_deleted):
            raise RuntimeError(
                f"{label} checked {deleted_checked} pruned positions, expected {expected_deleted}"
            )
        return deleted_checked

    checked = _check_state(encoder, "encoder")
    target_checked = None
    if is_wrapper:
        target = extract_target_encoder_state(raw)
        if target:
            if all(key in target for key in masks):
                target_checked = _check_state(target, "target_encoder")
    return {
        "is_wrapper": bool(is_wrapper),
        "encoder_deleted_positions": checked,
        "target_encoder_deleted_positions": target_checked,
    }


def _verify_forward(
    state_obj: Any,
    *,
    backbone: str,
    expected_slots: int,
    was_wrapper: bool,
    scalar_mask: Any = None,
) -> dict[str, Any]:
    from algo.shapelet_knapsack import build_full_encoder_model, infer_shapelet_layout, unwrap_state_dict
    from algo.ssl_model import ShapeletSSLModel
    from algo.shapelet_scalar_mask import apply_scalar_masks_to_model

    raw = unwrap_state_dict(dict(state_obj))
    encoder, _ = _extract_encoder_obj(raw)
    layout = infer_shapelet_layout(encoder)
    seq_len = max(int(v) for v in layout["scale_lengths"]) + 2
    sample = torch.randn(2, int(layout["in_channels"]), seq_len)

    if was_wrapper or backbone == "fedu2":
        model = ShapeletSSLModel(
            method="fedu2",
            shapelets_size_and_len=layout["shapelets_size_and_len"],
            in_channels=int(layout["in_channels"]),
            num_classes=int(layout["num_classes"] or 2),
            dist_measure="mix",
            to_cuda=False,
            mix_branch_counts=layout["mix_branch_counts"],
        )
        model.load_state_dict(raw, strict=True)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(model, scalar_mask)
        model.eval()
        with torch.no_grad():
            out = model.get_last_features(sample)
    else:
        model, _ = build_full_encoder_model(encoder, to_cuda=False)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(model, scalar_mask)
        model.eval()
        with torch.no_grad():
            out = model(sample, optimize=None, masking=False)

    if tuple(out.shape) != (2, int(expected_slots)):
        raise RuntimeError(
            f"forward shape {tuple(out.shape)} != expected (2, {int(expected_slots)})"
        )
    return {"forward_shape": list(out.shape), "sequence_length": int(seq_len)}


def _run_prepare_stage(
    *,
    dataset: str,
    backbone: str,
    prune_method: str,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    from algo.shapelet_knapsack import torch_load
    from algo.shapelet_scalar_mask import (
        apply_scalar_masks_to_state_dict,
        build_scalar_prune_masks,
        save_scalar_mask,
        shapelet_parameter_count,
    )

    required = [paths["mask"], paths["mask_meta"], paths["masked_encoder"]]
    if backbone == "fedu2":
        required.append(paths["masked_full"])
    if _stage_ok(records, dataset, backbone, prune_method, "prepare", required):
        print(f"[{_now()}] SKIP {dataset}/{backbone}/{prune_method}/prepare", flush=True)
        return

    log_path = paths["log_dir"] / "prepare.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        if not paths["ref_full_r20"].is_file():
            raise FileNotFoundError(f"missing reference checkpoint: {paths['ref_full_r20']}")
        if not paths["ref_plan"].is_file():
            raise FileNotFoundError(f"missing reference knapsack plan: {paths['ref_plan']}")

        source_obj = torch_load(str(paths["ref_full_r20"]))
        plan = json.loads(paths["ref_plan"].read_text(encoding="utf-8"))
        encoder_state, was_wrapper = _extract_encoder_obj(source_obj)
        if backbone == "fedu2" and not was_wrapper:
            raise RuntimeError("FedU2 reference checkpoint is not an SSL wrapper")
        if backbone == "fedavg" and was_wrapper:
            raise RuntimeError("FedAvg reference checkpoint unexpectedly has wrapper prefixes")

        total_scalar = int(shapelet_parameter_count(encoder_state))
        reference_total_cost = int(plan["total_cost"])
        deleted_scalars = int(plan["actual_deleted_cost"])
        if total_scalar != reference_total_cost:
            raise RuntimeError(
                f"scalar Shapelet parameter count {total_scalar} != reference total_cost "
                f"{reference_total_cost}"
            )

        mask_info = build_scalar_prune_masks(
            encoder_state,
            deleted_scalars,
            method=prune_method,
            seed=SEED,
        )
        masks = mask_info["masks"]
        stats = mask_info["stats"]
        if int(stats["deleted_parameters"]) != deleted_scalars:
            raise RuntimeError("scalar mask did not delete exactly the requested count")
        if int(stats["deleted_slots"]) != 0 or float(stats["slot_prune_rate"]) != 0.0:
            raise RuntimeError("scalar mask unexpectedly changed slot count")

        save_scalar_mask(
            masks,
            str(paths["mask"]),
            dataset=dataset,
            backbone=backbone,
            prune_method=prune_method,
            seed=SEED,
            reference_plan=str(paths["ref_plan"]),
            reference_deleted_cost=deleted_scalars,
        )

        masked_state = apply_scalar_masks_to_state_dict(source_obj, masks, clone=True)
        zero_check = _assert_mask_shape_and_zeros(
            masked_state,
            masks,
            deleted_scalars,
            require_wrapper=(backbone == "fedu2"),
        )
        layout = mask_info["layout"]
        original_slots = int(sum(int(v) for v in layout["shapelets_size_and_len"].values()))
        if original_slots != int(plan["original_slots"]):
            raise RuntimeError(
                f"original slots {original_slots} != reference plan {plan['original_slots']}"
            )
        forward_info = _verify_forward(
            masked_state,
            backbone=backbone,
            expected_slots=original_slots,
            was_wrapper=was_wrapper,
            scalar_mask=masks,
        )

        if backbone == "fedu2":
            paths["masked_full"].parent.mkdir(parents=True, exist_ok=True)
            torch.save(masked_state, paths["masked_full"])
            masked_encoder, masked_is_wrapper = _extract_encoder_obj(masked_state)
            if not masked_is_wrapper:
                raise RuntimeError("masked FedU2 state lost encoder wrapper")
            _save_encoder_state(masked_encoder, paths["masked_encoder"])
        else:
            _save_encoder_state(masked_state, paths["masked_encoder"])

        # Re-load persisted mask and verify it matches the in-memory mask exactly.
        from algo.shapelet_scalar_mask import load_scalar_mask

        persisted = load_scalar_mask(str(paths["mask"]))
        if set(persisted) != set(masks) or any(
            not torch.equal(persisted[key], masks[key]) for key in masks
        ):
            raise RuntimeError("persisted scalar mask differs from in-memory mask")

        reference_original_slots = int(plan.get("original_slots", original_slots))
        reference_retained_slots = int(plan.get("retained_slots", reference_original_slots))
        meta = {
            "protocol_id": PROTOCOL_ID,
            "created_at": _now(),
            "dataset": dataset,
            "backbone": backbone,
            "prune_method": prune_method,
            "pruning_unit": "scalar_parameter",
            "slot_policy": "unchanged",
            "seed": SEED,
            "source_checkpoint": _rel(paths["ref_full_r20"]),
            "reference_plan": _rel(paths["ref_plan"]),
            "reference_cost_definition": plan.get("cost_definition"),
            "reference_total_cost": reference_total_cost,
            "reference_actual_deleted_cost": deleted_scalars,
            "reference_actual_cost_prune_rate": float(plan.get("actual_prune_rate", 0.0)),
            "reference_original_slots": reference_original_slots,
            "reference_retained_slots": reference_retained_slots,
            "reference_deleted_slots": int(plan.get("deleted_slots", 0)),
            "shapelet_scalar_total": int(stats["total_parameters"]),
            "scalar_deleted_parameters": int(stats["deleted_parameters"]),
            "scalar_retained_parameters": int(stats["retained_parameters"]),
            "scalar_actual_prune_rate": float(stats["actual_prune_rate"]),
            "scalar_original_slots": original_slots,
            "scalar_retained_slots": original_slots,
            "scalar_deleted_slots": 0,
            "scalar_slot_prune_rate": 0.0,
            "per_scale": stats["per_scale"],
            "per_branch": stats["per_branch"],
            "zero_check": zero_check,
            "forward_check": forward_info,
            "mask": _rel(paths["mask"]),
            "masked_encoder": _rel(paths["masked_encoder"]),
            "masked_full": _rel(paths["masked_full"]) if backbone == "fedu2" else None,
        }
        paths["mask_meta"].write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        log_path.write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "backbone": backbone,
                    "prune_method": prune_method,
                    "stats": stats,
                    "zero_check": zero_check,
                    "forward_check": forward_info,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rec = {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "stage": "prepare",
            "dataset": dataset,
            "backbone": backbone,
            "prune_method": prune_method,
            "status": "ok",
            "returncode": 0,
            "wall_sec": round(time.perf_counter() - started, 1),
            "log": _rel(log_path),
            "mask": _rel(paths["mask"]),
            "mask_meta": _rel(paths["mask_meta"]),
            "masked_encoder": _rel(paths["masked_encoder"]),
            "masked_full": _rel(paths["masked_full"]) if backbone == "fedu2" else None,
            "shapelet_scalar_total": int(stats["total_parameters"]),
            "scalar_deleted_parameters": int(stats["deleted_parameters"]),
            "scalar_retained_parameters": int(stats["retained_parameters"]),
            "scalar_actual_prune_rate": float(stats["actual_prune_rate"]),
            "scalar_original_slots": original_slots,
            "scalar_retained_slots": original_slots,
            "scalar_deleted_slots": 0,
            "scalar_slot_prune_rate": 0.0,
            "reference_total_cost": reference_total_cost,
            "reference_actual_deleted_cost": deleted_scalars,
            "reference_actual_prune_rate": float(plan.get("actual_prune_rate", 0.0)),
            "reference_original_slots": reference_original_slots,
            "reference_retained_slots": reference_retained_slots,
            "error": None,
        }
        _append_scalar_record(records, rec)
        _write_summary(records)
        print(
            f"[{_now()}] END {dataset}/{backbone}/{prune_method}/prepare "
            f"deleted={deleted_scalars}/{total_scalar} slots={original_slots}/{original_slots}",
            flush=True,
        )
    except Exception as exc:
        rec = {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "stage": "prepare",
            "dataset": dataset,
            "backbone": backbone,
            "prune_method": prune_method,
            "status": "fail",
            "returncode": 1,
            "wall_sec": round(time.perf_counter() - started, 1),
            "log": _rel(log_path),
            "error": f"{type(exc).__name__}: {exc}",
        }
        _append_scalar_record(records, rec)
        _write_summary(records)
        print(f"[{_now()}] FAIL {dataset}/{backbone}/{prune_method}/prepare: {exc}", flush=True)
        raise


def _run_ft_stage(
    *,
    stage: str,
    dataset: str,
    backbone: str,
    prune_method: str,
    paths: dict[str, Path],
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    if stage != "pruned_pre_ft":
        raise ValueError(f"unsupported FT stage: {stage}")
    encoder_checkpoint = paths["masked_encoder"]
    required = [encoder_checkpoint]

    if _stage_ok(records, dataset, backbone, prune_method, stage, required):
        print(f"[{_now()}] SKIP {dataset}/{backbone}/{prune_method}/{stage}", flush=True)
        return

    log_path = paths["log_dir"] / f"{stage}.log"
    cmd = _ft_cmd(
        dataset=dataset,
        probe_config=paths["probe_config"],
        encoder_checkpoint=encoder_checkpoint,
        scalar_mask=paths["mask"],
        description=f"d5scalar_{dataset}_{backbone}_{prune_method}_{stage}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    print(f"[{_now()}] START {dataset}/{backbone}/{prune_method}/{stage}", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{backbone}_{prune_method}_{stage}_{int(time.time())}",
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
        "backbone": backbone,
        "prune_method": prune_method,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 1),
        "log": _rel(log_path),
        "source_checkpoint": _rel(encoder_checkpoint),
        "scalar_mask": _rel(paths["mask"]),
        "description": f"d5scalar_{dataset}_{backbone}_{prune_method}_{stage}",
        "cmd": cmd,
        **stats,
        "error": None if ok else f"rc={rc}",
    }
    _append_scalar_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{backbone}/{prune_method}/{stage} "
        f"status={rec['status']} ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')} "
        f"ft100={rec.get('ft100p_mean')} wall={rec['wall_sec']}s",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"FT failed: {dataset}/{backbone}/{prune_method}/{stage}; see {log_path}")


def _run_arm(
    *,
    dataset: str,
    backbone: str,
    prune_method: str,
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    paths = _paths(dataset, backbone, prune_method)
    paths["ckpt_dir"].mkdir(parents=True, exist_ok=True)
    paths["stripped_dir"].mkdir(parents=True, exist_ok=True)
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    _write_configs(dataset, backbone)

    _run_prepare_stage(
        dataset=dataset,
        backbone=backbone,
        prune_method=prune_method,
        paths=paths,
        records=records,
        args=args,
    )
    _run_ft_stage(
        stage="pruned_pre_ft",
        dataset=dataset,
        backbone=backbone,
        prune_method=prune_method,
        paths=paths,
        records=records,
        args=args,
    )


def _state_text() -> str:
    if (OUT_ROOT / "WAITING").is_file():
        return "WAITING_REFERENCE"
    if (OUT_ROOT / "RUNNING").is_file():
        return "RUNNING"
    if (OUT_ROOT / "DONE").is_file():
        return "DONE"
    return "STOPPED/INCOMPLETE"


def _ref_stage_valid(rec: dict[str, Any] | None) -> bool:
    return bool(rec and rec.get("status") == "ok")


def _render_summary(
    records: dict[tuple[str, str, str, str], dict[str, Any]],
    ref_records: dict[tuple[str, str, str], dict[str, Any]],
) -> str:
    total_arms = len(DATASETS) * len(BACKBONES) * len(PRUNE_METHODS)
    arm_done = 0
    stage_done = 0
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for prune_method in PRUNE_METHODS:
                if all(
                    (dataset, backbone, prune_method, stage) in records
                    and records[(dataset, backbone, prune_method, stage)].get("status") == "ok"
                    for stage in STAGES
                ):
                    arm_done += 1
                stage_done += sum(
                    1
                    for stage in STAGES
                    if (dataset, backbone, prune_method, stage) in records
                    and records[(dataset, backbone, prune_method, stage)].get("status") == "ok"
                )

    lines = [
        "# Demo 5 数据集：幅度 / 随机参数量剪枝对比完整 Shapelet Knapsack",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{_state_text()}",
        f"- 进度：arms {arm_done}/{total_arms}；stages {stage_done}/{total_arms * len(STAGES)}",
        f"- 协议：K={NUM_CLIENTS}，α={ALPHA}，seed={SEED}，batch={BATCH_SIZE}；剪枝后直接评估，不做恢复训练；"
        "训练侧 `wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。",
        "- 标量剪枝口径：**不选择槽位、不删除完整 Shapelet**。幅度/随机均直接作用在完整 Shapelet 模板权重张量的"
        "标量参数点上（每个槽 `D × L` 个标量；不含 cross-correlation bias），总槽位始终保留 `320/320`。",
        "- 预算对齐：每个数据集的标量删除数严格设为参考 Knapsack 计划的 `actual_deleted_cost`，"
        "因而标量剪枝率与参考计划的成本剪枝率完全一致；报告的是实际删除标量数而非槽位数。",
        "- 幅度：全局绝对值最小的 Shapelet 标量点；随机：固定 `seed=42` 均匀随机抽取同数量标量点。",
        "- 参考结果：`Full@20` 和完整 Shapelet Knapsack 的 `Pruned@20` 直接复用 "
        f"`{_rel(REF_ROOT)}`，不重跑 20 轮全量训练。",
        f"- 下游探针：冻结 encoder + 线性头，FT `{FT_RATIOS}`，`ft_seeds={FT_SEEDS}`，"
        f"`val_split={FT_VAL_SPLIT}`，`max_epoch=200`。",
        f"- 实时查看：`tail -f {_rel(OUT_ROOT / 'status.jsonl')}`；本文件每阶段完成后自动更新。",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 是剪枝源模型；三列 `Pruned@20` 都是剪枝后直接评估，不做恢复训练。",
        "",
        "| Dataset | Backbone | Full@20 | Knapsack Pruned@20 | Magnitude Pruned@20 | Random Pruned@20 |",
        "|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            full20 = ref_records.get((dataset, backbone, "full_r20_ft")) if _ref_stage_valid(
                ref_records.get((dataset, backbone, "full_r20_ft"))
            ) else None
            knap_pre = ref_records.get((dataset, backbone, "pruned_pre_ft")) if _ref_stage_valid(
                ref_records.get((dataset, backbone, "pruned_pre_ft"))
            ) else None
            mag_pre = records.get((dataset, backbone, "magnitude", "pruned_pre_ft"))
            rand_pre = records.get((dataset, backbone, "random", "pruned_pre_ft"))
            lines.append(
                f"| {dataset} | {backbone} | {_record_ft_tuple(full20)} | "
                f"{_record_ft_tuple(knap_pre)} | {_record_ft_tuple(mag_pre)} | {_record_ft_tuple(rand_pre)} |"
            )

    lines += [
        "",
        "## 2. 结构预算对照",
        "",
        "| Dataset | Backbone | Shapelet scalar total | Ref Knapsack deleted cost | Magnitude deleted | Random deleted | Scalar prune rate | Ref retained slots | Scalar retained slots | Scalar slot prune |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            ref_prune = ref_records.get((dataset, backbone, "prune"))
            mag_prep = records.get((dataset, backbone, "magnitude", "prepare"))
            rand_prep = records.get((dataset, backbone, "random", "prepare"))
            if mag_prep and mag_prep.get("status") == "ok":
                scalar_total = int(mag_prep.get("shapelet_scalar_total", 0))
                scalar_deleted = int(mag_prep.get("scalar_deleted_parameters", 0))
                scalar_rate = float(mag_prep.get("scalar_actual_prune_rate", 0.0))
                scalar_slots = f"{mag_prep.get('scalar_retained_slots')}/{mag_prep.get('scalar_original_slots')}"
                scalar_slot_rate = float(mag_prep.get("scalar_slot_prune_rate", 0.0))
            else:
                scalar_total = None
                scalar_deleted = None
                scalar_rate = None
                scalar_slots = "—"
                scalar_slot_rate = None
            rand_deleted = (
                int(rand_prep.get("scalar_deleted_parameters"))
                if rand_prep and rand_prep.get("status") == "ok"
                else None
            )
            if ref_prune and ref_prune.get("status") == "ok":
                ref_deleted = int(ref_prune.get("actual_deleted_cost", 0))
                ref_slots = f"{ref_prune.get('retained_slots')}/{ref_prune.get('original_slots')}"
            else:
                ref_deleted = None
                ref_slots = "—"
            lines.append(
                f"| {dataset} | {backbone} | {scalar_total if scalar_total is not None else '—'} | "
                f"{ref_deleted if ref_deleted is not None else '—'} | "
                f"{scalar_deleted if scalar_deleted is not None else '—'} | "
                f"{rand_deleted if rand_deleted is not None else '—'} | {_fmt(scalar_rate)} | "
                f"{ref_slots} | {scalar_slots} | {_fmt(scalar_slot_rate)} |"
            )

    lines += [
        "",
        "## 3. 待完成阶段",
        "",
    ]
    pending = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for prune_method in PRUNE_METHODS:
                missing = [
                    stage
                    for stage in STAGES
                    if not (
                        (dataset, backbone, prune_method, stage) in records
                        and records[(dataset, backbone, prune_method, stage)].get("status") == "ok"
                    )
                ]
                if missing:
                    pending.append(
                        f"- `{dataset}` / `{backbone}` / `{prune_method}`：{', '.join(missing)}"
                    )
    lines += pending if pending else ["- 无，全部阶段已完成。"]

    lines += [
        "",
        "## 4. 产物与实时进度",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总 JSON：`{_rel(OUT_ROOT / 'summary.json')}`",
        f"- 标量掩码与元数据：`{_rel(OUT_ROOT / 'masks')}`（含每尺度/每分支标量统计）",
        f"- 日志：`{_rel(OUT_ROOT / 'logs')}`",
        f"- Checkpoints：`{_rel(OUT_ROOT / 'checkpoints')}`",
        f"- 参考队列：`{_rel(REF_ROOT)}`",
        "",
    ]
    return "\n".join(lines)


def _write_summary(records: dict[tuple[str, str, str, str], dict[str, Any]]) -> None:
    ref_records = _load_ref_records()
    text = _render_summary(records, ref_records)
    DATA_MD.write_text(text, encoding="utf-8")
    DOCS_MD.write_text(text, encoding="utf-8")
    (OUT_ROOT / "summary.md").write_text(text, encoding="utf-8")
    ref_keys = [
        (dataset, backbone, stage)
        for dataset in DATASETS
        for backbone in BACKBONES
        for stage in ("full_r20_ft", "prune", "pruned_pre_ft")
        if (dataset, backbone, stage) in ref_records
    ]
    summary_json = {
        "updated_at": _now(),
        "protocol_id": PROTOCOL_ID,
        "state": _state_text(),
        "protocol": {
            "datasets": list(DATASETS),
            "backbones": list(BACKBONES),
            "prune_methods": list(PRUNE_METHODS),
            "num_clients": NUM_CLIENTS,
            "alpha": ALPHA,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "full_rounds_reused": FULL_ROUNDS,
            "recovery_rounds": 0,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "ft_min_samples": FT_MIN_SAMPLES,
            "pruning_unit": "scalar_parameter",
            "slot_policy": "unchanged",
            "scalar_budget_rule": "exact reference plan actual_deleted_cost",
        },
        "records": [
            records[key]
            for key in sorted(
                records,
                key=lambda item: (
                    DATASETS.index(item[0]) if item[0] in DATASETS else 99,
                    BACKBONES.index(item[1]) if item[1] in BACKBONES else 99,
                    PRUNE_METHODS.index(item[2]) if item[2] in PRUNE_METHODS else 99,
                    STAGES.index(item[3]) if item[3] in STAGES else 99,
                ),
            )
        ],
        "reference_records": [ref_records[key] for key in ref_keys],
    }
    (OUT_ROOT / "summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _wait_for_reference(poll_seconds: int) -> None:
    poll_seconds = max(5, int(poll_seconds))
    while not (REF_ROOT / "DONE").is_file():
        if (REF_ROOT / "FAILED").is_file():
            detail = (REF_ROOT / "FAILED").read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"reference knapsack queue FAILED: {detail}")
        print(
            f"[{_now()}] WAITING reference DONE marker: {_rel(REF_ROOT / 'DONE')} "
            f"(poll={poll_seconds}s)",
            flush=True,
        )
        time.sleep(poll_seconds)
    print(f"[{_now()}] reference knapsack queue is DONE", flush=True)


def _estimate_minutes(
    datasets: list[str],
    backbones: list[str],
    prune_methods: list[str],
) -> tuple[float, dict[str, float]]:
    ref_records = _load_ref_records()
    detail: dict[str, float] = {}
    total = 0.0
    for dataset in datasets:
        for backbone in backbones:
            ft_rec = (
                ref_records.get((dataset, backbone, "pruned_pre_ft"))
                or ref_records.get((dataset, backbone, "full_r20_ft"))
            )
            if ft_rec and ft_rec.get("status") == "ok" and ft_rec.get("wall_sec") is not None:
                ft_min = float(ft_rec["wall_sec"]) / 60.0
            else:
                ft_min = float(EST_FT_MIN[dataset])
            per_method = ft_min + 0.1
            arm_group = per_method * len(prune_methods)
            detail[f"{dataset}/{backbone}"] = arm_group
            total += arm_group
    return total, detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--prune-methods", default=",".join(PRUNE_METHODS))
    parser.add_argument("--gpu", type=int, default=SERVER_GPU)
    parser.add_argument("--client-gpus", default=CLIENT_GPUS)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Ignore existing completed stage records")
    parser.add_argument(
        "--wait-for-reference",
        action="store_true",
        help="Wait for result/demo5_shapelet_knapsack/DONE before training.",
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    datasets = [item.strip() for item in str(args.datasets).split(",") if item.strip()]
    backbones = [item.strip() for item in str(args.backbones).split(",") if item.strip()]
    prune_methods = [item.strip() for item in str(args.prune_methods).split(",") if item.strip()]
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(f"unsupported dataset: {dataset}; expected one of {DATASETS}")
    for backbone in backbones:
        if backbone not in BACKBONES:
            raise SystemExit(f"unsupported backbone: {backbone}; expected one of {BACKBONES}")
    for method in prune_methods:
        if method not in PRUNE_METHODS:
            raise SystemExit(f"unsupported prune method: {method}; expected one of {PRUNE_METHODS}")

    total_min, detail = _estimate_minutes(datasets, backbones, prune_methods)
    print(
        json.dumps(
            {
                "estimate_minutes": round(total_min, 1),
                "estimate_hours": round(total_min / 60.0, 2),
                "detail_minutes": {k: round(v, 1) for k, v in detail.items()},
                "datasets": datasets,
                "backbones": backbones,
                "prune_methods": prune_methods,
                "wait_for_reference": bool(args.wait_for_reference),
                "note": "Estimate excludes waiting time for the reference knapsack queue.",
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
    waiting_marker = OUT_ROOT / "WAITING"
    done_marker = OUT_ROOT / "DONE"
    fail_marker = OUT_ROOT / "FAILED"
    for marker in (running_marker, waiting_marker, done_marker, fail_marker):
        if marker.exists():
            marker.unlink()

    records = {} if args.force else _load_scalar_records(OUT_ROOT / "status.jsonl")
    try:
        if args.wait_for_reference:
            waiting_marker.write_text(_now() + "\n", encoding="utf-8")
            _write_summary(records)
            _wait_for_reference(int(args.poll_seconds))
            waiting_marker.unlink()
        running_marker.write_text(_now() + "\n", encoding="utf-8")
        _write_summary(records)
        for dataset in datasets:
            for backbone in backbones:
                for prune_method in prune_methods:
                    _run_arm(
                        dataset=dataset,
                        backbone=backbone,
                        prune_method=prune_method,
                        records=records,
                        args=args,
                    )
        all_ok = all(
            (dataset, backbone, prune_method, stage) in records
            and records[(dataset, backbone, prune_method, stage)].get("status") == "ok"
            for dataset in datasets
            for backbone in backbones
            for prune_method in prune_methods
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
        for marker in (running_marker, waiting_marker):
            try:
                marker.unlink()
            except OSError:
                pass
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
