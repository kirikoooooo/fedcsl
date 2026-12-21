#!/usr/bin/env python3
"""Benchmark shapelet structural pruning against dense and scalar-pruned encoders.

The benchmark runs one fresh worker process per dataset x variant so CUDA peak
memory is isolated.  It measures encoder-only inference and training-step
memory/latency, parameter counts, checkpoint size, and an analytical shapelet
core-work proxy.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.shapelet_knapsack import extract_encoder_state, torch_load  # noqa: E402
from blocks import LearningShapeletsModelMixDistances  # noqa: E402


DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

DEFAULT_OUT_ROOT = ROOT / "result" / "shapelet_prune_memory"
DEFAULT_DATA_MD = ROOT / "data" / "shapelet_prune_memory.md"
DEFAULT_DOCS_MD = ROOT / "docs" / "shapelet_prune_memory.md"
QUEUE_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune"
KNAPSACK_ROOT = QUEUE_ROOT / "knapsack"
SCALAR_ROOT = QUEUE_ROOT / "scalar"
SPECS_CSV = ROOT / "data" / "uea_dataset_specs.csv"

DEFAULT_DATASETS = ("Heartbeat", "EthanolConcentration", "FaceDetection")
DEFAULT_BACKBONES = ("fedavg",)
DEFAULT_VARIANTS = ("full", "knapsack", "scalar_magnitude", "scalar_random")

DATASET_SETTINGS = {
    "PEMS-SF": {"batch_size": 16, "checkpoint": True},
    "MotorImagery": {"batch_size": 4, "checkpoint": True},
    "EthanolConcentration": {"batch_size": 32, "checkpoint": False},
    "Heartbeat": {"batch_size": 32, "checkpoint": False},
    "FaceDetection": {"batch_size": 32, "checkpoint": False},
}

FALLBACK_LENGTHS = {
    "PEMS-SF": 144,
    "MotorImagery": 3000,
    "EthanolConcentration": 1751,
    "Heartbeat": 405,
    "FaceDetection": 62,
    "InsectWingbeat": 7,
}

VARIANT_LABELS = {
    "full": "Full dense",
    "knapsack": "Knapsack 物理剪枝",
    "scalar_magnitude": "标量幅度零填充",
    "scalar_random": "标量随机零填充",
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
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_specs() -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    with SPECS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = str(row.get("dataset", "")).strip()
            if not name:
                continue
            length_text = str(row.get("series_length") or "").strip()
            specs[name] = {
                "n_channels": int(float(row.get("n_channels") or 0)),
                "n_classes": int(float(row.get("n_classes") or 0)),
                "series_length": int(float(length_text)) if length_text else None,
            }
    return specs


def _paths(
    dataset: str,
    backbone: str,
    variant: str,
    *,
    knapsack_root: str | Path | None = None,
    scalar_root: str | Path | None = None,
) -> dict[str, Path]:
    knapsack_base = KNAPSACK_ROOT if knapsack_root is None else Path(knapsack_root)
    scalar_base = SCALAR_ROOT if scalar_root is None else Path(scalar_root)
    plan = knapsack_base / "plans" / dataset / backbone / "p50_knapsack_plan.json"
    if variant == "full":
        checkpoint = knapsack_base / "checkpoints" / dataset / backbone / "full_r20.pt"
    elif variant == "knapsack":
        checkpoint = knapsack_base / "checkpoints" / dataset / backbone / "pruned_r20_encoder.pt"
    elif variant == "scalar_magnitude":
        checkpoint = (
            scalar_base / "checkpoints" / dataset / backbone / "magnitude" / "masked_r20_encoder.pt"
        )
    elif variant == "scalar_random":
        checkpoint = (
            scalar_base / "checkpoints" / dataset / backbone / "random" / "masked_r20_encoder.pt"
        )
    else:
        raise ValueError(f"unknown variant: {variant}")
    return {"plan": plan, "checkpoint": checkpoint}


def _layout_for_variant(plan: dict[str, Any], variant: str) -> tuple[dict[int, int], dict[int, tuple[int, int, int]]]:
    if variant == "knapsack":
        slots_raw = plan["shapelets_size_and_len"]
        counts_raw = plan["mix_branch_counts"]
    else:
        slots_raw = plan["original_shapelets_size_and_len"]
        counts_raw = plan["original_mix_branch_counts"]
    slots = {int(length): int(count) for length, count in slots_raw.items()}
    counts = {
        int(length): tuple(int(value) for value in values)
        for length, values in counts_raw.items()
    }
    if sorted(slots) != sorted(counts):
        raise RuntimeError(f"layout scale mismatch: {sorted(slots)} != {sorted(counts)}")
    for length, total in slots.items():
        if sum(counts[length]) != total:
            raise RuntimeError(f"branch counts at length {length} do not sum to {total}")
    return slots, counts


def _shapelet_parameter_count(state: dict[str, Any]) -> int:
    total = 0
    for key, value in state.items():
        if "shapelets" not in str(key):
            continue
        if "prodictor" in str(key):
            continue
        if hasattr(value, "numel"):
            total += int(value.numel())
    return total


def _core_work_proxy(
    slots: dict[int, int],
    counts: dict[int, tuple[int, int, int]],
    in_channels: int,
    input_length: int,
    batch_size: int,
) -> int:
    total = 0
    for length in sorted(slots):
        windows = int(input_length) - int(length) + 1
        if windows <= 0:
            raise ValueError(
                f"input length {input_length} is shorter than shapelet length {length}"
            )
        retained = int(sum(counts[length]))
        total += int(batch_size) * int(in_channels) * retained * int(length) * windows
    return int(total)


def _unfold_elements_proxy(
    counts: dict[int, tuple[int, int, int]],
    in_channels: int,
    input_length: int,
    batch_size: int,
) -> int:
    total = 0
    for length, branches in sorted(counts.items()):
        windows = int(input_length) - int(length) + 1
        if windows <= 0:
            continue
        explicit_unfold_branches = int(branches[0] > 0) + int(branches[1] > 0)
        total += int(batch_size) * int(in_channels) * explicit_unfold_branches * windows * int(length)
    return int(total)


def _bytes_to_mb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / (1024.0 * 1024.0), 3)


def _disable_internal_memory_profiling(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_peak_mem_measured"):
            module._peak_mem_measured = True
        if hasattr(module, "_bw_peak_mem_measured"):
            module._bw_peak_mem_measured = True
        if hasattr(module, "_bw_profiling_enabled"):
            module._bw_profiling_enabled = False


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _require_cuda(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit("GPU-only benchmark: --device must be cuda or cuda:<index>; CPU estimation is forbidden")
    if not torch.cuda.is_available():
        raise SystemExit("GPU-only benchmark: CUDA is not available")
    return device


def _measure_forward(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            output = model(inputs, optimize=None)
            del output
    _cuda_sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        gc.collect()
        baseline = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline = None

    timings_ms: list[float] = []
    output_shape: list[int] | None = None
    with torch.no_grad():
        for _ in range(repeats):
            _cuda_sync(device)
            start = time.perf_counter()
            output = model(inputs, optimize=None)
            _cuda_sync(device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            timings_ms.append(elapsed_ms)
            output_shape = [int(dim) for dim in output.shape]
            del output
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        peak_allocated_mb = _bytes_to_mb(peak)
        peak_delta_mb = _bytes_to_mb(max(peak - int(baseline), 0))
    else:
        peak_allocated_mb = None
        peak_delta_mb = None
    return {
        "status": "ok",
        "ms": round(statistics.median(timings_ms), 3),
        "ms_all": [round(value, 3) for value in timings_ms],
        "baseline_allocated_mb": _bytes_to_mb(baseline),
        "peak_allocated_mb": peak_allocated_mb,
        "peak_delta_mb": peak_delta_mb,
        "output_shape": output_shape,
    }


def _measure_train_step(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.0, weight_decay=0.0)

    def _step() -> None:
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs, optimize=None)
        loss = output.float().square().mean()
        loss.backward()
        optimizer.step()

    for _ in range(max(0, warmup)):
        _step()
    _cuda_sync(device)
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        baseline = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline = None

    timings_ms: list[float] = []
    for _ in range(repeats):
        _cuda_sync(device)
        start = time.perf_counter()
        _step()
        _cuda_sync(device)
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        peak_allocated_mb = _bytes_to_mb(peak)
        peak_delta_mb = _bytes_to_mb(max(peak - int(baseline), 0))
    else:
        peak_allocated_mb = None
        peak_delta_mb = None
    return {
        "status": "ok",
        "ms": round(statistics.median(timings_ms), 3),
        "ms_all": [round(value, 3) for value in timings_ms],
        "baseline_allocated_mb": _bytes_to_mb(baseline),
        "peak_allocated_mb": peak_allocated_mb,
        "peak_delta_mb": peak_delta_mb,
    }


def _run_worker(args: argparse.Namespace) -> int:
    specs = _load_specs()
    dataset = str(args.dataset)
    backbone = str(args.backbone)
    variant = str(args.variant)
    if dataset not in specs:
        raise SystemExit(f"unknown dataset: {dataset}")
    if variant not in DEFAULT_VARIANTS:
        raise SystemExit(f"unknown variant: {variant}")

    settings = DATASET_SETTINGS.get(
        dataset,
        {"batch_size": 32, "checkpoint": False},
    )
    batch_size = int(args.batch_size) if args.batch_size is not None else int(settings["batch_size"])
    checkpoint = bool(settings["checkpoint"])
    input_length = int(args.input_length) if args.input_length else (
        specs[dataset]["series_length"] or FALLBACK_LENGTHS.get(dataset)
    )
    if not input_length:
        raise SystemExit(f"input length is unknown for {dataset}; pass --input-length")

    paths = _paths(
        dataset,
        backbone,
        variant,
        knapsack_root=getattr(args, "knapsack_root", None),
        scalar_root=getattr(args, "scalar_root", None),
    )
    plan_path = paths["plan"]
    checkpoint_path = paths["checkpoint"]
    if not plan_path.is_file():
        raise SystemExit(f"missing plan: {plan_path}")
    if not checkpoint_path.is_file():
        raise SystemExit(f"missing checkpoint: {checkpoint_path}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    slots, branch_counts = _layout_for_variant(plan, variant)
    in_channels = int(plan["in_channels"])
    num_classes = int(specs[dataset]["n_classes"]) or int(plan.get("num_classes") or 2)
    raw_state = torch_load(str(checkpoint_path))
    state, _is_wrapper = extract_encoder_state(raw_state)

    device = _require_cuda(str(args.device))
    torch.cuda.set_device(device)
    torch.manual_seed(int(args.seed))

    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=slots,
        in_channels=in_channels,
        num_classes=num_classes,
        dist_measure="mix",
        to_cuda=device.type == "cuda",
        checkpoint=checkpoint,
        device=device,
        mix_branch_counts=branch_counts,
    )
    load_result = model.load_state_dict(state, strict=True)
    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    model.to(device)
    _disable_internal_memory_profiling(model)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    inputs = torch.randn(
        (batch_size, in_channels, input_length),
        generator=generator,
        dtype=torch.float32,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    total_params = sum(int(param.numel()) for param in model.parameters())
    param_bytes = sum(int(param.numel() * param.element_size()) for param in model.parameters())
    shapelet_params = _shapelet_parameter_count(state)
    result: dict[str, Any] = {
        "ts": _now(),
        "dataset": dataset,
        "backbone": backbone,
        "variant": variant,
        "variant_label": VARIANT_LABELS[variant],
        "allocation_mode": plan.get("allocation_mode") if variant == "knapsack" else None,
        "status": "ok",
        "device": str(device),
        "batch_size": batch_size,
        "input_length": input_length,
        "input_shape": [batch_size, in_channels, input_length],
        "in_channels": in_channels,
        "num_classes": num_classes,
        "checkpointing": checkpoint,
        "slots": int(sum(slots.values())),
        "original_slots": int(plan["original_slots"]),
        "branch_counts": {str(key): [int(v) for v in value] for key, value in branch_counts.items()},
        "deleted_branch_totals": plan.get("deleted_branch_totals") if variant == "knapsack" else None,
        "retained_branch_totals": plan.get("retained_branch_totals") if variant == "knapsack" else None,
        "shapelet_params": shapelet_params,
        "total_params": total_params,
        "param_bytes": param_bytes,
        "param_mb": _bytes_to_mb(param_bytes),
        "checkpoint_path": _rel(checkpoint_path),
        "checkpoint_size_mb": round(checkpoint_path.stat().st_size / (1024.0 * 1024.0), 3),
        "core_work_proxy_per_batch": _core_work_proxy(
            slots,
            branch_counts,
            in_channels,
            input_length,
            batch_size,
        ),
        "unfold_elements_proxy_per_batch": _unfold_elements_proxy(
            branch_counts,
            in_channels,
            input_length,
            batch_size,
        ),
        "modes": {},
        "error": None,
    }

    try:
        result["modes"]["forward"] = _measure_forward(
            model,
            inputs,
            device=device,
            warmup=int(args.warmup),
            repeats=int(args.repeats),
        )
    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["modes"]["forward"] = {"status": "oom", "error": str(exc)}
        result["error"] = f"forward OOM: {exc}"
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if result["status"] == "ok":
        try:
            inputs.requires_grad_(True)
            result["modes"]["train"] = _measure_train_step(
                model,
                inputs,
                device=device,
                warmup=int(args.warmup),
                repeats=int(args.repeats),
            )
        except torch.cuda.OutOfMemoryError as exc:
            result["status"] = "oom"
            result["modes"]["train"] = {"status": "oom", "error": str(exc)}
            result["error"] = f"train OOM: {exc}"
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.worker_out:
        out_path = Path(args.worker_out)
        _atomic_write(out_path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


def _run_variant_subprocess(
    *,
    dataset: str,
    backbone: str,
    variant: str,
    batch_size: int,
    device: str,
    warmup: int,
    repeats: int,
    seed: int,
    worker_dir: Path,
    knapsack_root: str | None = None,
    scalar_root: str | None = None,
) -> dict[str, Any]:
    worker_out = worker_dir / f"{dataset}_{backbone}_{variant}_b{batch_size}.json"
    if worker_out.exists():
        worker_out.unlink()
    cmd = [
        PY,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--dataset",
        dataset,
        "--backbone",
        backbone,
        "--variant",
        variant,
        "--batch-size",
        str(batch_size),
        "--device",
        device,
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--seed",
        str(seed),
        "--worker-out",
        str(worker_out),
    ]
    if knapsack_root:
        cmd += ["--knapsack-root", str(knapsack_root)]
    if scalar_root:
        cmd += ["--scalar-root", str(scalar_root)]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0 or not worker_out.is_file():
        return {
            "dataset": dataset,
            "backbone": backbone,
            "variant": variant,
            "variant_label": VARIANT_LABELS[variant],
            "status": "error",
            "batch_size": batch_size,
            "error": f"worker rc={proc.returncode}: {(proc.stderr or proc.stdout)[-2000:]}",
        }
    result = json.loads(worker_out.read_text(encoding="utf-8"))
    result["worker_cmd"] = cmd
    return result


def _format_value(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _mode_value(result: dict[str, Any], mode: str, key: str) -> Any:
    mode_result = (result.get("modes") or {}).get(mode) or {}
    return mode_result.get(key)


def _add_ratios(record: dict[str, Any]) -> None:
    variants = record.get("variants") or {}
    full = variants.get("full") or {}
    for variant in variants:
        item = variants[variant]
        item["ratios_vs_full"] = {
            "peak_forward_mem": _ratio(
                _mode_value(item, "forward", "peak_allocated_mb"),
                _mode_value(full, "forward", "peak_allocated_mb"),
            ),
            "peak_train_mem": _ratio(
                _mode_value(item, "train", "peak_allocated_mb"),
                _mode_value(full, "train", "peak_allocated_mb"),
            ),
            "forward_ms": _ratio(
                _mode_value(item, "forward", "ms"),
                _mode_value(full, "forward", "ms"),
            ),
            "train_ms": _ratio(
                _mode_value(item, "train", "ms"),
                _mode_value(full, "train", "ms"),
            ),
            "core_work_proxy": _ratio(
                item.get("core_work_proxy_per_batch"),
                full.get("core_work_proxy_per_batch"),
            ),
            "shapelet_params": _ratio(
                item.get("shapelet_params"),
                full.get("shapelet_params"),
            ),
        }


def _render_markdown(payload: dict[str, Any]) -> str:
    selected_datasets = sorted(
        {str(record.get("dataset")) for record in payload.get("datasets", {}).values()}
    )
    lines: list[str] = [
        "# Shapelet 剪枝显存与计算基准",
        "",
        f"- 生成时间：`{payload['generated_at']}`",
        f"- 设备：`{payload['device']}`（仅 CUDA 实测，禁止 CPU 估算）",
        f"- 骨干：`{', '.join(payload['backbones'])}`（FedAvg 与 FedU2 共享同一 Shapelet encoder 结构）",
        f"- 每阶段测量：warmup={payload['warmup']}，repeats={payload['repeats']}",
        "- 训练步：encoder forward + 特征 MSE backward + SGD(lr=0.01, momentum=0, wd=0)，与纯 FedAvg 控制配置一致。",
        "- 峰值显存：每个 dataset × variant 使用独立子进程，warmup 后重置 `torch.cuda.max_memory_allocated`。",
        "- 结构计算量代理：`Batch × C × Σ_slots(N_scale × L_scale × (T - L_scale + 1))`，对应每个窗口、每个 shapelet 的核心比对/卷积工作量。",
        "",
        "## 数据集选择",
        "",
        f"本次实测数据集：`{'`, `'.join(selected_datasets)}`；各数据集尺寸、batch 与是否 checkpoint 见下文。",
        "",
    ]

    for dataset, record in payload.get("datasets", {}).items():
        lines.extend([f"## {dataset}", ""])
        lines.append(
            f"请求 batch={record['requested_batch_size']}，实际 batch={record['batch_size_used']}，"
            f"输入形状=`{record['input_shape']}`，gradient checkpointing={record['checkpointing']}。"
        )
        knapsack_item = (record.get("variants") or {}).get("knapsack") or {}
        if knapsack_item.get("allocation_mode"):
            deleted_totals = knapsack_item.get("deleted_branch_totals") or {}
            retained_totals = knapsack_item.get("retained_branch_totals") or {}
            lines.append(
                "- Knapsack 分支分配：`{mode}`；删除槽位 `{deleted}`，保留槽位 `{retained}`".format(
                    mode=knapsack_item.get("allocation_mode"),
                    deleted=deleted_totals,
                    retained=retained_totals,
                )
            )
        lines.append("")
        lines.extend(
            [
                "### 结构与显存",
                "",
                "| 变体 | 槽位 | Shapelet 参数 | 总参数 | Ckpt (MB) | Forward 峰值 (MB) | Train 峰值 (MB) | Train 峰值/Full |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, item in record["variants"].items():
            peak_fwd = _mode_value(item, "forward", "peak_allocated_mb")
            peak_train = _mode_value(item, "train", "peak_allocated_mb")
            mem_ratio = (item.get("ratios_vs_full") or {}).get("peak_train_mem")
            label = item.get("variant_label") or VARIANT_LABELS.get(variant, variant)
            if item.get("status") == "oom":
                peak_fwd_text = "OOM" if _mode_value(item, "forward", "status") == "oom" else _format_value(peak_fwd, 1)
                peak_train_text = "OOM" if _mode_value(item, "train", "status") == "oom" else _format_value(peak_train, 1)
            else:
                peak_fwd_text = _format_value(peak_fwd, 1)
                peak_train_text = _format_value(peak_train, 1)
            lines.append(
                "| {label} | {slots} | {sp} | {tp} | {ckpt} | {fwd} | {train} | {ratio} |".format(
                    label=label,
                    slots=item.get("slots", "—"),
                    sp=f"{item.get('shapelet_params', 0) / 1e6:.2f}M" if item.get("shapelet_params") else "—",
                    tp=f"{item.get('total_params', 0) / 1e6:.2f}M" if item.get("total_params") else "—",
                    ckpt=_format_value(item.get("checkpoint_size_mb"), 2),
                    fwd=peak_fwd_text,
                    train=peak_train_text,
                    ratio=_format_value(mem_ratio, 3),
                )
            )
        lines.append("")
        lines.extend(
            [
                "### 计算与耗时",
                "",
                "| 变体 | Forward (ms) | Train step (ms) | Train 耗时/Full | 核心计算量代理 | 计算量/Full |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, item in record["variants"].items():
            ratios = item.get("ratios_vs_full") or {}
            label = item.get("variant_label") or VARIANT_LABELS.get(variant, variant)
            lines.append(
                "| {label} | {fwd} | {train} | {time_ratio} | {work} | {work_ratio} |".format(
                    label=label,
                    fwd=_format_value(_mode_value(item, "forward", "ms"), 2),
                    train=_format_value(_mode_value(item, "train", "ms"), 2),
                    time_ratio=_format_value(ratios.get("train_ms"), 3),
                    work=f"{item.get('core_work_proxy_per_batch', 0) / 1e9:.3f}G" if item.get("core_work_proxy_per_batch") else "—",
                    work_ratio=_format_value(ratios.get("core_work_proxy"), 3),
                )
            )
        lines.append("")

    lines.extend(["## 结论", ""])
    for dataset, record in payload.get("datasets", {}).items():
        variants = record.get("variants") or {}
        full = variants.get("full") or {}
        knapsack = variants.get("knapsack") or {}
        ratios = knapsack.get("ratios_vs_full") or {}
        mem_ratio = ratios.get("peak_train_mem")
        time_ratio = ratios.get("train_ms")
        work_ratio = ratios.get("core_work_proxy")
        param_ratio = ratios.get("shapelet_params")
        if knapsack.get("status") == "ok":
            lines.append(
                f"- **{dataset}**：Knapsack 保留 {knapsack.get('slots')}/{knapsack.get('original_slots')} 槽，"
                f"Shapelet 参数为 Full 的 {_format_value(param_ratio, 3)}，核心计算量代理为 Full 的 {_format_value(work_ratio, 3)}，"
                f"训练峰值显存为 Full 的 {_format_value(mem_ratio, 3)}，训练步耗时为 Full 的 {_format_value(time_ratio, 3)}。"
            )
        else:
            lines.append(f"- **{dataset}**：Knapsack 基准失败：{knapsack.get('error')}")
        scalar_mag = variants.get("scalar_magnitude") or {}
        scalar_rand = variants.get("scalar_random") or {}
        if scalar_mag.get("status") == "ok" and scalar_rand.get("status") == "ok":
            lines.append(
                f"  - 标量零填充对照：幅度/随机均保持 {scalar_mag.get('slots')} 槽，"
                f"训练峰值显存比 Full 为 {_format_value((scalar_mag.get('ratios_vs_full') or {}).get('peak_train_mem'), 3)} / "
                f"{_format_value((scalar_rand.get('ratios_vs_full') or {}).get('peak_train_mem'), 3)}，"
                f"训练步耗时比 Full 为 {_format_value((scalar_mag.get('ratios_vs_full') or {}).get('train_ms'), 3)} / "
                f"{_format_value((scalar_rand.get('ratios_vs_full') or {}).get('train_ms'), 3)}。"
            )
    lines.extend(
        [
            "",
            "说明：只有完整槽位物理删除（Knapsack）缩小张量形状、参数量和 dense 计算；标量零填充仅改变数值而保留密集形状，因此不能带来真实的显存或计算加速。",
            "",
        ]
    )
    return "\n".join(lines)


def _run_driver(args: argparse.Namespace) -> int:
    _require_cuda(str(args.device))
    datasets = [item.strip() for item in str(args.datasets).split(",") if item.strip()]
    backbones = [item.strip() for item in str(args.backbones).split(",") if item.strip()]
    variants = [item.strip() for item in str(args.variants).split(",") if item.strip()]
    for variant in variants:
        if variant not in DEFAULT_VARIANTS:
            raise SystemExit(f"unknown variant: {variant}")

    out_root = Path(args.out_root)
    worker_dir = out_root / "raw"
    worker_dir.mkdir(parents=True, exist_ok=True)
    specs = _load_specs()
    payload: dict[str, Any] = {
        "generated_at": _now(),
        "device": str(args.device),
        "knapsack_root": _rel(Path(args.knapsack_root)) if getattr(args, "knapsack_root", None) else _rel(KNAPSACK_ROOT),
        "scalar_root": _rel(Path(args.scalar_root)) if getattr(args, "scalar_root", None) else _rel(SCALAR_ROOT),
        "backbones": backbones,
        "variants": variants,
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "datasets": {},
    }

    any_success = False
    for backbone in backbones:
        for dataset in datasets:
            settings = DATASET_SETTINGS.get(dataset, {"batch_size": 32, "checkpoint": False})
            requested_batch = int(args.batch_size) if args.batch_size is not None else int(settings["batch_size"])
            input_length = int(args.input_length) if args.input_length else (
                specs[dataset]["series_length"] or FALLBACK_LENGTHS.get(dataset)
            )
            if not input_length:
                raise SystemExit(f"input length is unknown for {dataset}; pass --input-length")
            record_key = dataset if len(backbones) == 1 else f"{dataset}/{backbone}"

            batch = requested_batch
            attempts: list[dict[str, Any]] = []
            selected_variants: dict[str, Any] = {}
            while batch >= 1:
                print(f"[{_now()}] BENCH {dataset}/{backbone} batch={batch}", flush=True)
                current: dict[str, Any] = {}
                any_oom = False
                any_error = False
                for variant in variants:
                    print(f"[{_now()}]   variant={variant}", flush=True)
                    item = _run_variant_subprocess(
                        dataset=dataset,
                        backbone=backbone,
                        variant=variant,
                        batch_size=batch,
                        device=str(args.device),
                        warmup=int(args.warmup),
                        repeats=int(args.repeats),
                        seed=int(args.seed),
                        worker_dir=worker_dir,
                        knapsack_root=getattr(args, "knapsack_root", None),
                        scalar_root=getattr(args, "scalar_root", None),
                    )
                    current[variant] = item
                    if item.get("status") == "oom":
                        any_oom = True
                    elif item.get("status") != "ok":
                        any_error = True
                    print(
                        f"[{_now()}]   {variant}: status={item.get('status')} "
                        f"train_ms={_mode_value(item, 'train', 'ms')} "
                        f"peak_train_mb={_mode_value(item, 'train', 'peak_allocated_mb')}",
                        flush=True,
                    )
                attempts.append({"batch_size": batch, "results": current})
                if any_oom and not bool(args.no_batch_fallback) and batch > 1:
                    batch = max(1, batch // 2)
                    print(f"[{_now()}] OOM detected; retrying {dataset}/{backbone} at batch={batch}", flush=True)
                    continue
                if any_error:
                    selected_variants = current
                    break
                selected_variants = current
                break

            _add_ratios({"variants": selected_variants})
            record = {
                "dataset": dataset,
                "backbone": backbone,
                "requested_batch_size": requested_batch,
                "batch_size_used": batch,
                "input_length": input_length,
                "input_shape": [batch, int(specs[dataset]["n_channels"]), input_length],
                "checkpointing": bool(settings["checkpoint"]),
                "attempts": [
                    {
                        "batch_size": attempt["batch_size"],
                        "statuses": {
                            key: value.get("status") for key, value in attempt["results"].items()
                        },
                    }
                    for attempt in attempts
                ],
                "variants": selected_variants,
            }
            payload["datasets"][record_key] = record
            if any(value.get("status") == "ok" for value in selected_variants.values()):
                any_success = True
            _atomic_write(out_root / "results.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    markdown = _render_markdown(payload)
    _atomic_write(out_root / "summary.md", markdown)
    if args.data_md:
        _atomic_write(Path(args.data_md), markdown)
    if args.docs_md:
        _atomic_write(Path(args.docs_md), markdown)
    print(f"[{_now()}] wrote {_rel(out_root / 'results.json')}", flush=True)
    return 0 if any_success else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--backbones", default=",".join(DEFAULT_BACKBONES))
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--input-length", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-batch-fallback", action="store_true")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--data-md", default=str(DEFAULT_DATA_MD))
    parser.add_argument("--docs-md", default=str(DEFAULT_DOCS_MD))
    parser.add_argument("--knapsack-root", default=None, help="Override knapsack plans/checkpoints root")
    parser.add_argument("--scalar-root", default=None, help="Override scalar-pruned checkpoints root")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--backbone", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--variant", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.worker:
        if not args.dataset or not args.backbone or not args.variant:
            raise SystemExit("--worker requires --dataset --backbone --variant")
        return _run_worker(args)
    return _run_driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
