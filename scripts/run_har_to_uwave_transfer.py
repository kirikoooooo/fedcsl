#!/usr/bin/env python3
"""Cross-domain transfer from HAR round-100 encoders to UWaveGestureLibrary.

The HAR checkpoints use 9 input channels and a HAR-specific shapelet bank
([12, 24, 37, 50, 63, 76, 89, 102]).  UWave is a 3-channel, length-315
accelerometer dataset.  To preserve the pretrained shapelet bank, this script
keeps the HAR scale bank and adapts the first-layer channel dimension from 9
to 3 by selecting the HAR body-acceleration channels (0:3), which are the
closest semantic match to UWave's tri-axial accelerometer signal.  The final
linear classifier is replaced because UWave has 8 classes while HAR has 6.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blocks import LearningShapeletsModelMixDistances  # noqa: E402
from dataset_utils import load_from_tsfile_to_dataframe, reshape_dataframe_to_tensor  # noqa: E402
from utils import z_normalize  # noqa: E402


DEFAULT_METHODS = [
    {
        "key": "fedavg",
        "label": "FedAvg",
        "group": "Baseline",
        "checkpoint": "result/har_round_baselines/checkpoints/fedavg/har_round_fedavg_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedbyol",
        "label": "FedBYOL",
        "group": "Baseline",
        "checkpoint": "result/har_round_baselines/checkpoints/fedbyol/har_round_fedbyol_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedu2",
        "label": "FedU2",
        "group": "Baseline",
        "checkpoint": "result/har_round_baselines/checkpoints/fedu2/har_round_fedu2_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_ref",
        "label": "FedCSL ref",
        "group": "FedCSL",
        "checkpoint": "result/har_scale_idea_validation/checkpoints/baseline/har_scale_idea_baseline_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_cs_neg",
        "label": "FedCSL + CS-negative",
        "group": "FedCSL variant",
        "checkpoint": "result/har_scale_idea_validation/checkpoints/cross_scale_negative/har_scale_idea_cross_scale_negative_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_cs_pos",
        "label": "FedCSL + CS-positive",
        "group": "FedCSL variant",
        "checkpoint": "result/har_scale_idea_validation/checkpoints/cross_scale_positive/har_scale_idea_cross_scale_positive_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_scale_reg",
        "label": "FedCSL + ScaleReg",
        "group": "FedCSL variant",
        "checkpoint": "result/har_scale_idea_validation/checkpoints/scale_reg/har_scale_idea_scale_reg_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_dep_kernel",
        "label": "FedCSL + Dep-kernel",
        "group": "Dep-kernel",
        "checkpoint": "result/har_scale_dep_validation/checkpoints/scale_dep_kernel/har_scale_idea_scale_dep_kernel_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_dep_moment",
        "label": "FedCSL + Dep-moment",
        "group": "Dep-kernel",
        "checkpoint": "result/har_scale_dep_validation/checkpoints/scale_dep_moment/har_scale_idea_scale_dep_moment_k10_r200_s42_round100.pt",
    },
    {
        "key": "fedcsl_dep_cos2",
        "label": "FedCSL + Dep-cos2",
        "group": "Dep-kernel",
        "checkpoint": "result/har_scale_dep_validation/checkpoints/scale_dep_cos2/har_scale_idea_scale_dep_cos2_k10_r200_s42_round100.pt",
    },
    {
        "key": "random_init",
        "label": "Random-init control",
        "group": "Control",
        "checkpoint": None,
    },
]


HAR20_METHODS = [
    {
        "key": "fedavg20",
        "label": "FedAvg (20r)",
        "group": "FL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/checkpoints/HAR/2026-12-18-04slt_fedavg_baseline_HAR_k10_r20_s42_HAR_model_final_round.pt",
    },
    {
        "key": "fedprox20",
        "label": "FedProx (20r)",
        "group": "FL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/checkpoints/HAR/2026-12-18-05slt_fedprox_baseline_HAR_k10_r20_s42_HAR_model_final_round.pt",
    },
    {
        "key": "scaffold20",
        "label": "SCAFFOLD (20r)",
        "group": "FL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/stripped/scaffold_baseline_HAR.pt",
    },
    {
        "key": "fedbyol20",
        "label": "FedBYOL (20r)",
        "group": "Contrastive/SSL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/stripped/fedbyol_baseline_HAR.pt",
    },
    {
        "key": "fedu220",
        "label": "FedU2 (20r)",
        "group": "Contrastive/SSL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/stripped/fedu2_baseline_HAR.pt",
    },
    {
        "key": "orchestra20",
        "label": "Orchestra (20r)",
        "group": "Contrastive/SSL baseline (20r)",
        "checkpoint": "result/scale_loss_transfer_all/stripped/orchestra_baseline_HAR.pt",
    },
    {
        "key": "fedcsl20",
        "label": "FedCSL ref (20r)",
        "group": "FedCSL (20r)",
        "checkpoint": "result/scale_loss_transfer_all/checkpoints/HAR/2026-12-18-08slt_fedcsl_baseline_HAR_k10_r20_s42_HAR_model_final_round.pt",
    },
    {
        "key": "random_init",
        "label": "Random-init control",
        "group": "Control",
        "checkpoint": None,
    },
]


ENCODER_KEY_PREFIXES = (
    "shapelets_euclidean.",
    "shapelets_cosine.",
    "shapelets_cross_correlation.",
    "ln1.",
    "ln2.",
    "ln3.",
    "projection.",
    "projection2.",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_torch_state(path: Path) -> Dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "server_state" in state:
        state = state["server_state"]
    if not isinstance(state, dict):
        raise TypeError(f"unsupported checkpoint payload: {type(state)}")
    return state


def normalize_har_encoder_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    normalized: Dict[str, torch.Tensor] = {}
    for raw_key, value in state.items():
        key = raw_key[len("encoder.") :] if raw_key.startswith("encoder.") else raw_key
        if key.startswith(("linear.", "classifier.")):
            continue
        if key.startswith(ENCODER_KEY_PREFIXES):
            normalized[key] = value
    return normalized


def infer_har_shapelet_bank(state: Dict[str, torch.Tensor]) -> "OrderedDict[int, int]":
    scales: "OrderedDict[int, int]" = OrderedDict()
    idx = 0
    while f"shapelets_cross_correlation.blocks.{idx}.shapelets.weight" in state:
        eu = state[f"shapelets_euclidean.blocks.{idx}.shapelets"]
        co = state[f"shapelets_cosine.blocks.{idx}.shapelets"]
        cc = state[f"shapelets_cross_correlation.blocks.{idx}.shapelets.weight"]
        width = int(cc.shape[2])
        count = int(eu.shape[1] + co.shape[1] + cc.shape[0])
        scales[width] = count
        idx += 1
    if not scales:
        raise ValueError("could not infer HAR shapelet bank from checkpoint")
    return scales


def adapt_har_state_for_uwave(
    state: Dict[str, torch.Tensor],
    channel_mode: str,
) -> Dict[str, torch.Tensor]:
    """Map HAR's 9-channel shapelet filters to UWave's 3 channels.

    HAR channel order is [body_acc_x, body_acc_y, body_acc_z,
    body_gyro_x, body_gyro_y, body_gyro_z, total_acc_x, total_acc_y,
    total_acc_z].  Euclid/cosine shapelets have shape (in_channels, k, width);
    cross-correlation Conv1d weights have shape (out_channels, in_channels, width).
    """
    if channel_mode not in {"body_acc", "total_acc", "group_avg", "replicate"}:
        raise ValueError(f"unsupported channel_mode={channel_mode!r}")

    adapted: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith(("linear.", "classifier.")):
            continue

        if channel_mode == "replicate":
            adapted[key] = value
            continue

        if (
            key.startswith("shapelets_euclidean.")
            or key.startswith("shapelets_cosine.")
        ) and key.endswith(".shapelets"):
            if channel_mode == "body_acc":
                adapted[key] = value[0:3].contiguous()
            elif channel_mode == "total_acc":
                adapted[key] = value[6:9].contiguous()
            else:
                adapted[key] = torch.stack(
                    [value[0:3].mean(dim=0), value[3:6].mean(dim=0), value[6:9].mean(dim=0)],
                    dim=0,
                ).contiguous()
        elif (
            key.startswith("shapelets_cross_correlation.")
            and key.endswith(".shapelets.weight")
        ):
            if channel_mode == "body_acc":
                adapted[key] = value[:, 0:3, :].contiguous()
            elif channel_mode == "total_acc":
                adapted[key] = value[:, 6:9, :].contiguous()
            else:
                adapted[key] = torch.stack(
                    [value[:, 0:3, :].mean(dim=1), value[:, 3:6, :].mean(dim=1), value[:, 6:9, :].mean(dim=1)],
                    dim=1,
                ).contiguous()
        else:
            adapted[key] = value
    return adapted


def input_channel_mode(channel_mode: str) -> Tuple[int, str]:
    if channel_mode == "replicate":
        return 9, "replicate"
    return 3, "direct"


def prepare_input(x: torch.Tensor, effective_mode: str) -> torch.Tensor:
    if effective_mode == "replicate":
        return x.repeat(1, 3, 1)
    return x


def build_model(
    shapelet_bank: "OrderedDict[int, int]",
    in_channels: int,
    num_classes: int,
    seed: int,
    device: torch.device,
) -> LearningShapeletsModelMixDistances:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=shapelet_bank,
        in_channels=in_channels,
        num_classes=num_classes,
        dist_measure="mix",
        to_cuda=(device.type == "cuda"),
        device=device,
    )
    model.to(device)
    return model


def load_target_dataset(dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_path = ROOT / "Multivariate_ts" / dataset / f"{dataset}_TRAIN.ts"
    test_path = ROOT / "Multivariate_ts" / dataset / f"{dataset}_TEST.ts"
    train_df = load_from_tsfile_to_dataframe(
        str(train_path), return_separate_X_and_y=False, replace_missing_vals_with="NaN"
    )
    test_df = load_from_tsfile_to_dataframe(
        str(test_path), return_separate_X_and_y=False, replace_missing_vals_with="NaN"
    )
    x_train = z_normalize(reshape_dataframe_to_tensor(train_df.iloc[:, :-1])).astype(np.float32)
    x_test = z_normalize(reshape_dataframe_to_tensor(test_df.iloc[:, :-1])).astype(np.float32)
    y_train_raw = train_df.iloc[:, -1].to_numpy()
    y_test_raw = test_df.iloc[:, -1].to_numpy()
    classes = sorted(set(y_train_raw.tolist()) | set(y_test_raw.tolist()))
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_train = np.asarray([label_to_idx[label] for label in y_train_raw], dtype=np.int64)
    y_test = np.asarray([label_to_idx[label] for label in y_test_raw], dtype=np.int64)
    return x_train, y_train, x_test, y_test


@torch.no_grad()
def extract_features(
    model: LearningShapeletsModelMixDistances,
    x_np: np.ndarray,
    device: torch.device,
    effective_mode: str,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    chunks: List[np.ndarray] = []
    for start in range(0, len(x_np), batch_size):
        xb = torch.as_tensor(x_np[start : start + batch_size], dtype=torch.float32, device=device)
        xb = prepare_input(xb, effective_mode)
        chunks.append(model(xb, optimize=None).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def eval_model(
    model: LearningShapeletsModelMixDistances,
    x_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    effective_mode: str,
    batch_size: int = 64,
) -> Tuple[float, float]:
    model.eval()
    preds: List[np.ndarray] = []
    losses: List[float] = []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for start in range(0, len(x_np), batch_size):
        xb = torch.as_tensor(x_np[start : start + batch_size], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y_np[start : start + batch_size], dtype=torch.long, device=device)
        xb = prepare_input(xb, effective_mode)
        logits = model(xb, optimize="acc")
        losses.append(float(criterion(logits, yb).detach().cpu()))
        preds.append(logits.argmax(dim=1).detach().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    acc = float(accuracy_score(y_np, pred))
    loss = float(sum(losses) / max(1, len(y_np)))
    return acc, loss


def train_linear_probe(
    features_all: np.ndarray,
    y_train: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    features_test: np.ndarray,
    y_test: np.ndarray,
    *,
    num_classes: int,
    seed: int,
    device: torch.device,
    max_epoch: int,
    lr: float,
    wd: float,
    batch_size: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_train_t = torch.as_tensor(features_all[train_idx], dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train[train_idx], dtype=torch.long)
    x_val_t = torch.as_tensor(features_all[val_idx], dtype=torch.float32)
    y_val_t = torch.as_tensor(y_train[val_idx], dtype=torch.long)
    x_test_t = torch.as_tensor(features_test, dtype=torch.float32)
    y_test_t = torch.as_tensor(y_test, dtype=torch.long)

    probe = nn.Linear(int(features_all.shape[1]), num_classes).to(device)
    optimizer = optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(10, max_epoch // 10), min_lr=1e-4
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train_t, y_train_t),
        batch_size=max(4, min(batch_size, len(x_train_t))),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    def evaluate(x_t: torch.Tensor, y_t: torch.Tensor) -> Tuple[float, float]:
        probe.eval()
        with torch.no_grad():
            logits = probe(x_t.to(device))
            pred = logits.argmax(dim=1).cpu().numpy()
            loss = float(nn.functional.cross_entropy(logits, y_t.to(device)).detach().cpu())
        return float(accuracy_score(y_t.numpy(), pred)), loss

    best_score = (-1.0, -float("inf"))
    best_state = copy.deepcopy(probe.state_dict())
    best_epoch = 0
    for epoch in range(max_epoch):
        probe.train()
        losses: List[float] = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = criterion(probe(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step(float(np.mean(losses)) if losses else 0.0)
        val_acc, val_loss = evaluate(x_val_t, y_val_t)
        score = (val_acc, -val_loss)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(probe.state_dict())
            best_epoch = epoch + 1

    probe.load_state_dict(best_state)
    train_acc, train_loss = evaluate(x_train_t, y_train_t)
    val_acc, val_loss = evaluate(x_val_t, y_val_t)
    test_acc, test_loss = evaluate(x_test_t, y_test_t)
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "best_epoch": best_epoch,
    }


def train_full_finetune(
    shapelet_bank: "OrderedDict[int, int]",
    adapted_state: Optional[Dict[str, torch.Tensor]],
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    in_channels: int,
    effective_mode: str,
    num_classes: int,
    seed: int,
    device: torch.device,
    max_epoch: int,
    batch_size: int,
    lr_encoder: float,
    lr_head: float,
    wd: float,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = build_model(shapelet_bank, in_channels, num_classes, seed, device)
    if adapted_state is not None:
        missing, unexpected = model.load_state_dict(adapted_state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:5]}")
        unexpected_missing = set(missing) - {"linear.weight", "linear.bias"}
        if unexpected_missing:
            raise RuntimeError(f"missing encoder keys: {sorted(unexpected_missing)[:5]}")

    encoder_params = [
        param for name, param in model.named_parameters() if not name.startswith("linear.")
    ]
    head_params = list(model.linear.parameters())
    optimizer = optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=wd,
    )
    criterion = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.as_tensor(x_train[train_idx], dtype=torch.float32),
            torch.as_tensor(y_train[train_idx], dtype=torch.long),
        ),
        batch_size=max(2, min(batch_size, len(train_idx))),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_score = (-1.0, -float("inf"))
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    for epoch in range(max_epoch):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = prepare_input(xb, effective_mode)
            loss = criterion(model(xb, optimize="acc"), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_acc, val_loss = eval_model(
            model, x_train[val_idx], y_train[val_idx], device, effective_mode
        )
        score = (val_acc, -val_loss)
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch + 1

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    train_acc, train_loss = eval_model(
        model, x_train[train_idx], y_train[train_idx], device, effective_mode
    )
    val_acc, val_loss = eval_model(
        model, x_train[val_idx], y_train[val_idx], device, effective_mode
    )
    test_acc, test_loss = eval_model(model, x_test, y_test, device, effective_mode)
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "best_epoch": best_epoch,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def stats(values: Iterable[float]) -> Dict[str, Optional[float]]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def fmt_stat(value: Dict[str, Optional[float]]) -> str:
    if not value or value.get("mean") is None:
        return "pending"
    return f"{value['mean']:.4f} ± {value['std']:.4f}"


def write_outputs(
    out_dir: Path,
    data_md: Optional[Path],
    method_specs: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> None:
    aggregated: Dict[str, Dict[str, Any]] = {}
    for spec in method_specs:
        key = spec["key"]
        per_protocol: Dict[str, Any] = {}
        for protocol in ("lp", "ft"):
            vals = [
                record["test_acc"]
                for record in records
                if record.get("method") == key
                and record.get("protocol") == protocol
                and record.get("status") == "ok"
            ]
            per_protocol[protocol] = stats(vals)
        aggregated[key] = per_protocol

    random_key = "random_init"
    random_stats = aggregated.get(random_key, {})
    source_rounds = int(config.get("source_rounds", 100))
    source_label = "HAR-20r" if source_rounds == 20 else "HAR-100r"
    source_note = config.get("source_note")
    lines = [
        f"# {source_label} -> UWaveGestureLibrary cross-domain transfer",
        "",
        f"- Updated: {now()}",
        f"- Source: HAR round-{source_rounds} encoders from the listed methods.",
        "- Target: UWaveGestureLibrary (3 channels, length 315, 8 classes; 120 train / 320 test).",
        f"- Channel adaptation: `{config['channel_mode']}` (HAR body-acc channels 0:3 vs UWave tri-axial accelerometer); HAR scale bank `[12..102]` is preserved.",
        "- Head adaptation: the source 6-class linear head is replaced by a new 8-class head.",
        f"- Split: stratified {int(round((1.0 - config['val_fraction']) * 100))}% train / {int(round(config['val_fraction'] * 100))}% validation from the 120-sample UWave training split; official 320-sample test set; seeds={config['seeds']}.",
        f"- Linear probe: frozen adapted encoder, linear head (Adam lr={config['lp_lr']}, wd={config['lp_wd']}, epochs={config['lp_epochs']}).",
        f"- Full fine-tune: all encoder + head parameters (AdamW encoder lr={config['lr_encoder']}, head lr={config['lr_head']}, wd={config['wd']}, batch={config['batch_size']}, epochs={config['ft_epochs']}); best checkpoint selected by validation accuracy/loss.",
    ]
    if source_note:
        lines.append(f"- {source_note}")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Method | Group | Linear probe (FT 100%) | Full fine-tune |",
            "|---|---|---:|---:|",
        ]
    )

    for spec in method_specs:
        key = spec["key"]
        lp = aggregated[key]["lp"]
        ft = aggregated[key]["ft"]
        lines.append(
            f"| {spec['label']} | {spec['group']} | {fmt_stat(lp)} | {fmt_stat(ft)} |"
        )

    lines.extend(
        [
            "",
            "## Per-seed details",
            "",
            "| Method | Protocol | Seed | Val acc | Test acc | Best epoch |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    ordered = {
        spec["key"]: idx for idx, spec in enumerate(method_specs)
    }
    ordered_records = sorted(
        [r for r in records if r.get("status") == "ok"],
        key=lambda r: (ordered.get(r["method"], 999), 0 if r["protocol"] == "lp" else 1, int(r["seed"])),
    )
    for record in ordered_records:
        lines.append(
            f"| {record['method_label']} | {record['protocol']} | {record['seed']} | "
            f"{record['val_acc']:.4f} | {record['test_acc']:.4f} | {record.get('best_epoch', '-')} |"
        )

    lines.append("")
    text = "\n".join(lines) + "\n"

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "updated_at": now(),
        "config": config,
        "methods": [
            {
                "key": spec["key"],
                "label": spec["label"],
                "group": spec["group"],
                "checkpoint": spec["checkpoint"],
            }
            for spec in method_specs
        ],
        "aggregated": aggregated,
        "results": records,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    if data_md is not None:
        data_md.parent.mkdir(parents=True, exist_ok=True)
        data_md.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="UWaveGestureLibrary")
    parser.add_argument(
        "--method-set",
        default="100r",
        choices=["100r", "20r"],
        help="source checkpoint set: 100r HAR round-100 or 20r HAR scale_loss_transfer_all",
    )
    parser.add_argument(
        "--methods",
        default=None,
        help="comma-separated method keys",
    )
    parser.add_argument("--protocols", default="lp,ft", help="comma-separated: lp,ft")
    parser.add_argument(
        "--channel-mode",
        default="body_acc",
        choices=["body_acc", "total_acc", "group_avg", "replicate"],
    )
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lp-epochs", type=int, default=200)
    parser.add_argument("--lp-lr", type=float, default=1e-3)
    parser.add_argument("--lp-wd", type=float, default=1e-4)
    parser.add_argument("--ft-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-encoder", type=float, default=3e-4)
    parser.add_argument("--lr-head", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "result/har_to_uwave_transfer")
    parser.add_argument("--data-md", type=Path, default=ROOT / "data/har_to_uwave_transfer.md")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    available_specs = DEFAULT_METHODS if args.method_set == "100r" else HAR20_METHODS
    method_by_key = {spec["key"]: spec for spec in available_specs}
    if args.methods is None:
        selected_keys = [spec["key"] for spec in available_specs]
    else:
        selected_keys = [key.strip() for key in args.methods.split(",") if key.strip()]
    unknown = [key for key in selected_keys if key not in method_by_key]
    if unknown:
        raise SystemExit(f"unknown methods: {unknown}")
    method_specs = [method_by_key[key] for key in selected_keys]
    protocols = [item.strip() for item in args.protocols.split(",") if item.strip()]
    if not set(protocols).issubset({"lp", "ft"}):
        raise SystemExit(f"invalid protocols: {protocols}")
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]

    device_name = args.device
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "logs").mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    summary_path = args.out_dir / "summary.json"
    if args.resume and summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            records = list(existing.get("results", []))
        except Exception:
            records = []
    done = {
        (record["method"], record["protocol"], int(record["seed"]))
        for record in records
        if record.get("status") == "ok"
    }

    status_path = args.out_dir / "status.jsonl"
    status_stream = status_path.open("a" if args.resume else "w", encoding="utf-8")

    x_train, y_train, x_test, y_test = load_target_dataset(args.dataset)
    num_classes = int(len(np.unique(y_train)))
    in_channels, effective_mode = input_channel_mode(args.channel_mode)
    print(
        f"[transfer] dataset={args.dataset} train={x_train.shape} test={x_test.shape} "
        f"classes={num_classes} channel_mode={args.channel_mode} in_channels={in_channels} "
        f"device={device} seeds={seeds}",
        flush=True,
    )

    checkpoint_banks: Dict[str, "OrderedDict[int, int]"] = {}
    adapted_states: Dict[str, Dict[str, torch.Tensor]] = {}
    for spec in method_specs:
        if spec["checkpoint"] is None:
            continue
        ckpt_path = ROOT / spec["checkpoint"]
        if not ckpt_path.is_file():
            raise SystemExit(f"missing checkpoint: {ckpt_path}")
        state = load_torch_state(ckpt_path)
        state = normalize_har_encoder_state(state)
        bank = infer_har_shapelet_bank(state)
        checkpoint_banks[spec["key"]] = bank
        adapted_states[spec["key"]] = adapt_har_state_for_uwave(state, args.channel_mode)

    if checkpoint_banks:
        unique_banks = {tuple(bank.items()) for bank in checkpoint_banks.values()}
        if len(unique_banks) != 1:
            raise SystemExit("selected checkpoints have different shapelet banks")
        shapelet_bank = next(iter(checkpoint_banks.values()))
    else:
        # All selected methods are controls; use the HAR bank standard for this comparison.
        shapelet_bank = OrderedDict(
            [
                (12, 40),
                (24, 40),
                (37, 40),
                (50, 40),
                (63, 40),
                (76, 40),
                (89, 40),
                (102, 40),
            ]
        )

    config = {
        "dataset": args.dataset,
        "method_set": args.method_set,
        "source_rounds": 100 if args.method_set == "100r" else 20,
        "source_note": (
            "Source training: three pure baselines use wd=0, momentum=0; FedCSL/dep variants use wd=1e-4, momentum=0.9."
            if args.method_set == "100r"
            else "Source models: 20-round HAR checkpoints (K=10, alpha=0.1, seed=42) from scale_loss_transfer_all; no HAR retraining."
        ),
        "protocols": protocols,
        "channel_mode": args.channel_mode,
        "in_channels": in_channels,
        "shapelet_bank": {str(k): v for k, v in shapelet_bank.items()},
        "seeds": seeds,
        "val_fraction": args.val_fraction,
        "lp_epochs": args.lp_epochs,
        "lp_lr": args.lp_lr,
        "lp_wd": args.lp_wd,
        "ft_epochs": args.ft_epochs,
        "batch_size": args.batch_size,
        "lr_encoder": args.lr_encoder,
        "lr_head": args.lr_head,
        "wd": args.wd,
    }

    try:
        for protocol in protocols:
            for spec in method_specs:
                key = spec["key"]
                adapted = adapted_states.get(key)
                for seed in seeds:
                    run_key = (key, protocol, int(seed))
                    if run_key in done:
                        print(
                            f"[transfer] skip {key} {protocol} seed={seed} (already done)",
                            flush=True,
                        )
                        continue

                    if protocol == "lp":
                        model = build_model(shapelet_bank, in_channels, num_classes, seed, device)
                        if adapted is not None:
                            missing, unexpected = model.load_state_dict(adapted, strict=False)
                            if unexpected or set(missing) - {"linear.weight", "linear.bias"}:
                                raise RuntimeError(
                                    f"checkpoint load mismatch for {key}: "
                                    f"missing={missing}, unexpected={unexpected}"
                                )
                        features_all = extract_features(
                            model, x_train, device, effective_mode, batch_size=64
                        )
                        features_test = extract_features(
                            model, x_test, device, effective_mode, batch_size=64
                        )
                        train_idx, val_idx = train_test_split(
                            np.arange(len(y_train)),
                            test_size=args.val_fraction,
                            random_state=int(seed),
                            stratify=y_train,
                        )
                        metrics = train_linear_probe(
                            features_all,
                            y_train,
                            np.asarray(train_idx),
                            np.asarray(val_idx),
                            features_test,
                            y_test,
                            num_classes=num_classes,
                            seed=int(seed),
                            device=device,
                            max_epoch=args.lp_epochs,
                            lr=args.lp_lr,
                            wd=args.lp_wd,
                            batch_size=256,
                        )
                    else:
                        train_idx, val_idx = train_test_split(
                            np.arange(len(y_train)),
                            test_size=args.val_fraction,
                            random_state=int(seed),
                            stratify=y_train,
                        )
                        metrics = train_full_finetune(
                            shapelet_bank,
                            adapted,
                            x_train,
                            y_train,
                            np.asarray(train_idx),
                            np.asarray(val_idx),
                            x_test,
                            y_test,
                            in_channels=in_channels,
                            effective_mode=effective_mode,
                            num_classes=num_classes,
                            seed=int(seed),
                            device=device,
                            max_epoch=args.ft_epochs,
                            batch_size=args.batch_size,
                            lr_encoder=args.lr_encoder,
                            lr_head=args.lr_head,
                            wd=args.wd,
                        )

                    record = {
                        "ts": now(),
                        "method": key,
                        "method_label": spec["label"],
                        "group": spec["group"],
                        "checkpoint": spec["checkpoint"],
                        "protocol": protocol,
                        "seed": int(seed),
                        "status": "ok",
                        **metrics,
                    }
                    records.append(record)
                    status_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    status_stream.flush()
                    write_outputs(
                        args.out_dir,
                        args.data_md,
                        method_specs,
                        records,
                        config,
                    )
                    print(
                        f"[transfer] {key} {protocol} seed={seed} "
                        f"val={metrics['val_acc']:.4f} test={metrics['test_acc']:.4f} "
                        f"best_epoch={metrics.get('best_epoch')}",
                        flush=True,
                    )
    finally:
        status_stream.close()

    write_outputs(
        args.out_dir,
        args.data_md,
        method_specs,
        records,
        config,
    )
    print(f"[transfer] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
