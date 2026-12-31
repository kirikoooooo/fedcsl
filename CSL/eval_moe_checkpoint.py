#!/usr/bin/env python3
"""Evaluate a saved MoE checkpoint with scorer-weighted global inference."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tsaug
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from distance_module import list_distance_modules  # noqa: E402
from fedavg_train import (  # noqa: E402
    _encode_labels,
    classification_metrics_from_probs,
    format_metrics,
    linear_probe_eval,
    moe_weighted_representation,
)
from moe_scorer import MoELinearModuleScorer, module_feature_layout  # noqa: E402
from train import LearningShapeletsCL  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402


def _resolve_dataset_path(raw_path: str, dataset: str) -> str:
    path = Path(raw_path)
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, HERE / path]
    for candidate in candidates:
        if (candidate / dataset).exists():
            return str(candidate)
    return str(candidates[-1])


def load_checkpoint_data(ckpt_args: dict):
    dataset = str(ckpt_args["dataset"])
    dataset_path = _resolve_dataset_path(str(ckpt_args["dataset_path"]), dataset)
    X_train, y_train, X_test, y_test = TSC_multivariate_data_loader(
        dataset_path, dataset
    )
    X_train_raw = np.asarray(X_train, dtype=np.float32).copy()
    X_test_raw = np.asarray(X_test, dtype=np.float32).copy()
    input_normalization = ckpt_args.get("input_normalization", ["z", "z"])
    if input_normalization[0] == "z":
        X_train = z_normalize(X_train).astype(np.float32)
    else:
        X_train = np.asarray(X_train, dtype=np.float32)
    if input_normalization[1] == "z":
        X_test = z_normalize(X_test).astype(np.float32)
    else:
        X_test = np.asarray(X_test, dtype=np.float32)

    resize = int(ckpt_args.get("resize", 0))
    if resize > 0:
        reset_seed = int(ckpt_args.get("seed", 42))
        X_train = tsaug.Resize(size=resize, seed=reset_seed).augment(
            X_train.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_test = tsaug.Resize(size=resize, seed=reset_seed).augment(
            X_test.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_train_raw = tsaug.Resize(size=resize, seed=reset_seed).augment(
            X_train_raw.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
        X_test_raw = tsaug.Resize(size=resize, seed=reset_seed).augment(
            X_test_raw.swapaxes(-1, -2)
        ).swapaxes(-1, -2).astype(np.float32)
    return X_train, y_train, X_test, y_test, X_train_raw, X_test_raw


def build_model(ckpt: dict, device: torch.device) -> LearningShapeletsCL:
    ckpt_args = ckpt["args"]
    csl = LearningShapeletsCL(
        shapelets_size_and_len={
            int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()
        },
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        loss_func=torch.nn.CrossEntropyLoss(),
        to_cuda=device.type == "cuda",
        verbose=0,
        dist_measure=ckpt_args["dist_measure"],
        l3=ckpt_args.get("lmd", 0.01),
        l4=ckpt_args.get("lmd_s", 1.0),
        T=ckpt_args.get("temperature", 0.1),
        alpha=ckpt_args.get("cov_alpha", 0.5),
        is_ddp=False,
        checkpoint=False,
        seed=ckpt_args.get("seed", 42),
        base_loss_weight=ckpt_args.get("loss_base_weight", 1.0),
        scale_loss_weight=ckpt_args.get("loss_scale_weight", 1.0),
    )
    csl.model.load_state_dict(ckpt["state_dict"])
    csl.model.eval()
    return csl


def build_aggregated_scorer(
    ckpt: dict,
    csl: LearningShapeletsCL,
    device: torch.device,
    *,
    series_length=None,
):
    state = ckpt.get("aggregated_scorer_state")
    if state is None:
        return None
    ckpt_args = ckpt["args"]
    scorer = MoELinearModuleScorer(
        in_channels=int(ckpt["in_channels"]),
        n_modules=len(list_distance_modules(csl.model)),
        noisy_gating="noise_linear.weight" in state,
        noise_epsilon=float(ckpt_args.get("scorer_noise_epsilon", 1e-2)),
        noise_scale=float(ckpt_args.get("scorer_noise_scale", 1.0)),
        feature_mode=str(ckpt_args.get("scorer_feature_mode", "meanstd")),
        series_length=series_length,
    )
    scorer.load_state_dict(state)
    scorer.to(device)
    scorer.eval()
    return scorer


def evaluate_representation(
    csl: LearningShapeletsCL,
    X_train,
    y_train,
    X_test,
    y_test,
    ckpt_args: dict,
    device: torch.device,
    *,
    scorer=None,
    scorer_train_input=None,
    scorer_test_input=None,
):
    eval_batch_size = max(1, int(ckpt_args.get("eval_batch_size", 16)))
    if scorer is not None:
        if scorer_train_input is None or scorer_test_input is None:
            raise RuntimeError(
                "weighted MoE checkpoint inference requires raw scorer inputs"
            )
        layout = module_feature_layout(csl.model)
        temperature = float(ckpt_args.get("scorer_temperature", 1.0))
        train_features, _ = moe_weighted_representation(
            csl.model,
            scorer,
            layout,
            X_train,
            scorer_train_input,
            batch_size=eval_batch_size,
            device=device,
            temperature=temperature,
        )
        test_features, _ = moe_weighted_representation(
            csl.model,
            scorer,
            layout,
            X_test,
            scorer_test_input,
            batch_size=eval_batch_size,
            device=device,
            temperature=temperature,
        )
    else:
        train_features = csl.transform(
            X_train,
            batch_size=eval_batch_size,
            result_type="numpy",
            normalize=True,
        )
        test_features = csl.transform(
            X_test,
            batch_size=eval_batch_size,
            result_type="numpy",
            normalize=True,
        )
    scaler = RobustScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    train_acc, test_acc, train_probs, test_probs = linear_probe_eval(
        train_features,
        test_features,
        y_train,
        y_test,
        lr=ckpt_args.get("probe_lr", 1e-3),
        wd=ckpt_args.get("probe_wd", 1e-4),
        batch_size=ckpt_args.get("probe_batch_size", 256),
        max_epoch=ckpt_args.get("probe_epochs", 200),
        seed=42,
        device=str(device),
    )
    metrics = {
        "linear_train_acc": float(train_acc),
        "linear_test_acc": float(test_acc),
    }
    y_train_enc, y_test_enc, _ = _encode_labels(y_train, y_test)
    for split, y_true, probs in (
        ("train", y_train_enc, train_probs),
        ("test", y_test_enc, test_probs),
    ):
        for metric_name, value in classification_metrics_from_probs(
            y_true, probs
        ).items():
            metrics[f"linear_{split}_{metric_name}"] = float(value)
    return metrics


def evaluate_checkpoint(
    checkpoint_path,
    *,
    device_name: str = "auto",
    dataset_path=None,
    include_equal: bool = True,
    scorer_input: str = "auto",
):
    checkpoint_path = Path(checkpoint_path).resolve()
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = dict(ckpt["args"])
    if dataset_path is not None:
        ckpt_args["dataset_path"] = str(dataset_path)
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    started = time.monotonic()
    X_train, y_train, X_test, y_test, X_train_raw, X_test_raw = load_checkpoint_data(
        ckpt_args
    )
    csl = build_model(ckpt, device)
    scorer = build_aggregated_scorer(
        ckpt, csl, device, series_length=int(X_train_raw.shape[2])
    )
    if scorer_input == "auto":
        use_znorm_scorer = bool(ckpt_args.get("scorer_znorm_input", False))
    else:
        use_znorm_scorer = scorer_input == "znorm"
    scorer_train_input = X_train if use_znorm_scorer else X_train_raw
    scorer_test_input = X_test if use_znorm_scorer else X_test_raw

    results = {
        "checkpoint": str(checkpoint_path),
        "dataset": str(ckpt_args.get("dataset")),
        "device": str(device),
        "inference_weighting": "server_aggregated_clean_softmax",
        "scorer_temperature": float(ckpt_args.get("scorer_temperature", 1.0)),
        "scorer_present": scorer is not None,
        "scorer_input_mode": scorer_input,
        "scorer_input": (
            "znorm_series" if use_znorm_scorer else "raw_series"
        ),
        "scorer_feature_mode": str(ckpt_args.get("scorer_feature_mode", "meanstd")),
    }
    if include_equal:
        results["equal"] = evaluate_representation(
            csl,
            X_train,
            y_train,
            X_test,
            y_test,
            ckpt_args,
            device,
        )
    if scorer is not None:
        results["scorer_weighted"] = evaluate_representation(
            csl,
            X_train,
            y_train,
            X_test,
            y_test,
            ckpt_args,
            device,
            scorer=scorer,
            scorer_train_input=scorer_train_input,
            scorer_test_input=scorer_test_input,
        )
    results["elapsed_s"] = round(time.monotonic() - started, 3)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--scorer-input",
        default="auto",
        choices=["auto", "raw", "znorm"],
        help="scorer input series; auto follows the checkpoint's "
             "scorer_znorm_input setting",
    )
    parser.add_argument("--skip-equal", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args(argv)

    results = evaluate_checkpoint(
        args.checkpoint,
        device_name=args.device,
        dataset_path=args.dataset_path,
        include_equal=not args.skip_equal,
        scorer_input=args.scorer_input,
    )
    output = (
        Path(args.output)
        if args.output is not None
        else Path(args.checkpoint).resolve().parent / "inference_eval.json"
    )
    if not args.print_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[save] wrote {output}", flush=True)
    for method in ("equal", "scorer_weighted"):
        if method in results:
            print(f"[{method}] {format_metrics(results[method])}", flush=True)
    if not args.print_only:
        print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
