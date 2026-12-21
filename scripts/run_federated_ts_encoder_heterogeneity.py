#!/usr/bin/env python3
"""FedAvg with time-series encoders under label Dirichlet heterogeneity.

This experiment answers a narrower question than the older FedCSL diagnosis:
does label heterogeneity affect a federated encoder when the encoder is
trained with (a) a supervised PatchTST objective, (b) PatchTST masked patch
reconstruction, or (c) the TS2Vec hierarchical contrastive objective?

All methods use the same client partitions, client participation, rounds,
local epochs, and a frozen-encoder logistic-regression probe for the headline
accuracy. The supervised PatchTST row additionally records its end-to-end
classification-head accuracy so it can be compared with the earlier phase-W
run.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import os
import random
import sys
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.patchtst_model import PatchTSTSSLModel  # noqa: E402
from algo.ts2vec_model import TS2VecEncoder  # noqa: E402
from scripts.run_federated_supervised_ts_heterogeneity import (  # noqa: E402
    aggregate,
    dirichlet_partition,
    evaluate,
    iid_partition,
    load_dataset,
    partition_nmi,
    set_seed,
)


DEFAULT_OUT_DIR = (
    ROOT
    / "task_logs/heterogeneity_diagnosis/runs/phase_x_ts_encoder_heterogeneity"
)
MODEL_METHODS = ("patchtst_sup", "patchtst_ssl", "ts2vec_ssl")
OUT_DIR = DEFAULT_OUT_DIR
RUN_DIR = OUT_DIR / "runs"
WEIGHT_DIR = OUT_DIR / "checkpoints"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def append_job_log(path: Path | None, message: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{now()}] {message}\n")


class SupervisedPatchTST(nn.Module):
    def __init__(self, channels: int, seq_len: int, classes: int) -> None:
        super().__init__()
        self.encoder = PatchTSTSSLModel(
            in_channels=channels,
            seq_len=seq_len,
            patch_len=min(16, max(4, seq_len // 8)),
            stride=max(1, min(8, max(2, seq_len // 16))),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            dropout=0.1,
            attn_dropout=0.0,
            head_dropout=0.1,
            mask_ratio=0.0,
            to_cuda=False,
        )
        self.classifier = nn.Linear(int(self.encoder.feature_dim), classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.get_last_features(x))


def build_model(
    method: str,
    *,
    channels: int,
    seq_len: int,
    classes: int,
) -> nn.Module:
    if method == "patchtst_sup":
        return SupervisedPatchTST(channels, seq_len, classes)
    if method == "patchtst_ssl":
        return PatchTSTSSLModel(
            in_channels=channels,
            seq_len=seq_len,
            patch_len=min(16, max(4, seq_len // 8)),
            stride=max(1, min(8, max(2, seq_len // 16))),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            dropout=0.1,
            attn_dropout=0.0,
            head_dropout=0.1,
            mask_ratio=0.4,
            to_cuda=False,
        )
    if method == "ts2vec_ssl":
        return TS2VecEncoder(
            in_channels=channels,
            seq_len=seq_len,
            output_dims=64,
            hidden_dims=64,
            depth=6,
            kernel_size=3,
            mask_ratio=0.1,
            alpha=0.5,
            temporal_unit=0,
            to_cuda=False,
        )
    raise ValueError(f"unknown method: {method!r}")


def model_encoder(model: nn.Module) -> nn.Module:
    if hasattr(model, "encoder"):
        return model.encoder
    return model


def local_train(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    rng: np.random.Generator,
) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    losses: List[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if len(indices) <= 1:
                continue
            xb = torch.from_numpy(x[indices]).float()
            yb = torch.from_numpy(y[indices]).long()
            if method == "patchtst_sup":
                loss = F.cross_entropy(model(xb), yb)
            elif method == "patchtst_ssl":
                loss = model.masked_reconstruction_loss(xb)
            elif method == "ts2vec_ssl":
                loss = model.ssl_loss(xb)
            else:
                raise ValueError(method)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss for {method}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def extract_features(encoder: nn.Module, x: np.ndarray) -> np.ndarray:
    encoder.eval()
    return np.asarray(
        encoder.transform(x, normalize=False, result_type="numpy"), dtype=np.float32
    )


def linear_probe_metrics(
    encoder: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
) -> Tuple[Dict[str, float], int]:
    train_features = extract_features(encoder, x_train)
    test_features = extract_features(encoder, x_test)
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    probe = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        multi_class="auto",
        random_state=seed,
    )
    with contextlib.redirect_stderr(io.StringIO()):
        probe.fit(train_features, y_train)
    train_pred = probe.predict(train_features)
    test_pred = probe.predict(test_features)
    return {
        "probe_train_accuracy": float(accuracy_score(y_train, train_pred)),
        "probe_accuracy": float(accuracy_score(y_test, test_pred)),
        "probe_macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "probe_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
    }, int(train_features.shape[1])


def result_path(
    job: Dict[str, Any],
    *,
    rounds: int,
    local_epochs: int,
) -> Path:
    token = "iid" if job["partition_name"] == "iid" else f"a{job['alpha']:g}"
    return (
        RUN_DIR
        / job["dataset"]
        / job["method"]
        / f"join{job['join_ratio']:g}"
        / f"r{rounds}_e{local_epochs}"
        / f"{token}_s{job['seed']}.json"
    )


def checkpoint_path(
    job: Dict[str, Any],
    *,
    rounds: int,
    local_epochs: int,
) -> Path:
    token = "iid" if job["partition_name"] == "iid" else f"a{job['alpha']:g}"
    return (
        WEIGHT_DIR
        / job["dataset"]
        / job["method"]
        / f"join{job['join_ratio']:g}"
        / f"r{rounds}_e{local_epochs}"
        / f"{token}_s{job['seed']}.pt"
    )


def requires_checkpoint(method: str) -> bool:
    return method in {"patchtst_ssl", "ts2vec_ssl"}


def checkpoint_matches(path: Path, job: Dict[str, Any], rounds: int, local_epochs: int) -> bool:
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu")
    except Exception:
        return False
    expected = {
        "dataset": job["dataset"],
        "method": job["method"],
        "partition": job["partition_name"],
        "alpha": float(job["alpha"]),
        "seed": int(job["seed"]),
        "join_ratio": float(job["join_ratio"]),
        "rounds": int(rounds),
        "local_epochs": int(local_epochs),
    }
    return all(payload.get(key) == value for key, value in expected.items())


def load_cached_result(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if row.get("status") == "failed" or "probe_accuracy" not in row:
        return None
    return row


def run_one(
    *,
    dataset: str,
    method: str,
    partition_name: str,
    alpha: float,
    seed: int,
    join_ratio: float,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    k_clients: int,
    patchtst_ssl_lr: float,
    checkpoint_path: Path | None,
    log_path: Path | None,
) -> Dict[str, Any]:
    x_train, y_train, x_test, y_test = load_dataset(dataset)
    set_seed(seed)
    if partition_name == "iid":
        parts = iid_partition(y_train, k_clients, seed)
    else:
        parts = dirichlet_partition(y_train, k_clients, alpha, seed)
    nmi = partition_nmi(y_train, parts)
    effective_lr = (
        float(patchtst_ssl_lr) if method == "patchtst_ssl" else float(lr)
    )

    set_seed(seed + 10_003)
    global_model = build_model(
        method,
        channels=x_train.shape[1],
        seq_len=x_train.shape[2],
        classes=int(y_train.max()) + 1,
    )
    client_models = [copy.deepcopy(global_model) for _ in range(k_clients)]
    client_rngs = [
        np.random.default_rng(seed * 10_000 + client_id + 101)
        for client_id in range(k_clients)
    ]

    append_job_log(
        log_path,
        f"start dataset={dataset} method={method} partition={partition_name} "
        f"alpha={alpha:g} seed={seed} nmi={nmi:.4f} "
        f"clients={[int(len(part)) for part in parts]} lr={effective_lr:g}",
    )
    for round_idx in range(rounds):
        select_rng = np.random.default_rng(seed * 100_000 + round_idx + 7_919)
        if join_ratio >= 1.0:
            selected = list(range(k_clients))
        else:
            count = max(1, int(round(k_clients * join_ratio)))
            selected = sorted(
                int(value)
                for value in select_rng.choice(k_clients, size=count, replace=False)
            )
        global_state = OrderedDict(
            (name, value.detach().cpu().clone())
            for name, value in global_model.state_dict().items()
        )
        states: List[Dict[str, torch.Tensor]] = []
        weights: List[int] = []
        client_losses: List[float] = []
        for client_id in selected:
            client = client_models[client_id]
            client.load_state_dict(global_state)
            client_losses.append(
                local_train(
                    client,
                    x_train[parts[client_id]],
                    y_train[parts[client_id]],
                    method=method,
                    epochs=local_epochs,
                    batch_size=batch_size,
                    lr=effective_lr,
                    wd=wd,
                    rng=client_rngs[client_id],
                )
            )
            states.append(
                {
                    name: value.detach().cpu().clone()
                    for name, value in client.state_dict().items()
                }
            )
            weights.append(int(len(parts[client_id])))
        aggregate(global_model, states, weights)
        append_job_log(
            log_path,
            f"round={round_idx + 1}/{rounds} selected={selected} "
            f"loss={float(np.mean(client_losses)):.6f}",
        )

    encoder = model_encoder(global_model)
    saved_checkpoint = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "dataset": dataset,
                "method": method,
                "partition": partition_name,
                "alpha": alpha,
                "seed": seed,
                "join_ratio": join_ratio,
                "rounds": rounds,
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "lr": effective_lr,
                "wd": wd,
                "clients": k_clients,
                "feature_dim": int(getattr(encoder, "feature_dim", 0)),
                "encoder_state_dict": encoder.state_dict(),
                "full_model_state_dict": global_model.state_dict(),
            },
            temporary_checkpoint,
        )
        os.replace(temporary_checkpoint, checkpoint_path)
        saved_checkpoint = str(checkpoint_path)
    probe_metrics, feature_dim = linear_probe_metrics(
        encoder,
        x_train,
        y_train,
        x_test,
        y_test,
        seed=seed,
    )
    head_metrics = None
    if method == "patchtst_sup":
        head_metrics = evaluate(global_model, x_test, y_test)
    row: Dict[str, Any] = {
        "dataset": dataset,
        "method": method,
        "partition": partition_name,
        "alpha": alpha,
        "seed": seed,
        "join_ratio": join_ratio,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "lr": effective_lr,
        "requested_lr": lr,
        "wd": wd,
        "clients": k_clients,
        "label_nmi": nmi,
        "feature_dim": feature_dim,
        "checkpoint": saved_checkpoint,
        "client_sizes": [int(len(part)) for part in parts],
        **probe_metrics,
    }
    if head_metrics is not None:
        row.update(
            {
                "supervised_head_accuracy": head_metrics["accuracy"],
                "supervised_head_macro_f1": head_metrics["macro_f1"],
                "supervised_head_balanced_accuracy": head_metrics["balanced_accuracy"],
            }
        )
    append_job_log(
        log_path,
        f"done probe_acc={row['probe_accuracy']:.4f} "
        f"head_acc={row.get('supervised_head_accuracy', float('nan')):.4f}",
    )
    return row


def build_jobs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    partitions = [("iid", -1.0)] + [
        (f"alpha={alpha:g}", alpha) for alpha in args.alphas
    ]
    for dataset in args.datasets:
        for method in args.methods:
            for partition_name, alpha in partitions:
                for seed in args.seeds:
                    jobs.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "partition_name": partition_name,
                            "alpha": alpha,
                            "seed": seed,
                            "join_ratio": args.join_ratio,
                        }
                    )
    return jobs


def summarize(rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    rows = sorted(
        rows,
        key=lambda row: (
            row["dataset"],
            row["method"],
            row["join_ratio"],
            row["rounds"],
            row["local_epochs"],
            row["partition"],
            row["seed"],
        ),
    )
    atomic_json(OUT_DIR / "summary.json", rows)
    fields = [
        "dataset",
        "method",
        "join_ratio",
        "rounds",
        "local_epochs",
        "partition",
        "alpha",
        "seed",
        "lr",
        "label_nmi",
        "feature_dim",
        "checkpoint",
        "probe_accuracy",
        "probe_macro_f1",
        "probe_balanced_accuracy",
        "probe_train_accuracy",
        "supervised_head_accuracy",
        "supervised_head_macro_f1",
        "wall_seconds",
    ]
    atomic_csv(OUT_DIR / "summary.csv", rows, fields)

    partitions = ["iid"] + [f"alpha={alpha:g}" for alpha in args.alphas]
    grouped: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["method"]), {}).setdefault(
            str(row["partition"]), []
        ).append(row)

    wide_rows: List[Dict[str, Any]] = []
    for (dataset, method), by_partition in sorted(grouped.items()):
        wide_row: Dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "join_ratio": args.join_ratio,
        }
        for partition in partitions:
            values = [
                float(row["probe_accuracy"])
                for row in by_partition.get(partition, [])
            ]
            wide_row[partition] = float(np.mean(values)) if values else float("nan")
        wide_rows.append(wide_row)
    atomic_csv(
        OUT_DIR / "summary_wide.csv",
        wide_rows,
        ["dataset", "method", "rounds", "local_epochs", "join_ratio"] + partitions,
    )

    lines = [
        "# FedAvg + time-series encoder heterogeneity",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: 10 clients, sample-weighted FedAvg, uniform partial client",
        "participation, identical Dirichlet partitions across methods, and a frozen",
        "encoder + standardized logistic-regression probe. The probe is fitted on the",
        "federated training split and evaluated once on the clean test split.",
        "",
        "Methods:",
        "- `patchtst_sup`: PatchTST encoder trained end to end with cross entropy.",
        "- `patchtst_ssl`: PatchTST masked-patch reconstruction without labels, then probe.",
        "- `ts2vec_ssl`: TS2Vec hierarchical instance/temporal contrastive loss, then probe.",
        "",
        f"Rounds: {args.rounds}; local epochs: {args.local_epochs}; "
        f"join ratio: {args.join_ratio:g}; seeds: {args.seeds}.",
        "",
        "## Seed-averaged frozen-probe accuracy",
        "",
        "| Dataset | Method | " + " | ".join(partitions) + " |",
        "|---|---|" + "---:|" * len(partitions),
    ]
    for row in wide_rows:
        values = " | ".join(f"{float(row[part]):.4f}" for part in partitions)
        lines.append(f"| {row['dataset']} | {row['method']} | {values} |")

    lines.extend(
        [
            "",
            "## IID-minus-heterogeneous probe gap",
            "",
            "Positive values mean that label heterogeneity lowers accuracy.",
            "",
            "| Dataset | Method | IID - a=0.05 | IID - a=0.1 | IID - a=0.3 | IID - a=1 | IID - a=10 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in wide_rows:
        iid = float(row.get("iid", float("nan")))
        gaps = []
        for alpha in (0.05, 0.1, 0.3, 1.0, 10.0):
            value = float(row.get(f"alpha={alpha:g}", float("nan")))
            gaps.append(iid - value if np.isfinite(value) else float("nan"))
        lines.append(
            f"| {row['dataset']} | {row['method']} | "
            + " | ".join(f"{gap:+.4f}" if np.isfinite(gap) else "NA" for gap in gaps)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-run results",
            "",
            "| Dataset | Method | Seed | Partition | NMI | Probe acc | Probe F1 | Supervised head acc | Seconds |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        head_acc = row.get("supervised_head_accuracy")
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['seed']} | "
            f"{row['partition']} | {row['label_nmi']:.4f} | "
            f"{row['probe_accuracy']:.4f} | {row['probe_macro_f1']:.4f} | "
            f"{head_acc:.4f} | {row.get('wall_seconds', 0.0):.1f} |"
            if head_acc is not None
            else (
                f"| {row['dataset']} | {row['method']} | {row['seed']} | "
                f"{row['partition']} | {row['label_nmi']:.4f} | "
                f"{row['probe_accuracy']:.4f} | {row['probe_macro_f1']:.4f} | NA | "
                f"{row.get('wall_seconds', 0.0):.1f} |"
            )
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _init_worker(threads: int) -> None:
    torch.set_num_threads(max(1, int(threads)))


def execute_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(payload["result_path"])
    saved_checkpoint_path = (
        Path(payload["checkpoint_path"]) if payload.get("checkpoint_path") else None
    )
    log_path = Path(payload["log_path"]) if payload.get("log_path") else None
    job = payload["job"]
    common = payload["common"]
    started = time.time()
    try:
        row = run_one(
            **job,
            **common,
            checkpoint_path=saved_checkpoint_path,
            log_path=log_path,
        )
        row["wall_seconds"] = round(time.time() - started, 2)
        atomic_json(path, row)
        return row
    except Exception as exc:
        failure = {
            **job,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "wall_seconds": round(time.time() - started, 2),
        }
        atomic_json(path, failure)
        append_job_log(log_path, f"FAILED {failure['error']}\n{failure['traceback']}")
        return failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["epilepsy", "har"])
    parser.add_argument("--methods", nargs="+", default=list(MODEL_METHODS))
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.3, 1.0, 10.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--join-ratio", type=float, default=0.3)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--patchtst-ssl-lr",
        type=float,
        default=1e-4,
        help="PatchTST masked-reconstruction pretraining learning rate",
    )
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pilot", action="store_true", help="1 round / 1 epoch / alpha=0.1")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    unknown = [method for method in args.methods if method not in MODEL_METHODS]
    if unknown:
        raise ValueError(f"unknown methods: {unknown}; expected {MODEL_METHODS}")
    global OUT_DIR, RUN_DIR, WEIGHT_DIR
    OUT_DIR = args.out_dir.resolve()
    RUN_DIR = OUT_DIR / "runs"
    WEIGHT_DIR = OUT_DIR / "checkpoints"
    if args.pilot:
        args.rounds = 1
        args.local_epochs = 1
        args.seeds = args.seeds[:1]
        args.alphas = [0.1]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(args)
    if args.limit > 0:
        jobs = jobs[: args.limit]
    common = {
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patchtst_ssl_lr": args.patchtst_ssl_lr,
        "wd": args.wd,
        "k_clients": args.clients,
    }
    pending: List[Tuple[Dict[str, Any], Path, Path]] = []
    rows: List[Dict[str, Any]] = []
    for job in jobs:
        path = result_path(job, rounds=args.rounds, local_epochs=args.local_epochs)
        saved_checkpoint = checkpoint_path(
            job, rounds=args.rounds, local_epochs=args.local_epochs
        )
        cached = load_cached_result(path)
        cache_has_weights = (
            not requires_checkpoint(job["method"])
            or checkpoint_matches(
                saved_checkpoint, job, args.rounds, args.local_epochs
            )
        )
        if cached is not None and cache_has_weights:
            rows.append(cached)
            print(f"skip complete {path.relative_to(ROOT)}", flush=True)
        else:
            if path.is_file():
                path.unlink()
            pending.append((job, path, saved_checkpoint))
    print(f"queue start: total={len(jobs)} pending={len(pending)} rows={len(rows)}", flush=True)

    completed = 0
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.parallel)),
        initializer=_init_worker,
        initargs=(args.threads,),
    ) as executor:
        future_map = {}
        for job, path, saved_checkpoint in pending:
            log_path = OUT_DIR / "logs" / (
                f"{job['dataset']}__{job['method']}__"
                f"{job['partition_name'].replace('=', '')}__s{job['seed']}.log"
            )
            payload = {
                "job": job,
                "common": common,
                "result_path": str(path),
                "checkpoint_path": str(saved_checkpoint),
                "log_path": str(log_path),
            }
            future_map[executor.submit(execute_job, payload)] = (job, path)

        for future in as_completed(future_map):
            job, path = future_map[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    **job,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if row.get("status") == "failed":
                print(
                    f"FAILED {path.relative_to(ROOT)}: {row.get('error', 'unknown')}",
                    flush=True,
                )
            else:
                rows.append(row)
                completed += 1
                print(
                    f"end {path.relative_to(ROOT)} "
                    f"probe={row['probe_accuracy']:.4f} "
                    f"head={row.get('supervised_head_accuracy', float('nan')):.4f} "
                    f"wall={row.get('wall_seconds', 0.0):.1f}s",
                    flush=True,
                )
            summarize(rows, args)
    summarize(rows, args)
    print(f"queue finished: completed={completed}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
