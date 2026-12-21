#!/usr/bin/env python3
"""Federated supervised time-series models under label Dirichlet heterogeneity.

The goal is to separate architecture robustness from the measurement artefacts
found in the earlier FedCSL diagnosis:

  * every model is trained end to end with cross entropy (no InfoNCE);
  * the global federated model is evaluated directly (no centralized SVM retrain);
  * partial participation is the primary setting, with a small full-participation
    control because full participation can mask client drift;
  * local client accuracy and worst-client accuracy are recorded separately.

Models: PatchTST (supervised head), FCN, MLP, GRU, low-capacity shapelet.
Datasets: Epilepsy and HAR by default.

Results are written per protocol (rounds/local epochs), so pilot and full runs
can share one output directory without a short pilot being mistaken for a
completed 20-round job.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import random
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_w_federated_supervised_ts"
OUT_DIR = DEFAULT_OUT_DIR
RUN_DIR = OUT_DIR / "runs"


class MLPClassifier(nn.Module):
    def __init__(self, channels: int, seq_len: int, classes: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels * seq_len, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class FCNClassifier(nn.Module):
    def __init__(self, channels: int, seq_len: int, classes: int, width: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width * 2, 5, padding=2), nn.BatchNorm1d(width * 2), nn.ReLU(),
            nn.Conv1d(width * 2, width * 2, 3, padding=1), nn.BatchNorm1d(width * 2), nn.ReLU(),
        )
        self.classifier = nn.Linear(width * 4, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        pooled = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.classifier(pooled)


class GRUClassifier(nn.Module):
    def __init__(self, channels: int, seq_len: int, classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.gru(x.transpose(1, 2))
        return self.classifier(z[:, -1])


class PatchTSTClassifier(nn.Module):
    def __init__(self, channels: int, seq_len: int, classes: int) -> None:
        super().__init__()
        from algo.patchtst_model import PatchTSTSSLModel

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


def shapelet_classifier(channels: int, seq_len: int, classes: int) -> nn.Module:
    from algo.baseline_model import ShapeletClassifier

    lengths = sorted({max(3, int(0.1 * seq_len)), max(3, int(0.5 * seq_len))})
    layout = {int(length): 12 for length in lengths}
    return ShapeletClassifier(
        shapelets_size_and_len=layout,
        in_channels=channels,
        num_classes=classes,
        dist_measure="mix",
        to_cuda=False,
    )


def build_model(name: str, channels: int, seq_len: int, classes: int) -> nn.Module:
    name = name.lower()
    if name == "patchtst":
        return PatchTSTClassifier(channels, seq_len, classes)
    if name == "fcn":
        return FCNClassifier(channels, seq_len, classes)
    if name == "mlp":
        return MLPClassifier(channels, seq_len, classes)
    if name == "gru":
        return GRUClassifier(channels, seq_len, classes)
    if name == "shapelet":
        return shapelet_classifier(channels, seq_len, classes)
    raise ValueError(f"unknown model: {name!r}")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from dataset_utils import LoadDataset_Epilepsy, LoadDataset_HAR

    name = name.lower()
    if name == "epilepsy":
        loader = lambda: LoadDataset_Epilepsy(10, 10.0)
    elif name == "har":
        loader = lambda: LoadDataset_HAR(10, 10.0)
    else:
        raise ValueError(f"unsupported dataset: {name!r}")
    with contextlib.redirect_stdout(io.StringIO()):
        x_train, y_train, x_test, y_test, _, _ = loader()
    x_train = np.asarray(x_train, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)
    if x_train.ndim != 3 or x_test.ndim != 3:
        raise RuntimeError(f"expected 3D arrays, got {x_train.shape} / {x_test.shape}")
    encoder = LabelEncoder().fit(np.concatenate([np.asarray(y_train), np.asarray(y_test)]))
    y_train = encoder.transform(np.asarray(y_train)).astype(np.int64)
    y_test = encoder.transform(np.asarray(y_test)).astype(np.int64)
    # Per-channel standardization fitted on the training split.
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = x_train.std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    return (x_train - mean) / std, y_train, (x_test - mean) / std, y_test


def iid_partition(labels: np.ndarray, k: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(labels)), k)
    return [np.sort(part.astype(np.int64)) for part in parts]


def dirichlet_partition(labels: np.ndarray, k: int, alpha: float, seed: int) -> List[np.ndarray]:
    from fedutil import dirichlet_split_noniid

    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        parts = dirichlet_split_noniid(labels, alpha, k)
    parts = [np.sort(np.asarray(part, dtype=np.int64)) for part in parts]
    flat = np.concatenate(parts)
    if len(flat) != len(labels) or len(np.unique(flat)) != len(labels):
        raise RuntimeError("Dirichlet partition lost or duplicated samples")
    return parts


def partition_nmi(labels: np.ndarray, parts: Sequence[np.ndarray]) -> float:
    client_ids = np.concatenate([
        np.full(len(part), idx, dtype=np.int64) for idx, part in enumerate(parts)
    ])
    sample_ids = np.concatenate(parts)
    order = np.argsort(sample_ids)
    return float(normalized_mutual_info_score(labels[sample_ids[order]], client_ids[order]))


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            xb = torch.from_numpy(x[start:start + 256])
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    pred = np.concatenate(preds)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def local_train(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    rng: np.random.Generator,
) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) <= 1:
                continue
            xb = torch.from_numpy(x[idx])
            yb = torch.from_numpy(y[idx]).long()
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def aggregate(global_model: nn.Module, local_states: Sequence[Dict[str, torch.Tensor]], weights: Sequence[int]) -> None:
    total = float(sum(weights))
    with torch.no_grad():
        for name, value in global_model.state_dict().items():
            if not value.is_floating_point():
                continue
            acc = torch.zeros_like(value, dtype=torch.float32)
            for state, weight in zip(local_states, weights):
                acc += state[name].float() * (float(weight) / total)
            value.copy_(acc.to(value.dtype))


def run_one(
    *,
    dataset: str,
    model_name: str,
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
) -> Dict[str, Any]:
    x_train, y_train, x_test, y_test = load_dataset(dataset)
    set_seed(seed)
    if partition_name == "iid":
        parts = iid_partition(y_train, k_clients, seed)
    else:
        parts = dirichlet_partition(y_train, k_clients, alpha, seed)
    nmi = partition_nmi(y_train, parts)

    set_seed(seed + 10_003)
    global_model = build_model(model_name, x_train.shape[1], x_train.shape[2], int(y_train.max()) + 1)
    client_models = [copy.deepcopy(global_model) for _ in range(k_clients)]
    client_rngs = [np.random.default_rng(seed * 10_000 + idx + 101) for idx in range(k_clients)]
    last_selected: List[int] = []

    for round_idx in range(rounds):
        select_rng = np.random.default_rng(seed * 100_000 + round_idx + 7_919)
        if join_ratio >= 1.0:
            selected = list(range(k_clients))
        else:
            count = max(1, int(round(k_clients * join_ratio)))
            selected = sorted(int(v) for v in select_rng.choice(k_clients, size=count, replace=False))
        last_selected = selected
        global_state = OrderedDict((k, v.detach().cpu().clone()) for k, v in global_model.state_dict().items())
        states, weights = [], []
        for cid in selected:
            client = client_models[cid]
            client.load_state_dict(global_state)
            local_train(
                client, x_train[parts[cid]], y_train[parts[cid]],
                epochs=local_epochs, batch_size=batch_size, lr=lr, wd=wd,
                rng=client_rngs[cid],
            )
            states.append({k: v.detach().cpu().clone() for k, v in client.state_dict().items()})
            weights.append(int(len(parts[cid])))
        aggregate(global_model, states, weights)
        if (round_idx + 1) % 10 == 0 or round_idx + 1 == rounds:
            log(f"{dataset}/{model_name} join={join_ratio:g} {partition_name} seed={seed} "
                f"round={round_idx + 1}/{rounds} test_acc={evaluate(global_model, x_test, y_test)['accuracy']:.4f}")

    global_metrics = evaluate(global_model, x_test, y_test)
    local_rows = []
    for cid in last_selected:
        local_metrics = evaluate(client_models[cid], x_test, y_test)
        local_rows.append({"client": cid, "size": int(len(parts[cid])), **local_metrics})
    local_weighted = float(np.average(
        [row["accuracy"] for row in local_rows], weights=[row["size"] for row in local_rows]
    )) if local_rows else float("nan")
    return {
        "dataset": dataset,
        "model": model_name,
        "partition": partition_name,
        "alpha": alpha,
        "seed": seed,
        "join_ratio": join_ratio,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "accuracy": global_metrics["accuracy"],
        "macro_f1": global_metrics["macro_f1"],
        "balanced_accuracy": global_metrics["balanced_accuracy"],
        "local_weighted_accuracy": local_weighted,
        "local_mean_accuracy": float(np.mean([row["accuracy"] for row in local_rows])) if local_rows else float("nan"),
        "local_worst_accuracy": float(np.min([row["accuracy"] for row in local_rows])) if local_rows else float("nan"),
        "label_nmi": nmi,
        "client_sizes": [int(len(part)) for part in parts],
        "last_selected_clients": last_selected,
        "local_clients": local_rows,
    }


def build_jobs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    partitions = [("iid", -1.0)] + [(f"alpha={a:g}", a) for a in args.alphas]
    for dataset in args.datasets:
        for model in args.models:
            for partition_name, alpha in partitions:
                for seed in args.seeds:
                    jobs.append({
                        "dataset": dataset, "model_name": model, "partition_name": partition_name,
                        "alpha": alpha, "seed": seed, "join_ratio": args.join_ratio,
                    })
            if args.full_control:
                for alpha in args.full_control_alphas:
                    jobs.append({
                        "dataset": dataset, "model_name": model, "partition_name": f"alpha={alpha:g}",
                        "alpha": alpha, "seed": args.seeds[0], "join_ratio": 1.0,
                    })
    return jobs


def result_path(job: Dict[str, Any], *, rounds: int, local_epochs: int) -> Path:
    tok = "iid" if job["partition_name"] == "iid" else f"a{job['alpha']:g}"
    return (
        RUN_DIR / job["dataset"] / job["model_name"]
        / f"join{job['join_ratio']:g}" / f"r{rounds}_e{local_epochs}"
        / f"{tok}_s{job['seed']}.json"
    )


def load_cached_result(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if row.get("status") == "failed" or "accuracy" not in row:
        return None
    return row


def atomic_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def summarize(rows: List[Dict[str, Any]]) -> None:
    atomic_json(OUT_DIR / "summary.json", rows)
    csv_fields = [
        "dataset", "model", "join_ratio", "rounds", "local_epochs", "partition",
        "alpha", "seed", "label_nmi", "accuracy", "macro_f1", "balanced_accuracy",
        "local_weighted_accuracy", "local_worst_accuracy", "wall_seconds",
    ]
    atomic_csv(OUT_DIR / "summary.csv", rows, csv_fields)
    lines = [
        "# Federated supervised time-series heterogeneity sweep",
        "",
        f"Updated: {now()}",
        "",
        "All models are trained end to end with CE and sample-weighted FedAvg. The table",
        "evaluates the global federated model directly; no centralized SVM or retrained",
        "probe is fitted. `local` evaluates selected client-only models at the final round.",
        "Each result path is keyed by rounds and local epochs, so short pilots cannot be",
        "mistaken for completed long runs.",
        "",
        "## Per-run results",
        "",
        "| Dataset | Model | Join | Rounds | Local E | Seed | Partition | NMI | Global acc | Macro-F1 | Local acc | Worst local |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: (r["dataset"], r["model"], r["join_ratio"], r["partition"], r["seed"])):
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['join_ratio']:g} | {row['rounds']} | "
            f"{row['local_epochs']} | {row['seed']} | {row['partition']} | {row['label_nmi']:.4f} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['local_weighted_accuracy']:.4f} | {row['local_worst_accuracy']:.4f} |"
        )

    # Seed-averaged gap table.  It is the primary table for deciding whether
    # heterogeneity is actually hurting the supervised federated model.
    groups: Dict[Tuple[Any, ...], Dict[str, List[Dict[str, Any]]]] = {}
    for row in rows:
        key = (
            row["dataset"], row["model"], float(row["join_ratio"]),
            int(row["rounds"]), int(row["local_epochs"]),
        )
        groups.setdefault(key, {}).setdefault(str(row["partition"]), []).append(row)
    lines.extend([
        "",
        "## Seed-averaged heterogeneity effect",
        "",
        "`IID - alpha` is positive when label heterogeneity hurts global test accuracy.",
        "The correlation column is Pearson correlation between client-label NMI and",
        "global accuracy within the dataset/model/protocol group (negative is expected).",
        "",
        "| Dataset | Model | Join | Rounds | Local E | IID acc | alpha=0.05 acc | IID-a=0.05 | alpha=10 acc | IID-a=10 | corr(NMI, acc) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in sorted(groups):
        dataset, model, join_ratio, rounds, local_epochs = key
        by_partition = groups[key]

        def mean_acc(name: str) -> float:
            values = [float(r["accuracy"]) for r in by_partition.get(name, [])]
            return float(np.mean(values)) if values else float("nan")

        iid_acc = mean_acc("iid")
        low_acc = mean_acc("alpha=0.05")
        high_acc = mean_acc("alpha=10.0")
        valid = [r for values in by_partition.values() for r in values]
        if len(valid) >= 2:
            nmis = np.asarray([float(r["label_nmi"]) for r in valid])
            accs = np.asarray([float(r["accuracy"]) for r in valid])
            corr = float(np.corrcoef(nmis, accs)[0, 1]) if np.std(nmis) > 1e-12 else float("nan")
        else:
            corr = float("nan")
        lines.append(
            f"| {dataset} | {model} | {join_ratio:g} | {rounds} | {local_epochs} | "
            f"{iid_acc:.4f} | {low_acc:.4f} | {iid_acc - low_acc:+.4f} | "
            f"{high_acc:.4f} | {iid_acc - high_acc:+.4f} | {corr:+.3f} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["epilepsy", "har"])
    parser.add_argument("--models", nargs="+", default=["patchtst", "fcn", "mlp", "gru", "shapelet"])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 10.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--join-ratio", type=float, default=0.3)
    parser.add_argument("--full-control", action="store_true")
    parser.add_argument("--full-control-alphas", type=float, nargs="+", default=[0.05, 10.0])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pilot", action="store_true", help="one round, one seed, endpoints only")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    global OUT_DIR, RUN_DIR
    OUT_DIR = args.out_dir.resolve()
    RUN_DIR = OUT_DIR / "runs"

    if args.pilot:
        args.rounds = 1
        args.local_epochs = 1
        args.seeds = args.seeds[:1]
        args.alphas = [0.05, 10.0]

    torch.set_num_threads(max(1, int(args.threads)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args)
    if args.limit > 0:
        jobs = jobs[:args.limit]
    log(f"queue start: {len(jobs)} jobs; args={vars(args)}")
    rows: List[Dict[str, Any]] = []
    completed = 0
    for idx, job in enumerate(jobs, 1):
        path = result_path(job, rounds=args.rounds, local_epochs=args.local_epochs)
        cached = load_cached_result(path)
        if cached is not None:
            rows.append(cached)
            completed += 1
            log(f"skip complete {idx}/{len(jobs)} {path.relative_to(ROOT)}")
            continue
        if path.is_file():
            path.unlink()
        log(f"start {idx}/{len(jobs)} {job}")
        t0 = time.time()
        try:
            result = run_one(**job, rounds=args.rounds, local_epochs=args.local_epochs,
                             batch_size=args.batch_size, lr=args.lr, wd=args.wd,
                             k_clients=args.clients)
            result["wall_seconds"] = round(time.time() - t0, 2)
            atomic_json(path, result)
            rows.append(result)
            completed += 1
            log(f"end {idx}/{len(jobs)} acc={result['accuracy']:.4f} "
                f"local={result['local_weighted_accuracy']:.4f} wall={result['wall_seconds']:.1f}s")
        except Exception as exc:
            log(f"FAILED {idx}/{len(jobs)} {job}: {type(exc).__name__}: {exc}")
            atomic_json(path, {**job, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        summarize(rows)
    summarize(rows)
    log(f"queue finished: completed_or_cached={completed}/{len(jobs)}")


if __name__ == "__main__":
    main()
