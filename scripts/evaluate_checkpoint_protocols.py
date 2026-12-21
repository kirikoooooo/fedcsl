#!/usr/bin/env python3
"""Re-evaluate existing UEA checkpoints under several downstream protocols.

This script deliberately uses the same frozen representation for every head:
  * full-label RBF-SVM (the project's default round evaluation)
  * 1% labels + linear head (protocol A)
  * 100% labels + linear head (protocol A)

It also evaluates both the saved best checkpoint and the saved final-round
checkpoint when both exist, so checkpoint-selection effects are visible.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import LearningShapeletsCL  # noqa: E402
from utils import z_normalize  # noqa: E402
from dataset_utils import load_from_tsfile_to_dataframe, reshape_dataframe_to_tensor  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_b_protocol"
CONFIG_PATH = ROOT / "config/configUEA30FedAvg.yml"
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
ALPHA_TOKEN = {0.05: "0.05", 0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 1.0: "1.0", 10.0: "10.0"}
SVG_GRID = [10 ** i for i in range(-4, 5)]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_checkpoints(dataset: str, alpha: float) -> Dict[str, Optional[Path]]:
    """Find the best/final checkpoints belonging to the same historical run."""
    token = ALPHA_TOKEN[alpha]
    prefix = "uea30fedavg1" if alpha in (0.1, 10.0) else "uea30fedavgalpha"
    token_path = ROOT / "checkpoint" / dataset
    best = sorted(
        token_path.glob(f"*{prefix}_{dataset}_a{token}_{dataset}_model.pt"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    final = sorted(
        token_path.glob(f"*{prefix}_{dataset}_a{token}_{dataset}_model_final_round.pt"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    return {"best": best[0] if best else None, "final": final[0] if final else None}


def load_dataset(dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    # Match LoadDataset_UEA exactly: it rebuilds X/y from the DataFrame loader,
    # whose labels remain strings.  Class order therefore matters for the
    # stratified 1% sampler in the official protocol.
    train = load_from_tsfile_to_dataframe(
        str(ROOT / "Multivariate_ts" / dataset / f"{dataset}_TRAIN.ts"),
        return_separate_X_and_y=False,
        replace_missing_vals_with="NaN",
    )
    test = load_from_tsfile_to_dataframe(
        str(ROOT / "Multivariate_ts" / dataset / f"{dataset}_TEST.ts"),
        return_separate_X_and_y=False,
        replace_missing_vals_with="NaN",
    )
    X_train = reshape_dataframe_to_tensor(train.iloc[:, :-1])
    y_train = train.iloc[:, -1].to_numpy()
    X_test = reshape_dataframe_to_tensor(test.iloc[:, :-1])
    y_test = test.iloc[:, -1].to_numpy()
    X_train = z_normalize(X_train).astype(np.float32)
    X_test = z_normalize(X_test).astype(np.float32)
    num_classes = int(len(np.unique(y_train)))
    return X_train, y_train, X_test, y_test, num_classes


def make_model(dataset: str, X_train: np.ndarray, num_classes: int, config: Dict[str, Any]):
    n_samples, n_channels, len_ts = X_train.shape
    shapelets_size_and_len = {
        int(i): 40
        for i in np.linspace(
            min(128, max(3, int(0.1 * len_ts))),
            int(0.8 * len_ts),
            8,
            dtype=int,
        )
    }
    model = LearningShapeletsCL(
        shapelets_size_and_len=shapelets_size_and_len,
        loss_func=nn.CrossEntropyLoss(),
        in_channels=n_channels,
        num_classes=num_classes,
        dist_measure=config["model"]["params"].get("dist_measure", "mix"),
        verbose=0,
        to_cuda=torch.cuda.is_available(),
        l3=0.0,
        l4=0.0,
        T=0.1,
        alpha=0.0,
        checkpoint=False,
        seed=42,
        configDir=str(CONFIG_PATH),
        config=config,
        beta=0.4,
    )
    return model, shapelets_size_and_len


def extract_features(model, X: np.ndarray, batch_size: int) -> np.ndarray:
    return np.asarray(model.transform(X, result_type="numpy", normalize=True, batch_size=batch_size))


def svm_full(transformation: np.ndarray, y_train: np.ndarray, transformation_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    best = (-1.0, None)
    for c in SVG_GRID:
        clf = SVC(C=float(c), random_state=42)
        clf.fit(transformation, y_train)
        acc = float(accuracy_score(clf.predict(transformation), y_train))
        if acc > best[0]:
            best = (acc, float(c))
    clf = SVC(C=best[1], random_state=42)
    clf.fit(transformation, y_train)
    return {
        "train_acc": float(accuracy_score(clf.predict(transformation), y_train)),
        "test_acc": float(accuracy_score(clf.predict(transformation_test), y_test)),
        "svm_c": best[1],
    }


def stratified_subset_indices(y: np.ndarray, ratio: float, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = max(1, int(round(len(idx) * ratio)))
        parts.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(parts))


def train_linear_head(
    x_train: np.ndarray,
    y_train_enc: np.ndarray,
    x_test: np.ndarray,
    y_test_enc: np.ndarray,
    *,
    num_classes: int,
    x_val: Optional[np.ndarray] = None,
    y_val_enc: Optional[np.ndarray] = None,
    seed: int = 42,
    max_epoch: int = 30,
    lr: float = 1e-3,
    wd: float = 1e-4,
    batch_size: int = 256,
) -> Tuple[float, float]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train_t = torch.as_tensor(x_train, dtype=torch.float32)
    x_test_t = torch.as_tensor(x_test, dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train_enc, dtype=torch.long)
    y_test_t = torch.as_tensor(y_test_enc, dtype=torch.long)
    has_val = x_val is not None and y_val_enc is not None
    if has_val:
        x_val_t = torch.as_tensor(x_val, dtype=torch.float32)
        y_val_t = torch.as_tensor(y_val_enc, dtype=torch.long)

    probe = nn.Linear(int(x_train.shape[1]), num_classes).to(device)
    opt = optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(10, max_epoch // 10), min_lr=1e-4
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train_t, y_train_t),
        batch_size=max(4, min(batch_size, int(x_train_t.shape[0]))),
        shuffle=True,
    )
    best_metric = -1.0
    best_state = copy.deepcopy(probe.state_dict())

    def accuracy(x: torch.Tensor, y: torch.Tensor) -> float:
        probe.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(x, y),
                batch_size=max(4, min(batch_size, int(x.shape[0]))),
            ):
                preds.append(probe(xb.to(device)).argmax(1).cpu())
                labels.append(yb)
        probe.train()
        return float(accuracy_score(torch.cat(labels).numpy(), torch.cat(preds).numpy()))

    for _ in range(max_epoch):
        probe.train()
        epoch_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(probe(xb), yb)
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))
        scheduler.step(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        metric = accuracy(x_val_t, y_val_t) if has_val else accuracy(x_train_t, y_train_t)
        if metric >= best_metric:
            best_metric = metric
            best_state = copy.deepcopy(probe.state_dict())
    probe.load_state_dict(best_state)
    return accuracy(x_train_t, y_train_t), accuracy(x_test_t, y_test_t)


def linear_probe_ratio(
    transformation: np.ndarray,
    transformation_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    ratio: float,
    seeds: int,
    min_val_samples: int = 50,
) -> Dict[str, Any]:
    classes = np.unique(y_train)
    class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
    y_train_enc = np.asarray([class_to_idx[c] for c in y_train.tolist()], dtype=np.int64)
    y_test_enc = np.asarray([class_to_idx[c] for c in y_test.tolist()], dtype=np.int64)
    per_seed = {}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        idx = stratified_subset_indices(y_train, ratio, rng)
        x_sub, y_sub = transformation[idx], y_train_enc[idx]
        x_val = y_val = None
        if len(idx) >= min_val_samples:
            val_idx = stratified_subset_indices(y_train[idx], 0.2, rng)
            rest = np.setdiff1d(np.arange(len(idx)), val_idx, assume_unique=True)
            x_val, y_val = x_sub[val_idx], y_sub[val_idx]
            x_sub, y_sub = x_sub[rest], y_sub[rest]
        _, test_acc = train_linear_head(
            x_sub,
            y_sub,
            transformation_test,
            y_test_enc,
            num_classes=len(classes),
            x_val=x_val,
            y_val_enc=y_val,
            seed=42,
        )
        per_seed[str(seed)] = float(test_acc)
    vals = list(per_seed.values())
    return {
        "ratio": ratio,
        "per_seed": per_seed,
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }


def evaluate_one(dataset: str, alpha: float, config: Dict[str, Any], seed_count: int) -> Dict[str, Any]:
    checkpoints = find_checkpoints(dataset, alpha)
    X_train, y_train, X_test, y_test, num_classes = load_dataset(dataset)
    record: Dict[str, Any] = {
        "dataset": dataset,
        "alpha": alpha,
        "num_classes": num_classes,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "checkpoints": {},
    }
    for kind, path in checkpoints.items():
        if path is None or not path.is_file():
            record["checkpoints"][kind] = {"available": False, "path": None}
            continue
        model, _ = make_model(dataset, X_train, num_classes, config)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.model.load_state_dict(state, strict=False)
        model.model.eval()
        train_features = extract_features(model, X_train, batch_size=32)
        test_features = extract_features(model, X_test, batch_size=32)
        scaler = RobustScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)
        record["checkpoints"][kind] = {
            "available": True,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "mtime_ns": path.stat().st_mtime_ns,
            "svm_full": svm_full(train_features, y_train, test_features, y_test),
            "linear_1pct": linear_probe_ratio(
                train_features, test_features, y_train, y_test, ratio=0.01, seeds=seed_count
            ),
            "linear_100pct": linear_probe_ratio(
                train_features, test_features, y_train, y_test, ratio=1.0, seeds=min(3, seed_count)
            ),
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return record


def write_markdown(payload: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Checkpoint / downstream protocol audit",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "All rows use the same frozen encoder features. `SVM-full` trains on all training labels;",
        "`linear-1%` and `linear-100%` use the linear-head protocol with class-stratified sampling.",
        "",
        "| Dataset | alpha | checkpoint | SVM-full | linear-1% | linear-100% |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for item in payload["results"]:
        for kind in ("best", "final"):
            ckpt = item["checkpoints"].get(kind, {})
            if not ckpt.get("available"):
                continue
            lines.append(
                f"| {item['dataset']} | {item['alpha']:g} | {kind} | "
                f"{ckpt['svm_full']['test_acc']:.4f} | "
                f"{ckpt['linear_1pct']['mean']:.4f} ± {ckpt['linear_1pct']['std']:.4f} | "
                f"{ckpt['linear_100pct']['mean']:.4f} ± {ckpt['linear_100pct']['std']:.4f} |"
            )
    lines.extend([
        "",
        "## Reading the table",
        "",
        "- A large SVM-full vs linear-100% gap indicates a classifier/protocol effect, not a federation effect.",
        "- A large 1% vs 100% gap is expected from label scarcity and should not be compared across different checkpoint kinds.",
        "- Best vs final should be interpreted together with the checkpoint hash and round metadata; the filename alone is not enough.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy"])
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload: Dict[str, Any] = {
        "updated_at": now(),
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "results": [],
    }
    for dataset in args.datasets:
        for alpha in args.alphas:
            print(f"[protocol] {dataset} alpha={alpha}", flush=True)
            payload["results"].append(evaluate_one(dataset, alpha, config, args.seed_count))
            json_path = args.out_dir / "summary.json"
            tmp = json_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, json_path)
    write_markdown(payload, args.out_dir / "summary.md")
    print(f"[protocol] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
