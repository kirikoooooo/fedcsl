#!/usr/bin/env python3
"""Train the same shapelet classifier centrally as an upper-bound control."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from algo.baseline_model import ShapeletClassifier  # noqa: E402
from evaluate_checkpoint_protocols import extract_features, svm_full  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_k_centralized_training"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy"])
    parser.add_argument("--epochs", nargs="+", type=int, default=[20, 100])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    rows: List[Dict[str, Any]] = []

    for dataset in args.datasets:
        x_train, y_train, x_test, y_test = TSC_multivariate_data_loader(
            str(ROOT / "Multivariate_ts"), dataset
        )
        x_train = z_normalize(x_train).astype(np.float32)
        x_test = z_normalize(x_test).astype(np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        y_test = np.asarray(y_test, dtype=np.int64)
        num_classes = int(max(y_train.max(), y_test.max())) + 1
        shapelets = {
            int(i): 40
            for i in np.linspace(
                min(128, max(3, int(0.1 * x_train.shape[2]))),
                int(0.8 * x_train.shape[2]),
                8,
                dtype=int,
            )
        }
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ShapeletClassifier(
                shapelets_size_and_len=shapelets,
                in_channels=int(x_train.shape[1]),
                num_classes=num_classes,
                dist_measure="mix",
                to_cuda=device.type == "cuda",
            )
            model.to(device)
            model.train()
            optimizer = torch.optim.SGD(
                model.parameters(), lr=args.lr, weight_decay=1e-4, momentum=0.9
            )
            criterion = nn.CrossEntropyLoss()
            x_t = torch.as_tensor(x_train, dtype=torch.float32)
            y_t = torch.as_tensor(y_train, dtype=torch.long)
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(x_t, y_t),
                batch_size=max(2, min(args.batch_size, len(y_t))),
                shuffle=True,
            )
            for epoch in range(max(args.epochs)):
                losses = []
                for xb, yb in loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                if epoch + 1 in args.epochs:
                    model.eval()
                    with torch.no_grad():
                        test_logits = model(torch.as_tensor(x_test, dtype=torch.float32).to(device))
                        native_pred = test_logits.argmax(dim=1).cpu().numpy()
                    train_features = extract_features(model, x_train, batch_size=64)
                    test_features = extract_features(model, x_test, batch_size=64)
                    scaler = RobustScaler()
                    train_features = scaler.fit_transform(train_features)
                    test_features = scaler.transform(test_features)
                    row = {
                        "dataset": dataset,
                        "seed": int(seed),
                        "epochs": int(epoch + 1),
                        "train_loss": float(np.mean(losses)) if losses else None,
                        "native": metrics(y_test, native_pred),
                        "svm_full": svm_full(train_features, y_train, test_features, y_test),
                    }
                    rows.append(row)
                    print(
                        f"[central] {dataset} seed={seed} epochs={epoch + 1} "
                        f"native={row['native']['accuracy']:.4f} svm={row['svm_full']['test_acc']:.4f}",
                        flush=True,
                    )

    payload = {"updated_at": now(), "rows": rows}
    json_path = args.out_dir / "summary.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, json_path)
    lines = [
        "# Centralized supervised shapelet training control",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "Same encoder, optimizer and batch size as the federated model, but trained on the pooled training split.",
        "",
        "| Dataset | Seed | Epochs | Train loss | Native acc. | SVM-full acc. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['seed']} | {row['epochs']} | {row['train_loss']:.4f} | "
            f"{row['native']['accuracy']:.4f} | {row['svm_full']['test_acc']:.4f} |"
        )
    lines.extend([
        "",
        "If the centralized control is also close to the random-feature baseline, the dataset/feature map is saturated.",
        "If it is substantially better, the federated optimisation or evaluation protocol is discarding learnable signal.",
        "",
    ])
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[central] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
