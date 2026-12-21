#!/usr/bin/env python3
"""Compare downstream classifier choices on frozen UEA checkpoints.

The production SVM picks its regularization strength by training-set accuracy.
That criterion can saturate on small datasets.  This audit keeps the encoder
fixed and compares it with cross-validated SVM / linear classifiers, while also
reporting macro-F1 and balanced accuracy so majority-class effects are visible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_checkpoint_protocols import (  # noqa: E402
    CONFIG_PATH,
    extract_features,
    load_dataset,
    make_model,
    svm_full,
)
from algo.baseline_model import ShapeletClassifier  # noqa: E402
from utils import get_label_dict  # noqa: E402


OUT_DIR = ROOT / "task_logs/heterogeneity_diagnosis/runs/phase_f_downstream_robustness"
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
ALPHA_TOKEN = {0.05: "0.05", 0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 1.0: "1", 10.0: "10"}
C_GRID = tuple(10.0 ** i for i in range(-4, 5))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def find_diagnostic_checkpoint(dataset: str, method: str, alpha: float) -> Optional[Path]:
    token = ALPHA_TOKEN[alpha]
    patterns = [
        f"*diag_{method}__{dataset}__*__a{token}__s42_{dataset}_model.pt",
        f"*diag_{method}__{dataset}__*__a{token}.0__s42_{dataset}_model.pt",
    ]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend((ROOT / "checkpoint" / dataset).glob(pattern))
    unique = {path.resolve(): path for path in candidates if path.is_file()}
    if not unique:
        return None
    return max(unique.values(), key=lambda path: path.stat().st_mtime_ns)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _cv_splits(y: np.ndarray) -> StratifiedKFold:
    _, counts = np.unique(y, return_counts=True)
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        raise ValueError("at least two samples per class are required for cross-validation")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


def _select_by_cv(make_estimator, x: np.ndarray, y: np.ndarray, grid: Iterable[float]) -> float:
    cv = _cv_splits(y)
    scores = []
    for value in grid:
        estimator = make_estimator(float(value))
        score = cross_val_score(estimator, x, y, cv=cv, scoring="accuracy", n_jobs=1)
        scores.append(float(score.mean()))
    return float(list(grid)[int(np.argmax(scores))])


def evaluate_protocols(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    result: Dict[str, Any] = {}

    production = svm_full(x_train, y_train, x_test, y_test)
    clf = SVC(C=float(production["svm_c"]), random_state=42)
    clf.fit(x_train, y_train)
    result["svm_train_acc_c"] = {
        "params": {"C": float(production["svm_c"])},
        **metrics(y_test, clf.predict(x_test)),
    }

    for name, factory, grid in (
        ("rbf_svm_cv", lambda c: SVC(C=c, random_state=42), C_GRID),
        (
            "linear_svm_cv",
            lambda c: SVC(C=c, kernel="linear", random_state=42),
            C_GRID,
        ),
        (
            "logreg_cv",
            lambda c: LogisticRegression(C=c, max_iter=3000, solver="lbfgs"),
            C_GRID,
        ),
    ):
        c_best = _select_by_cv(factory, x_train, y_train, grid)
        estimator = factory(c_best)
        estimator.fit(x_train, y_train)
        result[name] = {
            "params": {"C": float(c_best)},
            **metrics(y_test, estimator.predict(x_test)),
        }
    return result


def evaluate_checkpoint(dataset: str, path: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    x_train, y_train, x_test, y_test, num_classes = load_dataset(dataset)
    torch.manual_seed(42)
    np.random.seed(42)
    model, _ = make_model(dataset, x_train, num_classes, config)
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder_state = state
    if any(key.startswith("encoder.") for key in state):
        encoder_state = {
            key[len("encoder."):]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
    model.model.load_state_dict(encoder_state, strict=False)
    model.model.eval()
    train_features = extract_features(model, x_train, batch_size=32)
    test_features = extract_features(model, x_test, batch_size=32)
    scaler = RobustScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    result = {
        "checkpoint": str(path.relative_to(ROOT)),
        "num_classes": int(num_classes),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "protocols": evaluate_protocols(train_features, y_train, test_features, y_test),
    }
    if any(key.startswith("classifier.") for key in state):
        native = ShapeletClassifier(
            shapelets_size_and_len={
                int(i): 40
                for i in np.linspace(
                    min(128, max(3, int(0.1 * x_train.shape[2]))),
                    int(0.8 * x_train.shape[2]),
                    8,
                    dtype=int,
                )
            },
            in_channels=int(x_train.shape[1]),
            num_classes=int(num_classes),
            dist_measure=config["model"]["params"].get("dist_measure", "mix"),
            to_cuda=False,
        )
        native.load_state_dict(state, strict=True)
        native.eval()
        with torch.no_grad():
            x_test_t = torch.as_tensor(x_test, dtype=torch.float32)
            logits = native(x_test_t)
            predictions = logits.argmax(dim=1).cpu().numpy()
        label_map = get_label_dict(
            str(ROOT / "Multivariate_ts" / dataset / f"{dataset}_TRAIN.ts")
        )
        label_map = {str(key).lower(): int(value) for key, value in label_map.items()}
        y_test_enc = np.asarray([int(label_map[str(value).lower()]) for value in y_test])
        result["protocols"]["native_federated_head"] = {
            "params": {},
            **metrics(y_test_enc, predictions),
        }
    return result


def write_markdown(payload: Dict[str, Any], path: Path) -> None:
    protocol_order = (
        "native_federated_head",
        "svm_train_acc_c",
        "rbf_svm_cv",
        "linear_svm_cv",
        "logreg_cv",
    )
    lines = [
        "# Downstream classifier robustness audit",
        "",
        f"Updated: {payload['updated_at']}",
        "",
        "All rows reuse one frozen encoder checkpoint. `svm_train_acc_c` is the production",
        "protocol, which chooses C by training accuracy. The other rows choose C by",
        "stratified cross-validation on the training split.",
        "",
        "| Dataset | Method | alpha | Protocol | C | Accuracy | Macro-F1 | Balanced acc. |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for item in payload["results"]:
        for protocol in protocol_order:
            value = item["protocols"].get(protocol)
            if value is None:
                continue
            lines.append(
                f"| {item['dataset']} | {item['method']} | {item['alpha']:g} | {protocol} | "
                f"{value['params'].get('C', '-')} | {value['accuracy']:.4f} | "
                f"{value['macro_f1']:.4f} | {value['balanced_accuracy']:.4f} |"
            )
    lines.extend([
        "",
        "A stable alpha effect across all classifier protocols is evidence about the encoder.",
        "An effect that appears only under one protocol is a downstream-selection artifact.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Epilepsy"])
    parser.add_argument("--methods", nargs="+", default=["fedavg_ssl_e1", "fedavg_sup_e1", "fedavg_sup_e5"])
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        for method in args.methods:
            for alpha in args.alphas:
                path = find_diagnostic_checkpoint(dataset, method, alpha)
                if path is None:
                    print(f"[downstream] missing {dataset} {method} alpha={alpha:g}", flush=True)
                    continue
                print(f"[downstream] {dataset} {method} alpha={alpha:g} {path.name}", flush=True)
                item = evaluate_checkpoint(dataset, path, config)
                item.update({"dataset": dataset, "method": method, "alpha": float(alpha)})
                results.append(item)

    payload = {"updated_at": now(), "results": results}
    json_path = args.out_dir / "summary.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, json_path)
    write_markdown(payload, args.out_dir / "summary.md")
    print(f"[downstream] wrote {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
