#!/usr/bin/env python3
"""Audit the synthetic invariants of the time-series covariate-shift builder."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator

import numpy as np

from algo.covariate_shift import apply_covariate_shift_from_env


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "task_logs/covariate_shift_mi/construction_audit.json"


@contextmanager
def _env(values: Dict[str, str]) -> Iterator[None]:
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _synthetic(seed: int = 7):
    rng = np.random.default_rng(seed)
    n, channels, length = 240, 4, 32
    label = np.arange(n) % 6
    t = np.linspace(0.0, 2.0 * np.pi, length, dtype=np.float32)
    X = np.empty((n, channels, length), dtype=np.float32)
    for i, y in enumerate(label):
        for c in range(channels):
            phase = 0.3 * y + 0.5 * c
            amplitude = 1.0 + 0.2 * c
            X[i, c] = amplitude * np.sin(t + phase) + 0.15 * rng.normal(size=length)
    parts = np.array_split(rng.permutation(n), 10)
    X_fed = [X[idx] for idx in parts]
    y_fed = [label[idx] for idx in parts]
    return X, label, X_fed, y_fed, parts


def _run(scheme: str, alpha: float, X, label, X_fed, y_fed):
    meta_path = OUT.parent / "construction_audit_tmp.json"
    with _env({
        "FEDCSL_COVARIATE_SCHEME": scheme,
        "FEDCSL_COVARIATE_LABEL_PARTITION": "iid",
        "FEDCSL_COVARIATE_ALPHA": str(alpha),
        "FEDCSL_COVARIATE_BINS": "10",
        "FEDCSL_COVARIATE_BIN_MODE": "client",
        "FEDCSL_COVARIATE_SEED": "42",
        "FEDCSL_COVARIATE_TIME_DELTA": "0.25",
        "FEDCSL_COVARIATE_GAIN_AMP": "0.5",
        "FEDCSL_COVARIATE_OFFSET_AMP": "0.2",
        "FEDCSL_COVARIATE_LOWPASS_SIGMA": "1.5",
        "FEDCSL_COVARIATE_META_PATH": str(meta_path),
    }):
        meta, shifted_all, shifted_y, shifted_fed, _ = apply_covariate_shift_from_env(
            dataset="synthetic",
            X_all=X,
            y_all=label,
            X_fed=X_fed,
            y_fed=y_fed,
            num_clients=10,
            seed=42,
        )
    meta_path.unlink(missing_ok=True)
    changed = float(np.mean(np.abs(shifted_all - X)))
    return {
        "scheme": scheme,
        "cov_alpha": alpha,
        "label_client_nmi": float(meta["label_client_nmi"]),
        "bin_client_nmi": float(meta["bin_client_nmi"]),
        "active_bins_per_client": meta["active_bins_per_client"],
        "mean_abs_input_change": changed,
        "num_train_samples": int(len(shifted_y)),
        "original_num_train_samples": int(len(label)),
        "test_data_transformed": bool(meta["test_data_transformed"]),
    }


def main() -> None:
    X, label, X_fed, y_fed, _ = _synthetic()
    results = [
        _run("time", 0.1, X, label, X_fed, y_fed),
        _run("time", 10.0, X, label, X_fed, y_fed),
        _run("sensor", 0.1, X, label, X_fed, y_fed),
    ]
    failures = []
    for row in results:
        if row["label_client_nmi"] >= 0.10:
            failures.append(f"{row['scheme']} alpha={row['cov_alpha']}: label NMI too high")
        if row["num_train_samples"] != row["original_num_train_samples"]:
            failures.append(f"{row['scheme']} alpha={row['cov_alpha']}: sample count changed")
        if row["test_data_transformed"]:
            failures.append(f"{row['scheme']} alpha={row['cov_alpha']}: test data transformed")
    if results[0]["bin_client_nmi"] < 0.50:
        failures.append("strong time shift did not concentrate bins by client")
    if results[1]["bin_client_nmi"] >= 0.10:
        failures.append("global time control retained client-bin correlation")
    if results[0]["mean_abs_input_change"] <= 1e-6:
        failures.append("time transform produced no input change")
    if results[2]["mean_abs_input_change"] <= 1e-6:
        failures.append("sensor transform produced no input change")
    payload = {"passed": not failures, "failures": failures, "checks": results}
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
