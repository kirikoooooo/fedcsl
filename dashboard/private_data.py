# -*- coding: utf-8 -*-
"""Private dataset upload / load for dashboard training & SAX demo.

Accepted formats:
  1) ZIP with X_train.npy + y_train.npy (+ optional X_test.npy / y_test.npy)
     X shape: (N, C, T)
  2) CSV: first column = label, remaining columns = flattened series
     (univariate → C=1; or user passes channels)
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

DASHBOARD_DIR = Path(__file__).resolve().parent
UPLOAD_ROOT = DASHBOARD_DIR / "uploads"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)


def list_private_datasets() -> List[Dict[str, Any]]:
    out = []
    for p in sorted(UPLOAD_ROOT.glob("private_*")):
        meta_p = p / "meta.json"
        if not meta_p.is_file():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        out.append(meta)
    return out


def _dirichlet_partition(y: np.ndarray, k: int, alpha: float, seed: int = 42):
    """Simple label-Dirichlet split → list of index arrays per client."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).ravel()
    labels = np.unique(y)
    # map labels to 0..L-1 for indexing
    lab_to_i = {lab: i for i, lab in enumerate(labels)}
    idx_by_lab = {lab: np.where(y == lab)[0] for lab in labels}
    client_idx = [[] for _ in range(k)]
    for lab, idxs in idx_by_lab.items():
        idxs = idxs.copy()
        rng.shuffle(idxs)
        props = rng.dirichlet([alpha] * k)
        cuts = (np.cumsum(props) * len(idxs)).astype(int)
        cuts = np.clip(cuts, 0, len(idxs))
        prev = 0
        for c, cut in enumerate(cuts):
            client_idx[c].extend(idxs[prev:cut].tolist())
            prev = cut
        # remainder
        if prev < len(idxs):
            client_idx[-1].extend(idxs[prev:].tolist())
    return [np.asarray(ix, dtype=int) for ix in client_idx]


def load_fed_partition(dataset_id: str, k: int, alpha: float):
    """Return (X_fed, y_fed, T) for private_<id>."""
    if not dataset_id.startswith("private_"):
        raise KeyError(f"not a private dataset: {dataset_id}")
    d = UPLOAD_ROOT / dataset_id
    meta_p = d / "meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"private dataset missing: {dataset_id}")
    X = np.load(d / "X_train.npy")
    y = np.load(d / "y_train.npy", allow_pickle=True)
    if X.ndim != 3:
        raise ValueError(f"X_train must be (N,C,T), got {X.shape}")
    T = int(X.shape[2])
    parts = _dirichlet_partition(y, k, alpha)
    X_fed, y_fed = [], []
    for ix in parts:
        if len(ix) == 0:
            # ensure non-empty: put one random sample
            ix = np.array([0], dtype=int)
        X_fed.append(X[ix])
        y_fed.append(y[ix])
    return X_fed, y_fed, T


def _encode_labels(y_raw) -> Tuple[np.ndarray, Dict[str, int]]:
    y_raw = np.asarray(y_raw).ravel()
    uniq = sorted(set(y_raw.tolist()), key=lambda v: str(v))
    mapping = {u: i for i, u in enumerate(uniq)}
    y = np.asarray([mapping[v] for v in y_raw], dtype=np.int64)
    return y, {str(k): int(v) for k, v in mapping.items()}


def save_from_arrays(
    name: str,
    X: np.ndarray,
    y,
    channels: int | None = None,
) -> Dict[str, Any]:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        # (N, T) → (N, 1, T)
        X = X[:, None, :]
    if X.ndim != 3:
        raise ValueError("X must be (N,C,T) or (N,T)")
    if channels is not None and int(channels) != X.shape[1]:
        # try reshape from flat
        n, c, t = X.shape
        raise ValueError(f"channels mismatch: got C={c}, expected {channels}")
    y, label_map = _encode_labels(y)
    if len(y) != X.shape[0]:
        raise ValueError("X/y length mismatch")

    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or "upload"))[:40]
    dataset_id = f"private_{safe}_{np.random.randint(1000, 9999)}"
    dest = UPLOAD_ROOT / dataset_id
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    np.save(dest / "X_train.npy", X)
    np.save(dest / "y_train.npy", y)
    meta = {
        "id": dataset_id,
        "name": name or dataset_id,
        "n_train": int(X.shape[0]),
        "channels": int(X.shape[1]),
        "seq_len": int(X.shape[2]),
        "n_classes": int(len(label_map)),
        "label_map": label_map,
    }
    (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def ingest_upload(
    filename: str,
    raw: bytes,
    name: str = "",
    channels: int = 1,
) -> Dict[str, Any]:
    """Parse uploaded bytes into private dataset."""
    fname = (filename or "upload.bin").lower()
    channels = max(1, int(channels))

    if fname.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
            def _find(key):
                for n in names:
                    if n.replace("\\", "/").endswith(key):
                        return n
                return None
            x_name = _find("X_train.npy")
            y_name = _find("y_train.npy")
            if not x_name or not y_name:
                raise ValueError("ZIP must contain X_train.npy and y_train.npy")
            X = np.load(io.BytesIO(zf.read(x_name)))
            y = np.load(io.BytesIO(zf.read(y_name)), allow_pickle=True)
            return save_from_arrays(name or Path(filename).stem, X, y)

    if fname.endswith(".npy"):
        arr = np.load(io.BytesIO(raw), allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            raise ValueError("object npy not supported; upload ZIP with X_train/y_train")
        raise ValueError("single .npy not enough; upload ZIP (X_train.npy + y_train.npy) or CSV")

    if fname.endswith(".csv") or fname.endswith(".tsv"):
        delim = "\t" if fname.endswith(".tsv") else ","
        text = raw.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows = [r for r in reader if r and not str(r[0]).startswith("#")]
        if not rows:
            raise ValueError("empty CSV")
        # drop header if non-numeric label cell looks like header
        try:
            float(rows[0][1])
        except Exception:
            rows = rows[1:]
        labels = [r[0] for r in rows]
        feats = np.asarray([[float(x) for x in r[1:]] for r in rows], dtype=np.float32)
        if feats.ndim != 2 or feats.shape[1] == 0:
            raise ValueError("CSV needs label + feature columns")
        if feats.shape[1] % channels != 0:
            raise ValueError(
                f"feature dim {feats.shape[1]} not divisible by channels={channels}"
            )
        T = feats.shape[1] // channels
        X = feats.reshape(feats.shape[0], channels, T)
        return save_from_arrays(name or Path(filename).stem, X, labels, channels=channels)

    raise ValueError("unsupported format; use ZIP (X_train.npy+y_train.npy) or CSV/TSV")
