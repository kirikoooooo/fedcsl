# -*- coding: utf-8 -*-
"""Optimized window extraction for SAX discovery (bounded cost).

Strategies (can combine):
  - example_rate / max_examples: subsample examples per client
  - max_channels: subsample channels per example
  - overlap γ → stride = max(1, round(s*(1-γ)))
  - fixed budget N: never materialize more than N windows (direct starts)

Complexity upper bound per (client, scale): O(N * s + #kept_series).
"""
from __future__ import annotations

import numpy as np


def _znorm(series, starts, s):
    if len(starts) == 0:
        return np.zeros((0, s), dtype=np.float64)
    idx = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(s, dtype=np.int64)[None, :]
    w = series[idx]
    mu = w.mean(axis=1, keepdims=True)
    sd = w.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1e-8
    return (w - mu) / sd


def subsample_client(X_client, y_client, rng, example_rate=1.0, max_examples=0, max_channels=0):
    """Return filtered (X, y) with fewer examples and/or channels."""
    n = len(X_client)
    keep_n = n
    if example_rate < 1.0:
        keep_n = max(1, int(round(n * float(example_rate))))
    if max_examples and max_examples > 0:
        keep_n = min(keep_n, int(max_examples))
    if keep_n < n:
        idx = rng.choice(n, keep_n, replace=False)
        Xs = [X_client[i] for i in idx]
        ys = None if y_client is None else [y_client[i] for i in idx]
    else:
        Xs, ys = list(X_client), (None if y_client is None else list(y_client))

    if not max_channels or max_channels <= 0:
        return Xs, ys

    out_x, out_y = [], []
    for j, x in enumerate(Xs):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        C = x.shape[0]
        if C > max_channels:
            ch = rng.choice(C, int(max_channels), replace=False)
            x = x[ch]
        out_x.append(x)
        if ys is not None:
            out_y.append(ys[j])
    return out_x, (None if ys is None else out_y)


def extract_windows_labels_opt(
    X_client,
    y_client,
    s,
    cap,
    rng,
    overlap=0.5,
    example_rate=1.0,
    max_examples=0,
    max_channels=0,
):
    """Extract <=cap z-norm windows with labels; stride from overlap; direct starts.

    Returns (W, L) same contract as extract_windows_labels.
    """
    Xs, ys = subsample_client(
        X_client, y_client, rng,
        example_rate=example_rate,
        max_examples=max_examples,
        max_channels=max_channels,
    )
    stride = max(1, int(round(s * (1.0 - float(overlap)))))
    # collect series with labels
    series_list = []  # (series_1d, label)
    for j, x in enumerate(Xs):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        lab = 0 if ys is None else int(ys[j])
        for ch in range(x.shape[0]):
            ser = x[ch]
            if ser.shape[0] >= s:
                series_list.append((ser, lab))
    if not series_list:
        return np.zeros((0, s), dtype=np.float64), np.zeros(0, dtype=int)

    caps = [1 + (ser.shape[0] - s) // stride for ser, _ in series_list]
    Cap = int(sum(caps))
    n = min(int(cap), Cap)
    if n <= 0:
        return np.zeros((0, s), dtype=np.float64), np.zeros(0, dtype=int)

    weights = np.asarray(caps, dtype=np.float64)
    q = n * weights / weights.sum()
    alloc = np.floor(q).astype(int)
    rem = q - alloc
    left = n - int(alloc.sum())
    order = np.argsort(-rem)
    i = 0
    while left > 0 and i < len(order) * (int(max(caps)) + 3):
        j = int(order[i % len(order)])
        if alloc[j] < caps[j]:
            alloc[j] += 1
            left -= 1
        i += 1

    wins, labs = [], []
    for (ser, lab), ni in zip(series_list, alloc):
        if ni <= 0:
            continue
        max_start = ser.shape[0] - s
        if ni == 1:
            starts = [max_start // 2]
        else:
            raw = np.linspace(0, max_start, ni)
            starts = []
            seen = set()
            for v in raw:
                st = int(round(v / stride) * stride)
                st = min(max(0, st), max_start)
                if st not in seen:
                    seen.add(st)
                    starts.append(st)
            st = 0
            while len(starts) < ni and st <= max_start:
                if st not in seen:
                    seen.add(st)
                    starts.append(st)
                st += stride
            starts = sorted(starts)[:ni]
        w = _znorm(ser, starts, s)
        if w.shape[0]:
            wins.append(w)
            labs.append(np.full(w.shape[0], lab, dtype=int))
    if not wins:
        return np.zeros((0, s), dtype=np.float64), np.zeros(0, dtype=int)
    return np.concatenate(wins, axis=0), np.concatenate(labs, axis=0)


def preset_for_dataset(dataset, channels, n_train, T):
    """Aggressive but still SAX-faithful presets for heavy UEA sets."""
    # defaults: mild opt
    cfg = dict(overlap=0.5, example_rate=1.0, max_examples=0, max_channels=0, cap=600)
    name = dataset
    if name == "InsectWingbeat" or (n_train >= 10000 and channels >= 100):
        # 25k x 1200ch: hard-cap examples & channels
        cfg.update(example_rate=0.05, max_examples=200, max_channels=32, overlap=0.25, cap=400)
    elif name in ("FaceDetection", "MotorImagery") or channels >= 300:
        cfg.update(example_rate=0.35 if n_train >= 2000 else 1.0,
                   max_examples=400 if n_train >= 2000 else 0,
                   max_channels=64, overlap=0.5, cap=600)
    elif name == "EigenWorms" or T >= 5000 or (T >= 1000 and channels >= 20):
        # long series: stronger stride (lower overlap) + fixed N
        cfg.update(overlap=0.0, example_rate=1.0, max_channels=0, cap=600)
    elif channels >= 200 or n_train * channels >= 200000:
        cfg.update(max_channels=64, example_rate=0.5, max_examples=500, overlap=0.5, cap=600)
    return cfg
