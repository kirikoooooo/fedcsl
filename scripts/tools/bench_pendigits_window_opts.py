# -*- coding: utf-8 -*-
"""PenDigits: compare window-extraction / sampling optimizations (+ optional SAX).

Variants
  baseline_full_then_cap  current: materialize all stride-1 windows, then random cap
  stride_overlap          fixed overlap γ → stride=max(1, round(s*(1-γ))), take all, then cap
  dynamic_stride          stride grows with #legal starts so raw windows ≈ target_raw
  fixed_N_direct          never materialize >N; uniform starts across series (budget N)
  sample_rate_series      keep fraction ρ of (sample,channel) series, then baseline on kept
  sample_rate_examples    keep fraction ρ of examples, then baseline

Usage:
  python scripts/tools/bench_pendigits_window_opts.py
  python scripts/tools/bench_pendigits_window_opts.py --sax --clients 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts", "tools"))

import discover_capacity as dc  # noqa: E402


def _series_list(X_client):
    out = []
    for x in X_client:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        for ch in range(x.shape[0]):
            out.append(x[ch])
    return out


def _znorm_windows(series, starts, s):
    if len(starts) == 0:
        return np.zeros((0, s), dtype=np.float64)
    idx = np.asarray(starts)[:, None] + np.arange(s)[None, :]
    w = series[idx]
    mu = w.mean(axis=1, keepdims=True)
    sd = w.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1e-8
    return (w - mu) / sd


def extract_baseline(X_client, s, cap, rng):
    return dc.extract_windows(X_client, s, cap, rng)


def extract_stride_overlap(X_client, s, cap, rng, overlap=0.5):
    stride = max(1, int(round(s * (1.0 - overlap))))
    cands = []
    for series in _series_list(X_client):
        T = series.shape[0]
        if T < s:
            continue
        starts = list(range(0, T - s + 1, stride))
        cands.append(_znorm_windows(series, starts, s))
    if not cands:
        return np.zeros((0, s), dtype=np.float64)
    W = np.concatenate(cands, axis=0)
    if W.shape[0] > cap:
        W = W[rng.choice(W.shape[0], cap, replace=False)]
    return W


def extract_dynamic_stride(X_client, s, cap, rng, target_raw=None):
    """Choose stride so total raw windows ~ target_raw (default 2*cap), then cap."""
    target = int(target_raw if target_raw is not None else max(cap * 2, cap))
    series_list = [ser for ser in _series_list(X_client) if ser.shape[0] >= s]
    if not series_list:
        return np.zeros((0, s), dtype=np.float64)
    # binary search stride
    lo, hi = 1, max(ser.shape[0] for ser in series_list)
    best = hi

    def count(stride):
        return sum(1 + (ser.shape[0] - s) // stride for ser in series_list)

    while lo <= hi:
        mid = (lo + hi) // 2
        c = count(mid)
        if c > target:
            lo = mid + 1
        else:
            best = mid
            hi = mid - 1
    # if even stride=1 still > target, keep stride=1 then random cap
    stride = max(1, best if count(best) <= max(target * 4, target) else lo)
    cands = []
    for ser in series_list:
        starts = list(range(0, ser.shape[0] - s + 1, stride))
        cands.append(_znorm_windows(ser, starts, s))
    W = np.concatenate(cands, axis=0) if cands else np.zeros((0, s), dtype=np.float64)
    if W.shape[0] > cap:
        W = W[rng.choice(W.shape[0], cap, replace=False)]
    return W, stride


def extract_fixed_N_direct(X_client, s, cap, rng, overlap=0.5):
    """Allocate <=cap windows without materializing full slide; honor min stride from overlap."""
    stride = max(1, int(round(s * (1.0 - overlap))))
    series_list = [ser for ser in _series_list(X_client) if ser.shape[0] >= s]
    if not series_list:
        return np.zeros((0, s), dtype=np.float64)
    caps = [1 + (ser.shape[0] - s) // stride for ser in series_list]
    Cap = sum(caps)
    n = min(cap, Cap)
    if n <= 0:
        return np.zeros((0, s), dtype=np.float64)
    # proportional quota by caps (largest remainder)
    weights = np.asarray(caps, dtype=np.float64)
    q = n * weights / weights.sum()
    alloc = np.floor(q).astype(int)
    rem = q - alloc
    left = n - int(alloc.sum())
    order = np.argsort(-rem)
    i = 0
    while left > 0:
        j = int(order[i % len(order)])
        if alloc[j] < caps[j]:
            alloc[j] += 1
            left -= 1
        i += 1
        if i > len(order) * (max(caps) + 2):
            break
    parts = []
    for ser, ni, ci in zip(series_list, alloc, caps):
        if ni <= 0:
            continue
        T = ser.shape[0]
        max_start = T - s
        if ni == 1:
            starts = [max_start // 2]
        else:
            # uniform in [0,max_start], then snap to stride grid
            raw = np.linspace(0, max_start, ni)
            starts = sorted({int(round(v / stride) * stride) for v in raw})
            starts = [st for st in starts if 0 <= st <= max_start][:ni]
            # fill if collisions
            st = 0
            while len(starts) < ni and st <= max_start:
                if st not in starts:
                    starts.append(st)
                st += stride
            starts = sorted(starts)[:ni]
        parts.append(_znorm_windows(ser, starts, s))
    if not parts:
        return np.zeros((0, s), dtype=np.float64)
    return np.concatenate(parts, axis=0)


def subsample_client_examples(X_client, y_client, rate, rng):
    n = len(X_client)
    keep = max(1, int(round(n * rate)))
    idx = rng.choice(n, keep, replace=False)
    Xs = [X_client[i] for i in idx]
    ys = None if y_client is None else [y_client[i] for i in idx]
    return Xs, ys


def run_sax(W, min_cluster_size=8, seed=42):
    from benchmark_discovery_methods import method_sax

    return method_sax(W, None, min_cluster_size, seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="PenDigits")
    ap.add_argument("--num-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--sample-rate", type=float, default=0.25)
    ap.add_argument("--clients", type=int, default=0, help="0=all clients; else first K")
    ap.add_argument("--sax", action="store_true", help="also time SAX on extracted W")
    ap.add_argument("--out", default="result/discovery_plans/PenDigits_window_opt_bench.md")
    args = ap.parse_args()

    np.random.seed(args.seed + 1)
    t_load = time.perf_counter()
    X_all, y_all, X_test, y_test, X_fed, y_fed = dc.load_dataset(
        args.dataset, args.num_clients, args.alpha
    )
    load_s = time.perf_counter() - t_load
    T = int(np.asarray(X_all).shape[-1])
    scale_pool = dc.build_scale_pool(T)
    # unique scales only for fair bench (PenDigits linspace collapses)
    scales = list(dict.fromkeys(scale_pool))
    n_clients = len(X_fed) if args.clients <= 0 else min(args.clients, len(X_fed))

    variants = [
        "baseline_full_then_cap",
        "stride_overlap",
        "dynamic_stride",
        "fixed_N_direct",
        f"sample_rate_examples_{args.sample_rate}",
    ]

    rows = []
    print(
        f"[bench] {args.dataset} T={T} scales={scale_pool} unique={scales} "
        f"clients={n_clients}/{len(X_fed)} cap={args.cap} load={load_s:.2f}s",
        flush=True,
    )

    for vname in variants:
        rng = np.random.default_rng(args.seed)
        n_win = 0
        n_empty = 0
        strides = []
        t0 = time.perf_counter()
        sax_t = 0.0
        n_motifs = 0
        for k in range(n_clients):
            Xc = X_fed[k]
            for s in scales:
                if vname == "baseline_full_then_cap":
                    W = extract_baseline(Xc, s, args.cap, rng)
                elif vname == "stride_overlap":
                    W = extract_stride_overlap(Xc, s, args.cap, rng, overlap=args.overlap)
                elif vname == "dynamic_stride":
                    W, st = extract_dynamic_stride(Xc, s, args.cap, rng)
                    strides.append(st)
                elif vname == "fixed_N_direct":
                    W = extract_fixed_N_direct(Xc, s, args.cap, rng, overlap=args.overlap)
                elif vname.startswith("sample_rate_examples"):
                    Xs, _ = subsample_client_examples(Xc, None, args.sample_rate, rng)
                    W = extract_baseline(Xs, s, args.cap, rng)
                else:
                    raise ValueError(vname)
                n_win += int(W.shape[0])
                if W.shape[0] == 0:
                    n_empty += 1
                if args.sax and W.shape[0] >= 8:
                    ts = time.perf_counter()
                    motifs = run_sax(W, seed=args.seed)
                    sax_t += time.perf_counter() - ts
                    n_motifs += len(motifs)
        elapsed = time.perf_counter() - t0
        row = dict(
            variant=vname,
            extract_plus_optional_sax_s=round(elapsed, 3),
            sax_only_s=round(sax_t, 3) if args.sax else None,
            total_windows=n_win,
            empty_pairs=n_empty,
            mean_stride=round(float(np.mean(strides)), 3) if strides else None,
            motifs=n_motifs if args.sax else None,
        )
        rows.append(row)
        print(
            f"  {vname:32s} {elapsed:7.3f}s  windows={n_win}  "
            f"empty={n_empty}  sax={sax_t:.3f}s" if args.sax else
            f"  {vname:32s} {elapsed:7.3f}s  windows={n_win}  empty={n_empty}",
            flush=True,
        )

    # one-client profile: materialize cost vs direct
    rng = np.random.default_rng(args.seed)
    X0 = X_fed[0]
    print("[profile] client0 per-scale", flush=True)
    for s in scales:
        t0 = time.perf_counter()
        Wb = extract_baseline(X0, s, args.cap, rng)
        tb = time.perf_counter() - t0
        t0 = time.perf_counter()
        Wd = extract_fixed_N_direct(X0, s, args.cap, rng, overlap=args.overlap)
        td = time.perf_counter() - t0
        t0 = time.perf_counter()
        Ws = extract_stride_overlap(X0, s, args.cap, rng, overlap=args.overlap)
        ts = time.perf_counter() - t0
        t0 = time.perf_counter()
        Wy, st = extract_dynamic_stride(X0, s, args.cap, rng)
        ty = time.perf_counter() - t0
        print(
            f"  s={s}: baseline {tb*1000:.1f}ms n={Wb.shape[0]} | "
            f"stride_ov {ts*1000:.1f}ms n={Ws.shape[0]} | "
            f"dyn_stride={st} {ty*1000:.1f}ms n={Wy.shape[0]} | "
            f"fixedN {td*1000:.1f}ms n={Wd.shape[0]}",
            flush=True,
        )

    out = os.path.join(_REPO, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lines = [
        f"# PenDigits window-opt bench",
        "",
        f"- dataset={args.dataset} K={args.num_clients} alpha={args.alpha} seed={args.seed}",
        f"- T={T} scale_pool={scale_pool} unique_scales={scales}",
        f"- clients_timed={n_clients} cap={args.cap} overlap={args.overlap} "
        f"sample_rate={args.sample_rate} sax={args.sax}",
        f"- load_s={load_s:.3f}",
        "",
        "| variant | seconds | total_windows | empty_pairs | mean_stride | sax_s | motifs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['extract_plus_optional_sax_s']} | {r['total_windows']} | "
            f"{r['empty_pairs']} | {r['mean_stride'] if r['mean_stride'] is not None else ''} | "
            f"{r['sax_only_s'] if r['sax_only_s'] is not None else ''} | "
            f"{r['motifs'] if r['motifs'] is not None else ''} |"
        )
    lines.append("")
    lines.append(
        "Note: PenDigits UEA is short (T=8, C=2) but many examples; "
        "bottleneck is #samples×channels, not long-T sliding."
    )
    lines.append("")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print(f"[bench] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
