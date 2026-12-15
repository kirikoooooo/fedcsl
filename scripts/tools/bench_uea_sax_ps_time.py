# -*- coding: utf-8 -*-
"""Time original SAX discovery to p(s) on UEA datasets (K=10, alpha=0.1).

Uses the same path as export_discovery_plans:
  extract_windows_labels -> method_sax -> build_distributions

Default dataset list: result/uea_noniid_screen.jsonl (30 UEA).
Writes incremental CSV/MD so a slow dataset does not lose prior rows.

Usage:
  python scripts/tools/bench_uea_sax_ps_time.py
  python scripts/tools/bench_uea_sax_ps_time.py --datasets PenDigits,RacketSports
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts" / "tools"))

import discover_capacity as dc  # noqa: E402
from benchmark_discovery_methods import METHODS, extract_windows_labels  # noqa: E402
from sax_window_extract import extract_windows_labels_opt, preset_for_dataset  # noqa: E402


def default_datasets():
    screen = _REPO / "result" / "uea_noniid_screen.jsonl"
    if screen.is_file():
        rows = [json.loads(l) for l in screen.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [r["dataset"] for r in rows]
    return [
        p.stem for p in sorted((_REPO / "config" / "uea30_fedcsl_tuned").glob("*.yml"))
        if p.stem not in {"HAR"}
    ]


def time_one(dataset, num_clients, alpha, seed, cap, min_cluster_size, max_cap, opt=False):
    np.random.seed(seed + 1)
    t_load0 = time.perf_counter()
    X_all, y_all, X_test, y_test, X_fed, y_fed = dc.load_dataset(dataset, num_clients, alpha)
    load_s = time.perf_counter() - t_load0
    Xa = np.asarray(X_all)
    n_train, C, T = int(Xa.shape[0]), int(Xa.shape[1]), int(Xa.shape[2])
    n_test = int(np.asarray(X_test).shape[0])
    n_classes = int(len(np.unique(np.asarray(y_all))))
    scale_pool = dc.build_scale_pool(T)
    K = len(X_fed)
    rng = np.random.default_rng(seed)
    fn = METHODS["sax"]

    opt_cfg = {"mode": "baseline", "cap": cap}
    if opt:
        opt_cfg = preset_for_dataset(dataset, C, n_train, T)
        # allow CLI cap to raise budget, not lower below preset unless larger
        opt_cfg["cap"] = int(opt_cfg.get("cap", cap))
        print(f"[opt] {dataset} preset={opt_cfg}", flush=True)

    t0 = time.perf_counter()
    windows_by = {}
    for k in range(K):
        for s in scale_pool:
            if opt:
                W, L = extract_windows_labels_opt(
                    X_fed[k], y_fed[k], s, opt_cfg["cap"], rng,
                    overlap=opt_cfg.get("overlap", 0.5),
                    example_rate=opt_cfg.get("example_rate", 1.0),
                    max_examples=opt_cfg.get("max_examples", 0),
                    max_channels=opt_cfg.get("max_channels", 0),
                )
            else:
                W, L = extract_windows_labels(X_fed[k], y_fed[k], s, cap, rng)
            if W.shape[0] >= min_cluster_size:
                windows_by[(k, s)] = (W, L)
    win_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    mined = {}
    for (k, s), (W, L) in windows_by.items():
        res = fn(W, L, min_cluster_size, 10.0, seed)
        if not res:
            continue
        scores = np.asarray([float(t[1]) for t in res], dtype=np.float64)
        if scores.size and scores.min() <= 0:
            shift = float(-scores.min()) + 1e-6
            res = [(p, sc + shift, sz) for p, sc, sz in res]
        mined[(k, s)] = res
    sax_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_mats = []
    for k in range(K):
        scale_results = {}
        for s in scale_pool:
            if (k, s) in mined:
                scale_results[s] = [
                    (i, p, sc, sz) for i, (p, sc, sz) in enumerate(mined[(k, s)])
                ]
        per_scale, _joint = dc.build_distributions(scale_results, scale_pool, max_cap)
        p_mats.append([float(per_scale[s]["p_s"]) for s in scale_pool])
    dist_s = time.perf_counter() - t0
    total_s = win_s + sax_s + dist_s
    mean_p = [round(float(x), 4) for x in np.mean(np.asarray(p_mats), axis=0)]
    return {
        "dataset": dataset,
        "n_train": n_train,
        "n_test": n_test,
        "channels": C,
        "T": T,
        "n_classes": n_classes,
        "K": K,
        "scales": ",".join(str(s) for s in scale_pool),
        "window_pairs": len(windows_by),
        "mined_pairs": len(mined),
        "load_s": round(load_s, 3),
        "windows_s": round(win_s, 3),
        "sax_s": round(sax_s, 3),
        "dist_s": round(dist_s, 4),
        "total_to_ps_s": round(total_s, 3),
        "mean_p_s": json.dumps(mean_p),
        "opt": bool(opt),
        "opt_cfg": json.dumps(opt_cfg, ensure_ascii=False),
        "ok": True,
        "error": "",
    }


def write_outputs(rows, csv_path: Path, md_path: Path, title=None):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "n_train", "n_test", "channels", "T", "n_classes", "K", "scales",
        "window_pairs", "mined_pairs", "load_s", "windows_s", "sax_s", "dist_s",
        "total_to_ps_s", "mean_p_s", "opt", "opt_cfg", "ok", "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    ok_rows = [r for r in rows if r.get("ok")]
    title = title or "# UEA SAX → p(s) timing"
    lines = [
        title,
        "",
        f"- protocol: K=10, alpha=0.1, seed=42, method=sax",
        f"- path: extract → method_sax → build_distributions",
        f"- datasets_done={len(rows)} ok={len(ok_rows)}",
        "",
        "| dataset | n_train | C | T | windows_s | sax_s | dist_s | total_to_ps_s | opt | ok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r.get('n_train','')} | {r.get('channels','')} | {r.get('T','')} | "
            f"{r.get('windows_s','')} | {r.get('sax_s','')} | {r.get('dist_s','')} | "
            f"{r.get('total_to_ps_s','')} | {r.get('opt','')} | {r.get('ok')} |"
        )
    if ok_rows:
        tot = sum(float(r["total_to_ps_s"]) for r in ok_rows)
        lines += ["", f"Sum total_to_ps_s (ok only) = **{tot:.2f} s** ({tot/60:.2f} min).", ""]
    # append opt configs
    lines += ["", "## opt_cfg", ""]
    for r in rows:
        if r.get("opt_cfg"):
            lines.append(f"- `{r['dataset']}`: `{r['opt_cfg']}`")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="", help="comma list; empty = UEA30 screen list")
    ap.add_argument("--num-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--min-cluster-size", type=int, default=8)
    ap.add_argument("--max-capacity", type=int, default=40)
    ap.add_argument("--opt", action="store_true",
                    help="use stride/sample optimized window extraction presets")
    ap.add_argument("--timeout-s", type=float, default=0.0,
                    help="per-dataset soft note only; 0=no limit (still records errors)")
    ap.add_argument("--out-csv", default="result/discovery_plans/uea30_sax_ps_timing.csv")
    ap.add_argument("--out-md", default="result/discovery_plans/uea30_sax_ps_timing.md")
    args = ap.parse_args()

    if args.datasets.strip():
        datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    else:
        datasets = default_datasets()

    csv_path = _REPO / args.out_csv
    md_path = _REPO / args.out_md
    title = "# UEA SAX → p(s) timing（优化抽窗）" if args.opt else "# UEA SAX → p(s) timing（原方案）"
    rows = []
    print(f"[bench] opt={args.opt} n={len(datasets)} → {csv_path}", flush=True)
    for i, ds in enumerate(datasets, 1):
        print(f"\n===== [{i}/{len(datasets)}] {ds} =====", flush=True)
        t0 = time.perf_counter()
        try:
            rec = time_one(
                ds, args.num_clients, args.alpha, args.seed,
                args.cap, args.min_cluster_size, args.max_capacity, opt=args.opt,
            )
            print(
                f"[ok] {ds}: win={rec['windows_s']}s sax={rec['sax_s']}s "
                f"dist={rec['dist_s']}s total={rec['total_to_ps_s']}s "
                f"shape=({rec['n_train']},{rec['channels']},{rec['T']})",
                flush=True,
            )
            if args.timeout_s > 0 and rec["total_to_ps_s"] > args.timeout_s:
                print(f"[warn] exceeded soft timeout {args.timeout_s}s", flush=True)
        except Exception as e:
            rec = {
                "dataset": ds,
                "ok": False,
                "opt": bool(args.opt),
                "error": f"{type(e).__name__}: {e}",
                "total_to_ps_s": round(time.perf_counter() - t0, 3),
            }
            print(f"[fail] {ds}: {rec['error']}", flush=True)
            traceback.print_exc()
        rows.append(rec)
        write_outputs(rows, csv_path, md_path, title=title)
    print(f"\n[bench] done → {md_path}", flush=True)


if __name__ == "__main__":
    main()
