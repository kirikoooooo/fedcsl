"""Re-run dataset reports with memory budgets = 0.75 / 0.5 / 0.25 of the
MAST-estimated full-size peak.  Reuses the existing full-baseline row from the
current Markdown report; can resume after interruption (completed budget rows
already present in the report are skipped).
"""

import argparse
import contextlib
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fedavg_train as ft
import run_dataset_reports as rr
from utils import TSC_multivariate_data_loader, z_normalize
from distance_module import MB, preserve_rng_state, profile_distance_module_memory

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "experiment_reports"
LOG_ROOT = ROOT / "log" / "experiment_reports"
KNOWN_ALGORITHMS = {"large_scale_first", "small_scale_first", "knapsack_loss_dynamic"}
OLD_FRACTIONS = [0.94, 0.83, 0.72, 0.61]


def parse_report(path: Path):
    results = {}
    cur_alg = None
    table_kind = None
    loss_nodes_cur = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("### "):
            heading = line[4:].strip()
            if heading in KNOWN_ALGORITHMS:
                cur_alg = heading
                results.setdefault(cur_alg, [])
            else:
                cur_alg = None
            table_kind = None
            continue
        if line.startswith("## "):
            cur_alg = None
            table_kind = None
            continue
        if not cur_alg or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == "预算" and len(cells) >= 7 and cells[1] == "保留/24":
            table_kind = "main"
            continue
        if cells[0] == "预算" and len(cells) >= 2 and cells[1].startswith("r"):
            table_kind = "loss"
            loss_nodes_cur = {
                int(c[1:]): idx
                for idx, c in enumerate(cells)
                if c.startswith("r") and c[1:].isdigit()
            }
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue
        if table_kind == "main" and len(cells) >= 7:
            try:
                results[cur_alg].append(dict(
                    budget_label=cells[0],
                    budget_bytes=None,
                    kept=int(cells[1]),
                    acc=float(cells[2]) / 100.0,
                    actual_mem_mb=float(cells[3]),
                    est_mem_mb=float(cells[4]),
                    local_time_per_round=float(cells[5]),
                    full_time=float(cells[6]),
                    unique_masks=1,
                    loss_nodes={},
                ))
            except ValueError:
                pass
        elif table_kind == "loss" and loss_nodes_cur:
            row = next((r for r in results[cur_alg] if r["budget_label"] == cells[0]), None)
            if row:
                for node, idx in loss_nodes_cur.items():
                    if idx < len(cells):
                        try:
                            row["loss_nodes"][node] = float(cells[idx])
                        except ValueError:
                            pass
    return results


def row_sort_key(label):
    if label.startswith("full"):
        return (0, 0)
    m = re.match(r"([0-9.]+)×full", label)
    if m:
        return (1, -float(m.group(1)))
    m = re.match(r"B(\d+)$", label)
    if m:
        return (2, int(m.group(1)))
    return (9, 0)


def rebudget_dataset(dataset):
    report_path = REPORT_DIR / f"{dataset}.md"
    parsed = parse_report(report_path)
    X_train_raw, y_train, X_test_raw, y_test = TSC_multivariate_data_loader(
        str(ROOT / "Multivariate_ts"), dataset
    )
    X_train = z_normalize(X_train_raw).astype(np.float32)
    data_info = (X_train_raw.shape, X_test_raw.shape, len(set(y_train.tolist())))
    batch_size = rr.DATASET_BATCH.get(dataset, 8)
    cfg = dict(
        num_clients=3, partition="dirichlet", dirichlet_alpha=0.1,
        rounds=20, local_epochs=1, batch_size=batch_size, seed=42,
    )
    ref_batch = torch.as_tensor(
        X_train[: min(batch_size, len(X_train))], dtype=torch.float32
    )
    with preserve_rng_state():
        mem_csl = rr.make_csl(dataset, X_train, y_train, batch_size, seed=42)
        profile = profile_distance_module_memory(mem_csl, ref_batch)
    all_indices = {s.module.index for s in profile.stats}
    full_est_bytes = profile.estimated_peak_bytes(all_indices)
    fractions = rr.BUDGET_FRACTIONS
    labels = rr.budget_labels()
    budgets = [
        int(round(full_est_bytes * frac / MB)) * int(MB) for frac in fractions
    ]
    old_budgets = [
        int(round(full_est_bytes * frac / MB)) * int(MB) for frac in OLD_FRACTIONS
    ]

    # Find shared full-baseline row from existing report.
    full_row = None
    for rows in parsed.values():
        cand = next((r for r in rows if r["budget_label"].startswith("full")), None)
        if cand is not None:
            full_row = dict(cand)
            break
    if full_row is None:
        raise RuntimeError(f"No full baseline row in {report_path}")
    full_row["budget_label"] = "full（基线）"
    full_row["budget_bytes"] = None

    # Assign budget_bytes to old rows so partial reports stay well-formed.
    for rows in parsed.values():
        for row in rows:
            lbl = row["budget_label"]
            if lbl.startswith("full"):
                row["budget_bytes"] = None
            elif lbl in ("B1", "B2", "B3", "B4"):
                row["budget_bytes"] = old_budgets[int(lbl[1]) - 1]
            elif lbl in labels:
                row["budget_bytes"] = budgets[labels.index(lbl)]

    # results holds all algorithm sections; unprocessed ones keep parsed rows.
    results = {alg: list(rows) for alg, rows in parsed.items()}
    if not results:
        raise RuntimeError(f"No algorithm sections in {report_path}")

    log_dir = LOG_ROOT / dataset
    log_dir.mkdir(parents=True, exist_ok=True)
    actual_cache = {}
    profile_patch = ft.profile_distance_module_memory
    ft.profile_distance_module_memory = lambda csl_arg, batch_arg: profile
    active_mask_box = {"masks": []}
    orig_plan = ft.FedAvgServer.plan_submodel

    def wrapped_plan(self, client_id, round_idx):
        m = orig_plan(self, client_id, round_idx)
        if m is not None:
            active_mask_box["masks"].append(frozenset(m))
        return m

    ft.FedAvgServer.plan_submodel = wrapped_plan
    orig_local_train = ft.FedAvgClient.local_train
    timing = {"local": 0.0}

    def timed_local(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_local_train(self, *args, **kwargs)
        timing["local"] += time.perf_counter() - t0
        return out

    ft.FedAvgClient.local_train = timed_local

    base_argv = [
        dataset,
        "--num-clients", str(cfg["num_clients"]),
        "--partition", cfg["partition"],
        "--dirichlet-alpha", str(cfg["dirichlet_alpha"]),
        "--rounds", str(cfg["rounds"]),
        "--local-epochs", str(cfg["local_epochs"]),
        "--batch-size", str(cfg["batch_size"]),
        "--seed", str(cfg["seed"]),
        "--eval-method", "linear",
        "--eval-every", str(rr.EVAL_EVERY),
        "--eval-first-rounds", str(rr.EVAL_FIRST_ROUNDS),
        "--probe-epochs", "200",
    ]

    def write_md():
        ordered = {
            alg: sorted(rows, key=lambda r: row_sort_key(r["budget_label"]))
            for alg, rows in results.items()
        }
        report_path.write_text(
            rr.format_md(dataset, data_info, cfg, profile, budgets, ordered, actual_cache),
            encoding="utf-8",
        )

    def execute(label, algorithm, budget_bytes, tag):
        active_mask_box["masks"] = []
        timing["local"] = 0.0
        argv = list(base_argv) + ["--value-algorithm", algorithm]
        if budget_bytes is not None:
            argv += ["--memory-budget", f"{budget_bytes / 1024**3:.12f}"]
        log_path = log_dir / f"{algorithm}_{tag}.log"
        t0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            server, clients, metrics = ft.main(argv)
        full_time = time.perf_counter() - t0
        masks = list(dict.fromkeys(active_mask_box["masks"]))
        if not masks:
            masks = [frozenset(next(iter(server._last_masks.values())))]
        with preserve_rng_state():
            actual_mem = max(
                rr.measure_actual_peak(
                    mem_csl, ref_batch, m, actual_cache, profile.pre_forward_bytes
                )
                for m in masks
            )
        est_mem = max(profile.estimated_peak_bytes(m) for m in masks) / MB
        row = dict(
            budget_label=label,
            budget_bytes=budget_bytes,
            kept=len(masks[-1]),
            acc=float(metrics.get("linear_test_acc", float("nan"))),
            actual_mem_mb=actual_mem,
            est_mem_mb=est_mem,
            local_time_per_round=timing["local"] / cfg["rounds"],
            full_time=full_time,
            unique_masks=len(masks),
            loss_nodes=rr.parse_loss_nodes(log_path, cfg["rounds"]),
        )
        del server, clients
        gc.collect()
        torch.cuda.empty_cache()
        return row

    try:
        for alg in list(results.keys()):
            old_rows = results[alg]
            done = {
                r["budget_label"]: r for r in old_rows if r["budget_label"] in labels
            }
            if len(done) == len(labels):
                continue
            new_rows = [dict(full_row)]
            for frac, label, budget in zip(fractions, labels, budgets):
                if label in done:
                    row = done[label]
                else:
                    row = execute(label, alg, budget, rr.budget_tag(frac))
                    print(f"[rebudget] {dataset} {alg} {label} kept={row['kept']} "
                          f"acc={row['acc']:.4f} est={row['est_mem_mb']:.1f}MB", flush=True)
                new_rows.append(row)
                results[alg] = new_rows + [r for r in old_rows if r["budget_label"] in labels and r not in new_rows]
                # Write intermediate report after each completed row.
                if not all(lbl in {r["budget_label"] for r in new_rows} for lbl in labels):
                    # keep other algorithms' existing rows in intermediate report
                    pass
                tmp_results = {a: list(rs) for a, rs in results.items()}
                tmp_results[alg] = new_rows
                ordered = {a: sorted(rs, key=lambda r: row_sort_key(r["budget_label"]))
                           for a, rs in tmp_results.items()}
                report_path.write_text(
                    rr.format_md(dataset, data_info, cfg, profile, budgets, ordered, actual_cache),
                    encoding="utf-8",
                )
            results[alg] = new_rows
            write_md()
        write_md()
    finally:
        ft.profile_distance_module_memory = profile_patch
        ft.FedAvgServer.plan_submodel = orig_plan
        ft.FedAvgClient.local_train = orig_local_train
        try:
            del mem_csl
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="", help="comma-separated; empty=all")
    args = parser.parse_args()
    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets.strip()
        else sorted(p.name for p in (ROOT / "Multivariate_ts").iterdir() if p.is_dir())
    )
    for ds in datasets:
        t0 = time.perf_counter()
        print(f"[rebudget] start {ds}", flush=True)
        rebudget_dataset(ds)
        print(f"[rebudget] done {ds} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
