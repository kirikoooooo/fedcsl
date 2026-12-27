"""Run pruning experiments for every dataset in CSL/Multivariate_ts and write
one Markdown report per dataset under CSL/experiment_reports/.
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
from utils import TSC_multivariate_data_loader, z_normalize
from train import LearningShapeletsCL
from distance_module import (
    MB,
    apply_active_modules,
    preserve_rng_state,
    profile_distance_module_memory,
)

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "experiment_reports"
LOG_ROOT = ROOT / "log" / "experiment_reports"
STATUS_PATH = LOG_ROOT / "status.jsonl"

DEFAULT_ALGORITHMS = ["large_scale_first", "small_scale_first", "knapsack_loss_dynamic"]
DATASET_BATCH = {
    "BasicMotions": 8,
    "Epilepsy": 32,
    "UWaveGestureLibrary": 32,
    "HandMovementDirection": 32,
    "Cricket": 8,
    "SelfRegulationSCP1": 16,
    "LSST": 256,
}
BUDGET_FRACTIONS = [0.75, 0.5, 0.25]
EVAL_EVERY = 10
EVAL_FIRST_ROUNDS = 5


def budget_labels():
    return [f"{frac:g}×full" for frac in BUDGET_FRACTIONS]


def budget_tag(frac):
    return f"{frac:g}xfull"


def make_csl(dataset, X_train, y_train, batch_size, seed=42):
    L = X_train.shape[2]
    shapelets = {
        int(i): 40
        for i in np.linspace(
            min(128, max(3, int(0.1 * L))), int(0.8 * L), 8, dtype=int
        )
    }
    return LearningShapeletsCL(
        shapelets_size_and_len=shapelets,
        in_channels=X_train.shape[1],
        num_classes=len(set(y_train.tolist())),
        loss_func=nn.CrossEntropyLoss(),
        to_cuda=True,
        verbose=0,
        dist_measure="mix",
        l3=1e-2,
        l4=1.0,
        T=0.1,
        alpha=0.5,
        seed=seed,
    )


def measure_actual_peak(mem_csl, ref_batch, active_indices, cache, pre_forward_bytes):
    key = frozenset(int(i) for i in active_indices)
    if key in cache:
        return cache[key]
    apply_active_modules(mem_csl.model, key)
    device = next(mem_csl.model.parameters()).device
    x = ref_batch.to(device)
    old_opt = mem_csl.optimizer
    mem_csl.set_optimizer(optim.SGD(mem_csl.model.parameters(), lr=0.0))
    nlen = len(mem_csl.shapelets_size_and_len)

    def zc():
        return [torch.zeros(1, device=device) for _ in range(nlen)]

    def zf():
        return torch.zeros(1, device=device)

    try:
        mem_csl.model.train()
        np.random.seed(12345)
        for _ in range(2):
            mem_csl.update_CL(x, zc(), zf(), zc(), zf())
            mem_csl.model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        pre = int(torch.cuda.memory_allocated())
        np.random.seed(0)
        mem_csl.update_CL(x, zc(), zf(), zc(), zf())
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
        mem_csl.model.zero_grad(set_to_none=True)
        # Use the profiled pre-forward baseline so unrelated resident tensors
        # from earlier runs in the same process do not shift the measurement.
        peak_mb = (pre_forward_bytes + max(0, peak - pre)) / MB
    finally:
        mem_csl.model.zero_grad(set_to_none=True)
        mem_csl.set_optimizer(old_opt)
    cache[key] = peak_mb
    return peak_mb


def parse_loss_nodes(log_path, rounds):
    nodes = [1, 5, 10, 15, 20, rounds]
    nodes = sorted(set(n for n in nodes if 1 <= n <= rounds))
    found = {}
    pattern = re.compile(r"\[round (\d+)/\d+\] avg_loss=([0-9.eE+-]+)")
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    for m in pattern.finditer(text):
        r = int(m.group(1))
        if r in nodes:
            found[r] = float(m.group(2))
    return found


def format_md(dataset, data_info, dataset_cfg, profile, budgets, results, cache_state):
    X_shape, X_test_shape, n_classes = data_info
    lines = []
    lines.append(f"# {dataset}：Standalone CSL 纯 FedAvg + 距离模块剪枝实验记录")
    lines.append("")
    lines.append("> 由 `run_dataset_reports.py` 自动生成；日期：2026-12-23")
    lines.append("")
    lines.append("## 1. 数据集与协议")
    lines.append("")
    lines.append(f"- train 形状：{tuple(X_shape)}；test 形状：{tuple(X_test_shape)}；类别数：{n_classes}")
    lines.append(f"- 客户端数 K={dataset_cfg['num_clients']}，partition={dataset_cfg['partition']}"
                 + (f"(α={dataset_cfg['dirichlet_alpha']})" if dataset_cfg['partition'] == 'dirichlet' else ""))
    lines.append(f"- rounds={dataset_cfg['rounds']}，local_epochs={dataset_cfg['local_epochs']}，"
                 f"batch_size={dataset_cfg['batch_size']}，seed={dataset_cfg['seed']}")
    lines.append("- 优化器：SGD lr=0.01，wd=0，momentum=0（纯 FedAvg 协议）")
    lines.append(
        f"- 评估：冻结 encoder + 线性探针（200 epochs，lr=1e-3，wd=1e-4）；"
        f"记录 round 0、1–{EVAL_FIRST_ROUNDS} 及每 {EVAL_EVERY} 轮（含最终轮）的 train/test Acc"
    )
    lines.append("- 剪枝算法：" + "、".join(f"`{a}`" for a in results.keys()))
    lines.append("- 显存预算：按 MAST 预估 full 峰值的固定比例生成（候选比例 "
                 + ", ".join(f"{int(f*100)}%" for f in BUDGET_FRACTIONS) + "）")
    lines.append("- 显存列口径：实际显存=8 样本参考 batch、固定完整长度增广（seed=0）单步峰值；"
                 "预估显存=MAST 双视图生命周期公式")
    lines.append("- 时间口径：实际时间=每轮所有客户端 `local_train` wall time 之和（s/轮）；"
                 "完整时间=一次 `fedavg_train` 主流程 wall time（含 profiling/初始化/评估，s）")
    lines.append("")
    lines.append("### 预算列表")
    lines.append("")
    lines.append("| 标签 | 预算 (GB) | 预算 (MB) |")
    lines.append("|---|---:|---:|")
    for label, b in zip(budget_labels(), budgets):
        lines.append(f"| {label} | {b / 1024**3:.4f} | {b / MB:.1f} |")
    lines.append("")
    lines.append("## 2. 显存 Profile 摘要")
    lines.append("")
    all_idx = [s.module.index for s in profile.stats]
    lines.append(f"- measured_full_step_peak = {profile.full_step_peak_bytes / MB:.2f} MB")
    lines.append(f"- mast_estimated_full_peak = {profile.estimated_peak_bytes(all_idx) / MB:.2f} MB")
    lines.append(f"- pre_forward = {profile.pre_forward_bytes / MB:.2f} MB")
    lines.append(f"- 模块数 = {len(profile.stats)}；retained M 总和 = "
                 f"{sum(s.retained_bytes for s in profile.stats) / MB:.2f} MB")
    lines.append("")
    lines.append("## 3. 实验结果")
    lines.append("")
    for alg, alg_rows in results.items():
        lines.append(f"### {alg}")
        lines.append("")
        lines.append("| 预算 | 保留/24 | 精度 Acc (%) | 实际显存 (MB) | 预估显存 (MB) | 实际时间 (s/轮) | 完整时间 (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in alg_rows:
            lines.append(
                f"| {row['budget_label']} | {row['kept']} | {row['acc']*100:.2f} | "
                f"{row['actual_mem_mb']:.1f} | {row['est_mem_mb']:.1f} | "
                f"{row['local_time_per_round']:.2f} | {row['full_time']:.1f} |"
            )
        lines.append("")
        # loss nodes
        loss_rows = [r for r in alg_rows if r.get("loss_nodes")]
        if loss_rows:
            nodes = sorted({n for r in loss_rows for n in r["loss_nodes"]})
            if nodes:
                lines.append("loss 日志节点：")
                lines.append("")
                lines.append("| 预算 | " + " | ".join(f"r{n}" for n in nodes) + " |")
                lines.append("|---|" + "---:|" * len(nodes))
                for r in loss_rows:
                    vals = [f"{r['loss_nodes'].get(n, float('nan')):.4f}" for n in nodes]
                    lines.append(f"| {r['budget_label']} | " + " | ".join(vals) + " |")
                lines.append("")
        # algorithm observations
        full_row = alg_rows[0]
        budget_rows = alg_rows[1:]
        if budget_rows:
            max_mem_err = max(abs(r["actual_mem_mb"] - r["est_mem_mb"]) for r in alg_rows)
            over = [r for r in budget_rows if r["actual_mem_mb"] > r["budget_bytes"] / MB + 0.5]
            lines.append(
                f"- 显存预估最大误差 {max_mem_err:.1f} MB；"
                + ("所有预算配置实际峰值均未超过硬预算。" if not over else
                   f"超出硬预算的配置：{', '.join(r['budget_label'] for r in over)}。")
            )
            lines.append(
                f"- 精度范围：full {full_row['acc']*100:.2f}% → 各预算 "
                f"{min(r['acc'] for r in budget_rows)*100:.2f}%–{max(r['acc'] for r in budget_rows)*100:.2f}%"
            )
            lowest = min(
                (r for r in budget_rows if r.get("budget_bytes")),
                key=lambda r: r["budget_bytes"],
                default=budget_rows[-1],
            )
            lines.append(
                f"- 实际时间：full {full_row['local_time_per_round']:.2f} s/轮 → "
                f"最低预算 {lowest['local_time_per_round']:.2f} s/轮；"
                f"保留模块数 {lowest['kept']}/24"
            )
            dyn = [r for r in alg_rows if r.get("unique_masks", 1) > 1]
            if dyn:
                lines.append(
                    "- 动态掩码："
                    + "；".join(f"{r['budget_label']} 使用 {r['unique_masks']} 种 mask" for r in dyn)
                )
        lines.append("")
    lines.append("## 4. 日志")
    lines.append("")
    lines.append(f"- 日志目录：`CSL/log/experiment_reports/{dataset}/`")
    lines.append("- 复现命令示例：")
    lines.append("")
    lines.append("```bash")
    lines.append("cd CSL")
    alg0 = next(iter(results.keys()))
    b0 = budgets[len(budgets)//2] if budgets else 0
    lines.append(
        f"python fedavg_train.py {dataset} --num-clients {dataset_cfg['num_clients']} "
        f"--partition {dataset_cfg['partition']} --dirichlet-alpha {dataset_cfg['dirichlet_alpha']} "
        f"--rounds {dataset_cfg['rounds']} --local-epochs {dataset_cfg['local_epochs']} "
        f"--batch-size {dataset_cfg['batch_size']} --memory-budget {b0/1024**3:.4f} "
        f"--value-algorithm {alg0} --eval-method linear --eval-every {EVAL_EVERY} "
        f"--eval-first-rounds {EVAL_FIRST_ROUNDS} --probe-epochs 200 --seed {dataset_cfg['seed']}"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_dataset(dataset, algorithms, rounds, status_fh):
    X_train_raw, y_train, X_test_raw, y_test = TSC_multivariate_data_loader(
        str(ROOT / "Multivariate_ts"), dataset
    )
    X_train = z_normalize(X_train_raw).astype(np.float32)
    data_info = (X_train_raw.shape, X_test_raw.shape, len(set(y_train.tolist())))
    batch_size = DATASET_BATCH.get(dataset, 8)
    cfg = dict(
        num_clients=3,
        partition="dirichlet",
        dirichlet_alpha=0.1,
        rounds=rounds,
        local_epochs=1,
        batch_size=batch_size,
        seed=42,
    )
    log_dir = LOG_ROOT / dataset
    log_dir.mkdir(parents=True, exist_ok=True)

    # One cached profile + reference model for this dataset.
    ref_batch_size = min(batch_size, len(X_train))
    ref_batch = torch.as_tensor(X_train[:ref_batch_size], dtype=torch.float32)
    with preserve_rng_state():
        mem_csl = make_csl(dataset, X_train, y_train, batch_size, seed=42)
        profile = profile_distance_module_memory(mem_csl, ref_batch)
    all_indices = {s.module.index for s in profile.stats}
    full_est_bytes = profile.estimated_peak_bytes(all_indices)
    budgets = [
        int(round(full_est_bytes * frac / MB)) * int(MB)
        for frac in BUDGET_FRACTIONS
    ]
    actual_cache = {}
    profile_patch = ft.profile_distance_module_memory
    ft.profile_distance_module_memory = lambda csl_arg, batch_arg: profile

    # Track masks actually dispatched by server (especially for dynamic knapsack).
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
        "--eval-every", str(EVAL_EVERY),
        "--eval-first-rounds", str(EVAL_FIRST_ROUNDS),
        "--probe-epochs", "200",
    ]

    def execute(tag, algorithm, budget_bytes):
        active_mask_box["masks"] = []
        timing["local"] = 0.0
        argv = list(base_argv) + ["--value-algorithm", algorithm]
        if budget_bytes is not None:
            argv += ["--memory-budget", f"{budget_bytes / 1024**3:.6f}"]
        log_path = log_dir / f"{algorithm}_{tag}.log"
        t0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            server, clients, metrics = ft.main(argv)
        full_time = time.perf_counter() - t0
        masks = list(dict.fromkeys(active_mask_box["masks"]))
        if not masks:
            masks = [frozenset(server._last_masks.values().__iter__().__next__())]
        final_mask = masks[-1]
        unique_masks = len(masks)
        with preserve_rng_state():
            actual_mem = max(
                measure_actual_peak(
                    mem_csl, ref_batch, m, actual_cache, profile.pre_forward_bytes
                ) for m in masks
            )
        est_mem = max(profile.estimated_peak_bytes(m) for m in masks) / MB
        acc = float(metrics.get("linear_test_acc", float("nan")))
        row = dict(
            budget_label=tag,
            budget_bytes=budget_bytes,
            kept=len(final_mask),
            acc=acc,
            actual_mem_mb=actual_mem,
            est_mem_mb=est_mem,
            local_time_per_round=timing["local"] / cfg["rounds"],
            full_time=full_time,
            unique_masks=unique_masks,
            loss_nodes=parse_loss_nodes(log_path, cfg["rounds"]),
        )
        del server, clients
        gc.collect()
        torch.cuda.empty_cache()
        return row

    results = {}
    try:
        # Full baseline (shared by all algorithms).
        full_algorithm = algorithms[0]
        full_row = execute("full", full_algorithm, None)
        full_row["budget_bytes"] = None
        status_fh.write(json.dumps(dict(dataset=dataset, stage="full", algorithm="full",
                                         acc=full_row["acc"], kept=full_row["kept"],
                                         ts=time.time())) + "\n")
        status_fh.flush()
        for alg in algorithms:
            rows = [dict(full_row, budget_label="full（基线）")]
            for frac, label, b in zip(BUDGET_FRACTIONS, budget_labels(), budgets):
                row = execute(budget_tag(frac), alg, b)
                row["budget_label"] = label
                rows.append(row)
                status_fh.write(json.dumps(dict(
                    dataset=dataset, stage="budget", algorithm=alg, budget_label=label,
                    budget_gb=round(b / 1024**3, 4), kept=row["kept"], acc=row["acc"],
                    actual_mem_mb=round(row["actual_mem_mb"], 1),
                    est_mem_mb=round(row["est_mem_mb"], 1),
                    local_s=round(row["local_time_per_round"], 2),
                    full_s=round(row["full_time"], 1),
                    unique_masks=row["unique_masks"], ts=time.time(),
                )) + "\n")
                status_fh.flush()
                # Persist partial report after each run.
                results[alg] = rows
                REPORT_DIR.mkdir(exist_ok=True)
                (REPORT_DIR / f"{dataset}.md").write_text(
                    format_md(dataset, data_info, cfg, profile, budgets, results, actual_cache),
                    encoding="utf-8",
                )
            results[alg] = rows
        (REPORT_DIR / f"{dataset}.md").write_text(
            format_md(dataset, data_info, cfg, profile, budgets, results, actual_cache),
            encoding="utf-8",
        )
        status_fh.write(json.dumps(dict(dataset=dataset, stage="dataset_done", ts=time.time())) + "\n")
        status_fh.flush()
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
    parser.add_argument("--datasets", default="", help="comma-separated dataset names; empty=all")
    parser.add_argument("--algorithms", default=",".join(DEFAULT_ALGORITHMS))
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    REPORT_DIR.mkdir(exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if args.datasets.strip():
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        datasets = sorted(
            p.name for p in (ROOT / "Multivariate_ts").iterdir() if p.is_dir()
        )
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    with open(STATUS_PATH, "a", encoding="utf-8") as status_fh:
        for ds in datasets:
            print(f"[report-runner] start {ds} algorithms={algorithms}", flush=True)
            t0 = time.perf_counter()
            try:
                run_dataset(ds, algorithms, args.rounds, status_fh)
                print(f"[report-runner] done {ds} in {time.perf_counter()-t0:.1f}s", flush=True)
            except Exception as exc:
                status_fh.write(json.dumps(dict(dataset=ds, stage="error", error=repr(exc), ts=time.time())) + "\n")
                status_fh.flush()
                print(f"[report-runner] ERROR {ds}: {exc!r}", flush=True)
                raise


if __name__ == "__main__":
    main()
