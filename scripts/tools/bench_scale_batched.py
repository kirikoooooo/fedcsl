# -*- coding: utf-8 -*-
"""Scale 损失批量化：数值等价 + 微基准 + 可选短训对照。

用法:
  python scripts/tools/bench_scale_batched.py
  python scripts/tools/bench_scale_batched.py --train-rounds 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from algo.contrastive.local_infonce import local_infonce_loss
from algo.contrastive.scale_cl import scale_contrastive_loss
from algo.contrastive.scale_kd import scale_distill_loss
from algo.contrastive.scale_batched import (
    batched_scale_contrastive,
    batched_scale_distill,
    batched_scale_local_infonce,
)
from utils import direct_kl_loss

PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT_MD = ROOT / "data" / "scale_batched_bench.md"
OUT_JSON = ROOT / "data" / "scale_batched_bench.json"
OUT_DIR = ROOT / "task_logs" / "scale_batched_bench"


def loop_scale_all(q, k, q_g, k_g, R, D, T, weights, zeta, loss_func):
    loss_local = q.new_zeros(())
    loss_global = q.new_zeros(())
    for i in range(R):
        qi = q[:, i * D:(i + 1) * D]
        ki = k[:, i * D:(i + 1) * D]
        qi_g = q_g[:, i * D:(i + 1) * D]
        ki_g = k_g[:, i * D:(i + 1) * D]
        w = float(weights[i])
        loss_local = loss_local + w * local_infonce_loss(qi, ki, loss_func, T)
        loss_global = loss_global + scale_contrastive_loss(qi_g, ki, loss_func, T, weight=w)
        loss_global = loss_global + scale_distill_loss(qi_g, qi, ki_g, ki, weight=w, zeta=zeta)
    return loss_local, loss_global


def batched_scale_all(q, k, q_g, k_g, R, T, weights, zeta):
    loss_local = batched_scale_local_infonce(q, k, R, T, weights)
    loss_global = batched_scale_contrastive(q_g, k, R, T, weights)
    loss_global = loss_global + batched_scale_distill(q_g, q, k_g, k, R, weights, zeta)
    return loss_local, loss_global


def check_equiv(device: torch.device) -> dict:
    torch.manual_seed(0)
    B, R, D, T, zeta = 32, 8, 120, 0.1, 0.3
    q = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    k = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    q_g = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    k_g = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    weights = torch.tensor([1.0, 1.2, 0.8, 1.5, 1.0, 0.7, 1.1, 0.9], device=device)
    loss_func = nn.CrossEntropyLoss()

    loc_l, glo_l = loop_scale_all(q, k, q_g, k_g, R, D, T, weights, zeta, loss_func)
    loc_b, glo_b = batched_scale_all(q, k, q_g, k_g, R, T, weights, zeta)
    # also single KL spot-check
    qi = q[:, :D]
    qi2 = k[:, :D]
    kl_ref = direct_kl_loss(qi, qi2)
    from algo.contrastive.scale_batched import _batched_direct_kl, _as_scale_stack
    kl_b = _batched_direct_kl(_as_scale_stack(q, R)[:1], _as_scale_stack(k, R)[:1])[0]

    return {
        "local_abs_diff": float((loc_l - loc_b).abs().item()),
        "global_abs_diff": float((glo_l - glo_b).abs().item()),
        "local_rel": float(((loc_l - loc_b).abs() / (loc_l.abs() + 1e-12)).item()),
        "global_rel": float(((glo_l - glo_b).abs() / (glo_l.abs() + 1e-12)).item()),
        "kl_abs_diff": float((kl_ref - kl_b).abs().item()),
        "loop_local": float(loc_l.item()),
        "batched_local": float(loc_b.item()),
        "loop_global": float(glo_l.item()),
        "batched_global": float(glo_b.item()),
    }


@torch.no_grad()
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def microbench(device: torch.device, iters: int = 80, warmup: int = 20) -> dict:
    torch.manual_seed(1)
    B, R, D, T, zeta = 32, 8, 120, 0.1, 0.3
    q = F.normalize(torch.randn(B, R * D, device=device), dim=1).requires_grad_(True)
    k = F.normalize(torch.randn(B, R * D, device=device), dim=1).requires_grad_(True)
    q_g = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    k_g = F.normalize(torch.randn(B, R * D, device=device), dim=1)
    weights = torch.ones(R, device=device)
    loss_func = nn.CrossEntropyLoss()

    def run_loop():
        loc, glo = loop_scale_all(q, k, q_g, k_g, R, D, T, weights, zeta, loss_func)
        (loc + glo).backward()
        q.grad = None
        k.grad = None

    def run_batched():
        loc, glo = batched_scale_all(q, k, q_g, k_g, R, T, weights, zeta)
        (loc + glo).backward()
        q.grad = None
        k.grad = None

    for _ in range(warmup):
        run_loop()
        run_batched()
    _sync(device)

    t_loop = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        run_loop()
        _sync(device)
        t_loop.append(time.perf_counter() - t0)

    t_bat = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        run_batched()
        _sync(device)
        t_bat.append(time.perf_counter() - t0)

    return {
        "device": str(device),
        "iters": iters,
        "loop_ms_mean": statistics.mean(t_loop) * 1000,
        "loop_ms_std": statistics.stdev(t_loop) * 1000 if len(t_loop) > 1 else 0.0,
        "batched_ms_mean": statistics.mean(t_bat) * 1000,
        "batched_ms_std": statistics.stdev(t_bat) * 1000 if len(t_bat) > 1 else 0.0,
        "speedup": statistics.mean(t_loop) / max(statistics.mean(t_bat), 1e-12),
    }


def parse_train_means(log: Path) -> float | None:
    import re
    TIMING_RE = re.compile(
        r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
    )
    vals = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TIMING_RE.search(line)
        if m and int(m.group("round")) >= 1:
            vals.append(float(m.group("train")))
    return statistics.mean(vals) if vals else None


def run_train_arm(name: str, rounds: int, batched: bool) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / f"scale_all_{name}_r{rounds}.log"
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_BATCHED_SCALE": "1" if batched else "0",
    }
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "HAR",
        "--config", "config/configHARScaleBest.yml",
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", "32",
        "--client-workers", "1",
        "--server-gpu", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"scale_bat_{name}",
        "--algo", "fedcsl",
        "--disable-joint-cl", "--disable-joint-kd", "--disable-acf",
        "--loss-joint-weight", "0",
    ]
    print(f"===== train {name} batched={batched} =====", flush=True)
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# batched={batched}\n")
        subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env, check=True)
    wall = time.perf_counter() - t0
    mean = parse_train_means(log)
    return {"name": name, "batched": batched, "train_mean": mean, "wall_sec": wall, "log": str(log)}


def timing_overhead_notes() -> list[str]:
    return [
        "## 计时统计额外开销（对照上次消融）",
        "",
        "主表用的 `timing train=` = **整轮 train_stage 墙钟**（workers=1 时≈各客户端串行求和）。",
        "",
        "| 来源 | 是否计入 train_stage | 是否计入 client train_sec | 相对消融影响 |",
        "|---|---|---|---|",
        "| 每客户端训练前 `cuda.synchronize` + `reset_peak_memory` | 是（在 train() 外） | 否（timer 在 sync 之后开） | 各臂相近，约毫秒～数十毫秒级/客户端 |",
        "| 每客户端训练后 `synchronize` + `max_memory_allocated` | 是 | 否（timer 已停） | 同上，**不进** client-time |",
        "| 每 batch `_loss_record(...).item()` GPU 同步 | 是 | 是 | 各臂都有；快臂占比更高，但**不改变** full vs fedavg 排序 |",
        "| DataLoader / tqdm / 状态 dict CPU 拷贝 | 是 | 部分 | 与损失无关，各臂近似常数 |",
        "",
        "结论：相对倍数可信；绝对秒数略含同步与记账开销，**不是纯 kernel 时间**。"
        " `scale_all−joint_all ≈ +3.8s` 主要来自 8 尺度小矩阵 InfoNCE/KL，而非计时伪影。",
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--train-rounds", type=int, default=3,
                    help="0=只做微基准；>0 再跑 scale_all 短训对照")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    equiv = check_equiv(device)
    print("equiv:", json.dumps(equiv, indent=2), flush=True)
    micro = microbench(device, iters=args.iters)
    print("micro:", json.dumps(micro, indent=2), flush=True)

    train = []
    if args.train_rounds > 0:
        train.append(run_train_arm("loop", args.train_rounds, batched=False))
        train.append(run_train_arm("batched", args.train_rounds, batched=True))
        print("train:", json.dumps(train, indent=2), flush=True)

    payload = {"equiv": equiv, "micro": micro, "train": train}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = timing_overhead_notes()
    lines += [
        "## 批量化小实验",
        "",
        f"- device: `{micro['device']}`；合成形状 B=32,R=8,D=120（对齐 mix 每尺度宽度量级）",
        f"- 数值差: local abs={equiv['local_abs_diff']:.2e} rel={equiv['local_rel']:.2e}; "
        f"global abs={equiv['global_abs_diff']:.2e} rel={equiv['global_rel']:.2e}",
        f"- 微基准 (fwd+bwd, n={micro['iters']}): "
        f"loop={micro['loop_ms_mean']:.3f}±{micro['loop_ms_std']:.3f} ms, "
        f"batched={micro['batched_ms_mean']:.3f}±{micro['batched_ms_std']:.3f} ms, "
        f"**speedup={micro['speedup']:.2f}×**",
        "",
    ]
    if train:
        base = train[0]["train_mean"]
        bat = train[1]["train_mean"]
        lines += [
            "### scale_all 短训（HAR, workers=1, 关 joint/ACF）",
            "",
            "| variant | train_mean (s, round≥1) | wall (s) |",
            "|---|---:|---:|",
            f"| loop | {base:.3f} | {train[0]['wall_sec']:.1f} |",
            f"| batched | {bat:.3f} | {train[1]['wall_sec']:.1f} |",
            f"| speedup | **{(base / bat) if bat else float('nan'):.3f}×** | "
            f"{(train[0]['wall_sec'] / train[1]['wall_sec']):.3f}× |",
            "",
            "开关：`FEDCSL_BATCHED_SCALE=1`（默认关，不改原训练路径）。",
            "",
        ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
