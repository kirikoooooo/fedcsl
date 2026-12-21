#!/usr/bin/env python3
"""FedCSL 聚合权重对比：样本数加权 (fedavg) vs 相对变化率均衡 (balance_relative)。

Protocol 与 dep 家族 baseline 一致：
  configACF (wd=1e-4, momentum=0.9), JointCL+ScaleCL (w_j=1, w_sg=2),
  KD/ACF off, K=10, 20r, α=0.1, seed=42, batch32 (SCP1 batch16/workers2);
  FT 1%/5%/100% 线性探针（3 seeds, val_split=0.2, min-samples 50, 新 quota 采样）。

Arms:
  fedavg_agg         —— 聚合权重 = n_k/N（原 FedAvg 口径，baseline）
  balance_agg        —— 聚合权重 ∝ 1/‖Δ_k‖，各客户端加权更新范数均衡
                        （相对变化率均衡，--agg-weights balance_relative）
输出：result/agg_balance_compare/（status.jsonl + summary.md，断点续跑）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN") or str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT = ROOT / "result" / "agg_balance_compare"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SUMMARY = OUT / "summary.md"

DATASETS = (
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
)
ARMS = (
    ("fedavg_agg", "fedavg"),
    ("balance_agg", "balance_relative"),
    ("fedu2_agg", "fedu2_eua"),
)
ARM_LABEL = {
    "fedavg_agg": "FedCSL (样本数加权)",
    "balance_agg": "FedCSL (变化率均衡加权)",
    "fedu2_agg": "FedCSL (FedU2-EUA 聚合)",
}
LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
}
EST_MIN = {
    "UWaveGestureLibrary": 5,
    "SelfRegulationSCP1": 6,
    "Epilepsy": 5,
    "LSST": 7,
}
K = 10
ROUNDS = 20
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
FT_SAMPLING_RE = re.compile(
    r"\[ft-sampling\]\s+mode=(?P<mode>[A-Za-z0-9_]+).*?"
    r"subset_sizes=(?P<sizes>[0-9.:,]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def mem(ds: str) -> dict[str, str]:
    return LOW_MEM.get(ds, {"workers": "3", "batch": "32"})


def done_keys() -> set[tuple[str, str]]:
    if not STATUS.is_file():
        return set()
    out = set()
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("status") == "ok" and r.get("ft1p_mean") is not None:
            out.add((r["dataset"], r["agg"]))
    return out


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group("seeds").split(",") if x.strip()]
        out[ratio] = (float(m.group("mean")), float(m.group("std")), seeds)
    return out


def build_cmd(ds: str, agg_mode: str) -> tuple[list[str], str]:
    m = mem(ds)
    desc = f"aggbal_{ds}_{agg_mode}"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", ds,
        "--config", "config/configACF.yml",
        "--algo", "fedcsl",
        "--num-client", str(K),
        "--num-rounds", str(ROUNDS),
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", m["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
        "--description", desc,
        "--scale-memory-cache",
        "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
        "--enable-joint-cl", "--enable-scale-cl",
        "--loss-joint-weight", "1.0",
        "--loss-scale-local-weight", "0",
        "--loss-scale-global-weight", "2.0",
    ]
    if agg_mode in ("balance_relative", "fedu2_eua"):
        cmd += ["--agg-weights", agg_mode]
    return cmd, desc


def run_one(ds: str, agg_mode: str, arm: str) -> dict:
    cmd, desc = build_cmd(ds, agg_mode)
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
                 "CUDA_VISIBLE_DEVICES": "0",
                 "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    f1, f5, f100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    sizes = {}
    sm = FT_SAMPLING_RE.search(text)
    if sm:
        for part in sm.group("sizes").split(","):
            if ":" in part:
                a, b = part.split(":", 1)
                sizes[str(float(a))] = int(b)
    rec = {
        "ts": _now(),
        "dataset": ds,
        "agg": arm,
        "agg_mode": agg_mode,
        "k": K,
        "rounds": ROUNDS,
        "alpha": 0.1,
        "seed": 42,
        "status": "ok" if proc.returncode == 0 and f1 is not None else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "ft_sampling_mode": sm.group("mode") if sm else None,
        "ft_subset_sizes": sizes or None,
        "ft1p_mean": None if f1 is None else f1[0],
        "ft1p_std": None if f1 is None else f1[1],
        "ft1p_seeds": None if f1 is None else f1[2],
        "ft5p_mean": None if f5 is None else f5[0],
        "ft5p_std": None if f5 is None else f5[1],
        "ft5p_seeds": None if f5 is None else f5[2],
        "ft100p_mean": None if f100 is None else f100[0],
        "ft100p_std": None if f100 is None else f100[1],
        "ft100p_seeds": None if f100 is None else f100[2],
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "config": "config/configACF.yml",
        "error": None if proc.returncode == 0 else "nonzero returncode",
    }
    tag = "ok" if rec["status"] == "ok" else "FAIL"
    print(f"[{tag}] {ds}/{arm} wall={rec['wall_sec']}s "
          f"ft1={rec['ft1p_mean']} ft5={rec['ft5p_mean']} ft100={rec['ft100p_mean']}",
          flush=True)
    return rec


def write_summary() -> None:
    best: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "ok":
                best[(r["dataset"], r["agg"])] = r

    def fmt(x):
        return "—" if x is None else f"{float(x):.4f}"

    def dlt(mk):
        b = best.get((ds, "fedavg_agg"))
        r = best.get((ds, "balance_agg"))
        if b is None or r is None or r.get(mk) is None or b.get(mk) is None:
            return "—"
        return f"{float(r[mk]) - float(b[mk]):+.4f}"

    lines = [
        "# FedCSL 聚合方式对比：样本数加权 vs 变化率均衡 vs FedU2-EUA",
        "",
        f"Updated: {_now()}",
        "协议：configACF (wd=1e-4, mom=0.9) + JointCL+ScaleCL (w_j=1, w_sg=2)，KD/ACF 关，",
        "K=10, 20r, α=0.1, seed=42；FT 1%/5%/100% 线性探针（原分层采样, min-samples 50）。",
        "balance_relative: w_k ∝ 1/‖Δ_k‖（各客户端加权更新范数均衡）。",
        "fedu2_eua: sharpen(样本权重 0.1) + MinNorm 分歧方向求解 + 服务器梯度步 (server_lr=0.1)。",
        "硬件：NVIDIA GeForce RTX 4060 Laptop 8GB。",
        "",
        "| Dataset | Arm | FT 1% | FT 5% | Acc100% | Δ FT1 | Δ FT5 | Δ FT100 | wall_s | 来源 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        for arm, _ in ARMS:
            r = best.get((ds, arm))
            if r is None:
                lines.append(f"| {ds} | {ARM_LABEL[arm]} | — | — | — | — | — | — | — | — |")
                continue
            lg = r.get("log")
            src = f"[log]({lg})" if lg else "—"
            lines.append(
                f"| {ds} | {ARM_LABEL[arm]} | {fmt(r.get('ft1p_mean'))} | {fmt(r.get('ft5p_mean'))} | "
                f"{fmt(r.get('ft100p_mean'))} | {dlt('ft1p_mean') if arm != 'fedavg_agg' else '—'} | "
                f"{dlt('ft5p_mean') if arm != 'fedavg_agg' else '—'} | "
                f"{dlt('ft100p_mean') if arm != 'fedavg_agg' else '—'} | "
                f"{r.get('wall_sec', '—')} | {src} |"
            )
        lines.append("")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding="utf-8")
    print("wrote", SUMMARY, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--arms", nargs="+", default=[a for a, _ in ARMS],
                    choices=[a for a, _ in ARMS])
    args = ap.parse_args()
    jobs = [(ds, arm) for ds in args.datasets for arm in args.arms]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if j not in done]
    total = sum(EST_MIN[ds] for ds, _ in pending)
    print(f"===== ESTIMATE {len(pending)} jobs, ~{total} min; skip={len(jobs) - len(pending)} =====",
          flush=True)
    write_summary()
    for ds, arm in pending:
        mode = dict(ARMS)[arm]
        rec = run_one(ds, mode, arm)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_summary()
    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
