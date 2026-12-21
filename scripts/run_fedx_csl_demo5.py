#!/usr/bin/env python3
"""Fed-CSL-FedX 验证：CSL 多尺度对齐 + FedX 全局知识蒸馏（docs/fedx和csl加损失优化.md）。

demo 5 数据集 × 2 臂：
  csl_base —— 官方 CSL 本地损失（--sync-global-each-round，无 FedX 项）
  csl_fedx —— +FedX 扩展（fedx_enabled: 实例级全局对齐 β·‖Z̄−Z_g‖² +
             尺度级全局对比 γ·Σ_r InfoNCE(q_r,g_r) + 尺度级全局关系 γ·λ_r·‖A_k−A_g‖²）
协议：K=10，20r×1ep，α=0.1，seed 42；FT 1%/5%/100% 线性探针（3 seeds）。
输出：result/fedx_csl_demo5/（status.jsonl + summary.md，断点续跑）。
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
OUT = ROOT / "result" / "fedx_csl_demo5"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SUMMARY = OUT / "summary.md"

DATASETS = (
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
    "HandMovementDirection",
)
ARMS = {
    "csl_base": "config/csl_verify",
    "csl_fedx": "config/csl_verify_fedx",
}
ARM_LABEL = {
    "csl_base": "CSL (官方本地损失)",
    "csl_fedx": "CSL + FedX 全局蒸馏",
}
LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "HandMovementDirection": {"workers": "2", "batch": "16"},
}
K = 10
ROUNDS = 20
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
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
            out.add((r["dataset"], r["arm"]))
    return out


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group("seeds").split(",") if x.strip()]
        out[ratio] = (float(m.group("mean")), float(m.group("std")), seeds)
    return out


def run_one(ds: str, arm: str) -> dict:
    m = mem(ds)
    desc = f"fedxcsl_{ds}_{arm}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", ds,
        "--config", f"{ARMS[arm]}/{ds}.yml",
        "--algo", "fedcsl",
        "--num-client", str(K),
        "--num-rounds", str(ROUNDS),
        "--seed", "42",
        "--dirichlet-alpha", "0.1",
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        "--batch-size", m["batch"],
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--sync-global-each-round",
    ]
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
    ft = parse_ft(log_path.read_text(encoding="utf-8", errors="replace"))
    f1, f5, f100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    rec = {
        "ts": _now(),
        "dataset": ds,
        "arm": arm,
        "k": K,
        "rounds": ROUNDS,
        "alpha": 0.1,
        "seed": 42,
        "status": "ok" if proc.returncode == 0 and f1 is not None else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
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
        "config": f"{ARMS[arm]}/{ds}.yml",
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
                best[(r["dataset"], r["arm"])] = r

    def fmt(x):
        return "—" if x is None else f"{float(x):.4f}"

    def dlt(mk):
        b = best.get((ds, "csl_base"))
        r = best.get((ds, "csl_fedx"))
        if b is None or r is None or r.get(mk) is None or b.get(mk) is None:
            return "—"
        return f"{float(r[mk]) - float(b[mk]):+.4f}"

    lines = [
        "# Fed-CSL-FedX 验证（demo 5 数据集）",
        "",
        f"Updated: {_now()}",
        "协议：官方 CSL 本地损失，K=10，20r×1ep，α=0.1，seed 42，--sync-global-each-round；",
        "FT 1%/5%/100% 线性探针。FedX 臂：β=1.0, γ=1.0, λ_r=0.1（docs/fedx和csl加损失优化.md）。",
        "",
        "| Dataset | Arm | FT 1% | FT 5% | FT 100% | Δ FT1 | Δ FT5 | Δ FT100 | wall_s | 来源 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        for arm, _ in ARMS.items():
            r = best.get((ds, arm))
            if r is None:
                lines.append(f"| {ds} | {ARM_LABEL[arm]} | — | — | — | — | — | — | — | — |")
                continue
            lg = r.get("log")
            src = f"[log]({lg})" if lg else "—"
            lines.append(
                f"| {ds} | {ARM_LABEL[arm]} | {fmt(r.get('ft1p_mean'))} | {fmt(r.get('ft5p_mean'))} | "
                f"{fmt(r.get('ft100p_mean'))} | {dlt('ft1p_mean') if arm == 'csl_fedx' else '—'} | "
                f"{dlt('ft5p_mean') if arm == 'csl_fedx' else '—'} | "
                f"{dlt('ft100p_mean') if arm == 'csl_fedx' else '—'} | "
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
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    args = ap.parse_args()
    jobs = [(ds, arm) for ds in args.datasets for arm in args.arms]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if j not in done]
    print(f"===== ESTIMATE {len(pending)} jobs; skip={len(jobs) - len(pending)} =====", flush=True)
    write_summary()
    for ds, arm in pending:
        rec = run_one(ds, arm)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_summary()
    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
