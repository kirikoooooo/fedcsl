#!/usr/bin/env python3
"""FedBYOL / FedU2 SSL baselines on the paper four-dataset dep comparison sets.

Same downstream protocol as the dep-kernel experiments (FT 1%/5%/100% linear
probe, 3 seeds, val_split=0.2), so the FedCSL dep-kernel table can include
SSL baseline rows from the same machine (RTX 4060) and protocol.

Datasets: UWaveGestureLibrary / SelfRegulationSCP1 / Epilepsy / LSST (K=10).
Baselines: wd=0, momentum=0, CL/KD/ACF off (standard SSL-baseline protocol,
same as run_fedcsl_vs_fedu2_extra20r.py).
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
OUT = ROOT / "result" / "p4d4060" / "ssl"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
STRIP_DIR = OUT / "stripped"
SUMMARY = OUT / "summary.md"

DATASETS = (
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
)
METHODS = ("fedbyol", "fedu2")
K_BY_DS = {
    "UWaveGestureLibrary": 10,
    "SelfRegulationSCP1": 10,
    "Epilepsy": 10,
    "LSST": 10,
}
LOW_MEM = {
    # 8GB 笔记本卡：SSL 双网络比较吃显存，保守 batch/workers
    "LSST": {"workers": "2", "batch": "16"},
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
}
CFG = {
    "fedbyol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
}
ALGO = {
    "fedbyol": "byol",
    "fedu2": "fedu2",
}
TAG = "p4ssl"
ROUNDS = 20

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _common_env() -> dict:
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def mem(dataset: str) -> dict[str, str]:
    return LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})


def done_keys() -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    if not STATUS.is_file():
        return out
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft1p_mean") is not None:
            out.add((o["dataset"], o["method"]))
    return out


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_ft(text: str) -> dict[float, tuple[float, float]]:
    out: dict[float, tuple[float, float]] = {}
    for m in FT_RE.finditer(text):
        out[round(float(m.group("pct")) / 100, 4)] = (
            float(m.group("mean")),
            float(m.group("std")),
        )
    return out


def build_pretrain_cmd(dataset: str, method: str) -> list[str]:
    k = str(K_BY_DS[dataset])
    m = mem(dataset)
    desc = f"{TAG}_{dataset}_{method}"
    return [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG[method],
        "--algo", ALGO[method],
        "--num-client", k,
        "--num-rounds", str(ROUNDS),
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", m["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--eval-skip-round0",
        "--description", desc,
        "--scale-memory-cache",
        "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
        "--disable-scale-cl", "--loss-scale-global-weight", "0",
        "--disable-joint-cl", "--loss-joint-weight", "0",
        "--loss-scale-local-weight", "0",
    ]


def find_ckpt(dataset: str, desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def run_ssl_ft(dataset: str, method: str, stripped: Path) -> tuple[int, Path]:
    desc = f"{TAG}_{dataset}_{method}_ft"
    log_path = LOG_DIR / f"{desc}.log"
    k = str(K_BY_DS[dataset])
    m = mem(dataset)
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", cfg,
        "--algo", "fedcsl",
        "--num-client", k,
        "--num-rounds", "0",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", m["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        "--load-state", str(stripped),
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--description", desc,
        "--scale-memory-cache",
    ]
    print("=====", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=_common_env()
        )
    return proc.returncode, log_path


def run_one(dataset: str, method: str) -> dict:
    desc = f"{TAG}_{dataset}_{method}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)

    cmd = build_pretrain_cmd(dataset, method)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=_common_env()
        )
    wall = time.perf_counter() - t0

    if proc.returncode != 0:
        return {
            "ts": _now(), "dataset": dataset, "method": method,
            "rounds": ROUNDS, "k": K_BY_DS[dataset],
            "status": "fail", "returncode": proc.returncode,
            "wall_sec": round(wall, 1), "error": "pretrain nonzero returncode",
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        }
    ckpt = find_ckpt(dataset, desc)
    if ckpt is None:
        return {
            "ts": _now(), "dataset": dataset, "method": method,
            "rounds": ROUNDS, "k": K_BY_DS[dataset],
            "status": "fail", "returncode": proc.returncode,
            "wall_sec": round(wall, 1), "error": "ckpt not found after pretrain",
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        }
    stripped = STRIP_DIR / f"{dataset}_{method}_20r.pt"
    strip_cmd = [
        PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
        str(ckpt), str(stripped),
    ]
    print("=====", " ".join(strip_cmd), flush=True)
    subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
    rc2, ft_log = run_ssl_ft(dataset, method, stripped)
    ft = parse_ft(ft_log.read_text(encoding="utf-8", errors="replace"))
    ft1, ft5, ft100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "rounds": ROUNDS,
        "k": K_BY_DS[dataset],
        "status": "ok" if rc2 == 0 and ft1 is not None else "fail",
        "returncode": rc2,
        "wall_sec": round(wall, 1),
        "svm_last": None,
        "ft1p_mean": None if ft1 is None else ft1[0],
        "ft1p_std": None if ft1 is None else ft1[1],
        "ft5p_mean": None if ft5 is None else ft5[0],
        "ft5p_std": None if ft5 is None else ft5[1],
        "ft100p_mean": None if ft100 is None else ft100[0],
        "ft100p_std": None if ft100 is None else ft100[1],
        "log": str(ft_log.relative_to(ROOT)).replace("\\", "/"),
        "error": None if rc2 == 0 else "ft nonzero returncode",
    }
    tag = "ok" if rec["status"] == "ok" else "FAIL"
    print(
        f"[{tag}] {dataset}/{method} wall={rec['wall_sec']}s "
        f"ft1={rec['ft1p_mean']} ft100={rec['ft100p_mean']}",
        flush=True,
    )
    return rec


def write_summary() -> None:
    best: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") == "ok":
                best[(o["dataset"], o["method"])] = o

    def fmt(x):
        return "—" if x is None else f"{float(x):.4f}"

    lines = [
        "# FedBYOL / FedU2 SSL baselines (paper four-dataset dep comparison sets)",
        "",
        f"Updated: {_now()}",
        "Protocol: 20r, α=0.1, seed=42; SSL baselines wd=0 momentum=0, CL/KD/ACF off; "
        "FT 1%/5%/100% linear probe (3 seeds, val_split=0.2, min-samples 50) — "
        "same downstream protocol as the dep-kernel experiments.",
        "Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8GB).",
        "Datasets: UWaveGestureLibrary / SelfRegulationSCP1 / Epilepsy / LSST (K=10).",
        "",
        "| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | wall_s | status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        for method in METHODS:
            o = best.get((ds, method))
            if o is None:
                lines.append(f"| {ds} | {method} | — | — | — | — | — |")
            else:
                lines.append(
                    f"| {ds} | {method} | {fmt(o.get('ft1p_mean'))} | "
                    f"{fmt(o.get('ft5p_mean'))} | {fmt(o.get('ft100p_mean'))} | "
                    f"{o.get('wall_sec', '—')} | {o.get('status')} |"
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
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = ap.parse_args()

    jobs = [(ds, m) for ds in args.datasets for m in args.methods]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if j not in done]
    est = {"UWaveGestureLibrary": 5, "SelfRegulationSCP1": 6,
           "Epilepsy": 5, "LSST": 20}
    total = sum(est[ds] for ds, _ in pending)
    print(
        f"===== ESTIMATE {len(pending)} jobs, ~{total} min; "
        f"skip={len(jobs) - len(pending)} =====",
        flush=True,
    )
    write_summary()
    for ds, m in pending:
        append(run_one(ds, m))
        write_summary()
    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
