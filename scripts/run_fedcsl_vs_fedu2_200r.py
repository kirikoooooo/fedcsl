#!/usr/bin/env python3
"""FedCSL vs FedU2 @ 200 rounds on the 4 loss-table datasets.

Protocol
  - rounds=200, α=0.1, seed=42
  - Acc 1%/5%/100% = linear probe (--ft-ratios 0.01,0.05,1.0)
  - FedU2: configFedU2, wd=0, momentum=0, no Joint/Scale/ACF
  - FedCSL: configACF, wd=1e-4, momentum=0.9, JointCL+ScaleCL (KD/ACF off)
  - K: LSST=10 (uniform K=10 across datasets)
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
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT = ROOT / "result" / "compare_fedcsl_fedu2_200r"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
STRIP_DIR = OUT / "stripped"
SUMMARY = OUT / "summary.md"
DATA_MD = ROOT / "data" / "compare_fedcsl_fedu2_200r.md"

DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
)
METHODS = ("fedu2", "fedcsl")
ROUNDS = 200

K_BY_DS = {
    "Epilepsy": 10,
    "UWaveGestureLibrary": 10,
    "SelfRegulationSCP1": 10,
    "LSST": 10,
}
LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
}

# Measured 20r+FT walls → ×10 for 200r (+FT), rough.
EST_MIN = {
    ("Epilepsy", "fedu2"): 12,
    ("Epilepsy", "fedcsl"): 10,
    ("UWaveGestureLibrary", "fedu2"): 12,
    ("UWaveGestureLibrary", "fedcsl"): 11,
    ("SelfRegulationSCP1", "fedu2"): 39,
    ("SelfRegulationSCP1", "fedcsl"): 340,  # 20r≈35min historically
    ("LSST", "fedu2"): 85,
    ("LSST", "fedcsl"): 55,
}

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
SVM_RE = re.compile(r"Classification:\s*train=[0-9.eE+-]+\s+test=([0-9.eE+-]+)")
SSL_TEST_RE = re.compile(r"test_acc=([0-9.eE+-]+)")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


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


def parse_svm(text: str) -> float | None:
    ms = list(SVM_RE.finditer(text))
    if ms:
        return float(ms[-1].group(1))
    ms = list(SSL_TEST_RE.finditer(text))
    return float(ms[-1].group(1)) if ms else None


def mem(dataset: str) -> dict[str, str]:
    return LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})


def build_pretrain_cmd(dataset: str, method: str) -> list[str]:
    k = str(K_BY_DS[dataset])
    m = mem(dataset)
    desc = f"cmp200_{dataset}_{method}"
    if method == "fedu2":
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", dataset,
            "--config", "config/configFedU2.yml",
            "--algo", "fedu2",
            "--num-client", k,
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
            "--description", desc,
            "--scale-memory-cache",
            "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
            "--disable-joint-cl", "--loss-joint-weight", "0",
            "--disable-scale-cl",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
        ]
    else:
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", dataset,
            "--config", "config/configACF.yml",
            "--algo", "fedcsl",
            "--num-client", k,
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
            "--description", desc,
            "--scale-memory-cache",
            "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
            "--enable-joint-cl", "--loss-joint-weight", "1.0",
            "--enable-scale-cl",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "2.0",
        ]
    return cmd


def find_ckpt(dataset: str, desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def run_ssl_ft(dataset: str, stripped: Path) -> tuple[int, float, Path]:
    desc = f"cmp200_{dataset}_fedu2_ft"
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
        "--description", desc,
        "--scale-memory-cache",
    ]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    return proc.returncode, time.perf_counter() - t0, log_path


def run_one(dataset: str, method: str) -> dict:
    desc = f"cmp200_{dataset}_{method}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = build_pretrain_cmd(dataset, method)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    svm = parse_svm(text)

    if method == "fedu2" and proc.returncode == 0:
        ckpt = find_ckpt(dataset, desc)
        if ckpt is None:
            return {
                "ts": _now(),
                "dataset": dataset,
                "method": method,
                "status": "fail",
                "returncode": proc.returncode,
                "wall_sec": round(wall, 1),
                "error": "ckpt not found after pretrain",
                "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            }
        stripped = STRIP_DIR / f"{dataset}_fedu2_200r.pt"
        strip_cmd = [
            PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
            str(ckpt), str(stripped),
        ]
        print("=====", " ".join(strip_cmd), flush=True)
        subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
        rc2, wall2, ft_log = run_ssl_ft(dataset, stripped)
        wall += wall2
        ft_text = ft_log.read_text(encoding="utf-8", errors="replace")
        ft = parse_ft(ft_text)
        if rc2 != 0:
            proc = type("P", (), {"returncode": rc2})()
            log_path = ft_log

    ft1 = ft.get(0.01)
    ft5 = ft.get(0.05)
    ft100 = ft.get(1.0)
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "rounds": ROUNDS,
        "status": "ok" if proc.returncode == 0 and ft1 is not None else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "svm_last": svm,
        "ft1p_mean": None if ft1 is None else ft1[0],
        "ft1p_std": None if ft1 is None else ft1[1],
        "ft5p_mean": None if ft5 is None else ft5[0],
        "ft5p_std": None if ft5 is None else ft5[1],
        "ft100p_mean": None if ft100 is None else ft100[0],
        "ft100p_std": None if ft100 is None else ft100[1],
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "error": None if proc.returncode == 0 else "nonzero returncode",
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
            if o.get("status") != "ok":
                continue
            key = (o["dataset"], o["method"])
            best[key] = o

    def fmt(x):
        return "—" if x is None else f"{float(x):.4f}"

    lines = [
        "# FedCSL vs FedU2 @ 200 rounds",
        "",
        f"Updated: {_now()}",
        "Protocol: 200r, α=0.1, seed=42; Acc=linear probe 1%/5%/100%.",
        "FedU2: `configFedU2` wd=0 momentum=0；FedCSL: `configACF` JointCL+ScaleCL "
        "(KD/ACF off), wd=1e-4 momentum=0.9。LSST 与其余数据集统一 K=10。",
        "",
        "| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |",
        "|---|---|---:|---:|---:|---:|---:|",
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
                    f"{fmt(o.get('svm_last'))} | {o.get('wall_sec', '—')} |"
                )
        lines.append("| | | | | | | |")

    lines += [
        "",
        "Acc100% = linear probe only；SVM 另列，不得混用。",
        "",
    ]
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding="utf-8")
    DATA_MD.write_text(text, encoding="utf-8")
    docs = ROOT / "docs" / DATA_MD.name
    docs.write_text(text, encoding="utf-8")
    print("wrote", SUMMARY, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        choices=list(METHODS),
    )
    args = ap.parse_args()

    jobs = [(ds, m) for ds in args.datasets for m in args.methods]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if j not in done]
    total_est = sum(EST_MIN.get(j, 30) for j in pending)
    print(
        f"===== ESTIMATE {len(pending)} jobs, ~{total_est} min "
        f"(~{total_est/60:.1f} h); skip={len(jobs)-len(pending)} =====",
        flush=True,
    )
    for ds, method in pending:
        est = EST_MIN.get((ds, method), 30)
        print(f"  {ds}/{method}  ~{est} min", flush=True)

    for ds, method in pending:
        rec = run_one(ds, method)
        append(rec)
        write_summary()

    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
