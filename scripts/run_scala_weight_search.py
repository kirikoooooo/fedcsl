#!/usr/bin/env python3
"""Search Joint/Scale loss weights on datasets where SCALA transfer is weak.

Fixed: FedAvg base (configAVG_FT20), K per scalecl protocol, 20r, α=0.1, seed=42,
KD/ACF off. Sweep (w_j, w_sg); w_j=0 ⇒ scale_only.

Default targets: RacketSports / NATOPS / LSST (overview Δ FT1% 差或接近 0).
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
PY = r"E:\code_tools\miniconda3\envs\CSL\python.exe"
OUT = ROOT / "result" / "scala_weight_search"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SUMMARY = OUT / "summary.md"

# Poor / flat SCALA transfer (see data/scalecl_transfer_overview.md)
DEFAULT_DATASETS = ("RacketSports", "NATOPS", "LSST")
K_BY_DS = {
    "RacketSports": 10,
    "NATOPS": 10,
    "LSST": 50,
    "Epilepsy": 10,
    "UWaveGestureLibrary": 10,
    "SelfRegulationSCP1": 10,
}
MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
}
EST_MIN = {
    "RacketSports": 6,
    "NATOPS": 7,
    "LSST": 25,
    "Epilepsy": 6,
    "UWaveGestureLibrary": 7,
    "SelfRegulationSCP1": 20,
}

# Compact grid: scale_only w_sg + joint with fixed/varied pairs
W_SG_SCALE_ONLY = (0.5, 1.0, 2.0, 4.0)
W_J_JOINT = (0.5, 1.0, 2.0)
W_SG_JOINT = (1.0, 2.0)  # 3×2 = 6 joint cells

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
SVM_RE = re.compile(r"Classification:\s*train=[0-9.eE+-]+\s+test=([0-9.eE+-]+)")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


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
    return float(ms[-1].group(1)) if ms else None


def grid() -> list[tuple[float, float]]:
    cells: list[tuple[float, float]] = [(0.0, w) for w in W_SG_SCALE_ONLY]
    for wj in W_J_JOINT:
        for wsg in W_SG_JOINT:
            cells.append((wj, wsg))
    return cells


def done_keys() -> set[tuple[str, float, float]]:
    out = set()
    if not STATUS.is_file():
        return out
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft1p_mean") is not None:
            out.add((o["dataset"], float(o["w_j"]), float(o["w_sg"])))
    return out


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_summary() -> None:
    best: dict[tuple[str, float, float], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok":
                continue
            key = (o["dataset"], float(o["w_j"]), float(o["w_sg"]))
            prev = best.get(key)
            if prev is None or float(o.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0):
                best[key] = o
    lines = [
        "# SCALA weight search (FedAvg base)",
        "",
        f"Updated: {_now()}",
        "Protocol: configAVG_FT20 + algo=fedavg, 20r, α=0.1, seed=42; Acc=linear probe.",
        "Grid: scale_only w_sg∈{0.5,1,2,4}; joint w_j∈{0.5,1,2} × w_sg∈{1,2}.",
        "",
    ]
    datasets = sorted({k[0] for k in best})
    for ds in datasets:
        lines += [f"## {ds}", "", "| w_j | w_sg | FT 1% | FT 5% | Acc100% | SVM | wall_s |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        rows = [best[k] for k in sorted(best) if k[0] == ds]
        rows.sort(key=lambda r: (-(r.get("ft1p_mean") or -1), -(r.get("ft100p_mean") or -1)))
        for o in rows:
            def f(x):
                return "—" if x is None else f"{x:.4f}"
            lines.append(
                f"| {o['w_j']} | {o['w_sg']} | {f(o.get('ft1p_mean'))} | {f(o.get('ft5p_mean'))} | "
                f"{f(o.get('ft100p_mean'))} | {f(o.get('svm_last'))} | {o.get('wall_sec', '—')} |"
            )
        lines.append("")
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def run_one(ds: str, w_j: float, w_sg: float) -> dict:
    mem = MEM.get(ds, {"workers": "3", "batch": "32"})
    tag = f"wj{w_j}_wsg{w_sg}".replace(".", "p")
    desc = f"scala_wsearch_{ds}_{tag}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", ds,
        "--config", "config/configAVG_FT20.yml",
        "--algo", "fedavg",
        "--num-client", str(K_BY_DS.get(ds, 10)),
        "--num-rounds", "20",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", mem["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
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
        "--loss-scale-local-weight", "0",
        "--loss-scale-global-weight", str(w_sg),
        "--enable-scale-cl",
    ]
    if w_j > 0:
        cmd += ["--enable-joint-cl", "--loss-joint-weight", str(w_j)]
    else:
        cmd += ["--disable-joint-cl", "--loss-joint-weight", "0"]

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
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    ok = proc.returncode == 0 and 0.01 in ft
    rec = {
        "ts": _now(),
        "dataset": ds,
        "w_j": w_j,
        "w_sg": w_sg,
        "arm": "scale_only" if w_j == 0 else "joint_scale",
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "svm_last": parse_svm(text),
        "ft1p_mean": None if 0.01 not in ft else ft[0.01][0],
        "ft1p_std": None if 0.01 not in ft else ft[0.01][1],
        "ft5p_mean": None if 0.05 not in ft else ft[0.05][0],
        "ft5p_std": None if 0.05 not in ft else ft[0.05][1],
        "ft100p_mean": None if 1.0 not in ft else ft[1.0][0],
        "ft100p_std": None if 1.0 not in ft else ft[1.0][1],
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "error": None if ok else f"rc={proc.returncode}",
    }
    append(rec)
    write_summary()
    print(
        f"[{rec['status']}] {ds} w_j={w_j} w_sg={w_sg} "
        f"ft1={rec['ft1p_mean']} ft100={rec['ft100p_mean']} wall={rec['wall_sec']}s",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    args = ap.parse_args()
    cells = grid()
    jobs = [(ds, wj, wsg) for ds in args.datasets for wj, wsg in cells]
    already = done_keys()
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in already]
    est = sum(EST_MIN.get(ds, 15) for ds, _, _ in todo)
    print(
        f"===== ESTIMATE {len(todo)} weight-search jobs, ~{est} min "
        f"(~{est/60:.1f} h) =====",
        flush=True,
    )
    for ds, wj, wsg in todo:
        run_one(ds, wj, wsg)
    write_summary()
    print("DONE scala weight search", flush=True)


if __name__ == "__main__":
    main()
