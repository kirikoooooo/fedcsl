# -*- coding: utf-8 -*-
"""FT-only 1%+5% for remaining Acc(5%) holes using discover/fill final_round ckpts."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
OUT = ROOT / "result" / "setting_table_fill"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
FT_RATIOS = "0.01,0.05,1.0"

# (dataset, method_id, name_in_table) — skip if fine_tuning already covers
GAPS = [
    ("HAR", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("FaceDetection", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("LSST", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("Epilepsy", "fedcsl_full", "FedCSL (full)"),
    ("Epilepsy", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("RacketSports", "fedcsl_full", "FedCSL (full)"),
    ("RacketSports", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("NATOPS", "fedcsl_full", "FedCSL (full)"),
    ("NATOPS", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("UWaveGestureLibrary", "fedavg", "FedAvg"),
    ("UWaveGestureLibrary", "fedcsl_full", "FedCSL (full)"),
    ("UWaveGestureLibrary", "sax_spread_r50", "FedCSL spread ρ=0.50"),
    ("SelfRegulationSCP1", "fedavg", "FedAvg"),
    ("SelfRegulationSCP1", "fedcsl_full", "FedCSL (full)"),
    ("SelfRegulationSCP1", "sax_spread_r50", "FedCSL spread ρ=0.50"),
]

LOW_MEM = {
    "PenDigits": {"workers": 1, "batch": 16},
    "Heartbeat": {"workers": 1, "batch": 16},
    "HandMovementDirection": {"workers": 2, "batch": 32},
    "PEMS-SF": {"workers": 1, "batch": 16},
    "FaceDetection": {"workers": 2, "batch": 16},
    "HAR": {"workers": 3, "batch": 32},
    "LSST": {"workers": 3, "batch": 32},
    "SelfRegulationSCP1": {"workers": 2, "batch": 16},
}

FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def find_ckpt(dataset: str, method_id: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = list(folder.glob(f"*dp20*{method_id}*final_round.pt"))
    cands += list(folder.glob(f"*fill20*{method_id}*final_round.pt"))
    if not cands:
        cands = list(folder.glob(f"*{method_id}*final_round.pt"))
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def already_done(dataset: str, method_id: str) -> bool:
    if not STATUS.is_file():
        return False
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if (
            o.get("status") == "ok"
            and o.get("dataset") == dataset
            and o.get("method_id") == method_id
            and o.get("kind") in {"ft_repair", "ft5_gap", "ssl_ft"}
            and o.get("ft5p_mean") is not None
        ):
            return True
    return False


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_LINE_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group("seeds").split(",") if x.strip()]
        out[ratio] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
            "seeds": seeds,
        }
    return out


def main() -> None:
    jobs = []
    for ds, mid, _ in GAPS:
        if already_done(ds, mid):
            print(f"SKIP done {ds}/{mid}", flush=True)
            continue
        ckpt = find_ckpt(ds, mid)
        if ckpt is None:
            print(f"MISS ckpt {ds}/{mid}", flush=True)
            continue
        jobs.append((ds, mid, ckpt))
    print(f"===== ESTIMATE {len(jobs)} FT-only jobs ~{len(jobs)*3} min =====", flush=True)
    for ds, mid, ckpt in jobs:
        print(f"  {ds}/{mid} <- {ckpt.name}", flush=True)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for ds, mid, ckpt in jobs:
        mem = LOW_MEM.get(ds, {"workers": 3, "batch": 32})
        tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{ds}.yml"
        cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
        # K from discover = 10
        k = 10
        desc = f"fill_ft5gap_{ds}_{mid}"
        log_path = LOG_DIR / f"{desc}.log"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", ds,
            "--config", cfg,
            "--algo", "fedcsl",
            "--num-client", str(k),
            "--num-rounds", "0",
            "--dirichlet-alpha", "0.1",
            "--seed", "42",
            "--batch-size", str(mem["batch"]),
            "--server-gpu", "0",
            "--client-gpus", "0",
            "--client-workers", str(mem["workers"]),
            "--load-state", str(ckpt),
            "--ft-ratios", FT_RATIOS,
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
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
        wall = time.perf_counter() - t0
        ft = parse_ft(log_path.read_text(encoding="utf-8", errors="replace"))
        ok = proc.returncode == 0 and 0.05 in ft
        rec = {
            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "dataset": ds,
            "kind": "ft5_gap",
            "method_id": mid,
            "status": "ok" if ok else "fail",
            "returncode": proc.returncode,
            "wall_sec": round(wall, 1),
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            "ckpt": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
            "k": k,
            "ft1p_mean": None if 0.01 not in ft else ft[0.01]["mean"],
            "ft1p_std": None if 0.01 not in ft else ft[0.01]["std"],
            "ft5p_mean": None if 0.05 not in ft else ft[0.05]["mean"],
            "ft5p_std": None if 0.05 not in ft else ft[0.05]["std"],
            "error": None if ok else f"rc={proc.returncode}",
        }
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"DONE {ds}/{mid} status={rec['status']} ft5={rec['ft5p_mean']} wall={rec['wall_sec']}s",
            flush=True,
        )
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
