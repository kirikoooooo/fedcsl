#!/usr/bin/env python3
"""FT-only Acc100% LP for FedAvg+SCALA / FedAvg+Joint+SCALA checkpoints.

Loads existing scalecl transfer ckpts; --num-rounds 0; --ft-ratios 0.01,0.05,1.0.
Never writes SVM into Acc100%. Updates status.jsonl + regenerates merged table.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = r"E:\code_tools\miniconda3\envs\CSL\python.exe"
OUT = ROOT / "result" / "scalecl_transfer" / "acc100_lp_fedavg"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SCALECL_STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)

# Prefer non-prune ft15; fall back to ft1.
CKPT_GLOBS = {
    ("UWaveGestureLibrary", "scale_only"): [
        "*scalecl_UWaveGestureLibrary_fedavg_scale_only_ft15*_model.pt",
        "*scalecl_UWaveGestureLibrary_fedavg_scale_only_ft1*_model.pt",
    ],
    ("UWaveGestureLibrary", "joint_scale"): [
        "*scalecl_UWaveGestureLibrary_fedavg_joint_scale_ft15*_model.pt",
        "*scalecl_UWaveGestureLibrary_fedavg_joint_scale_ft1*_model.pt",
    ],
    ("Epilepsy", "scale_only"): [
        "*scalecl_Epilepsy_fedavg_scale_only_ft15*_model.pt",
        "*scalecl_Epilepsy_fedavg_scale_only_ft1*_model.pt",
    ],
    ("Epilepsy", "joint_scale"): [
        "*scalecl_Epilepsy_fedavg_joint_scale_ft15*_model.pt",
        "*scalecl_Epilepsy_fedavg_joint_scale_ft1*_model.pt",
    ],
    ("SelfRegulationSCP1", "scale_only"): [
        "*scalecl_SelfRegulationSCP1_fedavg_scale_only_ft15*_model.pt",
        "*scalecl_SelfRegulationSCP1_fedavg_scale_only_ft1*_model.pt",
    ],
    ("SelfRegulationSCP1", "joint_scale"): [
        "*scalecl_SelfRegulationSCP1_fedavg_joint_scale_ft15*_model.pt",
        "*scalecl_SelfRegulationSCP1_fedavg_joint_scale_ft1*_model.pt",
    ],
    ("LSST", "scale_only"): [
        "*scalecl_LSST_fedavg_scale_only_ft15*_model.pt",
        "*scalecl_LSST_fedavg_scale_only_ft1*_model.pt",
    ],
    ("LSST", "joint_scale"): [
        "*scalecl_LSST_fedavg_joint_scale_ft15*_model.pt",
        "*scalecl_LSST_fedavg_joint_scale_ft1*_model.pt",
    ],
}

K = {
    "UWaveGestureLibrary": 10,
    "SelfRegulationSCP1": 10,
    "Epilepsy": 10,
    "LSST": 50,  # scalecl transfer protocol
}
MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
}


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


def pick_ckpt(ds: str, arm: str) -> Path:
    folder = ROOT / "checkpoint" / ds
    for pat in CKPT_GLOBS[(ds, arm)]:
        cands = [
            p
            for p in folder.glob(pat)
            if p.is_file() and "final_round" not in p.name and "prune" not in p.name
        ]
        # Prefer ft15 / longer names; allow *_ftonly_* (SCP1 backfill ckpts).
        if cands:
            def score(p: Path) -> tuple:
                n = p.name
                return (
                    1 if "ft15" in n else 0,
                    1 if "ftonly" in n else 0,
                    p.stat().st_mtime,
                )
            return max(cands, key=score)
    raise FileNotFoundError(f"no ckpt for {ds}/{arm}")


def done() -> set[tuple[str, str]]:
    out = set()
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
                out.add((o["dataset"], o["arm"]))
    return out


def append(rec: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_one(ds: str, arm: str) -> dict:
    ckpt = pick_ckpt(ds, arm)
    mem = MEM.get(ds, {"workers": "3", "batch": "32"})
    desc = f"acc100lp_fedavg_{ds}_{arm}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", ds,
        "--config", "config/configAVG_FT20.yml",
        "--algo", "fedavg",
        "--num-client", str(K[ds]),
        "--num-rounds", "0",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", mem["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
        "--load-state", str(ckpt),
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--description", desc,
        "--scale-memory-cache",
        "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
        "--disable-joint-cl", "--disable-scale-cl",
        "--loss-joint-weight", "0",
        "--loss-scale-global-weight", "0",
        "--loss-scale-local-weight", "0",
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
    ok = proc.returncode == 0 and 1.0 in ft
    rec = {
        "ts": _now(),
        "dataset": ds,
        "method": "fedavg",
        "arm": arm,
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "k": K[ds],
        "ckpt": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "ft1p_mean": None if 0.01 not in ft else ft[0.01][0],
        "ft1p_std": None if 0.01 not in ft else ft[0.01][1],
        "ft5p_mean": None if 0.05 not in ft else ft[0.05][0],
        "ft5p_std": None if 0.05 not in ft else ft[0.05][1],
        "ft100p_mean": None if 1.0 not in ft else ft[1.0][0],
        "ft100p_std": None if 1.0 not in ft else ft[1.0][1],
        "error": None if ok else f"rc={proc.returncode} missing_ft100={1.0 not in ft}",
    }
    append(rec)
    print(
        f"[{rec['status']}] {ds}/{arm} ft100={rec['ft100p_mean']} wall={rec['wall_sec']}s",
        flush=True,
    )
    return rec


def patch_scalecl_status() -> None:
    """Append ft100 onto scalecl_transfer/status.jsonl as phase=ft15_acc100lp rows."""
    if not STATUS.is_file():
        return
    best: dict[tuple[str, str], dict] = {}
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            best[(o["dataset"], o["arm"])] = o
    for (ds, arm), o in best.items():
        rec = {
            "ts": _now(),
            "dataset": ds,
            "method": "fedavg",
            "arm": arm,
            "phase": "ft15_acc100lp",
            "status": "ok",
            "returncode": 0,
            "wall_sec": o.get("wall_sec"),
            "svm_last": None,
            "ft1p_mean": o.get("ft1p_mean"),
            "ft1p_std": o.get("ft1p_std"),
            "ft5p_mean": o.get("ft5p_mean"),
            "ft5p_std": o.get("ft5p_std"),
            "ft100p_mean": o["ft100p_mean"],
            "ft100p_std": o.get("ft100p_std"),
            "log": o.get("log"),
            "note": "FT-only Acc100% LP backfill for FedAvg+SCALA arms",
        }
        with SCALECL_STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    jobs = [
        (ds, arm)
        for ds in ("UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST")
        for arm in ("scale_only", "joint_scale")
    ]
    already = done()
    todo = [j for j in jobs if j not in already]
    # Estimate: ~2 / ~4 / ~2 / ~8 min per job → ~30–40 min
    print(f"===== ESTIMATE {len(todo)} Acc100 LP jobs, ~35 min =====", flush=True)
    for ds, arm in todo:
        run_one(ds, arm)
    patch_scalecl_status()
    # refresh merged table
    subprocess.run(
        [PY, "-u", str(ROOT / "scripts/tools/_write_loss_methods_merged.py")],
        cwd=str(ROOT),
        check=False,
    )
    print("DONE Acc100 LP backfill", flush=True)


if __name__ == "__main__":
    main()
