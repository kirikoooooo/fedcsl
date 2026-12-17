#!/usr/bin/env python3
"""FT-only Acc100% linear-probe backfill for demo external baselines.

Uses the same checkpoints that underlie FT1%/5% in demo summary (align CSV sources).
Never writes SVM into Acc100%.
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
OUT = ROOT / "result" / "demo_fed_ms_scl"
STATUS = OUT / "acc100_lp_status.jsonl"
LOG_DIR = OUT / "logs_acc100_lp"
STRIP_DIR = ROOT / "result" / "scalecl_transfer" / "stripped"
SCALECL_STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
}
K = {
    "UWaveGestureLibrary": 10,
    "SelfRegulationSCP1": 10,
    "Epilepsy": 10,
    "LSST": 10,
}
# LSST scalecl baseline Acc was K=50
K_OVERRIDE = {
    ("LSST", "FedAvg"): 50,
    ("LSST", "FedProx"): 50,
    ("LSST", "FedBYOL"): 50,
    ("LSST", "Orchestra"): 50,
    ("LSST", "FedU2"): 50,
}

SSL = {"FedBYOL", "FedU2", "Orchestra"}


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


def newest(glob_pat: str, folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    cands = [
        p
        for p in folder.glob(glob_pat)
        if p.is_file() and "final_round" not in p.name
    ]
    # Prefer final_round when explicitly requested via pattern
    if not cands:
        cands = [p for p in folder.glob(glob_pat) if p.is_file()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def resolve_ckpt(ds: str, method: str) -> tuple[Path, str, bool]:
    """Return (path, note, need_strip)."""
    ck = ROOT / "checkpoint" / ds
    if method == "FedCSL":
        p = newest(f"*prune_best_{ds}_fedcsl_full*_model.pt", ck)
        if p is None:
            raise FileNotFoundError(f"missing prune_best FedCSL for {ds}")
        return p, "prune_best_joint_scale_full", False

    if method == "FedAvg":
        if ds == "UWaveGestureLibrary":
            p = newest("*dp20_*fedavg_a0p1*_model.pt", ck)
            return p, "setting_master_dp20", False
        if ds == "Epilepsy":
            p = newest("*fill20_acc_*fedavg*_model_final_round.pt", ck)
            if p is None:
                p = newest("*fill20_acc_*fedavg*_model.pt", ck)
            return p, "setting_master_fill_ft_repair", False
        if ds == "LSST":
            p = newest("*scalecl_*fedavg_baseline_ft1*_model.pt", ck)
            return p, "scalecl_baseline_ft1_k50", False
        # SCP1
        p = newest("*scalecl_*fedavg_baseline_ft15*_model.pt", ck)
        if p is None:
            p = newest("*scalecl_*fedavg_baseline_ft1*_model.pt", ck)
        return p, "scalecl_baseline", False

    if method == "FedProx":
        if ds == "Epilepsy":
            p = newest("*fill20_acc_*fedprox*_model_final_round.pt", ck)
            if p is None:
                p = newest("*fill20_acc_*fedprox*_model.pt", ck)
            return p, "setting_master_fill_ft_repair", False
        if ds == "LSST":
            p = newest("*fill20_acc_*fedprox*_model.pt", ck)
            if p is None:
                p = newest("*stable_timing_*fedprox*_model.pt", ck)
            return p, "setting_master", False
        p = newest(f"*scalecl_*fedprox_baseline_ft15*_model.pt", ck)
        if p is None:
            p = newest(f"*scalecl_*fedprox_baseline_ft1*_model.pt", ck)
        return p, "scalecl_baseline", False

    # SSL
    mid = {"FedBYOL": "fedbyol", "FedU2": "fedu2", "Orchestra": "orchestra"}[method]
    stripped = STRIP_DIR / f"{ds}_{mid}_baseline_ft15.pt"
    if stripped.is_file():
        return stripped, "scalecl_stripped_baseline_ft15", False
    fill_stripped = (
        ROOT / "result" / "setting_table_fill" / "stripped" / ds / f"{mid}_k{K_OVERRIDE.get((ds, method), K[ds])}.pt"
    )
    if fill_stripped.is_file():
        return fill_stripped, "setting_table_fill_stripped", False
    p = newest(f"*scalecl_*{mid}_baseline_ft15*_model.pt", ck)
    if p is None:
        p = newest(f"*fill20_acc_*{mid}*_model.pt", ck)
    if p is None:
        raise FileNotFoundError(f"missing SSL ckpt for {ds}/{method}")
    return p, "raw_ssl_needs_strip", True


def already_done() -> set[tuple[str, str]]:
    done = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            done.add((o["dataset"], o["method"]))
    # seed FedU2 from scalecl if already have LP
    if SCALECL_STATUS.is_file():
        for line in SCALECL_STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if (
                o.get("method") == "fedu2"
                and o.get("arm") == "baseline"
                and o.get("phase") == "ft15"
                and o.get("status") == "ok"
                and o.get("ft100p_mean") is not None
            ):
                done.add((o["dataset"], "FedU2"))
    return done


def append_status(rec: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_ft(ds: str, method: str, state: Path, k: int) -> dict:
    mem = MEM.get(ds, {"workers": "3", "batch": "32"})
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{ds}.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    mid = {
        "FedAvg": "fedavg",
        "FedProx": "fedprox",
        "FedBYOL": "fedbyol",
        "FedU2": "fedu2",
        "Orchestra": "orchestra",
        "FedCSL": "fedcsl",
    }[method]
    desc = f"demo_acc100lp_{ds}_{mid}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY,
        "-u",
        "FedCSL_All.py",
        "-dataset",
        ds,
        "--config",
        cfg,
        "--algo",
        "fedcsl",
        "--num-client",
        str(k),
        "--num-rounds",
        "0",
        "--dirichlet-alpha",
        "0.1",
        "--seed",
        "42",
        "--batch-size",
        mem["batch"],
        "--server-gpu",
        "0",
        "--client-gpus",
        "0",
        "--client-workers",
        mem["workers"],
        "--load-state",
        str(state),
        "--ft-ratios",
        "0.01,0.05,1.0",
        "--ft-seeds",
        "3",
        "--ft-val-split",
        "0.2",
        "--description",
        desc,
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
    wall = time.perf_counter() - t0
    ft = parse_ft(log_path.read_text(encoding="utf-8", errors="replace"))
    ok = proc.returncode == 0 and 1.0 in ft
    return {
        "ts": _now(),
        "dataset": ds,
        "method": method,
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "k": k,
        "ckpt": str(state.relative_to(ROOT)).replace("\\", "/"),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "ft1p_mean": None if 0.01 not in ft else ft[0.01][0],
        "ft1p_std": None if 0.01 not in ft else ft[0.01][1],
        "ft5p_mean": None if 0.05 not in ft else ft[0.05][0],
        "ft5p_std": None if 0.05 not in ft else ft[0.05][1],
        "ft100p_mean": None if 1.0 not in ft else ft[1.0][0],
        "ft100p_std": None if 1.0 not in ft else ft[1.0][1],
        "error": None if ok else f"rc={proc.returncode} missing_ft100={1.0 not in ft}",
    }


def jobs() -> list[tuple[str, str]]:
    methods = ["FedAvg", "FedProx", "FedBYOL", "FedU2", "Orchestra", "FedCSL"]
    datasets = ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]
    return [(ds, m) for ds in datasets for m in methods]


def _status_methods() -> set[tuple[str, str]]:
    out = set()
    if not STATUS.is_file():
        return out
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            out.add((o["dataset"], o["method"]))
    return out


def seed_fedu2_from_scalecl() -> None:
    if not SCALECL_STATUS.is_file():
        return
    have = _status_methods()
    best = {}
    for line in SCALECL_STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if (
            o.get("method") == "fedu2"
            and o.get("arm") == "baseline"
            and o.get("phase") == "ft15"
            and o.get("status") == "ok"
            and o.get("ft100p_mean") is not None
        ):
            best[o["dataset"]] = o
    for ds, o in best.items():
        if (ds, "FedU2") in have:
            continue
        append_status(
            {
                "ts": _now(),
                "dataset": ds,
                "method": "FedU2",
                "status": "ok",
                "returncode": 0,
                "wall_sec": o.get("wall_sec"),
                "k": K_OVERRIDE.get((ds, "FedU2"), K[ds]),
                "ckpt": "scalecl_transfer/status (ft100p_mean)",
                "log": o.get("log"),
                "ft1p_mean": o.get("ft1p_mean"),
                "ft5p_mean": o.get("ft5p_mean"),
                "ft100p_mean": o.get("ft100p_mean"),
                "ft100p_std": o.get("ft100p_std"),
                "note": "seeded_from_scalecl_verify",
                "error": None,
            }
        )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seed_fedu2_from_scalecl()
    done = set() if args.force else already_done()

    pending = []
    for ds, method in jobs():
        if (ds, method) in done:
            continue
        try:
            ckpt, note, need_strip = resolve_ckpt(ds, method)
        except FileNotFoundError as e:
            print("[skip-missing]", ds, method, e)
            continue
        if ckpt is None:
            print("[skip-null]", ds, method)
            continue
        k = K_OVERRIDE.get((ds, method), K[ds])
        pending.append((ds, method, ckpt, note, need_strip, k))

    # rough wall from demo FT-only experience
    est = {
        "UWaveGestureLibrary": 0.7,
        "SelfRegulationSCP1": 2.0,
        "Epilepsy": 0.6,
        "LSST": 2.5,
    }
    total = sum(est[ds] for ds, *_ in pending)
    print(f"===== ESTIMATE {len(pending)} FT-only jobs, ~{total:.0f} min =====")
    for ds, method, ckpt, note, need_strip, k in pending:
        print(f"  {ds}/{method} K={k} ~{est[ds]}min  [{note}] {ckpt.name}")
    if args.estimate_only:
        return

    for ds, method, ckpt, note, need_strip, k in pending:
        state = ckpt
        if need_strip:
            mid = {
                "FedBYOL": "fedbyol",
                "FedU2": "fedu2",
                "Orchestra": "orchestra",
            }[method]
            stripped = OUT / "stripped_acc100" / f"{ds}_{mid}.pt"
            stripped.parent.mkdir(parents=True, exist_ok=True)
            cmd = [PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"), str(ckpt), str(stripped)]
            print("=====", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=str(ROOT), check=True)
            state = stripped
        rec = run_ft(ds, method, state, k)
        rec["note"] = note
        append_status(rec)
        print(
            f"[{rec['status']}] {ds}/{method} wall={rec['wall_sec']}s "
            f"ft100={rec.get('ft100p_mean')} ft1={rec.get('ft1p_mean')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
