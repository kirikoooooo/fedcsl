# -*- coding: utf-8 -*-
"""Repair setting-table Acc gaps using existing checkpoints (no retrain).

1) SSL fails (byol/fedu2/orchestra): strip encoder.* → FT 1%+5%; SVM from pretrain log
2) Ok Acc with *_final_round.pt: FT-only 1%+5% to add 5% column

Writes result/setting_table_fill/status.jsonl (kind=ft_repair / ssl_ft).
"""
from __future__ import annotations

import argparse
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
STRIP_DIR = OUT / "stripped"
LOG_DIR = OUT / "logs"
FT_RATIOS = "0.01,0.05,1.0"

SSL_METHODS = {"fedbyol", "fedu2", "orchestra"}
SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
SVM_TESTACC_RE = re.compile(r"testACC:([0-9.eE+-]+)")
SSL_TEST_RE = re.compile(r"test_acc=([0-9.eE+-]+)")
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)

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


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_rows() -> list[dict]:
    if not STATUS.is_file():
        return []
    return [json.loads(l) for l in STATUS.read_text(encoding="utf-8").splitlines() if l.strip()]


def _done_keys(rows: list[dict]) -> set[tuple]:
    done = set()
    for r in rows:
        if r.get("status") != "ok":
            continue
        if r.get("kind") in {"ssl_ft", "ft_repair"} and r.get("ft5p_mean") is not None:
            done.add((r["dataset"], r["method_id"], r["kind"]))
        # also treat repaired ssl as covering the failed acc cell
        if r.get("kind") == "ssl_ft" and r.get("ft1p_mean") is not None:
            done.add((r["dataset"], r["method_id"], "ssl_ft"))
    return done


def parse_ft_block(text: str) -> dict:
    out = {}
    for m in FT_LINE_RE.finditer(text):
        pct = float(m.group("pct"))
        ratio = round(pct / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group("seeds").split(",") if x.strip()]
        out[ratio] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
            "seeds": seeds,
        }
    return out


def parse_svm(text: str) -> float | None:
    accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SVM_TESTACC_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SSL_TEST_RE.finditer(text)]
    return accs[-1] if accs else None


def find_ckpt(dataset: str, method_id: str, final: bool) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    if final:
        pats = list(folder.glob(f"*fill20_acc_{dataset}_{method_id}_*_model_final_round.pt"))
    else:
        pats = [
            p for p in folder.glob(f"*fill20_acc_{dataset}_{method_id}_*_model.pt")
            if "final_round" not in p.name
        ]
    return max(pats, key=lambda p: p.stat().st_mtime) if pats else None


def find_pretrain_log(dataset: str, method_id: str) -> Path | None:
    # prefer status.jsonl log for the fail/ok acc row
    for r in reversed(_load_rows()):
        if r.get("dataset") == dataset and r.get("method_id") == method_id and r.get("kind") == "acc":
            if r.get("log"):
                p = ROOT / r["log"]
                if p.is_file():
                    return p
    p = LOG_DIR / f"fill20_acc_{dataset}_{method_id}_k10.log"
    if p.is_file():
        return p
    # k50 variants
    for cand in LOG_DIR.glob(f"fill20_acc_{dataset}_{method_id}_k*.log"):
        return cand
    return None


def mem_for(dataset: str) -> dict:
    return LOW_MEM.get(dataset, {"workers": 3, "batch": 32})


def infer_k(dataset: str, method_id: str, ckpt: Path) -> int:
    m = re.search(r"_k(\d+)_", ckpt.name)
    if m:
        return int(m.group(1))
    if dataset in {"HAR", "LSST", "FaceDetection"} and method_id in SSL_METHODS | {
        "fedprox", "fedavg", "orchestra", "fedu2", "fedbyol"
    }:
        # paper baseline Acc used K=50 when scheduled that way
        if "_k50_" in ckpt.name:
            return 50
    return 10


def strip_ckpt(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"), str(src), str(dst)]
    print("=====", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def run_ft_only(dataset: str, method_id: str, state_path: Path, k: int, log_path: Path) -> dict:
    mem = mem_for(dataset)
    # FT-only uses fedcsl path + load-state; tuned yaml if present else AVG
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    desc = f"fill_ft_{dataset}_{method_id}_k{k}"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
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
        "--load-state", str(state_path),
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
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft_block(text)
    ok = proc.returncode == 0 and (0.01 in ft or 0.05 in ft)
    return {
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "k": k,
        "ft1p_mean": None if 0.01 not in ft else ft[0.01]["mean"],
        "ft1p_std": None if 0.01 not in ft else ft[0.01]["std"],
        "ft1p_seeds": None if 0.01 not in ft else ft[0.01]["seeds"],
        "ft5p_mean": None if 0.05 not in ft else ft[0.05]["mean"],
        "ft5p_std": None if 0.05 not in ft else ft[0.05]["std"],
        "ft5p_seeds": None if 0.05 not in ft else ft[0.05]["seeds"],
        "error": None if ok else f"rc={proc.returncode}",
    }


def collect_ssl_jobs(rows: list[dict]) -> list[dict]:
    # latest fail per (ds, mid)
    latest = {}
    for r in rows:
        if r.get("kind") != "acc" or r.get("method_id") not in SSL_METHODS:
            continue
        key = (r["dataset"], r["method_id"])
        latest[key] = r
    jobs = []
    for (ds, mid), r in latest.items():
        if r.get("status") != "fail":
            continue
        ckpt = find_ckpt(ds, mid, final=False)
        if ckpt is None:
            print(f"[skip] no ssl ckpt {ds}/{mid}", flush=True)
            continue
        jobs.append({"dataset": ds, "method_id": mid, "ckpt": ckpt, "k": infer_k(ds, mid, ckpt)})
    return jobs


def collect_ft5_jobs(rows: list[dict]) -> list[dict]:
    latest = {}
    for r in rows:
        if r.get("kind") != "acc" or r.get("status") != "ok":
            continue
        key = (r["dataset"], r["method_id"])
        latest[key] = r
    # also include ssl_ft ok later for 5% already in same call
    jobs = []
    for (ds, mid), r in latest.items():
        if mid in SSL_METHODS:
            continue  # handled by ssl path with 1%+5%
        ckpt = find_ckpt(ds, mid, final=True)
        if ckpt is None:
            print(f"[skip] no final_round {ds}/{mid}", flush=True)
            continue
        jobs.append({"dataset": ds, "method_id": mid, "ckpt": ckpt, "k": infer_k(ds, mid, ckpt)})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only-ssl", action="store_true")
    ap.add_argument("--only-ft5", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()

    rows = _load_rows()
    done = set() if args.force else _done_keys(rows)
    ssl_jobs = [] if args.only_ft5 else collect_ssl_jobs(rows)
    ft5_jobs = [] if args.only_ssl else collect_ft5_jobs(rows)

    # rough minutes
    est = len(ssl_jobs) * 3.0 + len(ft5_jobs) * 2.0
    print(
        f"===== ESTIMATE ssl_ft={len(ssl_jobs)} ft5={len(ft5_jobs)} ~{est:.0f} min =====",
        flush=True,
    )
    for j in ssl_jobs:
        print(f"  ssl {j['dataset']}/{j['method_id']} k={j['k']}", flush=True)
    for j in ft5_jobs[:8]:
        print(f"  ft5 {j['dataset']}/{j['method_id']} k={j['k']}", flush=True)
    if len(ft5_jobs) > 8:
        print(f"  ... +{len(ft5_jobs)-8} more ft5", flush=True)
    if args.estimate_only:
        return

    for j in ssl_jobs:
        key = (j["dataset"], j["method_id"], "ssl_ft")
        if key in done:
            print(f"SKIP ssl_ft {j['dataset']}/{j['method_id']}", flush=True)
            continue
        stripped = STRIP_DIR / j["dataset"] / f"{j['method_id']}_k{j['k']}.pt"
        print(f"RUN ssl_ft {j['dataset']}/{j['method_id']}", flush=True)
        rec = {
            "ts": _now(),
            "dataset": j["dataset"],
            "kind": "ssl_ft",
            "method_id": j["method_id"],
            "why": "strip_ft_1p5p",
            "ckpt": str(j["ckpt"].relative_to(ROOT)).replace("\\", "/"),
        }
        try:
            strip_ckpt(j["ckpt"], stripped)
            log_path = LOG_DIR / f"fill_ssl_ft_{j['dataset']}_{j['method_id']}_k{j['k']}.log"
            rec.update(run_ft_only(j["dataset"], j["method_id"], stripped, j["k"], log_path))
            pre = find_pretrain_log(j["dataset"], j["method_id"])
            if pre is not None:
                rec["svm_last"] = parse_svm(pre.read_text(encoding="utf-8", errors="replace"))
                rec["pretrain_log"] = str(pre.relative_to(ROOT)).replace("\\", "/")
        except Exception as e:
            rec.update({"status": "fail", "error": f"{type(e).__name__}:{e}"})
        _append(rec)
        if rec.get("status") == "ok":
            done.add(key)
        print(
            f"DONE ssl_ft {j['dataset']}/{j['method_id']} status={rec.get('status')} "
            f"svm={rec.get('svm_last')} ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')}",
            flush=True,
        )

    for j in ft5_jobs:
        key = (j["dataset"], j["method_id"], "ft_repair")
        if key in done:
            print(f"SKIP ft_repair {j['dataset']}/{j['method_id']}", flush=True)
            continue
        print(f"RUN ft_repair {j['dataset']}/{j['method_id']}", flush=True)
        rec = {
            "ts": _now(),
            "dataset": j["dataset"],
            "kind": "ft_repair",
            "method_id": j["method_id"],
            "why": "final_round_ft_1p5p",
            "ckpt": str(j["ckpt"].relative_to(ROOT)).replace("\\", "/"),
        }
        try:
            log_path = LOG_DIR / f"fill_ft5_{j['dataset']}_{j['method_id']}_k{j['k']}.log"
            rec.update(run_ft_only(j["dataset"], j["method_id"], j["ckpt"], j["k"], log_path))
        except Exception as e:
            rec.update({"status": "fail", "error": f"{type(e).__name__}:{e}"})
        _append(rec)
        if rec.get("status") == "ok":
            done.add(key)
        print(
            f"DONE ft_repair {j['dataset']}/{j['method_id']} status={rec.get('status')} "
            f"ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')}",
            flush=True,
        )

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
