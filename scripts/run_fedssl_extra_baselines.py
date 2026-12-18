#!/usr/bin/env python3
"""Run paper FedSSL baselines on 4 demo datasets (linear-probe Acc).

ONLY methods listed in docs/fedssl_methods_sources.md (paper / official FedSSL code).
Do NOT add standalone SSL + homemade FedAvg.

Ten paper FedSSL methods (docs/fedssl_methods_sources.md):
  fedsimclr, fedmoco, fedsimsiam, fedu, fedema, fedx, specloss, fedca, ldawa, fedprotocl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = r"E:\code_tools\miniconda3\envs\CSL\python.exe"
OUT = ROOT / "result" / "fedssl_extra"
LOG_DIR = OUT / "logs"
STRIP_DIR = OUT / "stripped"
STATUS = OUT / "status.jsonl"
CFG = "config/configFedSSLExtra.yml"

METHODS = [
    "fedsimclr",
    "fedmoco",
    "fedsimsiam",
    "fedu",
    "fedema",
    "fedx",
    "specloss",
    "fedca",
    "ldawa",
    "fedprotocl",
]
DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
]
K = {ds: 10 for ds in DATASETS}
MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
}
EST_MIN = {
    "UWaveGestureLibrary": 2.0,
    "SelfRegulationSCP1": 5.0,
    "Epilepsy": 1.5,
    "LSST": 6.0,
}
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
SVM_RE = re.compile(r"testACC:([0-9.eE+-]+)")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_RE.finditer(text):
        out[round(float(m.group("pct")) / 100, 4)] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
        }
    return out


def parse_svm(text: str):
    vals = [float(x) for x in SVM_RE.findall(text)]
    return vals[-1] if vals else None


def find_ckpt(dataset: str, desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p
        for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def done_keys() -> set[tuple[str, str]]:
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


def append(rec: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_cmd(cmd: list[str], log_path: Path) -> tuple[int, float]:
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    return proc.returncode, time.perf_counter() - t0


def write_summary() -> None:
    rows = []
    if STATUS.is_file():
        rows = [
            json.loads(l)
            for l in STATUS.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
    best = {}
    for o in rows:
        if o.get("status") != "ok":
            continue
        best[(o["dataset"], o["method"])] = o
    lines = [
        "# Paper FedSSL baselines (sources: docs/fedssl_methods_sources.md)",
        "",
        "Protocol: K=10, 20r, α=0.1, seed=42; Acc 1%/5%/100% = linear probe.",
        "Methods: " + ", ".join(METHODS),
        "",
    ]
    for ds in DATASETS:
        lines += [
            f"## {ds}",
            "",
            "| Method | FT 1% | FT 5% | Acc100% (LP) | SVM |",
            "|---|---:|---:|---:|---:|",
        ]
        for m in METHODS:
            o = best.get((ds, m))

            def fmt(x):
                return "—" if x is None else f"{float(x):.4f}"

            if not o:
                lines.append(f"| {m} | — | — | — | — |")
                continue
            lines.append(
                f"| {m} | {fmt(o.get('ft1p_mean'))} | {fmt(o.get('ft5p_mean'))} | "
                f"{fmt(o.get('ft100p_mean'))} | {fmt(o.get('svm_last'))} |"
            )
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT / "summary.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    done = set() if args.force else done_keys()
    jobs = [(ds, m) for ds in datasets for m in methods if (ds, m) not in done]

    total = sum(EST_MIN[ds] for ds, _ in jobs)
    print(f"===== ESTIMATE {len(jobs)} jobs, ~{total:.0f} min =====")
    print("Sources: docs/fedssl_methods_sources.md (paper FedSSL only)")
    for ds, m in jobs:
        print(f"  {ds}/{m}  ~{EST_MIN[ds]} min")
    if args.estimate_only:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)

    for ds, method in jobs:
        mem = MEM.get(ds, {"workers": "3", "batch": "32"})
        k = str(K[ds])
        desc = f"fedssl_extra_{ds}_{method}"
        pre_log = LOG_DIR / f"{desc}.log"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", ds,
            "--config", CFG,
            "--algo", method,
            "--num-client", k,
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
            "--description", desc,
            "--scale-memory-cache",
            "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
            "--disable-scale-cl", "--disable-joint-cl",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
            "--loss-joint-weight", "0",
        ]
        rc1, wall1 = run_cmd(cmd, pre_log)
        text1 = pre_log.read_text(encoding="utf-8", errors="replace")
        svm = parse_svm(text1)
        ckpt = find_ckpt(ds, desc)
        if rc1 != 0 or ckpt is None:
            append({
                "ts": _now(), "dataset": ds, "method": method, "status": "fail",
                "returncode": rc1, "wall_sec": round(wall1, 1), "svm_last": svm,
                "log": str(pre_log.relative_to(ROOT)).replace("\\", "/"),
                "error": "pretrain_fail" if rc1 != 0 else "ckpt_missing",
            })
            write_summary()
            print(f"[fail] {ds}/{method} pretrain", flush=True)
            continue

        stripped = STRIP_DIR / f"{ds}_{method}.pt"
        strip_cmd = [PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"), str(ckpt), str(stripped)]
        print("=====", " ".join(strip_cmd), flush=True)
        subprocess.run(strip_cmd, cwd=str(ROOT), check=True)

        tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{ds}.yml"
        ft_cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
        ft_desc = f"{desc}_ft"
        ft_log = LOG_DIR / f"{ft_desc}.log"
        ft_cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", ds, "--config", ft_cfg, "--algo", "fedcsl",
            "--num-client", k, "--num-rounds", "0",
            "--dirichlet-alpha", "0.1", "--seed", "42",
            "--batch-size", mem["batch"],
            "--server-gpu", "0", "--client-gpus", "0",
            "--client-workers", mem["workers"],
            "--load-state", str(stripped),
            "--ft-ratios", "0.01,0.05,1.0", "--ft-seeds", "3", "--ft-val-split", "0.2",
            "--description", ft_desc, "--scale-memory-cache",
        ]
        rc2, wall2 = run_cmd(ft_cmd, ft_log)
        ft = parse_ft(ft_log.read_text(encoding="utf-8", errors="replace"))
        ok = rc2 == 0 and 0.01 in ft and 0.05 in ft and 1.0 in ft
        append({
            "ts": _now(), "dataset": ds, "method": method,
            "status": "ok" if ok else "fail", "returncode": rc2,
            "wall_sec": round(wall1 + wall2, 1), "svm_last": svm,
            "ft1p_mean": None if 0.01 not in ft else ft[0.01]["mean"],
            "ft1p_std": None if 0.01 not in ft else ft[0.01]["std"],
            "ft5p_mean": None if 0.05 not in ft else ft[0.05]["mean"],
            "ft5p_std": None if 0.05 not in ft else ft[0.05]["std"],
            "ft100p_mean": None if 1.0 not in ft else ft[1.0]["mean"],
            "ft100p_std": None if 1.0 not in ft else ft[1.0]["std"],
            "log": str(ft_log.relative_to(ROOT)).replace("\\", "/"),
            "pretrain_log": str(pre_log.relative_to(ROOT)).replace("\\", "/"),
            "error": None if ok else "missing_ft100_or_rc",
        })
        write_summary()
        print(
            f"[{'ok' if ok else 'fail'}] {ds}/{method} wall={wall1+wall2:.1f}s "
            f"ft100={None if 1.0 not in ft else ft[1.0]['mean']}",
            flush=True,
        )

    # Marker for queue waiters (avoid Windows PID-reuse false positives)
    n_ok = len(done_keys())
    (OUT / "DONE").write_text(
        f"ts={_now()}\nok={n_ok}\njobs_attempted={len(jobs)}\n",
        encoding="utf-8",
    )
    print(f"[fedssl_extra] DONE ok={n_ok}", flush=True)


if __name__ == "__main__":
    main()
