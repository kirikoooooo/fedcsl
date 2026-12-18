#!/usr/bin/env python3
"""Fed-MS-SCL loss combinations × 4 demo datasets (after singles).

Combos follow docs/ai给出的联邦损失方案.MD §四 (MIRC+MCPC modules + FPDC/FCSC,
and pairwise ablations). Env: FEDCSL_DEMO_MS_SCL_LOSS=mirc+mcpc+...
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
_CSL = Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe")
PY = str(_CSL if _CSL.is_file() else Path(sys.executable))
OUT = ROOT / "result" / "demo_fed_ms_scl_combos"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"
CFG = "config/configDemoFedAvg.yml"
RUN_ONE = ROOT / "demo" / "fed_ms_scl" / "run_one.py"

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
]

# Paper-recommended stacks + pairwise ablations (combinable, non-redundant focus).
COMBOS = [
    # Module stacks (design doc §四)
    "mirc+mcpc",
    "mirc+mcpc+fpdc",
    "mirc+mcpc+fcsc",
    "mirc+mcpc+fpdc+fcsc",
    "mirc+mcpc+fpdc+fcsc+mscc",
    # Pairwise independence checks
    "mirc+fpdc",
    "mirc+fcsc",
    "mirc+mscc",
    "mcpc+fpdc",
    "mcpc+fcsc",
    "mcpc+mscc",
    "fpdc+fcsc",
    "fpdc+mscc",
    "fcsc+mscc",
]

K = 10
ROUNDS = 20
FT_RATIOS = "0.01,0.05,1.0"
LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
}
EST_MIN = {
    "UWaveGestureLibrary": 1.2,
    "SelfRegulationSCP1": 3.5,
    "Epilepsy": 1.0,
    "LSST": 4.5,
}

FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def mem_for(ds: str) -> dict[str, str]:
    return LOW_MEM.get(ds, {"workers": "3", "batch": "32"})


def parse_log(text: str) -> dict:
    ft_map: dict[float, dict] = {}
    for m in FT_LINE_RE.finditer(text):
        pct = float(m.group("pct"))
        ft_map[pct / 100.0] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
        }
    return {
        "ft1p_mean": None if 0.01 not in ft_map else ft_map[0.01]["mean"],
        "ft1p_std": None if 0.01 not in ft_map else ft_map[0.01]["std"],
        "ft5p_mean": None if 0.05 not in ft_map else ft_map[0.05]["mean"],
        "ft5p_std": None if 0.05 not in ft_map else ft_map[0.05]["std"],
        "ft100p_mean": None if 1.0 not in ft_map else ft_map[1.0]["mean"],
        "ft100p_std": None if 1.0 not in ft_map else ft_map[1.0]["std"],
    }


def load_done() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok":
            done.add((o["dataset"], o["method"]))
    return done


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def method_tag(combo: str) -> str:
    # Stable filesystem-safe method id
    return combo.replace("+", "_")


def write_summary() -> Path:
    rows: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok":
                continue
            if o.get("log") and (ROOT / o["log"]).is_file():
                stats = parse_log((ROOT / o["log"]).read_text(encoding="utf-8", errors="replace"))
                for k, v in stats.items():
                    if v is not None:
                        o[k] = v
            rows[(o["dataset"], o["method"])] = o

    lines = [
        "# Demo: Fed-MS-SCL loss combinations",
        "",
        "Protocol: configDemoFedAvg, K=10, 20r, α=0.1, seed=42; Acc=linear probe.",
        "Source: `docs/ai给出的联邦损失方案.MD` §四 recommended stacks + pairwise ablations.",
        "",
    ]
    for ds in DATASETS:
        lines += [
            f"## {ds}",
            "",
            "| Combo | FT 1% | FT 5% | Acc100% | wall_s |",
            "|---|---:|---:|---:|---:|",
        ]
        for c in COMBOS:
            mid = method_tag(c)
            o = rows.get((ds, mid))

            def fmt(x):
                return "—" if x is None else f"{float(x):.4f}"

            if o is None:
                lines.append(f"| {c} | — | — | — | — |")
            else:
                lines.append(
                    f"| {c} | {fmt(o.get('ft1p_mean'))} | {fmt(o.get('ft5p_mean'))} | "
                    f"{fmt(o.get('ft100p_mean'))} | {o.get('wall_sec', '—')} |"
                )
        lines.append("")
    path = OUT / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--combos", default=",".join(COMBOS))
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    combos = [c.strip().lower() for c in args.combos.split(",") if c.strip()]
    done = set() if args.force else load_done()
    jobs = [
        (ds, c)
        for ds in datasets
        for c in combos
        if (ds, method_tag(c)) not in done
    ]
    total = sum(EST_MIN[ds] for ds, _ in jobs)
    print(f"===== ESTIMATE {len(jobs)} combo jobs, ~{total:.0f} min =====")
    for ds, c in jobs:
        print(f"  {ds}/{c}  ~{EST_MIN[ds]} min")
    if args.estimate_only:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for ds, combo in jobs:
        mid = method_tag(combo)
        mem = mem_for(ds)
        # Keep description short: Windows MAX_PATH breaks long result/*.txt names.
        ds_short = {
            "UWaveGestureLibrary": "UWave",
            "SelfRegulationSCP1": "SCP1",
            "Epilepsy": "Epi",
            "LSST": "LSST",
        }.get(ds, ds[:8])
        desc = f"dcomb_{ds_short}_{mid}"
        log_path = LOG_DIR / f"demo_ms_scl_combo_{ds}_{mid}.log"
        cmd = [
            PY, "-u", str(RUN_ONE),
            "-dataset", ds,
            "--config", CFG,
            "--algo", "fedavg",
            "--num-client", str(K),
            "--num-rounds", str(ROUNDS),
            "--seed", "42",
            "--dirichlet-alpha", "0.1",
            "--description", desc,
            "--server-gpu", "0",
            "--client-gpus", "0",
            "--client-workers", mem["workers"],
            "--batch-size", mem["batch"],
            "--eval-protocol", "svm",
            "--eval-every-n-rounds", "10000",
            "--eval-last-n-rounds", "1",
            "--eval-skip-round0",
            "--ft-ratios", FT_RATIOS,
            "--ft-seeds", "3",
            "--ft-val-split", "0.2",
            "--scale-memory-cache",
            "--disable-joint-kd", "--disable-scale-kd",
            "--disable-joint-cl", "--disable-scale-cl",
            "--disable-acf",
            "--loss-scale-local-weight", "0",
            "--loss-joint-weight", "0",
            "--loss-scale-global-weight", "0",
        ]
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": str(ROOT),
            "FEDCSL_DEMO_MS_SCL_LOSS": combo,
            "FEDCSL_DEMO_MS_SCL_WEIGHT": os.environ.get("FEDCSL_DEMO_MS_SCL_WEIGHT", "1.0"),
        }
        print("=====", " ".join(cmd), flush=True)
        print(f"[combo] FEDCSL_DEMO_MS_SCL_LOSS={combo}", flush=True)
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8", errors="replace") as fh:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
            )
        wall = time.perf_counter() - t0
        text = log_path.read_text(encoding="utf-8", errors="replace")
        stats = parse_log(text)
        ok = proc.returncode == 0 and stats.get("ft100p_mean") is not None
        rec = {
            "ts": _now(),
            "dataset": ds,
            "method": mid,
            "combo": combo,
            "status": "ok" if ok else "fail",
            "returncode": proc.returncode,
            "wall_sec": round(wall, 1),
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            **stats,
            "error": None if ok else f"rc={proc.returncode}",
        }
        append(rec)
        write_summary()
        print(
            f"[{rec['status']}] {ds}/{combo} wall={wall:.1f}s "
            f"ft1={stats.get('ft1p_mean')} ft100={stats.get('ft100p_mean')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
