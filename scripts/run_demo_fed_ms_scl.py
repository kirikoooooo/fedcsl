#!/usr/bin/env python3
"""Demo queue: FedAvg baseline + five Fed-MS-SCL losses × paper datasets.

Isolated from formal experiments:
  - uses config/configDemoFedAvg.yml
  - monkey-patches train.update_CL via demo/fed_ms_scl (no train.py edits)
  - writes only under result/demo_fed_ms_scl/

Protocol (aligned with recent Acc tables):
  K=10, α=0.1, 20r, seed=42, FT 1%/5%/100% linear probe.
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
OUT = ROOT / "result" / "demo_fed_ms_scl"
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
# baseline = pure FedAvg CSL; others = FedAvg + one demo loss
METHODS = ["baseline", "mirc", "fpdc", "mcpc", "fcsc", "mscc"]
K = 10
ROUNDS = 20
FT_RATIOS = "0.01,0.05,1.0"

LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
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
            "seeds": m.group("seeds").strip(),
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


def build_cmd(dataset: str, method: str) -> tuple[list[str], Path, dict]:
    mem = mem_for(dataset)
    desc = f"demo_ms_scl_{dataset}_{method}"
    log_path = LOG_DIR / f"{desc}.log"
    env_loss = "" if method == "baseline" else method
    cmd = [
        PY, "-u", str(RUN_ONE),
        "-dataset", dataset,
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
    }
    if env_loss:
        env["FEDCSL_DEMO_MS_SCL_LOSS"] = env_loss
        env["FEDCSL_DEMO_MS_SCL_WEIGHT"] = os.environ.get("FEDCSL_DEMO_MS_SCL_WEIGHT", "1.0")
    else:
        env.pop("FEDCSL_DEMO_MS_SCL_LOSS", None)
    return cmd, log_path, env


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
        "# Demo: FedAvg + Fed-MS-SCL losses (ρ=none, full slots)",
        "",
        "Protocol: configDemoFedAvg, K=10, 20r, α=0.1, seed=42.",
        "Acc = frozen encoder linear probe (1% / 5% / 100%).",
        "Isolation: `demo/fed_ms_scl` monkey-patch; formal `train.py` untouched.",
        "",
        "Losses from `docs/ai给出的联邦损失方案.MD`: MIRC / FPDC / MCPC / FCSC / MSCC.",
        "",
    ]
    for ds in DATASETS:
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| Method | FT 1% | FT 5% | Acc100% | wall_s |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in METHODS:
            o = rows.get((ds, m))
            if o is None:
                lines.append(f"| {m} | — | — | — | — |")
                continue

            def fmt(x):
                return "—" if x is None else f"{float(x):.4f}"

            lines.append(
                f"| {m} | {fmt(o.get('ft1p_mean'))} | {fmt(o.get('ft5p_mean'))} | "
                f"{fmt(o.get('ft100p_mean'))} | {o.get('wall_sec', '—')} |"
            )
        lines.append("")
    path = OUT / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ds_filter = {x.strip() for x in args.datasets.split(",") if x.strip()}
    meths = [x.strip() for x in args.methods.split(",") if x.strip()]

    done = load_done()
    todo = []
    for ds in DATASETS:
        if ds not in ds_filter:
            continue
        for m in meths:
            if (ds, m) in done:
                continue
            todo.append((ds, m))
    print(f"todo={len(todo)} done={len(done)}", flush=True)
    for ds, m in todo:
        print(f"  - {ds} {m}", flush=True)
    if args.dry_run:
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for ds, m in todo:
        cmd, log_path, env = build_cmd(ds, m)
        print("=====", " ".join(cmd), flush=True)
        print(f"     DEMO_LOSS={env.get('FEDCSL_DEMO_MS_SCL_LOSS', '') or 'baseline'}", flush=True)
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8", errors="replace") as fh:
            rc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        wall = round(time.perf_counter() - t0, 1)
        stats = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
        ok = rc == 0 and stats.get("ft1p_mean") is not None
        rec = {
            "ts": _now(),
            "dataset": ds,
            "method": m,
            "status": "ok" if ok else "fail",
            "returncode": rc,
            "wall_sec": wall,
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            **stats,
            "error": None if ok else f"rc={rc}",
        }
        append(rec)
        print(
            f">>> {ds} {m} status={rec['status']} "
            f"ft1={stats.get('ft1p_mean')} ft100={stats.get('ft100p_mean')} wall={wall}s",
            flush=True,
        )
    print("summary ->", write_summary(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
