#!/usr/bin/env python3
"""FedCSL Joint/Scale weight search on SCP2 / PhonemeSpectra / SpokenArabicDigits.

Fixed to the extra20r FedCSL protocol; only w_j and w_sg change.
  - configACF, algo=fedcsl, 20r, α=0.1, seed=42, K=10
  - wd=1e-4, momentum=0.9
  - JointCL+ScaleCL, KD/ACF off, w_sl=0
  - Acc 1%/5%/100% = linear probe only
  - batch=16, workers=2

Default cell (w_j=1, w_sg=2) is reused from result/compare_fedcsl_fedu2_extra20r.
Grid matches scripts/run_scala_weight_search.py:
  scale_only w_sg∈{0.5,1,2,4}; joint w_j∈{0.5,1,2} × w_sg∈{1,2}.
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
OUT = ROOT / "result" / "fedcsl_weight_search_extra20r"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SUMMARY = OUT / "summary.md"
DATA_MD = ROOT / "data" / "fedcsl_weight_search_extra20r.md"
EXTRA_STATUS = ROOT / "result" / "compare_fedcsl_fedu2_extra20r" / "status.jsonl"

DATASETS = (
    "SelfRegulationSCP2",
    "PhonemeSpectra",
    "SpokenArabicDigits",
)
K = 10
ROUNDS = 20
BATCH = "16"
WORKERS = "2"
TAG = "fedcsl_wsearch"

W_SG_SCALE_ONLY = (0.5, 1.0, 2.0, 4.0)
W_J_JOINT = (0.5, 1.0, 2.0)
W_SG_JOINT = (1.0, 2.0)
DEFAULT_CELL = (1.0, 2.0)

# extra20r FedCSL walls on this machine, minutes, rounded up.
EST_MIN = {
    "SelfRegulationSCP2": 19,
    "PhonemeSpectra": 29,
    "SpokenArabicDigits": 50,
}

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def grid() -> list[tuple[float, float]]:
    cells: list[tuple[float, float]] = [(0.0, w) for w in W_SG_SCALE_ONLY]
    for wj in W_J_JOINT:
        for wsg in W_SG_JOINT:
            cells.append((wj, wsg))
    return cells


def parse_ft(text: str) -> dict[float, tuple[float, float]]:
    out: dict[float, tuple[float, float]] = {}
    for m in FT_RE.finditer(text):
        out[round(float(m.group("pct")) / 100, 4)] = (
            float(m.group("mean")),
            float(m.group("std")),
        )
    return out


def cell_key(dataset: str, w_j: float, w_sg: float) -> tuple[str, float, float]:
    return (dataset, float(w_j), float(w_sg))


def load_status() -> list[dict]:
    if not STATUS.is_file():
        return []
    rows = []
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def done_keys() -> set[tuple[str, float, float]]:
    out: set[tuple[str, float, float]] = set()
    for o in load_status():
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            out.add(cell_key(o["dataset"], o["w_j"], o["w_sg"]))
    return out


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def seed_default_from_extra20r() -> int:
    """Reuse extra20r FedCSL (w_j=1, w_sg=2) so the default cell is not rerun."""
    if not EXTRA_STATUS.is_file():
        return 0
    have = done_keys()
    added = 0
    best: dict[str, dict] = {}
    for line in EXTRA_STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("method") != "fedcsl" or o.get("status") != "ok":
            continue
        if o.get("dataset") not in DATASETS or o.get("ft100p_mean") is None:
            continue
        best[o["dataset"]] = o
    for ds, o in best.items():
        key = cell_key(ds, DEFAULT_CELL[0], DEFAULT_CELL[1])
        if key in have:
            continue
        append(
            {
                "ts": o.get("ts") or _now(),
                "dataset": ds,
                "w_j": DEFAULT_CELL[0],
                "w_sg": DEFAULT_CELL[1],
                "arm": "joint_scale",
                "status": "ok",
                "returncode": 0,
                "wall_sec": o.get("wall_sec"),
                "ft1p_mean": o.get("ft1p_mean"),
                "ft1p_std": o.get("ft1p_std"),
                "ft5p_mean": o.get("ft5p_mean"),
                "ft5p_std": o.get("ft5p_std"),
                "ft100p_mean": o.get("ft100p_mean"),
                "ft100p_std": o.get("ft100p_std"),
                "log": o.get("log"),
                "error": None,
                "reused_from": "result/compare_fedcsl_fedu2_extra20r",
            }
        )
        added += 1
    return added


def _env() -> dict:
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def build_cmd(dataset: str, w_j: float, w_sg: float, desc: str) -> list[str]:
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", "config/configACF.yml",
        "--algo", "fedcsl",
        "--num-client", str(K),
        "--num-rounds", str(ROUNDS),
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", BATCH,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", WORKERS,
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--eval-skip-round0",
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--description", desc,
        "--scale-memory-cache",
        "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
        "--enable-scale-cl",
        "--loss-scale-local-weight", "0",
        "--loss-scale-global-weight", str(w_sg),
    ]
    if w_j > 0:
        cmd += ["--enable-joint-cl", "--loss-joint-weight", str(w_j)]
    else:
        cmd += ["--disable-joint-cl", "--loss-joint-weight", "0"]
    return cmd


def run_one(dataset: str, w_j: float, w_sg: float) -> dict:
    tag = f"wj{w_j}_wsg{w_sg}".replace(".", "p")
    desc = f"{TAG}_{dataset}_{tag}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(dataset, w_j, w_sg, desc)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=_env()
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    ft1, ft5, ft100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    ok = proc.returncode == 0 and ft100 is not None
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "w_j": w_j,
        "w_sg": w_sg,
        "arm": "scale_only" if w_j == 0 else "joint_scale",
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "ft1p_mean": None if ft1 is None else ft1[0],
        "ft1p_std": None if ft1 is None else ft1[1],
        "ft5p_mean": None if ft5 is None else ft5[0],
        "ft5p_std": None if ft5 is None else ft5[1],
        "ft100p_mean": None if ft100 is None else ft100[0],
        "ft100p_std": None if ft100 is None else ft100[1],
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "error": None if ok else f"rc={proc.returncode}",
        "reused_from": None,
    }
    print(
        f"[{rec['status']}] {dataset} w_j={w_j} w_sg={w_sg} "
        f"ft1={rec['ft1p_mean']} ft100={rec['ft100p_mean']} wall={rec['wall_sec']}s",
        flush=True,
    )
    return rec


def _fmt(x) -> str:
    return "—" if x is None else f"{float(x):.4f}"


def write_summary() -> None:
    best: dict[tuple[str, float, float], dict] = {}
    for o in load_status():
        if o.get("status") != "ok" or o.get("ft100p_mean") is None:
            continue
        best[cell_key(o["dataset"], o["w_j"], o["w_sg"])] = o

    lines = [
        "# FedCSL Joint/Scale weight search @ 20 rounds",
        "",
        f"Updated: {_now()}",
        "Protocol: FedCSL `configACF`, 20r, α=0.1, seed=42, K=10; "
        "`wd=1e-4 momentum=0.9`; JointCL+ScaleCL, KD/ACF off, `w_sl=0`.",
        "Acc=linear probe 1%/5%/100%（**无 SVM**）。batch=16, workers=2。",
        "Grid: scale_only `w_j=0`, `w_sg∈{0.5,1,2,4}`; "
        "joint `w_j∈{0.5,1,2} × w_sg∈{1,2}`。",
        "Default `(w_j=1, w_sg=2)` reused from `compare_fedcsl_fedu2_extra20r`。",
        "Rank: FT 1% then Acc100%。",
        "",
    ]
    for ds in DATASETS:
        lines += [
            f"## {ds}",
            "",
            "| w_j | w_sg | FT 1% | FT 5% | Acc100% (LP) | wall_s | note |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
        rows = [best[k] for k in best if k[0] == ds]
        rows.sort(
            key=lambda r: (
                -(r.get("ft1p_mean") or -1),
                -(r.get("ft100p_mean") or -1),
            )
        )
        seen = {(float(r["w_j"]), float(r["w_sg"])) for r in rows}
        for o in rows:
            note = []
            if (float(o["w_j"]), float(o["w_sg"])) == DEFAULT_CELL:
                note.append("default")
            if o.get("reused_from"):
                note.append("reused")
            lines.append(
                f"| {o['w_j']} | {o['w_sg']} | {_fmt(o.get('ft1p_mean'))} | "
                f"{_fmt(o.get('ft5p_mean'))} | {_fmt(o.get('ft100p_mean'))} | "
                f"{o.get('wall_sec', '—')} | {', '.join(note) or '—'} |"
            )
        for w_j, w_sg in grid():
            if (w_j, w_sg) not in seen:
                lines.append(f"| {w_j} | {w_sg} | — | — | — | — | pending |")
        if rows:
            top = rows[0]
            lines += [
                "",
                f"Best by FT1%: `w_j={top['w_j']}`, `w_sg={top['w_sg']}` "
                f"(FT1%={_fmt(top.get('ft1p_mean'))}, "
                f"Acc100%={_fmt(top.get('ft100p_mean'))}).",
            ]
        lines.append("")
    lines += ["Acc100% = linear probe only。", ""]
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding="utf-8")
    DATA_MD.write_text(text, encoding="utf-8")
    (ROOT / "docs" / DATA_MD.name).write_text(text, encoding="utf-8")
    print("wrote", SUMMARY, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()

    seeded = seed_default_from_extra20r()
    if seeded:
        print(f"seeded {seeded} default cells from extra20r", flush=True)

    jobs = [(ds, wj, wsg) for ds in args.datasets for wj, wsg in grid()]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if cell_key(*j) not in done]
    total_est = sum(EST_MIN.get(ds, 30) for ds, _, _ in pending)
    print(
        f"===== ESTIMATE {len(pending)} jobs, ~{total_est} min "
        f"(~{total_est/60:.1f} h); skip={len(jobs)-len(pending)} =====",
        flush=True,
    )
    for ds, wj, wsg in pending:
        print(f"  {ds} w_j={wj} w_sg={wsg}  ~{EST_MIN.get(ds, 30)} min", flush=True)

    write_summary()
    for ds, wj, wsg in pending:
        rec = run_one(ds, wj, wsg)
        append(rec)
        write_summary()
    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
