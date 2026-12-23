#!/usr/bin/env python3
"""Re-run Table5 prune Acc under scalecl best FedCSL setting (joint_scale).

Does NOT touch paper tex/PDF. Writes to result/prune_acc_best_setting/.

Best setting (= scalecl_transfer FedCSL joint_scale):
  config/configACF.yml
  --enable-joint-cl --loss-joint-weight 1.0
  --enable-scale-cl --loss-scale-global-weight 2.0
  --disable-joint-kd --disable-scale-kd --disable-acf
  --loss-scale-local-weight 0
  K=10, 20r, α=0.1, seed=42, e=1, SVM last-round + FT 1%/5%
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CSL = Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe")
PY = str(_CSL if _CSL.is_file() else Path(sys.executable))
OUT = ROOT / "result" / "prune_acc_best_setting"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
CFG = "config/configACF.yml"

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
    "HandMovementDirection",
]
RHOS = [0.00, 0.25, 0.50, 0.75, 0.875]
K = 10
FT_RATIOS = "0.01,0.05,1.0"  # Acc 1%/5%/100% = linear probe (not SVM)

LOW_MEM = {
    "FingerMovements": {"workers": "2", "batch": "32"},
    "ArticularyWordRecognition": {"workers": "2", "batch": "32"},
    "SelfRegulationSCP2": {"workers": "1", "batch": "32"},
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
    # Match extra20r HMD Acc runs (batch 16, workers 2).
    "HandMovementDirection": {"workers": "2", "batch": "16"},
}

JOINT_SCALE_FLAGS = [
    "--disable-joint-kd",
    "--disable-scale-kd",
    "--disable-acf",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "2.0",
    "--enable-scale-cl",
    "--enable-joint-cl",
    "--loss-joint-weight", "1.0",
]

SVM_RE = re.compile(r"testACC:([0-9.eE+-]+)")
SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _spread_id(rho: float) -> str:
    if abs(rho - 0.875) < 1e-9:
        return "sax_spread_r875"
    return f"sax_spread_r{int(round(rho * 100)):02d}"


def plan_csv(dataset: str, rho: float) -> Path:
    if abs(rho - 0.875) < 1e-9:
        name = "spread_r875.csv"
    elif abs(rho - 0.00) < 1e-9:
        name = "spread_r00.csv"
    elif abs(rho - 0.25) < 1e-9:
        name = "spread_r25.csv"
    elif abs(rho - 0.50) < 1e-9:
        name = "spread_r50.csv"
    elif abs(rho - 0.75) < 1e-9:
        name = "spread_r75.csv"
    else:
        name = f"spread_r{int(round(rho * 100)):02d}.csv"
    return PLAN_ROOT / f"{dataset}_K10_alpha0.1" / "sax" / name


def ensure_plans(dataset: str) -> None:
    missing = [r for r in RHOS if not plan_csv(dataset, r).is_file()]
    if not missing:
        return
    cmd = [
        PY, "-u", str(ROOT / "scripts" / "tools" / "export_discovery_plans.py"),
        "--dataset", dataset,
        "--num-clients", "10",
        "--alphas", "0.1",
        "--seed", "42",
        "--methods", "sax",
        "--outdir", str(PLAN_ROOT),
    ]
    print("===== EXPORT", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def mem_for(dataset: str) -> dict:
    return LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})


def parse_log(text: str) -> dict:
    accs = [float(m.group(1)) for m in SVM_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    ft_map = {}
    for m in FT_LINE_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group("seeds").split(",") if x.strip()]
        ft_map[ratio] = {
            "seeds": seeds,
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
        }
    ft1 = ft_map.get(0.01)
    ft5 = ft_map.get(0.05)
    return {
        "svm_last": accs[-1] if accs else None,
        "n_svm": len(accs),
        "ft1p_mean": None if ft1 is None else ft1["mean"],
        "ft1p_std": None if ft1 is None else ft1["std"],
        "ft1p_seeds": None if ft1 is None else ft1["seeds"],
        "ft5p_mean": None if ft5 is None else ft5["mean"],
        "ft5p_std": None if ft5 is None else ft5["std"],
        "ft5p_seeds": None if ft5 is None else ft5["seeds"],
        "ft100p_mean": None if ft_map.get(1.0) is None else ft_map[1.0]["mean"],
        "ft100p_std": None if ft_map.get(1.0) is None else ft_map[1.0]["std"],
        "ft100p_seeds": None if ft_map.get(1.0) is None else ft_map[1.0]["seeds"],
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
            done.add((o["dataset"], o["method_id"]))
    return done


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_cmd(cmd: list[str], log_path: Path) -> tuple[int, float]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - t0


def build_cmd(dataset: str, method_id: str, rho: float | None) -> tuple[list[str], Path]:
    mem = mem_for(dataset)
    desc = f"prune_best_{dataset}_{method_id}"
    log_path = LOG_DIR / f"{desc}.log"
    if method_id.startswith("sax_spread"):
        ensure_plans(dataset)
        algo = "spilter"
        csv = plan_csv(dataset, float(rho))
        if not csv.is_file():
            raise FileNotFoundError(csv)
        capacity = [
            "--capacity-csv", str(csv),
            "--capacity-eval", "union",
            "--spilter-top-m", "4",
        ]
    else:
        algo = "fedcsl"
        capacity = []
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG,
        "--algo", algo,
        "--num-client", str(K),
        "--num-rounds", "20",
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
        *JOINT_SCALE_FLAGS,
        *capacity,
    ]
    return cmd, log_path


def jobs(datasets: list[str] | None = None) -> list[dict]:
    out = []
    for ds in (datasets or DATASETS):
        out.append({"dataset": ds, "method_id": "fedcsl_full", "rho": None})
        for rho in RHOS:
            out.append({"dataset": ds, "method_id": _spread_id(rho), "rho": rho})
    return out


def _row_from_status_or_log(o: dict) -> dict:
    """Prefer live status; re-parse log so SVM Classification lines are filled."""
    log = o.get("log")
    if log:
        p = ROOT / log
        if p.is_file():
            stats = parse_log(p.read_text(encoding="utf-8", errors="replace"))
            merged = dict(o)
            for k, v in stats.items():
                if v is not None:
                    merged[k] = v
            return merged
    return o


def write_summary(datasets: list[str] | None = None) -> Path:
    rows: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if o.get("status") != "ok":
                continue
            rows[(o["dataset"], o["method_id"])] = _row_from_status_or_log(o)
    # FT-only 100% backfill lives beside the original 1%/5% logs.
    lp_status = OUT / "acc100_lp_status.jsonl"
    if lp_status.is_file():
        for line in lp_status.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok" or not o.get("reproduced_1_5"):
                continue
            key = (o["dataset"], o["method_id"])
            if key not in rows or o.get("ft100p_mean") is None:
                continue
            rows[key]["ft100p_mean"] = o["ft100p_mean"]
            if o.get("ft100p_std") is not None:
                rows[key]["ft100p_std"] = o["ft100p_std"]
    lines = [
        "# Prune Acc under best FedCSL setting (joint_scale)",
        "",
        "Protocol: configACF + JointCL+ScaleCL (w_j=1, w_sg=2), KD/ACF off, "
        "K=10, 20r, α=0.1, seed=42, SVM last-round, FT 1%/5%/100% × 3 seeds.",
        "Output only — paper tables NOT updated.",
        "",
        "Compare vs old setting_master (tuned yaml + ACF/KD, tiny scale weights).",
        "",
    ]
    for ds in (datasets or DATASETS):
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| Method | FT 1% | FT 5% | FT 100% | SVM | wall_s |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for mid in ["fedcsl_full"] + [_spread_id(r) for r in RHOS]:
            o = rows.get((ds, mid))
            if o is None:
                lines.append(f"| {mid} | — | — | — | — |")
                continue
            ft1 = o.get("ft1p_mean")
            ft5 = o.get("ft5p_mean")
            ft100 = o.get("ft100p_mean")
            svm = o.get("svm_last")
            wall = o.get("wall_sec")

            def fmt(x):
                return "—" if x is None else f"{x:.4f}"

            lines.append(
                f"| {mid} | {fmt(ft1)} | {fmt(ft5)} | {fmt(ft100)} | {fmt(svm)} | "
                f"{'—' if wall is None else wall} |"
            )
        lines.append("")
    path = OUT / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    global OUT, LOG_DIR, STATUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out-dir", default=str(OUT),
                    help="Output dir for status/logs/summary (default: result/prune_acc_best_setting)")
    ap.add_argument("--skip-full", action="store_true",
                    help="Only run sax_spread ρ sweep (reuse existing full elsewhere)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    OUT = Path(args.out_dir)
    if not OUT.is_absolute():
        OUT = ROOT / OUT
    LOG_DIR = OUT / "logs"
    STATUS = OUT / "status.jsonl"
    ds_filter = {x.strip() for x in args.datasets.split(",") if x.strip()}
    selected = [d for d in DATASETS if d in ds_filter]
    selected += sorted(ds_filter - set(selected))
    done = load_done()
    todo = []
    for j in jobs(selected):
        if j["dataset"] not in ds_filter:
            continue
        if args.skip_full and j["method_id"] == "fedcsl_full":
            continue
        if (j["dataset"], j["method_id"]) in done:
            continue
        todo.append(j)
    print(f"todo={len(todo)} done={len(done)}", flush=True)
    for j in todo:
        print(f"  - {j['dataset']} {j['method_id']}", flush=True)
    if args.dry_run:
        return 0
    for j in todo:
        ds, mid, rho = j["dataset"], j["method_id"], j["rho"]
        try:
            cmd, log_path = build_cmd(ds, mid, rho)
        except FileNotFoundError as e:
            rec = {
                "ts": _now(), "dataset": ds, "method_id": mid, "rho": rho,
                "status": "fail", "error": f"missing_plan:{e}",
            }
            append(rec)
            print("FAIL", rec, flush=True)
            continue
        rc, wall = run_cmd(cmd, log_path)
        stats = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
        ok = rc == 0 and (stats["ft1p_mean"] is not None or stats["svm_last"] is not None)
        rec = {
            "ts": _now(),
            "dataset": ds,
            "method_id": mid,
            "rho": rho,
            "status": "ok" if ok else "fail",
            "returncode": rc,
            "wall_sec": round(wall, 1),
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            "setting": "joint_scale",
            "config": CFG,
            "k": K,
            **stats,
            "error": None if ok else f"rc={rc}",
        }
        append(rec)
        print(
            f">>> {ds} {mid} status={rec['status']} "
            f"ft1={stats.get('ft1p_mean')} svm={stats.get('svm_last')} "
            f"wall={rec['wall_sec']}s",
            flush=True,
        )
    summary = write_summary(selected)
    print(f"summary -> {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
