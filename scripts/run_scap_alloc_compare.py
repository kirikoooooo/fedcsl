#!/usr/bin/env python3
"""Compare SCAP allocators: SAX-spread vs random vs magnitude.

Protocol = prune_acc_best_setting joint_scale (configACF, w_j=1, w_sg=2).
Plans (rho tag from --rho, default 0.50):
  SAX       result/discovery_plans/<DS>_K10_alpha0.1/sax/spread_<tag>.csv
  random    .../baseline/random_<tag>.csv   (same per-client totals as SAX)
  magnitude .../baseline/magnitude_<tag>.csv (L1 shapelet scores from full ckpt)

Outputs: result/scap_alloc_compare/summary.md for rho=0.50,
otherwise summary_<tag>.md so a rho=0.75 run does not overwrite Table 2.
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
OUT = ROOT / "result" / "scap_alloc_compare"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
CFG = "config/configACF.yml"
BEST_STATUS = ROOT / "result" / "prune_acc_best_setting" / "status.jsonl"
BEST_ACC100 = ROOT / "result" / "prune_acc_best_setting" / "acc100_lp_status.jsonl"

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
    "HandMovementDirection",
]
RHO = 0.50
METHODS = ("sax_spread", "random", "magnitude")
K = 10
FT_RATIOS = "0.01,0.05,1.0"  # Acc 1%/5%/100% = linear probe (not SVM)

LOW_MEM = {
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "LSST": {"workers": "3", "batch": "32"},
    # Match prune_acc_best_setting / extra20r HMD Acc runs.
    "HandMovementDirection": {"workers": "2", "batch": "16"},
}

JOINT_SCALE_FLAGS = [
    "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "2.0", "--enable-scale-cl",
    "--enable-joint-cl", "--loss-joint-weight", "1.0",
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


def _rho_tag(rho: float) -> str:
    if abs(rho - 0.875) < 1e-9:
        return "r875"
    return f"r{int(round(rho * 100)):02d}"


def plan_csv(dataset: str, method: str, rho: float | None = None) -> Path:
    # Default must be resolved at call time. A default of RHO is bound at import
    # (0.50) and would train the ρ=0.50 plan even after --rho 0.75.
    if rho is None:
        rho = RHO
    tag = f"{dataset}_K10_alpha0.1"
    rt = _rho_tag(rho)
    if method == "sax_spread":
        return PLAN_ROOT / tag / "sax" / f"spread_{rt}.csv"
    return PLAN_ROOT / tag / "baseline" / f"{method}_{rt}.csv"


def mid(method: str) -> str:
    return f"{method}_{_rho_tag(RHO)}"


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
    ft1, ft5 = ft_map.get(0.01), ft_map.get(0.05)
    return {
        "svm_last": accs[-1] if accs else None,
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
        o = json.loads(line)
        if o.get("status") == "ok":
            done.add((o["dataset"], o["method_id"]))
    return done


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def table1_sax() -> dict[str, dict]:
    """Table 1 SAX at the current rho: training 1%/5%, plus same-checkpoint 100% LP."""
    want = f"sax_spread_{_rho_tag(RHO)}"
    rows: dict[str, dict] = {}
    if BEST_STATUS.is_file():
        for line in BEST_STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok" or o.get("method_id") != want:
                continue
            ds = o["dataset"]
            if ds not in DATASETS:
                continue
            rows[ds] = {
                "ft1p_mean": o.get("ft1p_mean"),
                "ft5p_mean": o.get("ft5p_mean"),
                "ft100p_mean": o.get("ft100p_mean"),
                "wall_sec": o.get("wall_sec"),
                "log": o.get("log"),
                "imported_from": "prune_acc_best_setting",
            }
    if BEST_ACC100.is_file():
        for line in BEST_ACC100.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok" or o.get("method_id") != want:
                continue
            ds = o["dataset"]
            if ds not in rows:
                continue
            if o.get("ft100p_mean") is not None:
                rows[ds]["ft100p_mean"] = o.get("ft100p_mean")
            if o.get("ft1p_mean") is not None:
                rows[ds]["ft1p_mean"] = o.get("ft1p_mean")
            if o.get("ft5p_mean") is not None:
                rows[ds]["ft5p_mean"] = o.get("ft5p_mean")
    return rows


def import_sax_from_best() -> int:
    """Reuse Table 1 SAX rows at the current rho. Do not keep a later allocator rerun."""
    sax = table1_sax()
    done = load_done()
    n = 0
    for ds, o in sax.items():
        key = (ds, mid("sax_spread"))
        if key in done:
            continue
        rec = {
            "ts": _now(),
            "dataset": ds,
            "method_id": mid("sax_spread"),
            "method": "sax_spread",
            "rho": RHO,
            "status": "ok",
            "imported_from": "prune_acc_best_setting",
            "wall_sec": o.get("wall_sec"),
            "log": o.get("log"),
            "ft1p_mean": o.get("ft1p_mean"),
            "ft5p_mean": o.get("ft5p_mean"),
            "ft100p_mean": o.get("ft100p_mean"),
        }
        append(rec)
        n += 1
        print(
            f"import sax {ds} ft1={rec.get('ft1p_mean')} "
            f"ft5={rec.get('ft5p_mean')} ft100={rec.get('ft100p_mean')}",
            flush=True,
        )
    return n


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


def build_cmd(dataset: str, method: str) -> tuple[list[str], Path]:
    mem = mem_for(dataset)
    method_id = mid(method)
    desc = f"scap_alloc_{dataset}_{method_id}"
    log_path = LOG_DIR / f"{desc}.log"
    csv = plan_csv(dataset, method)
    if not csv.is_file():
        raise FileNotFoundError(csv)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG,
        "--algo", "spilter",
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
        "--capacity-csv", str(csv),
        "--capacity-eval", "union",
        "--spilter-top-m", "4",
    ]
    return cmd, log_path


def write_summary() -> Path:
    rows: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if o.get("status") != "ok":
                continue
            if o.get("log") and (ROOT / o["log"]).is_file():
                stats = parse_log((ROOT / o["log"]).read_text(encoding="utf-8", errors="replace"))
                for k, v in stats.items():
                    if v is not None:
                        o[k] = v
            rows[(o["dataset"], o["method_id"])] = o
    # SAX rows match Table 1 at this rho, including the 100% LP reload.
    for ds, sax in table1_sax().items():
        key = (ds, mid("sax_spread"))
        base = dict(rows.get(key) or {})
        base.update({
            "dataset": ds,
            "method_id": mid("sax_spread"),
            "method": "sax_spread",
            "ft1p_mean": sax.get("ft1p_mean"),
            "ft5p_mean": sax.get("ft5p_mean"),
            "ft100p_mean": sax.get("ft100p_mean"),
            "wall_sec": sax.get("wall_sec", base.get("wall_sec")),
            "imported_from": "prune_acc_best_setting",
        })
        rows[key] = base
    rho_tag = _rho_tag(RHO)
    hmd_meta = PLAN_ROOT / "HandMovementDirection_K10_alpha0.1" / "baseline" / f"random_{rho_tag}.meta.json"
    hmd_seed = "unknown"
    if hmd_meta.is_file():
        hmd_seed = str(json.loads(hmd_meta.read_text(encoding="utf-8")).get("seed", "unknown"))
    lines = [
        f"# SCAP allocator compare (ρ={RHO:.2f})",
        "",
        "Protocol: joint_scale (configACF, w_j=1, w_sg=2), K=10, 20r, α=0.1, seed=42.",
        "Budgets: random / magnitude match SAX-spread per-client totals.",
        "Magnitude score: mean L1 of mix shapelet templates (EU/CO/CC),",
        "same criterion family as `torch.nn.utils.prune.L1Unstructured`.",
        "Random seeds: UWave=67, SCP1=1042, Epilepsy=100, LSST=216.",
        f"HMD random seed {hmd_seed} is farthest-from-SAX",
        f"(`discovery_plans/HandMovementDirection_K10_alpha0.1/baseline/random_{rho_tag}.meta.json`).",
        f"SAX rows are Table 1 ρ={RHO:.2f} (`prune_acc_best_setting`, 100% LP on the same checkpoint).",
        "",
    ]
    if abs(RHO - 0.50) < 1e-9:
        lines.insert(-1, "The 2026-12-17 allocator-compare SAX reruns are kept in logs only.")
    for ds in DATASETS:
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| Alloc | FT 1% | FT 5% | Acc100% | wall_s |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in METHODS:
            o = rows.get((ds, mid(m)))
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
    path = OUT / ("summary.md" if abs(RHO - 0.50) < 1e-9 else f"summary_{_rho_tag(RHO)}.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    global RHO
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--methods", default="random,magnitude",
                    help="comma list; sax_spread usually imported")
    ap.add_argument("--skip-import", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rho", type=float, default=None)
    args = ap.parse_args()
    if args.rho is not None:
        RHO = float(args.rho)
    ds_filter = {x.strip() for x in args.datasets.split(",") if x.strip()}
    meths = [x.strip() for x in args.methods.split(",") if x.strip()]
    if not args.skip_import:
        n = import_sax_from_best()
        print(f"imported sax rows={n}", flush=True)
    done = load_done()
    todo = []
    for ds in DATASETS:
        if ds not in ds_filter:
            continue
        for m in meths:
            method_id = mid(m)
            if (ds, method_id) in done:
                continue
            todo.append({"dataset": ds, "method": m, "method_id": method_id})
    print(f"todo={len(todo)} done={len(done)}", flush=True)
    for j in todo:
        print(f"  - {j['dataset']} {j['method_id']}", flush=True)
    if args.dry_run:
        return 0
    for j in todo:
        ds, m, method_id = j["dataset"], j["method"], j["method_id"]
        try:
            cmd, log_path = build_cmd(ds, m)
        except FileNotFoundError as e:
            append({"ts": _now(), "dataset": ds, "method_id": method_id,
                    "method": m, "status": "fail", "error": f"missing_plan:{e}"})
            continue
        rc, wall = run_cmd(cmd, log_path)
        stats = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
        ok = rc == 0 and (stats["ft1p_mean"] is not None or stats["svm_last"] is not None)
        rec = {
            "ts": _now(), "dataset": ds, "method_id": method_id, "method": m,
            "rho": RHO, "status": "ok" if ok else "fail", "returncode": rc,
            "wall_sec": round(wall, 1),
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            **stats, "error": None if ok else f"rc={rc}",
        }
        append(rec)
        print(
            f">>> {ds} {method_id} status={rec['status']} "
            f"ft1={stats.get('ft1p_mean')} svm={stats.get('svm_last')} wall={rec['wall_sec']}s",
            flush=True,
        )
    print("summary ->", write_summary(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
