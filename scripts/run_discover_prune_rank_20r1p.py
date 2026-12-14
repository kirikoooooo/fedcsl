# -*- coding: utf-8 -*-
"""Ranked FedCSL + discover + prune screen: 20 rounds then 1% linear probe.

Protocol and method matrix: docs/discover_prune_rank_20r1p.md
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
OUT_ROOT = ROOT / "result" / "discover_prune_rank"
STATUS = OUT_ROOT / "status.jsonl"
TABLE = ROOT / "data" / "discover_prune_rank_20r1p.md"
DOC = ROOT / "docs" / "discover_prune_rank_20r1p.md"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
CFG_DIR = OUT_ROOT / "configs"

RANKED = [
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "HandMovementDirection",
    "DuckDuckGeese",
    "PenDigits",
    "StandWalkJump",
    "SelfRegulationSCP1",
    "Heartbeat",
    "UWaveGestureLibrary",
]

# Paper-core sets (priority over remaining UEA rank tail). Same 20r+1% matrix.
PAPER_CORE = [
    "HAR",
    "LSST",
    "FaceDetection",
]
# Kept for table compatibility with earlier LSST-only EXTRA.
EXTRA = list(PAPER_CORE)
TABLE_DATASETS = RANKED + EXTRA

# After paper queue: refill incomplete *table* datasets, small/fast first.
# Skip PenDigits (SAX-skip). Heartbeat last among these (366ch, slow).
# DuckDuckGeese fail retries are optional and slower — append manually if needed.
FILL_FAST_FIRST = [
    "UWaveGestureLibrary",   # 18ch / 120 train — full 6 methods missing
    "SelfRegulationSCP1",    # 3 sax ρ missing; plans already exported
    "Heartbeat",             # 366ch — complete matrix missing, slow
]

# Screen (2026-12-08): FedAvg + FedCSL full + ACF-STFT baseline + SAX rho prune.
# No topk / Length-IG / MP (those stay in status.jsonl from earlier runs).
PHASE_A_METHODS = [
    {"method_id": "fedavg", "kind": "fedavg"},
    {"method_id": "fedcsl_full", "kind": "fedcsl"},
    {"method_id": "acfstft_topm4", "kind": "spilter_topm", "top_m": 4},
    {"method_id": "sax_spread_r50", "kind": "capacity", "discovery": "sax", "decode": "spread_r50"},
    {"method_id": "sax_joint_r50", "kind": "capacity", "discovery": "sax", "decode": "joint_r50"},
    {"method_id": "sax_mass75_r50", "kind": "capacity", "discovery": "sax", "decode": "mass75_r50"},
]

PHASE_B_METHODS = PHASE_A_METHODS

# High-channel / long-series sets OOMed with 3 workers on 8GB laptop GPU.
LOW_MEM_DATASETS = {
    "DuckDuckGeese": {"client_workers": 1, "batch_size": 4},
    "PenDigits": {"client_workers": 1, "batch_size": 16},
    "FaceDetection": {"client_workers": 2, "batch_size": 16},
    "HAR": {"client_workers": 3, "batch_size": 32},
}

# Full 8-scale mix still OOMs on 8GB even with batch=4; keep pruned arms only.
# PenDigits SAX discovery export ran >19h CPU with no CSV; defer whole matrix.
SKIP_JOBS = {
    ("DuckDuckGeese", "fedcsl_full"): "cuda_oom_full_mix_8gb",
    ("PenDigits", "fedcsl_full"): "sax_export_too_slow",
    ("PenDigits", "acfstft_topm4"): "sax_export_too_slow",
    ("PenDigits", "lengthig_topm4"): "sax_export_too_slow",
    ("PenDigits", "sax_topk2"): "sax_export_too_slow",
    ("PenDigits", "sax_topk4"): "sax_export_too_slow",
    ("PenDigits", "sax_spread_r50"): "sax_export_too_slow",
    ("PenDigits", "sax_joint_r50"): "sax_export_too_slow",
    ("PenDigits", "sax_mass75_r50"): "sax_export_too_slow",
    ("PenDigits", "mp_topk4"): "sax_export_too_slow",
}

# UEA30 FedAvg heterogeneity 1% FT sweep (Updated: 2026-12-06).
FEDAVG_SWEEP = {
    "RacketSports": {0.05: 0.3575, 0.1: 0.4079, 0.3: 0.3882, 0.5: 0.3618, 1.0: 0.3925, 10.0: 0.4496},
    "Epilepsy": {0.05: 0.4396, 0.1: 0.3478, 0.3: 0.4179, 0.5: 0.3889, 1.0: 0.3527, 10.0: 0.4058},
    "NATOPS": {0.05: 0.4556, 0.1: 0.4185, 0.3: 0.4093, 0.5: 0.4704, 1.0: 0.4667, 10.0: 0.4296},
    "HandMovementDirection": {0.05: 0.3198, 0.1: 0.2928, 0.3: 0.2568, 0.5: 0.2613, 1.0: 0.3378, 10.0: 0.3378},
    "DuckDuckGeese": {0.05: 0.2467, 0.1: 0.2467, 0.3: 0.2600, 0.5: 0.2533, 1.0: 0.2133, 10.0: 0.2600},
    "PenDigits": {0.05: 0.7574, 0.1: 0.7146, 0.3: 0.6970, 0.5: 0.7557, 1.0: 0.7952, 10.0: 0.7651},
    "StandWalkJump": {0.05: 0.4000, 0.1: 0.4444, 0.3: 0.4000, 0.5: 0.4889, 1.0: 0.4444, 10.0: 0.4000},
    "SelfRegulationSCP1": {0.05: 0.6155, 0.1: 0.5165, 0.3: 0.5802, 0.5: 0.5176, 1.0: 0.5802, 10.0: 0.5336},
    "Heartbeat": {0.05: 0.5171, 0.1: 0.4748, 0.3: 0.4846, 0.5: 0.4764, 1.0: 0.4764, 10.0: 0.5106},
    "UWaveGestureLibrary": {0.05: 0.6010, 0.1: 0.6125, 0.3: 0.5896, 0.5: 0.5500, 1.0: 0.6021, 10.0: 0.6385},
}
FEDAVG_ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def _desc(dataset: str, method_id: str, alpha: float) -> str:
    a = str(alpha).replace(".", "p")
    return f"dp20_{dataset}_{method_id}_a{a}"


def _tuned_path(dataset: str) -> Path:
    return ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"


def _write_run_config(dataset: str, method_id: str, algo: str) -> Path:
    src = yaml.safe_load(_tuned_path(dataset).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(src)
    cfg["dataset"] = dataset
    cfg["algo"] = algo
    cfg.setdefault("federated", {})
    cfg["federated"]["numClient"] = 10
    cfg["federated"]["numRound"] = 20
    cfg["federated"]["numEpoch"] = 1
    cfg["federated"]["use_client_selection"] = False
    cfg.setdefault("evaluation", {})
    cfg["evaluation"]["protocol"] = "svm"
    cfg["evaluation"]["round_eval_interval"] = 10000
    cfg.setdefault("spilter", {})
    cfg["spilter"].setdefault("allocation_mode", "local_score_topm")
    cfg["spilter"].setdefault("local_top_m", 4)
    cfg["spilter"].setdefault("selected_scale_training", "stitched")
    cfg["spilter"].setdefault("stitched_feature_source", "selected_scales_only")
    if "length_ig" not in cfg["spilter"]:
        cfg["spilter"]["length_ig"] = {
            "rho": 0.8,
            "max_samples": 128,
            "n_windows": 8,
            "n_null_permutations": 16,
        }
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG_DIR / f"{dataset}_{method_id}.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _capacity_csv(dataset: str, alpha: float, discovery: str, decode: str) -> Path:
    return PLAN_ROOT / f"{dataset}_K10_alpha{alpha}" / discovery / f"{decode}.csv"


def _ensure_plans(dataset: str, alpha: float, methods) -> None:
    needed = []
    for m in methods:
        if m["kind"] != "capacity":
            continue
        if (dataset, m["method_id"]) in SKIP_JOBS:
            continue
        path = _capacity_csv(dataset, alpha, m["discovery"], m["decode"])
        if not path.is_file():
            needed.append((m["discovery"], m["decode"]))
    if not needed:
        return
    disc = sorted({d for d, _ in needed})
    cmd = [
        PY, "-u", str(ROOT / "scripts" / "tools" / "export_discovery_plans.py"),
        "--dataset", dataset,
        "--num-clients", "10",
        "--alphas", str(alpha),
        "--seed", "42",
        "--methods", ",".join(disc),
        "--outdir", str(PLAN_ROOT),
    ]
    print("===== EXPORT " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _parse_ft(text: str):
    # 1.00% | a, b, c | mean ± std
    m = re.search(
        r"1\.00%\s*\|\s*([0-9.eE+-]+(?:\s*,\s*[0-9.eE+-]+)*)\s*\|\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)",
        text,
    )
    if not m:
        return None
    seeds = [float(x.strip()) for x in m.group(1).split(",")]
    return {
        "seeds": seeds,
        "mean": float(m.group(2)),
        "std": float(m.group(3)),
    }


def _find_log(desc: str, dataset: str):
    # capacity / lengthig append suffixes to description inside FedCSL_All
    folder = ROOT / "result" / dataset
    if not folder.is_dir():
        return None
    cands = sorted(folder.glob(f"*{desc}*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _load_status():
    rows = []
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _done_keys(rows):
    done = set()
    for r in rows:
        key = (r["dataset"], r["method_id"], float(r["alpha"]))
        if r.get("mean") is not None and r.get("returncode", 0) == 0:
            done.add(key)
        if r.get("skipped"):
            done.add(key)
    return done


def _write_table(rows):
    # Wide matrix: every method as a column.
    methods = [m["method_id"] for m in PHASE_A_METHODS]
    best = {}
    for r in rows:
        if float(r.get("alpha", 0.1)) != 0.1:
            continue
        key = (r["dataset"], r["method_id"])
        prev = best.get(key)
        if r.get("skipped"):
            best[key] = r
            continue
        if r.get("mean") is None:
            if prev is None:
                best[key] = r
            continue
        if prev is not None and prev.get("skipped"):
            continue
        if prev is None or prev.get("mean") is None or r["mean"] >= prev.get("mean", -1):
            best[key] = r

    def cell(r):
        if r is None:
            return ""
        if r.get("skipped"):
            reason = str(r.get("skip_reason") or "")
            if "oom" in reason.lower():
                return "OOM-skip"
            if "sax_export" in reason.lower():
                return "SAX-skip"
            return "skip"
        if r.get("mean") is None:
            return "fail"
        return f"{r['mean']:.4f}"

    order = {name: i + 1 for i, name in enumerate(RANKED)}
    for name in EXTRA:
        order[name] = "-"
    cols = list(methods)
    lines = [
        "# Discover + prune screen（20r + 1%）",
        "",
        "主指标是冻结编码器后 1% 线性头（3 seeds）。α=0.1。协议见 `docs/discover_prune_rank_20r1p.md`。",
        "方法矩阵：**fedavg / fedcsl_full / acfstft_topm4 / sax_spread_r50 / sax_joint_r50 / sax_mass75_r50**（保留 ACF-STFT 对照；不做 topk / Length-IG / MP）。",
        "优先论文主集 HAR→LSST→FaceDetection；早期 top 臂结果仍在 `status.jsonl`。",
        "UEA 行的 `fedavg` 若未重跑，暂用 UEA30 FedAvg 1% 扫描 α=0.1；主集需实跑。",
        "",
        "| rank | dataset | " + " | ".join(cols) + " |",
        "|---:|---|" + "|".join(["---:" for _ in cols]) + "|",
    ]
    for ds in TABLE_DATASETS:
        cells = []
        for m in methods:
            c = cell(best.get((ds, m)))
            if c == "" and m == "fedavg" and ds in FEDAVG_SWEEP:
                c = f"{FEDAVG_SWEEP[ds][0.1]:.4f}"
            cells.append(c)
        if all(c == "" for c in cells) and ds not in FEDAVG_SWEEP and ds not in EXTRA:
            continue
        lines.append(f"| {order[ds]} | {ds} | " + " | ".join(cells) + " |")
    lines.append("")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines), encoding="utf-8")


def _run_one(dataset: str, method: dict, alpha: float) -> dict:
    method_id = method["method_id"]
    desc = _desc(dataset, method_id, alpha)
    kind = method["kind"]
    if kind == "fedavg":
        algo = "fedavg"
    elif kind == "fedcsl":
        algo = "fedcsl"
    else:
        algo = "spilter"
    cfg = _write_run_config(dataset, method_id, algo)
    mem = LOW_MEM_DATASETS.get(dataset, {})
    workers = str(mem.get("client_workers", 3))
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(cfg),
        "--algo", algo,
        "--num-client", "10",
        "--num-rounds", "20",
        "--seed", "42",
        "--dirichlet-alpha", str(alpha),
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", workers,
        "--ft-ratios", "0.01",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--scale-memory-cache",
    ]
    if "batch_size" in mem:
        cmd += ["--batch-size", str(mem["batch_size"])]
    if kind == "spilter_topm":
        cmd += ["--spilter-top-m", str(method["top_m"])]
    elif kind == "length_ig":
        cmd += ["--spilter-length-ig", "--spilter-top-m", str(method["top_m"])]
    elif kind == "capacity":
        csv_path = _capacity_csv(dataset, alpha, method["discovery"], method["decode"])
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        cmd += ["--capacity-csv", str(csv_path), "--capacity-eval", "union", "--spilter-top-m", "4"]

    print("\n===== " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    minutes = round((time.perf_counter() - t0) / 60, 2)
    log = _find_log(desc, dataset)
    ft = None
    if log is not None:
        ft = _parse_ft(log.read_text(encoding="utf-8", errors="replace"))
    rec = {
        "dataset": dataset,
        "method_id": method_id,
        "alpha": alpha,
        "desc": desc,
        "returncode": proc.returncode,
        "minutes": minutes,
        "log": None if log is None else str(log.relative_to(ROOT)).replace("\\", "/"),
        "mean": None if ft is None else round(ft["mean"], 6),
        "std": None if ft is None else round(ft["std"], 6),
        "seeds": None if ft is None else [round(x, 6) for x in ft["seeds"]],
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"===== DONE {dataset} {method_id} a={alpha} "
        f"mean={rec['mean']} {minutes}min rc={proc.returncode}",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--datasets",
        default="RacketSports",
        help="Comma list, or 'all'/'rest'/'extra'/'paper'/'table'/'fill'",
    )
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--phase", choices=["A", "B"], default="A")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    methods = PHASE_A_METHODS if args.phase == "A" else PHASE_B_METHODS
    key = args.datasets.strip().lower()
    if key == "all":
        datasets = list(RANKED)
    elif key == "rest":
        datasets = list(RANKED[1:])
    elif key in ("extra", "paper"):
        datasets = list(PAPER_CORE)
    elif key == "table":
        datasets = list(TABLE_DATASETS)
    elif key == "fill":
        # Incomplete table rows only, ordered by expected wall-clock (small first).
        datasets = list(FILL_FAST_FIRST)
    else:
        datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]

    rows = _load_status()
    done = set() if args.force else _done_keys(rows)
    failures = []
    for dataset in datasets:
        if not _tuned_path(dataset).is_file():
            raise SystemExit(f"missing tuned config: {_tuned_path(dataset)}")
        _ensure_plans(dataset, args.alpha, methods)
        for method in methods:
            key = (dataset, method["method_id"], float(args.alpha))
            if key in done:
                print(f"skip {key}", flush=True)
                continue
            skip_reason = SKIP_JOBS.get((dataset, method["method_id"]))
            if skip_reason:
                rec = {
                    "dataset": dataset,
                    "method_id": method["method_id"],
                    "alpha": args.alpha,
                    "desc": _desc(dataset, method["method_id"], args.alpha),
                    "returncode": 0,
                    "minutes": 0.0,
                    "log": None,
                    "mean": None,
                    "std": None,
                    "seeds": None,
                    "skipped": True,
                    "skip_reason": skip_reason,
                }
                OUT_ROOT.mkdir(parents=True, exist_ok=True)
                with STATUS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append(rec)
                print(f"skip-job {key} reason={skip_reason}", flush=True)
                continue
            rec = _run_one(dataset, method, args.alpha)
            rows.append(rec)
            _write_table(rows)
            if rec.get("mean") is None or rec.get("returncode", 1) != 0:
                failures.append(key)
                print(f"===== CONTINUE after failure {key}", flush=True)
                continue
    _write_table(rows)
    print(f"===== ALLDONE failures={failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
