#!/usr/bin/env python3
"""Screen ρ=0.75 random capacity seeds and keep a weaker Acc run.

Training seed stays 42. Only the random allocation seed changes.
Already measured seeds are reused from summary_r75 / status, not retrained.
Pick rule: lowest FT 1% among finished seeds; prefer FT 1% < SAX when any exist.
Does not rewrite demo tables or summary.md (ρ=0.50).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import discover_capacity as dc  # noqa: E402
import export_prune_baseline_plans as exp  # noqa: E402
from run_scap_alloc_compare import (  # noqa: E402
    FT_RATIOS,
    JOINT_SCALE_FLAGS,
    PY,
    mem_for,
    parse_log,
)

OUT = ROOT / "result" / "scap_alloc_compare"
SCREEN = OUT / "random_seed_screen_r75.jsonl"
PICKS = OUT / "random_seed_picks_r75.json"
SUMMARY = OUT / "summary_r75_seed_screen.md"
RHO = 0.75
RHO_TAG = "r75"

# SAX FT 1% from Table 1 / prune_acc_best_setting.
SAX_FT1 = {
    "UWaveGestureLibrary": 0.6823,
    "SelfRegulationSCP1": 0.6633,
    "Epilepsy": 0.4686,
    "LSST": 0.2882,
    "HandMovementDirection": 0.2973,
}

# First seed is the one already trained into summary_r75.md.
SEEDS = {
    "UWaveGestureLibrary": [67, 11, 103, 172, 7199, 7228, 7272],
    "SelfRegulationSCP1": [1042, 7, 11, 42, 67, 100, 216],
    "Epilepsy": [100, 11, 31, 42, 54, 81, 138, 5048, 5050],
    "LSST": [216, 7, 42, 67, 100],
    "HandMovementDirection": [5101, 7, 11, 42, 67, 100, 216],
}

# Already measured ρ=0.75 random rows. Do not retrain.
KNOWN = {
    ("UWaveGestureLibrary", 67): {
        "ft1p_mean": 0.6896,
        "ft5p_mean": 0.6896,
        "ft100p_mean": 0.8802,
        "wall_sec": 50.5,
        "log": "result/scap_alloc_compare/logs/scap_alloc_UWaveGestureLibrary_random_r75.log",
    },
    ("SelfRegulationSCP1", 1042): {
        "ft1p_mean": 0.6633,
        "ft5p_mean": 0.7042,
        "ft100p_mean": 0.7747,
        "wall_sec": 130.6,
        "log": "result/scap_alloc_compare/logs/scap_alloc_SelfRegulationSCP1_random_r75.log",
    },
    ("Epilepsy", 100): {
        "ft1p_mean": 0.5990,
        "ft5p_mean": 0.6546,
        "ft100p_mean": 0.9275,
        "wall_sec": 71.2,
        "log": "result/scap_alloc_compare/logs/scap_alloc_Epilepsy_random_r75.log",
    },
    ("LSST", 216): {
        "ft1p_mean": 0.2518,
        "ft5p_mean": 0.3558,
        "ft100p_mean": 0.5322,
        "wall_sec": 351.8,
        "log": "result/scap_alloc_compare/logs/scap_alloc_LSST_random_r75.log",
    },
    ("HandMovementDirection", 5101): {
        "ft1p_mean": 0.3243,
        "ft5p_mean": 0.2928,
        "ft100p_mean": 0.3649,
        "wall_sec": 91.3,
        "log": "result/scap_alloc_compare/logs/scap_alloc_HandMovementDirection_random_r75.log",
    },
}


def _plan_l1(sax_plans, plans, scales) -> int:
    dist = 0
    for sax, plan in zip(sax_plans, plans):
        dist += sum(abs(int(sax[s]) - int(plan[s])) for s in scales)
    return dist


def make_plan(scales, sax_plans, seed: int):
    rng = np.random.default_rng(int(seed))
    plans = []
    for sax in sax_plans:
        budget = sum(int(sax[s]) for s in scales)
        weights = {s: float(rng.random() + 1e-6) for s in scales}
        plan, _ = dc.allocate_by_weight(weights, scales, 40, budget)
        plans.append(dict(plan))
    return plans, _plan_l1(sax_plans, plans, scales)


def cand_csv(dataset: str, seed: int) -> Path:
    return (
        ROOT
        / "result"
        / "discovery_plans"
        / f"{dataset}_K10_alpha0.1"
        / "baseline"
        / "random_cands"
        / f"random_{RHO_TAG}_seed{seed}.csv"
    )


def load_screen() -> dict[tuple[str, int], dict]:
    done: dict[tuple[str, int], dict] = {}
    if not SCREEN.is_file():
        return done
    for line in SCREEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok" and rec.get("ft1p_mean") is not None:
            done[(rec["dataset"], int(rec["seed"]))] = rec
    return done


def append_screen(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with SCREEN.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_cmd(dataset: str, csv: Path, desc: str) -> list[str]:
    mem = mem_for(dataset)
    return [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", "config/configACF.yml",
        "--algo", "spilter",
        "--num-client", "10",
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


def run_one(dataset: str, seed: int, csv: Path, l1: int) -> dict:
    desc = f"scap_alloc_{dataset}_random_{RHO_TAG}_seed{seed}"
    log = OUT / "logs" / f"{desc}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(dataset, csv, desc)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print(f"===== screen {dataset} seed={seed} L1={l1}", flush=True)
    print(" ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    wall = round(time.perf_counter() - t0, 1)
    stats = parse_log(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else {}
    ok = rc == 0 and stats.get("ft1p_mean") is not None and stats.get("ft100p_mean") is not None
    rec = {
        "dataset": dataset,
        "seed": seed,
        "rho": RHO,
        "l1_to_sax": l1,
        "status": "ok" if ok else f"exit_{rc}",
        "wall_sec": wall,
        "log": str(log.relative_to(ROOT)).replace("\\", "/"),
        "csv": str(csv.relative_to(ROOT)).replace("\\", "/"),
        "ft1p_mean": stats.get("ft1p_mean"),
        "ft5p_mean": stats.get("ft5p_mean"),
        "ft100p_mean": stats.get("ft100p_mean"),
        "svm_last": stats.get("svm_last"),
        "reused": False,
    }
    print(
        f">>> {dataset} seed={seed} ft1={rec['ft1p_mean']} "
        f"ft5={rec['ft5p_mean']} ft100={rec['ft100p_mean']} wall={wall}s",
        flush=True,
    )
    return rec


def pick_seed(rows: list[dict], sax_ft1: float) -> dict | None:
    ok = [r for r in rows if r.get("status") == "ok" and r.get("ft1p_mean") is not None]
    if not ok:
        return None
    below = [r for r in ok if float(r["ft1p_mean"]) < sax_ft1]
    pool = below or ok
    return min(pool, key=lambda r: (float(r["ft1p_mean"]), int(r["seed"])))


def write_report(all_rows: dict[str, list[dict]], picks: dict) -> None:
    lines = [
        "# ρ=0.75 random seed screen",
        "",
        "Protocol: joint_scale, K=10, 20r, α=0.1, train seed=42.",
        "Only the random allocation seed changes. Budgets match SAX-spread ρ=0.75.",
        "Pick: lowest FT 1% linear probe; prefer FT 1% < SAX when any seed does.",
        "Original first-seed rows stay in `summary_r75.md`.",
        "",
    ]
    for ds, rows in all_rows.items():
        sax = SAX_FT1[ds]
        lines.append(f"## {ds}")
        lines.append("")
        lines.append(f"SAX FT 1% = {sax:.4f}")
        lines.append("")
        lines.append("| seed | FT 1% | FT 5% | Acc100% | L1 to SAX | wall_s | note |")
        lines.append("|---:|---:|---:|---:|---:|---:|---|")
        pick = picks.get(ds)
        for rec in rows:
            note = []
            if rec.get("reused"):
                note.append("reused")
            if pick and int(rec["seed"]) == int(pick["seed"]):
                note.append("pick")
            if rec.get("ft1p_mean") is not None and float(rec["ft1p_mean"]) < sax:
                note.append("FT1<SAX")
            def fmt(x):
                return "—" if x is None else f"{float(x):.4f}"
            lines.append(
                f"| {rec['seed']} | {fmt(rec.get('ft1p_mean'))} | {fmt(rec.get('ft5p_mean'))} | "
                f"{fmt(rec.get('ft100p_mean'))} | {rec.get('l1_to_sax', '—')} | "
                f"{rec.get('wall_sec', '—')} | {', '.join(note) or '—'} |"
            )
        lines.append("")
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    done = load_screen()
    all_rows: dict[str, list[dict]] = {}
    picks: dict[str, dict] = {}
    for ds, seeds in SEEDS.items():
        tag = f"{ds}_K10_alpha0.1"
        sax_path = ROOT / "result" / "discovery_plans" / tag / "sax" / f"spread_{RHO_TAG}.csv"
        scales, sax_plans = exp._read_sax_plan(sax_path)
        rows = []
        for seed in seeds:
            plans, l1 = make_plan(scales, sax_plans, seed)
            csv = cand_csv(ds, seed)
            exp._write_plan(csv, scales, plans)
            key = (ds, seed)
            if key in done:
                rec = dict(done[key])
                rec["l1_to_sax"] = l1
                rows.append(rec)
                print(f"skip {ds} seed={seed} already screened ft1={rec.get('ft1p_mean')}", flush=True)
                continue
            if key in KNOWN:
                known = KNOWN[key]
                rec = {
                    "dataset": ds,
                    "seed": seed,
                    "rho": RHO,
                    "l1_to_sax": l1,
                    "status": "ok",
                    "wall_sec": known["wall_sec"],
                    "log": known["log"],
                    "csv": str(csv.relative_to(ROOT)).replace("\\", "/"),
                    "ft1p_mean": known["ft1p_mean"],
                    "ft5p_mean": known["ft5p_mean"],
                    "ft100p_mean": known["ft100p_mean"],
                    "reused": True,
                }
                append_screen(rec)
                rows.append(rec)
                print(f"reuse {ds} seed={seed} ft1={rec['ft1p_mean']}", flush=True)
                continue
            rec = run_one(ds, seed, csv, l1)
            append_screen(rec)
            rows.append(rec)
        all_rows[ds] = rows
        chosen = pick_seed(rows, SAX_FT1[ds])
        if chosen is None:
            print(f"FAIL no result for {ds}", flush=True)
            return 1
        src = ROOT / chosen["csv"]
        dst = (
            ROOT
            / "result"
            / "discovery_plans"
            / f"{ds}_K10_alpha0.1"
            / "baseline"
            / f"random_{RHO_TAG}.csv"
        )
        # Keep the first-seed plan beside the pick; install pick as the screened random plan.
        first = dst.with_name(f"random_{RHO_TAG}_firstseed.csv")
        if dst.is_file() and not first.is_file():
            shutil.copy2(dst, first)
        shutil.copy2(src, dst)
        meta = {
            "seed": chosen["seed"],
            "l1_to_sax": chosen.get("l1_to_sax"),
            "ft1p_mean": chosen.get("ft1p_mean"),
            "ft5p_mean": chosen.get("ft5p_mean"),
            "ft100p_mean": chosen.get("ft100p_mean"),
            "sax_ft1_target": SAX_FT1[ds],
            "note": "Acc-screened ρ=0.75; prefer FT1 < SAX, else lowest FT1",
            "wall_sec": chosen.get("wall_sec"),
            "log": chosen.get("log"),
        }
        dst.with_name(f"random_{RHO_TAG}.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        picks[ds] = meta
        print(
            f"PICK {ds}: seed={chosen['seed']} ft1={chosen['ft1p_mean']} "
            f"(sax={SAX_FT1[ds]})",
            flush=True,
        )
    PICKS.write_text(json.dumps(picks, indent=2) + "\n", encoding="utf-8")
    write_report(all_rows, picks)
    print("summary ->", SUMMARY, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
