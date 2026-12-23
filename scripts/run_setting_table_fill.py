# -*- coding: utf-8 -*-
"""Fill blanks in setting_master_table_a0.1_20r.md (Acc + Train), fast datasets first.

Protocols
---------
Acc (small UEA): K=10, 20r, last-round SVM + 1% FT  (align discover-prune)
Acc (HAR/FD/LSST baselines): K=50, 20r, last-10 SVM + 1% FT  (align fine_tuning_*)
Acc (HAR/FD/LSST spread ρ): K=10, 20r, last-round SVM + 1% FT  (align discover ρ=0.50)
Train: K=10, 6r, skip mid SVM, active-slot  (align stable_round_timing / sax_prune)

Order: PenDigits → Heartbeat → HandMovementDirection → PEMS-SF → existing sets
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
OUT = ROOT / "result" / "setting_table_fill"
STATUS = OUT / "status.jsonl"
CFG_DIR = OUT / "configs"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
LOG_DIR = OUT / "logs"

PRIORITY_DATASETS = [
    "PenDigits",
    "Heartbeat",
    "HandMovementDirection",
    "PEMS-SF",
]

# Fast → slow by measured Acc wall (discover) / proxy.
DATASETS_FAST_FIRST = [
    *PRIORITY_DATASETS,
    "UWaveGestureLibrary",
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "LSST",
    "HAR",
    "SelfRegulationSCP1",
    "FaceDetection",
]

SMALL_UEA = {
    "UWaveGestureLibrary",
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "SelfRegulationSCP1",
}
PAPER = {"HAR", "LSST", "FaceDetection"}

BASELINES = ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl")
SPREAD_RHO = (0.00, 0.25, 0.50, 0.75, 0.875)
SSL_METHODS = {"fedbyol", "fedu2", "orchestra"}
FT_RATIOS = "0.01,0.05,1.0"  # Acc 1%/5%/100% = linear probe (not SVM)
STRIP_DIR = OUT / "stripped"

ALGO = {
    "fedavg": "fedavg",
    "fedprox": "fedprox",
    "fedbyol": "byol",
    "fedu2": "fedu2",
    "orchestra": "orchestra",
    "fedcsl": "fedcsl",
}
BASE_CFG = {
    "fedavg": "config/configAVG.yml",
    "fedprox": "config/configFedProx.yml",
    "fedbyol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
    "orchestra": "config/configOrchestra.yml",
    "fedcsl": None,  # tuned yaml
}

LOW_MEM = {
    "PenDigits": {"workers": 1, "batch": 16},
    "Heartbeat": {"workers": 1, "batch": 16},
    "HandMovementDirection": {"workers": 2, "batch": 32},
    "PEMS-SF": {"workers": 1, "batch": 16},
    "FaceDetection": {"workers": 2, "batch": 16},
    "HAR": {"workers": 3, "batch": 32},
    "LSST": {"workers": 3, "batch": 32},
    "SelfRegulationSCP1": {"workers": 2, "batch": 16},
    "DuckDuckGeese": {"workers": 1, "batch": 4},
}

# Priority UEA runs use batch sizes aligned with the tuned configs while keeping
# one client worker to avoid the old multi-worker GPU/CPU contention.
ACC_MEM = {
    "PenDigits": {"workers": 1, "batch": 32},
    "Heartbeat": {"workers": 1, "batch": 16},
    "HandMovementDirection": {"workers": 1, "batch": 32},
    "PEMS-SF": {"workers": 1, "batch": 16},
}
TIMING_MEM = {
    "PenDigits": {"workers": 1, "batch": 16},
    "Heartbeat": {"workers": 1, "batch": 16},
    "HandMovementDirection": {"workers": 1, "batch": 32},
    "PEMS-SF": {"workers": 1, "batch": 16},
}

# Already filled Acc cells we should NOT re-run (method_id keys).
# Small UEA: have 1% for fedavg/fedcsl/spread_r50 — still need SVM except where
# discover logs already have last-round SVM (handled as backfill, skip Acc re-run
# if both svm+ft present in STATUS or discover).
HAVE_FT_DISCOVER = {
    # dataset -> method_ids with ok 1% in discover status
}

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
)
SVM_RE = re.compile(r"testACC:([0-9.eE+-]+)")
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
SSL_TEST_RE = re.compile(r"test_acc=([0-9.eE+-]+)")

_OFF_ALL = [
    "--disable-joint-cl", "--disable-joint-kd",
    "--disable-scale-cl", "--disable-scale-kd",
    "--disable-acf",
    "--loss-joint-weight", "0",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "0",
]


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_done() -> set[tuple]:
    done = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok":
            done.add((o["dataset"], o["kind"], o["method_id"]))
        elif o.get("status") == "skip":
            done.add((o["dataset"], o["kind"], o["method_id"]))
    return done


def _append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _discover_have_ft() -> dict[str, set[str]]:
    path = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
    have: dict[str, set[str]] = {}
    if not path.is_file():
        return have
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("alpha") != 0.1 or o.get("mean") is None or o.get("returncode", 1) != 0:
            continue
        have.setdefault(o["dataset"], set()).add(o["method_id"])
    return have


def _discover_svm_last(dataset: str, method_id: str) -> float | None:
    path = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
    if not path.is_file():
        return None
    best = None
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("dataset") != dataset or o.get("method_id") != method_id:
            continue
        if o.get("mean") is None or o.get("returncode", 1) != 0:
            continue
        log = o.get("log")
        if not log:
            continue
        p = ROOT / log
        if not p.is_file():
            continue
        accs = [float(m.group(1)) for m in SVM_RE.finditer(p.read_text(encoding="utf-8", errors="replace"))]
        if accs:
            best = accs[-1]
    return best


def plan_csv(dataset: str, rho: float) -> Path:
    tag = f"spread_r{int(rho * 1000) if abs(rho * 1000 - int(rho * 1000)) > 0 else int(rho * 100):02d}"
    # 0.875 → spread_r875 ; 0.00 → spread_r00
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
        name = f"{tag}.csv"
    return PLAN_ROOT / f"{dataset}_K10_alpha0.1" / "sax" / name


def ensure_plans(dataset: str) -> None:
    missing = [r for r in SPREAD_RHO if not plan_csv(dataset, r).is_file()]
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


def tuned_path(dataset: str) -> Path:
    path = ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"
    if path.is_file():
        return path
    return ROOT / "config" / "configUEA30Hetero.yml"


def write_acc_cfg(dataset: str, method_id: str, algo: str, k: int) -> Path:
    if method_id.startswith("sax_spread") or method_id == "fedcsl":
        src = yaml.safe_load(tuned_path(dataset).read_text(encoding="utf-8"))
    else:
        src = yaml.safe_load((ROOT / BASE_CFG[method_id]).read_text(encoding="utf-8"))
    cfg = dict(src)
    cfg["dataset"] = dataset
    cfg["algo"] = algo
    cfg.setdefault("federated", {})
    cfg["federated"]["numClient"] = k
    cfg["federated"]["numRound"] = 20
    cfg["federated"]["numEpoch"] = 1
    cfg["federated"]["use_client_selection"] = False
    cfg.setdefault("evaluation", {})
    cfg["evaluation"]["protocol"] = "svm"
    cfg["evaluation"]["round_eval_interval"] = 10000
    if key_is_baseline_ssl(method_id):
        cfg.setdefault("ablation", {}).update({
            "UseJointKD": False, "UseJointCL": False,
            "UseScaleKD": False, "UseScaleCL": False, "UseACF": False,
        })
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG_DIR / f"acc_{dataset}_{method_id}_k{k}.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def key_is_baseline_ssl(method_id: str) -> bool:
    return method_id in {"fedavg", "fedprox", "fedbyol", "fedu2", "orchestra"}


def mem_for(dataset: str, kind: str = "acc") -> dict:
    if kind == "acc" and dataset in ACC_MEM:
        return ACC_MEM[dataset]
    if kind == "timing" and dataset in TIMING_MEM:
        return TIMING_MEM[dataset]
    return LOW_MEM.get(dataset, {"workers": 3, "batch": 32})


def parse_log(text: str) -> dict:
    accs = [float(m.group(1)) for m in SVM_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SSL_TEST_RE.finditer(text)]
    trains = []
    for m in TIMING_RE.finditer(text):
        if int(m.group("round")) >= 1:
            trains.append(float(m.group("train")))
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
        "svm_last10": statistics.mean(accs[-10:]) if accs else None,
        "n_svm": len(accs),
        "ft1p_mean": None if ft1 is None else ft1["mean"],
        "ft1p_std": None if ft1 is None else ft1["std"],
        "ft1p_seeds": None if ft1 is None else ft1["seeds"],
        "ft5p_mean": None if ft5 is None else ft5["mean"],
        "ft5p_std": None if ft5 is None else ft5["std"],
        "ft5p_seeds": None if ft5 is None else ft5["seeds"],
        "train_mean": statistics.mean(trains) if trains else None,
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
    }


def run_cmd(cmd: list[str], log_path: Path, env_extra: dict | None = None) -> tuple[int, float]:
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
    if env_extra:
        env.update(env_extra)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - t0


def needed_acc_jobs(dataset: str, have_ft: dict[str, set[str]]) -> list[dict]:
    """Return Acc jobs still missing for this dataset."""
    jobs = []
    have = have_ft.get(dataset, set())

    if dataset not in SMALL_UEA and dataset not in PAPER:
        for mid in BASELINES:
            jobs.append({"method_id": mid, "k": 10, "last_n": 1, "why": "matrix_k10"})
        for rho in SPREAD_RHO:
            jobs.append({
                "method_id": _spread_id(rho), "k": 10, "last_n": 1,
                "rho": rho, "why": "spread_k10",
            })
        return jobs

    if dataset in SMALL_UEA:
        # baselines: skip if discover already has ft AND we can backfill svm
        for mid in BASELINES:
            if mid == "fedcsl":
                mid_key = "fedcsl_full"
            else:
                mid_key = mid
            # Need Acc run if missing FT in discover, OR missing SVM in discover logs
            has_ft = mid_key in have or (mid == "fedavg" and dataset in {
                # fedavg FT from UEA30 sweep for some sets without discover row
                "RacketSports", "Epilepsy", "NATOPS", "UWaveGestureLibrary", "SelfRegulationSCP1",
            })
            svm = _discover_svm_last(dataset, mid_key if mid != "fedcsl" else "fedcsl_full")
            if mid == "fedavg" and mid_key not in have:
                # sweep-only FT: still need a run for SVM (and refresh FT under same protocol)
                jobs.append({"method_id": mid, "k": 10, "last_n": 1, "why": "baseline_k10"})
                continue
            if mid in {"fedprox", "fedbyol", "fedu2", "orchestra"}:
                jobs.append({"method_id": mid, "k": 10, "last_n": 1, "why": "baseline_k10"})
                continue
            if mid == "fedcsl":
                if svm is None:
                    jobs.append({"method_id": mid, "k": 10, "last_n": 1, "why": "fedcsl_svm"})
                # else backfill only
                continue
        for rho in SPREAD_RHO:
            mid = _spread_id(rho)
            if mid in have and _discover_svm_last(dataset, mid) is not None:
                continue  # both present
            if abs(rho - 0.50) < 1e-9 and mid in have and _discover_svm_last(dataset, mid) is not None:
                continue
            if abs(rho - 0.50) < 1e-9 and mid in have:
                # have FT, missing SVM only — still skip retrain; backfill svm
                continue
            if abs(rho - 0.50) < 1e-9:
                continue  # have FT from discover
            jobs.append({"method_id": mid, "k": 10, "last_n": 1, "rho": rho, "why": "spread_k10"})
        return jobs

    # PAPER sets
    # Baselines missing vs fine_tuning K=50 matrix
    need_base = {
        "HAR": ["fedprox", "fedu2", "orchestra"],  # SVM; 1% already mostly there
        "LSST": ["fedprox", "fedbyol", "orchestra"],
        "FaceDetection": ["fedprox"],  # U2/Orchestra have 1%; need SVM for Prox/U2/Orchestra
    }[dataset]
    if dataset == "FaceDetection":
        need_base = ["fedprox", "fedu2", "orchestra"]  # SVM for U2/Orchestra; Prox both
    for mid in need_base:
        jobs.append({"method_id": mid, "k": 50, "last_n": 10, "why": "baseline_k50"})
    for rho in SPREAD_RHO:
        if abs(rho - 0.50) < 1e-9:
            continue  # 1% already in table from discover
        jobs.append({
            "method_id": _spread_id(rho), "k": 10, "last_n": 1, "rho": rho, "why": "spread_k10",
        })
    return jobs


def _spread_id(rho: float) -> str:
    if abs(rho - 0.875) < 1e-9:
        return "sax_spread_r875"
    return f"sax_spread_r{int(round(rho * 100)):02d}"


def _stable_timing_methods(dataset: str) -> set[str]:
    path = ROOT / "data" / "stable_round_timing.md"
    if not path.is_file():
        return set()
    cols = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] == "#":
            cols = [c.lower() for c in cells]
            continue
        if cols is None or len(cells) < 2 or cells[1] != dataset:
            continue
        return {
            col for i, col in enumerate(cols)
            if i < len(cells) and col in BASELINES
            and cells[i] not in {"", "-", "---"}
        }
    return set()


def needed_timing_jobs(dataset: str) -> list[dict]:
    jobs = []
    legacy = {
        "HAR", "FaceDetection", "LSST", "Epilepsy", "RacketSports",
        "NATOPS", "UWaveGestureLibrary", "SelfRegulationSCP1",
    }
    if dataset not in legacy:
        stable = _stable_timing_methods(dataset)
        for mid in ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"):
            if mid not in stable:
                jobs.append({"method_id": mid, "why": "timing_baseline"})
        for rho in SPREAD_RHO:
            jobs.append({"method_id": _spread_id(rho), "rho": rho, "why": "timing_spread"})
        return jobs
    # baseline timing: only SCP1 / FaceDetection missing in stable_round_timing
    if dataset in {"SelfRegulationSCP1", "FaceDetection"}:
        for mid in ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"):
            jobs.append({"method_id": mid, "why": "timing_baseline"})
    # spread timing: LSST + SCP1 + FD (HAR/small already in sax_prune_timing_multi)
    if dataset in {"LSST", "SelfRegulationSCP1", "FaceDetection"}:
        for rho in SPREAD_RHO:
            jobs.append({"method_id": _spread_id(rho), "rho": rho, "why": "timing_spread"})
        if dataset != "LSST":
            # also need fedcsl_full timing on these if not in stable — covered by baseline fedcsl
            pass
    return jobs


def run_acc_job(dataset: str, job: dict) -> dict:
    mid = job["method_id"]
    k = int(job["k"])
    last_n = int(job["last_n"])
    rho = job.get("rho")
    if mid.startswith("sax_spread"):
        ensure_plans(dataset)
        algo = "spilter"
        csv = plan_csv(dataset, float(rho))
        if not csv.is_file():
            return {"status": "fail", "error": f"missing_plan:{csv}"}
    elif mid == "fedcsl":
        algo = "fedcsl"
        csv = None
    else:
        algo = ALGO[mid]
        csv = None
    cfg = write_acc_cfg(dataset, mid, algo, k)
    mem = mem_for(dataset, "acc")
    desc = f"fill20_acc_{dataset}_{mid}_k{k}"
    log_path = LOG_DIR / f"{desc}.log"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(cfg),
        "--algo", algo,
        "--num-client", str(k),
        "--num-rounds", "20",
        "--seed", "42",
        "--dirichlet-alpha", "0.1",
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(mem["workers"]),
        "--batch-size", str(mem["batch"]),
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", str(last_n),
        "--eval-skip-round0",
        "--ft-ratios", FT_RATIOS,
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--scale-memory-cache",
    ]
    if key_is_baseline_ssl(mid):
        cmd += list(_OFF_ALL)
    if csv is not None:
        cmd += ["--capacity-csv", str(csv), "--capacity-eval", "union", "--spilter-top-m", "4"]
    # SSL methods: pretrain without in-process FT, then strip + FT 1%/5%.
    if mid in SSL_METHODS:
        # Remove FT option/value pairs without touching unrelated values that
        # happen to match (for example client-workers=3).
        drop = {"--ft-ratios", "--ft-seeds", "--ft-val-split"}
        new_cmd = []
        i = 0
        while i < len(cmd):
            if cmd[i] in drop:
                i += 2
                continue
            new_cmd.append(cmd[i])
            i += 1
        cmd = new_cmd
    rc, wall = run_cmd(cmd, log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = parse_log(text)
    if mid in SSL_METHODS and rc == 0:
        # find saved model.pt
        folder = ROOT / "checkpoint" / dataset
        cands = sorted(
            [p for p in folder.glob(f"*{desc}*_model.pt") if "final_round" not in p.name],
            key=lambda p: p.stat().st_mtime,
        )
        if cands:
            stripped = STRIP_DIR / dataset / f"{mid}_k{k}.pt"
            stripped.parent.mkdir(parents=True, exist_ok=True)
            strip_cmd = [PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"), str(cands[-1]), str(stripped)]
            print("===== " + " ".join(strip_cmd), flush=True)
            subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
            ft_log = LOG_DIR / f"{desc}_ssl_ft.log"
            cfg_ft = str(tuned_path(dataset))
            ft_cmd = [
                PY, "-u", "FedCSL_All.py",
                "-dataset", dataset,
                "--config", cfg_ft,
                "--algo", "fedcsl",
                "--num-client", str(k),
                "--num-rounds", "0",
                "--dirichlet-alpha", "0.1",
                "--seed", "42",
                "--batch-size", str(mem["batch"]),
                "--server-gpu", "0",
                "--client-gpus", "0",
                "--client-workers", str(mem["workers"]),
                "--load-state", str(stripped),
                "--ft-ratios", FT_RATIOS,
                "--ft-seeds", "3",
                "--ft-val-split", "0.2",
                "--description", f"{desc}_ssl_ft",
                "--scale-memory-cache",
            ]
            rc2, wall2 = run_cmd(ft_cmd, ft_log)
            wall += wall2
            ft_stats = parse_log(ft_log.read_text(encoding="utf-8", errors="replace"))
            stats["ft1p_mean"] = ft_stats.get("ft1p_mean")
            stats["ft1p_std"] = ft_stats.get("ft1p_std")
            stats["ft1p_seeds"] = ft_stats.get("ft1p_seeds")
            stats["ft5p_mean"] = ft_stats.get("ft5p_mean")
            stats["ft5p_std"] = ft_stats.get("ft5p_std")
            stats["ft5p_seeds"] = ft_stats.get("ft5p_seeds")
            if stats.get("svm_last") is None:
                stats["svm_last"] = parse_log(text).get("svm_last")
            rc = rc2 if rc2 != 0 else rc
            log_path = ft_log
    ok = rc == 0 and (stats["ft1p_mean"] is not None or stats["svm_last"] is not None)
    return {
        "status": "ok" if ok else "fail",
        "returncode": rc,
        "wall_sec": round(wall, 1),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "k": k,
        "last_n": last_n,
        **stats,
        "error": None if ok else f"rc={rc}",
    }


def run_timing_job(dataset: str, job: dict) -> dict:
    mid = job["method_id"]
    rho = job.get("rho")
    mem = mem_for(dataset, "timing")
    # timing uses workers=1 like stable_round_timing
    workers = 1
    batch = mem["batch"]
    desc = f"fill6_time_{dataset}_{mid}"
    log_path = LOG_DIR / f"{desc}.log"
    if mid.startswith("sax_spread"):
        ensure_plans(dataset)
        csv = plan_csv(dataset, float(rho))
        if not csv.is_file():
            return {"status": "fail", "error": f"missing_plan:{csv}"}
        cfg = "config/configHARScaleBest.yml" if dataset == "HAR" else "config/configUEA30Hetero.yml"
        extra = [
            "--algo", "spilter",
            "--capacity-csv", str(csv),
            "--capacity-eval", "union",
            "--spilter-top-m", "4",
        ]
    else:
        csv = None
        if mid == "fedcsl":
            cfg = "config/configHARScaleBest.yml" if dataset == "HAR" else "config/configUEA30Hetero.yml"
            extra = ["--algo", "fedcsl"]
        elif mid == "fedavg":
            # Align local epochs with FedCSL/SSL (legacy configAVG.yml has numEpoch=3).
            cfg = "config/configUEA30FedAvg.yml"
            extra = ["--algo", "fedavg", *_OFF_ALL]
        else:
            cfg = BASE_CFG[mid]
            extra = ["--algo", ALGO[mid], *_OFF_ALL]
    # Force numEpoch=1 for fair Train comparison (FedProx/legacy yamls still use 3).
    cfg_path = Path(cfg)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg
    aligned = CFG_DIR / f"time_{dataset}_{mid}_e1.yml"
    aligned.parent.mkdir(parents=True, exist_ok=True)
    cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_obj.setdefault("federated", {})
    cfg_obj["federated"]["numEpoch"] = 1
    aligned.write_text(yaml.safe_dump(cfg_obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(aligned),
        "--num-client", "10",
        "--num-rounds", "6",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", str(batch),
        "--client-workers", str(workers),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", desc,
        *extra,
    ]
    rc, wall = run_cmd(cmd, log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = parse_log(text)
    ok = rc == 0 and stats["train_mean"] is not None
    return {
        "status": "ok" if ok else "fail",
        "returncode": rc,
        "wall_sec": round(wall, 1),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "batch": batch,
        **stats,
        "error": None if ok else (f"rc={rc}" if rc else "no_train_mean"),
    }


def estimate_minutes(datasets: list[str], have_ft: dict) -> list[tuple[str, int, float]]:
    """Rough minutes per dataset from discover wall clocks."""
    # per-job Acc minutes approx
    acc_min = {
        "PenDigits": 8.0,
        "Heartbeat": 55.0,
        "HandMovementDirection": 3.0,
        "PEMS-SF": 45.0,
        "UWaveGestureLibrary": 1.0,
        "RacketSports": 1.4,
        "Epilepsy": 1.3,
        "NATOPS": 1.5,
        "LSST": 12.0,
        "HAR": 28.0,  # blend K10/K50
        "SelfRegulationSCP1": 40.0,
        "FaceDetection": 65.0,
    }
    time_min = {
        "PenDigits": 2.0,
        "Heartbeat": 12.0,
        "HandMovementDirection": 0.5,
        "PEMS-SF": 15.0,
        "LSST": 2.5,
        "HAR": 4.0,
        "SelfRegulationSCP1": 12.0,
        "FaceDetection": 18.0,
        "UWaveGestureLibrary": 0.5,
        "RacketSports": 0.5,
        "Epilepsy": 0.5,
        "NATOPS": 0.5,
    }
    rows = []
    for ds in datasets:
        n_acc = len(needed_acc_jobs(ds, have_ft))
        n_time = len(needed_timing_jobs(ds))
        est = n_acc * acc_min.get(ds, 15.0) + n_time * time_min.get(ds, 2.0)
        rows.append((ds, n_acc + n_time, est))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="", help="comma list; empty=all fast-first")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--kinds", default="timing,acc", help="timing,acc")
    args = ap.parse_args()
    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets else list(DATASETS_FAST_FIRST)
    )
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    have_ft = _discover_have_ft()
    est = estimate_minutes(datasets, have_ft)
    total = sum(e for _, _, e in est)
    print("===== ESTIMATE (rough, single-GPU serial) =====", flush=True)
    for ds, n, minutes in est:
        print(f"  {ds:24s} jobs≈{n:3d}  ~{minutes/60:.1f} h ({minutes:.0f} min)", flush=True)
    print(f"  TOTAL ~{total/60:.1f} h ({total:.0f} min)", flush=True)
    if args.estimate_only:
        return

    done = set() if args.force else _load_done()
    for ds in datasets:
        print(f"\n######## DATASET {ds} ########", flush=True)
        if "timing" in kinds:
            for job in needed_timing_jobs(ds):
                key = (ds, "timing", job["method_id"])
                if key in done:
                    print(f"SKIP timing {ds}/{job['method_id']}", flush=True)
                    continue
                print(f"RUN timing {ds}/{job['method_id']} ({job['why']})", flush=True)
                rec = {
                    "ts": _now(), "dataset": ds, "kind": "timing",
                    "method_id": job["method_id"], "why": job["why"],
                }
                try:
                    rec.update(run_timing_job(ds, job))
                except Exception as e:
                    rec.update({"status": "fail", "error": f"{type(e).__name__}:{e}"})
                _append(rec)
                if rec.get("status") == "ok":
                    done.add(key)
                print(
                    f"DONE timing {ds}/{job['method_id']} status={rec.get('status')} "
                    f"train={rec.get('train_mean')} wall={rec.get('wall_sec')}s",
                    flush=True,
                )
        if "acc" in kinds:
            for job in needed_acc_jobs(ds, have_ft):
                key = (ds, "acc", job["method_id"])
                if key in done:
                    print(f"SKIP acc {ds}/{job['method_id']}", flush=True)
                    continue
                print(f"RUN acc {ds}/{job['method_id']} k={job['k']} ({job['why']})", flush=True)
                rec = {
                    "ts": _now(), "dataset": ds, "kind": "acc",
                    "method_id": job["method_id"], "why": job["why"],
                }
                try:
                    rec.update(run_acc_job(ds, job))
                except Exception as e:
                    rec.update({"status": "fail", "error": f"{type(e).__name__}:{e}"})
                _append(rec)
                if rec.get("status") == "ok":
                    done.add(key)
                print(
                    f"DONE acc {ds}/{job['method_id']} status={rec.get('status')} "
                    f"svm={rec.get('svm_last')} ft={rec.get('ft1p_mean')} "
                    f"wall={rec.get('wall_sec')}s",
                    flush=True,
                )
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
