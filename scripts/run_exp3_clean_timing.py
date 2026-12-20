# -*- coding: utf-8 -*-
"""Serial aligned re-measure of Train (s/r) + peak GPU for Exp3 Table-5.

Protocol:
  K=10, 6 rounds, workers=1, α=0.1, seed=42, skip mid-eval,
  **numEpoch=1 for ALL methods** (fixes FedAvg/FedProx legacy configs with 3).
  One job at a time; torch.cuda.empty_cache between jobs.

Outputs under result/exp3_align_timing/
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT = ROOT / "result" / "exp3_align_timing"
LOG_DIR = OUT / "logs"
CFG_DIR = OUT / "configs"
STATUS = OUT / "status.jsonl"
SUMMARY = OUT / "summary.json"
PLAN_ROOT = ROOT / "result" / "discovery_plans"

DATASETS = [
    "UWaveGestureLibrary",
    "Epilepsy",
    "LSST",
    "SelfRegulationSCP1",
    "HandMovementDirection",
]
SPREAD_RHO = (0.00, 0.25, 0.50, 0.75, 0.875)
BASELINES = ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl")

ALGO = {
    "fedavg": "fedavg",
    "fedprox": "fedprox",
    "fedbyol": "byol",
    "fedu2": "fedu2",
    "orchestra": "orchestra",
    "fedcsl": "fedcsl",
}
# Source yamls; all rewritten with numEpoch=1 before launch.
BASE_CFG = {
    "fedavg": "config/configUEA30FedAvg.yml",  # already epoch=1; matches FedCSL optim
    "fedprox": "config/configUEA30FedAvg.yml",  # clone + algo=fedprox
    "fedbyol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
    "orchestra": "config/configOrchestra.yml",
    "fedcsl": "config/configUEA30Hetero.yml",
}
LOW_MEM = {
    "LSST": {"batch": 32},
    "SelfRegulationSCP1": {"batch": 16},
    "UWaveGestureLibrary": {"batch": 32},
    "Epilepsy": {"batch": 32},
    # Match extra20r / prune Acc HMD runs.
    "HandMovementDirection": {"batch": 16},
}
_OFF_ALL = [
    "--disable-joint-cl", "--disable-joint-kd",
    "--disable-scale-cl", "--disable-scale-kd",
    "--disable-acf",
    "--loss-joint-weight", "0",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "0",
]

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
)
PEAK_RE = re.compile(
    r"\[round (\d+)\] GPU 显存峰值\(实测\): (.*?) \| 最大=(\d+)MB"
)

# Prior clean walls with FedAvg/Prox@3ep → align@1ep roughly cuts those; others similar.
EST_MIN = {
    "UWaveGestureLibrary": 0.55,
    "Epilepsy": 0.55,
    "LSST": 1.1,
    "SelfRegulationSCP1": 1.0,
    "HandMovementDirection": 0.7,
}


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


def write_aligned_cfg(src_rel: str, mid: str, dataset: str) -> Path:
    """Copy source yaml, force numEpoch=1 and algo for this method."""
    src = yaml.safe_load((ROOT / src_rel).read_text(encoding="utf-8"))
    src.setdefault("federated", {})
    src["federated"]["numEpoch"] = 1
    src["federated"]["numClient"] = 10
    src["federated"]["numRound"] = 6
    src["federated"]["dirichlet_alpha"] = 0.1
    src["algo"] = ALGO.get(mid, mid if not mid.startswith("sax") else "spilter")
    src["dataset"] = dataset
    if mid in {"fedavg", "fedprox"}:
        abl = src.setdefault("ablation", {})
        for k in (
            "UseJointKD", "UseJointCL", "UseScaleKD", "UseScaleCL",
            "UseACF", "UseProdictor", "UseMTLHomo", "UseDistribution",
        ):
            abl[k] = False
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    out = CFG_DIR / f"{dataset}_{mid}_e1.yml"
    out.write_text(yaml.safe_dump(src, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def all_jobs() -> list[dict]:
    jobs = []
    for ds in DATASETS:
        for mid in BASELINES:
            jobs.append({"dataset": ds, "method_id": mid})
        for rho in SPREAD_RHO:
            jobs.append({"dataset": ds, "method_id": _spread_id(rho), "rho": rho})
    return jobs


def parse_log(text: str) -> dict:
    trains = []
    for m in TIMING_RE.finditer(text):
        r = int(m.group("round"))
        if r >= 1:
            trains.append(float(m.group("train")))
    peaks = []
    client_means = []
    for m in PEAK_RE.finditer(text):
        if int(m.group(1)) < 1:
            continue
        peaks.append(int(m.group(3)))
        clients = [int(x) for x in re.findall(r"c\d+:(\d+)MB", m.group(2))]
        if clients:
            client_means.append(statistics.mean(clients))
    # also capture declared local epochs if present
    em = re.search(r"local train epochs:\s*(\d+)", text)
    return {
        "train_mean": statistics.mean(trains) if trains else None,
        "train_n": len(trains),
        "peak_max_mean": statistics.mean(peaks) if peaks else None,
        "peak_client_mean": statistics.mean(client_means) if client_means else None,
        "peak_n": len(peaks),
        "num_epoch_logged": int(em.group(1)) if em else None,
    }


def empty_cuda() -> None:
    code = (
        "import gc\n"
        "try:\n"
        " import torch\n"
        " gc.collect()\n"
        " if torch.cuda.is_available():\n"
        "  torch.cuda.empty_cache()\n"
        "  torch.cuda.ipc_collect()\n"
        "  torch.cuda.synchronize()\n"
        " print('cuda_ok', torch.cuda.memory_allocated()/1024/1024)\n"
        "except Exception as e:\n"
        " print('cuda_skip', e)\n"
    )
    subprocess.run([PY, "-c", code], cwd=str(ROOT), check=False)


def run_job(job: dict) -> dict:
    dataset = job["dataset"]
    mid = job["method_id"]
    rho = job.get("rho")
    batch = LOW_MEM.get(dataset, {}).get("batch", 32)
    desc = f"align6_time_{dataset}_{mid}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if mid.startswith("sax_spread"):
        ensure_plans(dataset)
        csv = plan_csv(dataset, float(rho))
        if not csv.is_file():
            return {"status": "fail", "error": f"missing_plan:{csv}"}
        cfg_path = write_aligned_cfg("config/configUEA30Hetero.yml", mid, dataset)
        extra = [
            "--algo", "spilter",
            "--capacity-csv", str(csv),
            "--capacity-eval", "union",
            "--spilter-top-m", "4",
        ]
    elif mid == "fedcsl":
        cfg_path = write_aligned_cfg(BASE_CFG["fedcsl"], mid, dataset)
        extra = ["--algo", "fedcsl"]
    else:
        cfg_path = write_aligned_cfg(BASE_CFG[mid], mid, dataset)
        extra = ["--algo", ALGO[mid], *_OFF_ALL]

    # sanity: refuse to run if written cfg is not epoch=1
    check = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if int(check["federated"]["numEpoch"]) != 1:
        return {"status": "fail", "error": f"numEpoch!=1 in {cfg_path}"}

    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(cfg_path),
        "--num-client", "10",
        "--num-rounds", "6",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", str(batch),
        "--client-workers", "1",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", desc,
        *extra,
    ]
    empty_cuda()
    t0 = time.perf_counter()
    print("===== " + " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=False
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stats = parse_log(text)
    ok = (
        proc.returncode == 0
        and stats["train_mean"] is not None
        and (stats.get("num_epoch_logged") in (None, 1))
    )
    return {
        "status": "ok" if ok else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "cfg": str(cfg_path.relative_to(ROOT)).replace("\\", "/"),
        "batch": batch,
        "num_epoch": 1,
        **stats,
        "error": None if ok else (
            f"rc={proc.returncode}" if proc.returncode else "no_train_mean_or_bad_epoch"
        ),
    }


def _append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_done() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("num_epoch", 1) == 1:
            done.add((o["dataset"], o["method_id"]))
    return done


def build_summary() -> dict:
    latest: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") != "ok":
                continue
            latest[(o["dataset"], o["method_id"])] = o
    out: dict = {"datasets": {}, "protocol": {"num_epoch": 1, "rounds": 6, "workers": 1}}
    for ds in DATASETS:
        ref = latest.get((ds, "fedavg"))
        ref_peak = ref.get("peak_max_mean") if ref else None
        methods = {}
        for mid in list(BASELINES) + [_spread_id(r) for r in SPREAD_RHO]:
            rec = latest.get((ds, mid))
            if not rec:
                methods[mid] = None
                continue
            peak = rec.get("peak_max_mean")
            mem_vs_fedavg = None
            if ref_peak and peak is not None and ref_peak > 0:
                mem_vs_fedavg = float(peak) / float(ref_peak)
            methods[mid] = {
                "train_mean": rec.get("train_mean"),
                "peak_max_mean": peak,
                "peak_client_mean": rec.get("peak_client_mean"),
                "mem_vs_fedavg": mem_vs_fedavg,
                "wall_sec": rec.get("wall_sec"),
                "num_epoch": rec.get("num_epoch_logged") or rec.get("num_epoch"),
                "log": rec.get("log"),
            }
        out["datasets"][ds] = {
            "ref": "fedavg",
            "ref_peak": ref_peak,
            "methods": methods,
        }
    SUMMARY.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def estimate() -> None:
    jobs = all_jobs()
    total = 0.0
    print("===== ESTIMATE (serial, numEpoch=1 aligned; based on prior clean walls) =====")
    for ds in DATASETS:
        n = sum(1 for j in jobs if j["dataset"] == ds)
        m = n * EST_MIN[ds]
        total += m
        print(f"  {ds:24s} jobs={n:2d}  ~{m:.0f} min")
    print(f"  TOTAL jobs={len(jobs)}  ~{total:.0f} min (~{total/60:.1f} h)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", default="", help="comma subset")
    args = ap.parse_args()
    estimate()
    if args.estimate_only:
        return

    wanted = (
        {d.strip() for d in args.datasets.split(",") if d.strip()}
        if args.datasets
        else set(DATASETS)
    )
    jobs = [j for j in all_jobs() if j["dataset"] in wanted]
    done = set() if args.force else _load_done()
    if args.force and STATUS.is_file():
        STATUS.write_text("", encoding="utf-8")
        done = set()
    print(
        f"\n===== START aligned timing n={len(jobs)} force={args.force} "
        f"numEpoch=1 =====",
        flush=True,
    )
    for i, job in enumerate(jobs, 1):
        key = (job["dataset"], job["method_id"])
        if key in done:
            print(f"[{i}/{len(jobs)}] SKIP {key[0]}/{key[1]}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] RUN {key[0]}/{key[1]}", flush=True)
        rec = {
            "ts": _now(),
            "dataset": job["dataset"],
            "method_id": job["method_id"],
            "rho": job.get("rho"),
        }
        try:
            rec.update(run_job(job))
        except Exception as e:
            rec.update({"status": "fail", "error": repr(e)})
        _append(rec)
        print(
            f"  -> {rec['status']} epoch={rec.get('num_epoch_logged') or rec.get('num_epoch')} "
            f"train={rec.get('train_mean')} peak={rec.get('peak_max_mean')} "
            f"wall={rec.get('wall_sec')}s",
            flush=True,
        )
    summary = build_summary()
    print("\n===== SUMMARY written", SUMMARY, flush=True)
    for ds, block in summary["datasets"].items():
        print(f"---- {ds} ref_peak={block.get('ref_peak')}")
        for mid, m in (block.get("methods") or {}).items():
            if not m:
                print(f"  {mid}: MISSING")
                continue
            ratio = m.get("mem_vs_fedavg")
            mem_s = f"{100*ratio:.1f}%" if ratio is not None else "—"
            tr = m.get("train_mean")
            print(
                f"  {mid:18s} e={m.get('num_epoch')} train={tr:.3f}s  "
                f"peak={m.get('peak_max_mean')}  Mem={mem_s}"
                if tr is not None
                else f"  {mid}: incomplete"
            )


if __name__ == "__main__":
    main()
