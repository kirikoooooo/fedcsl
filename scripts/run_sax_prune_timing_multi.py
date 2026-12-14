# -*- coding: utf-8 -*-
"""多数据集 SAX spread 剪枝稳定轮计时（优化后 active-slot）。

默认数据集（有完整 spread 计划、偏快优先）：
  RacketSports, NATOPS, Epilepsy, UWaveGestureLibrary, HAR

每数据集臂：fedcsl_full + spread_r{00,25,50,75,875}
协议：K=10 / α=0.1 / seed=42 / workers=1 / 6 轮 / 跳过中途 SVM

结果：data/sax_prune_timing_multi.md（每完成一格刷新）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT_DIR = ROOT / "task_logs" / "sax_prune_timing_multi"
DATA_MD = ROOT / "data" / "sax_prune_timing_multi.md"
DATA_JSON = ROOT / "data" / "sax_prune_timing_multi.json"
DOC = ROOT / "docs" / "sax_prune_timing_multi.md"

DEFAULT_DATASETS = [
    "RacketSports",
    "NATOPS",
    "Epilepsy",
    "UWaveGestureLibrary",
    "HAR",
]

SPREADS = [
    ("spread_r00", "spread_r00.csv", 0.00),
    ("spread_r25", "spread_r25.csv", 0.25),
    ("spread_r50", "spread_r50.csv", 0.50),
    ("spread_r75", "spread_r75.csv", 0.75),
    ("spread_r875", "spread_r875.csv", 0.875),
]

LOW_MEM = {
    "HAR": 32,
    "FaceDetection": 16,
    "Heartbeat": 8,
    "DuckDuckGeese": 4,
}

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
)
CLIENT_TIME_RE = re.compile(r"\[client-time\]\s+round=(?P<round>\d+)\s+(?P<body>.+)$")
CLIENT_ONE_RE = re.compile(r"c(\d+):([0-9.]+)s")


def plan_dir(dataset: str) -> Path:
    return ROOT / "result" / "discovery_plans" / f"{dataset}_K10_alpha0.1" / "sax"


def config_for(dataset: str) -> str:
    if dataset == "HAR":
        return "config/configHARScaleBest.yml"
    return "config/configUEA30Hetero.yml"


def mean_slots(csv_path: Path) -> float | None:
    if not csv_path.is_file():
        return None
    rows = []
    for i, line in enumerate(csv_path.read_text(encoding="utf-8").splitlines()):
        if i == 0 or not line.strip():
            continue
        vals = [int(float(x)) for x in line.split(",")[1:]]
        rows.append(sum(vals))
    return statistics.mean(rows) if rows else None


def parse_log(path: Path) -> dict:
    trains, client_max = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TIMING_RE.search(line)
        if m and int(m.group("round")) >= 1:
            trains.append(float(m.group("train")))
        m = CLIENT_TIME_RE.search(line)
        if m and int(m.group("round")) >= 1:
            vals = [float(x) for _, x in CLIENT_ONE_RE.findall(m.group("body"))]
            if vals:
                client_max.append(max(vals))
    return {
        "train_mean": statistics.mean(trains) if trains else None,
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
        "n_stable": len(trains),
        "client_max_mean": statistics.mean(client_max) if client_max else None,
    }


def arm_list(dataset: str) -> list[dict]:
    pdir = plan_dir(dataset)
    arms = [{
        "arm": "fedcsl_full",
        "rho": None,
        "csv": None,
        "extra": ["--algo", "fedcsl"],
    }]
    for arm_id, csv_name, rho in SPREADS:
        csv_path = pdir / csv_name
        arms.append({
            "arm": arm_id,
            "rho": rho,
            "csv": csv_path,
            "extra": [
                "--algo", "spilter",
                "--capacity-csv", str(csv_path),
                "--capacity-eval", "union",
                "--spilter-top-m", "4",
            ],
        })
    return arms


def write_outputs(datasets: list[str], results: list[dict], note: str = "") -> None:
    by = {(r["dataset"], r["arm"]): r for r in results}
    arm_ids = ["fedcsl_full"] + [a for a, *_ in SPREADS]
    total = len(datasets) * len(arm_ids)
    ok = sum(1 for r in results if r.get("status") == "ok")
    fail = sum(1 for r in results if r.get("status") == "fail")
    pending = total - ok - fail

    lines = [
        "# 多数据集 SAX spread 剪枝稳定轮计时（active-slot）",
        "",
        f"- 更新：{datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}",
        "- 协议：K=10 / α=0.1 / seed=42 / workers=1 / 6 轮 / 跳过中途 SVM",
        "- 优化：`FEDCSL_CAPACITY_SLOT_COMPUTE=active`",
        "- 臂：fedcsl_full + Spilter+capacity spread ρ∈{0,0.25,0.50,0.75,0.875}",
        f"- 进度：ok {ok} / fail {fail} / pending {pending}（共 {total}）",
    ]
    if note:
        lines.append(f"- 备注：{note}")

    lines += ["", "## train_mean（s）", "",
              "| dataset | " + " | ".join(arm_ids) + " |",
              "|---|" + "|".join(["---:"] * len(arm_ids)) + "|"]
    for ds in datasets:
        cells = []
        for arm in arm_ids:
            r = by.get((ds, arm))
            if r is None:
                cells.append("-")
            elif r.get("status") == "ok":
                cells.append(f"{r['train_mean']:.2f}")
            else:
                cells.append("fail")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")

    # 相对同数据集 fedcsl_full
    lines += ["", "## × vs 同数据集 fedcsl_full", "",
              "| dataset | " + " | ".join(arm_ids) + " |",
              "|---|" + "|".join(["---:"] * len(arm_ids)) + "|"]
    for ds in datasets:
        base = by.get((ds, "fedcsl_full"))
        bm = base["train_mean"] if base and base.get("status") == "ok" else None
        cells = []
        for arm in arm_ids:
            r = by.get((ds, arm))
            if r is None or r.get("status") != "ok" or not bm:
                cells.append("-")
            else:
                cells.append(f"{r['train_mean'] / bm:.2f}×")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")

    lines += ["", "## 明细", "",
              "| dataset | arm | ρ | mean_slots | batch | train_mean±std | client_max | wall | status |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for ds in datasets:
        for arm in arm_list(ds):
            r = by.get((ds, arm["arm"]))
            if r is None:
                continue
            rho = "-" if arm["rho"] is None else f"{arm['rho']}"
            ms = "-" if r.get("mean_slots") is None else f"{r['mean_slots']:.1f}"
            if r.get("status") == "ok":
                cm = "-" if r.get("client_max_mean") is None else f"{r['client_max_mean']:.2f}"
                lines.append(
                    f"| {ds} | {arm['arm']} | {rho} | {ms} | {r.get('batch')} | "
                    f"{r['train_mean']:.2f}±{r.get('train_std', 0):.2f} | {cm} | "
                    f"{r.get('wall_sec', 0):.1f} | ok |"
                )
            else:
                lines.append(
                    f"| {ds} | {arm['arm']} | {rho} | {ms} | {r.get('batch')} | - | - | "
                    f"{r.get('wall_sec', 0):.1f} | fail:{r.get('error', '')[:40]} |"
                )
    lines.append("")
    DATA_MD.write_text("\n".join(lines), encoding="utf-8")
    DOC.write_text(
        "# 多数据集 SAX prune 计时\n\n"
        "驱动：`scripts/run_sax_prune_timing_multi.py`\n"
        "结果：`data/sax_prune_timing_multi.md`\n",
        encoding="utf-8",
    )
    DATA_JSON.write_text(
        json.dumps(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "datasets": datasets,
                "results": results,
                "progress": {"ok": ok, "fail": fail, "pending": pending, "total": total},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[update] ok={ok} fail={fail} pending={pending}/{total}", flush=True)


def run_one(dataset: str, arm: dict, rounds: int, seed: int, batch: int) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / f"{dataset}_{arm['arm']}_r{rounds}.log"
    if arm["csv"] is not None and not Path(arm["csv"]).is_file():
        return {
            "dataset": dataset, "arm": arm["arm"], "status": "fail",
            "batch": batch, "wall_sec": 0.0, "error": f"missing_csv:{arm['csv']}",
            "mean_slots": None, "rho": arm["rho"],
        }
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", config_for(dataset),
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", str(seed),
        "--batch-size", str(batch),
        "--client-workers", "1",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"sax_prune_timing_{dataset}_{arm['arm']}",
        *arm["extra"],
    ]
    print(f"===== START {dataset}/{arm['arm']} batch={batch} =====", flush=True)
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# {dataset} {arm['arm']}\n")
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    ms = mean_slots(Path(arm["csv"])) if arm["csv"] else None
    if proc.returncode != 0:
        return {
            "dataset": dataset, "arm": arm["arm"], "status": "fail", "batch": batch,
            "wall_sec": wall, "error": f"rc={proc.returncode}", "log": str(log),
            "mean_slots": ms, "rho": arm["rho"],
        }
    stats = parse_log(log)
    if stats["train_mean"] is None:
        return {
            "dataset": dataset, "arm": arm["arm"], "status": "fail", "batch": batch,
            "wall_sec": wall, "error": "no_stable_timing", "log": str(log),
            "mean_slots": ms, "rho": arm["rho"],
        }
    stats.update({
        "dataset": dataset, "arm": arm["arm"], "status": "ok", "batch": batch,
        "wall_sec": wall, "log": str(log), "mean_slots": ms, "rho": arm["rho"],
    })
    print(
        f"===== DONE {dataset}/{arm['arm']} train={stats['train_mean']:.2f}s "
        f"wall={wall:.1f}s slots={ms} =====",
        flush=True,
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    results = []
    if args.resume and DATA_JSON.exists():
        prev = json.loads(DATA_JSON.read_text(encoding="utf-8"))
        results = [r for r in prev.get("results", []) if r.get("status") == "ok"]
        print(f"resume keep {len(results)}", flush=True)

    write_outputs(datasets, results, note="queued")
    done = {(r["dataset"], r["arm"]) for r in results if r.get("status") == "ok"}

    for ds in datasets:
        for arm in arm_list(ds):
            if (ds, arm["arm"]) in done:
                print(f"SKIP {ds}/{arm['arm']}", flush=True)
                continue
            batch = LOW_MEM.get(ds, 32)
            r = run_one(ds, arm, args.rounds, args.seed, batch)
            results.append(r)
            if r.get("status") == "ok":
                done.add((ds, arm["arm"]))
            write_outputs(datasets, results)

    write_outputs(datasets, results, note="finished")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
