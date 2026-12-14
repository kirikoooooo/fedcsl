# -*- coding: utf-8 -*-
"""SAX prune 剪枝比例集合的训练时间测试（HAR）。

ρ 集合对齐 export_discovery_plans 的 spread：
  r00 / r25 / r50 / r75 / r875
另加 fedcsl_full（无 capacity）作对照。

协议同 loss_timing_ablation：
  HAR, K=10, α=0.1, seed=42, batch=32, client-workers=1
  6 轮，跳过中途 SVM；统计 round≥1 的 timing train=

用法:
  python scripts/run_sax_prune_timing.py
  python scripts/run_sax_prune_timing.py --arms sax_spread_r50,sax_spread_r75
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT_DIR = ROOT / "task_logs" / "sax_prune_timing"
DATA_MD = ROOT / "data" / "sax_prune_timing_HAR.md"
DATA_JSON = ROOT / "data" / "sax_prune_timing_HAR.json"
PLAN_DIR = ROOT / "result" / "discovery_plans" / "HAR_K10_alpha0.1" / "sax"
DEFAULT_CONFIG = "config/configHARScaleBest.yml"

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s.*?"
    r"eval=(?P<eval>[-+0-9.eE]+)s.*?total=(?P<total>[-+0-9.eE]+)s"
)
CLIENT_TIME_RE = re.compile(
    r"\[client-time\]\s+round=(?P<round>\d+)\s+(?P<body>.+)$"
)
CLIENT_ONE_RE = re.compile(r"c(\d+):([0-9.]+)s")

# ρ = XX/100；预算 B ≈ (1-ρ)*320
SPREAD_RATIOS = [
    ("sax_spread_r00", "spread_r00.csv", 0.00, "ρ=0（全槽 ≈320）"),
    ("sax_spread_r25", "spread_r25.csv", 0.25, "ρ=0.25（约 75% 槽）"),
    ("sax_spread_r50", "spread_r50.csv", 0.50, "ρ=0.50（约 50% 槽）"),
    ("sax_spread_r75", "spread_r75.csv", 0.75, "ρ=0.75（约 25% 槽）"),
    ("sax_spread_r875", "spread_r875.csv", 0.875, "ρ=0.875（约 12.5% 槽）"),
]

ARMS = {
    "fedcsl_full": {
        "desc": "Full FedCSL, no capacity prune",
        "rho": None,
        "csv": None,
        "extra": ["--algo", "fedcsl"],
    },
}
for arm_id, csv_name, rho, note in SPREAD_RATIOS:
    ARMS[arm_id] = {
        "desc": f"SAX spread {note}",
        "rho": rho,
        "csv": PLAN_DIR / csv_name,
        "extra": [
            "--algo", "spilter",
            "--capacity-csv", str(PLAN_DIR / csv_name),
            "--capacity-eval", "union",
            "--spilter-top-m", "4",
        ],
    }

ARM_ORDER = ["fedcsl_full"] + [a for a, *_ in SPREAD_RATIOS]


def mean_slots(csv_path: Path) -> float | None:
    if csv_path is None or not csv_path.is_file():
        return None
    rows = []
    for i, line in enumerate(csv_path.read_text(encoding="utf-8").splitlines()):
        if i == 0 or not line.strip():
            continue
        parts = line.split(",")
        # client_id, s0..s7
        vals = [int(float(x)) for x in parts[1:]]
        rows.append(sum(vals))
    return statistics.mean(rows) if rows else None


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    timings, client_sums = {}, {}
    for line in text.splitlines():
        m = TIMING_RE.search(line)
        if m:
            timings[int(m.group("round"))] = {
                "train_sec": float(m.group("train")),
                "eval_sec": float(m.group("eval")),
                "total_sec": float(m.group("total")),
            }
            continue
        m = CLIENT_TIME_RE.search(line.strip())
        if m:
            secs = [float(x) for _, x in CLIENT_ONE_RE.findall(m.group("body"))]
            if secs:
                client_sums[int(m.group("round"))] = {
                    "sum_sec": sum(secs),
                    "max_sec": max(secs),
                    "mean_sec": statistics.mean(secs),
                }
    return {"timings": timings, "client_sums": client_sums}


def summarize(parsed: dict, skip_round0: bool = True) -> dict:
    rounds = sorted(parsed["timings"])
    if skip_round0:
        rounds = [r for r in rounds if r >= 1]
    if not rounds:
        return {"n": 0}
    trains = [parsed["timings"][r]["train_sec"] for r in rounds]
    out = {
        "n": len(rounds),
        "rounds": rounds,
        "train_mean": statistics.mean(trains),
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
        "train_min": min(trains),
        "train_max": max(trains),
    }
    client_max = [
        parsed["client_sums"][r]["max_sec"]
        for r in rounds if r in parsed["client_sums"]
    ]
    if client_max:
        out["client_max_mean"] = statistics.mean(client_max)
    return out


def run_arm(name: str, rounds: int, seed: int) -> Path:
    meta = ARMS[name]
    if meta.get("csv") is not None and not Path(meta["csv"]).is_file():
        raise FileNotFoundError(meta["csv"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / f"timing_{name}_r{rounds}.log"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "HAR",
        "--config", DEFAULT_CONFIG,
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", str(seed),
        "--batch-size", "32",
        "--client-workers", "1",
        "--server-gpu", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"sax_prune_time_{name}",
        *meta["extra"],
    ]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    print(f"\n===== START {name} =====", flush=True)
    print(" ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# arm={name}\n# desc={meta['desc']}\n# cmd={' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    print(f"===== END {name} status={proc.returncode} wall={wall:.1f}s =====", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed rc={proc.returncode}; see {log}")
    return log


def to_markdown(results: dict) -> str:
    base = results.get("fedcsl_full", {}).get("train_mean")
    r00 = results.get("sax_spread_r00", {}).get("train_mean")
    lines = [
        "# HAR SAX prune 剪枝比例训练时间",
        "",
        "- 协议：HAR / K=10 / α=0.1 / seed=42 / batch=32 / client-workers=1 / 跳过中途 SVM",
        "- 容量：`result/discovery_plans/HAR_K10_alpha0.1/sax/spread_rXX.csv` + `--capacity-eval union`",
        "- 统计：round≥1 的 `timing train=`；×full 相对 `fedcsl_full`，×r00 相对同路径 `spread_r00`",
        "",
        "| arm | ρ | mean_slots | train_mean ± std (s) | × vs full | × vs r00 | n | note |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ARM_ORDER:
        if name not in results:
            continue
        r = results[name]
        meta = ARMS[name]
        rho = meta["rho"]
        rho_s = "-" if rho is None else f"{rho:g}"
        slots = mean_slots(meta["csv"]) if meta.get("csv") else None
        slots_s = "-" if slots is None else f"{slots:.1f}"
        if r.get("n", 0) == 0:
            lines.append(f"| {name} | {rho_s} | {slots_s} | - | - | - | 0 | {meta['desc']} |")
            continue
        x_full = (r["train_mean"] / base) if base else float("nan")
        x_r00 = (r["train_mean"] / r00) if r00 else float("nan")
        lines.append(
            f"| {name} | {rho_s} | {slots_s} | {r['train_mean']:.2f} ± {r['train_std']:.2f} | "
            f"{x_full:.2f}× | {x_r00:.2f}× | {r['n']} | {meta['desc']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default=",".join(ARM_ORDER))
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a}; choose from {list(ARMS)}")

    results, logs = {}, {}
    if not args.skip_run:
        for name in arms:
            log = run_arm(name, args.rounds, args.seed)
            logs[name] = str(log)
            results[name] = summarize(parse_log(log))
            results[name]["desc"] = ARMS[name]["desc"]
            results[name]["rho"] = ARMS[name]["rho"]
            results[name]["mean_slots"] = mean_slots(ARMS[name].get("csv"))
            results[name]["log"] = str(log)
    else:
        for name in arms:
            log = OUT_DIR / f"timing_{name}_r{args.rounds}.log"
            if not log.exists():
                print(f"[skip] missing {log}", flush=True)
                continue
            logs[name] = str(log)
            results[name] = summarize(parse_log(log))
            results[name]["desc"] = ARMS[name]["desc"]
            results[name]["rho"] = ARMS[name]["rho"]
            results[name]["mean_slots"] = mean_slots(ARMS[name].get("csv"))
            results[name]["log"] = str(log)

    payload = {
        "protocol": {
            "dataset": "HAR",
            "num_clients": 10,
            "alpha": 0.1,
            "seed": args.seed,
            "rounds": args.rounds,
            "client_workers": 1,
            "decode": "sax/spread_rXX",
            "config": DEFAULT_CONFIG,
        },
        "results": results,
        "logs": logs,
    }
    DATA_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(results)
    DATA_MD.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"wrote {DATA_MD}", flush=True)


if __name__ == "__main__":
    main()
