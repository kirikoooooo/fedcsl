# -*- coding: utf-8 -*-
"""FedCSL 损失模块 + 外部基线训练时间消融（基线 FedAvg）。

协议（与显存/微基准对齐）：
  HAR, K=10, α=0.1, seed=42, batch=32, 1 local epoch
  --client-workers 1（串行，避免并发争用污染计时）
  --eval-every-n-rounds 10000（跳过中途 SVM，只看 train_stage）
  默认 6 轮：统计 round>=1 的 train 均值

指标：解析日志 `[round N] timing train=...s`，报告相对 FedAvg 的倍数。

用法:
  python scripts/run_loss_timing_ablation.py
  python scripts/run_loss_timing_ablation.py --arms fedbyol,fedu2,orchestra,fedprox
  python scripts/run_loss_timing_ablation.py --skip-run --merge-existing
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
OUT_DIR = ROOT / "task_logs" / "loss_timing_ablation"
DATA_MD = ROOT / "data" / "loss_timing_ablation_HAR.md"
DATA_JSON = ROOT / "data" / "loss_timing_ablation_HAR.json"
DEFAULT_CONFIG = "config/configHARScaleBest.yml"

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s.*?"
    r"eval=(?P<eval>[-+0-9.eE]+)s.*?total=(?P<total>[-+0-9.eE]+)s"
)
CLIENT_TIME_RE = re.compile(
    r"\[client-time\]\s+round=(?P<round>\d+)\s+(?P<body>.+)$"
)
CLIENT_ONE_RE = re.compile(r"c(\d+):([0-9.]+)s")

# 关闭全部 FedCSL 教师/尺度/周期项；保留 local InfoNCE + CCA/SDL（走同一 train 路径）
_OFF_ALL = [
    "--disable-joint-cl", "--disable-joint-kd",
    "--disable-scale-cl", "--disable-scale-kd",
    "--disable-acf",
    "--loss-joint-weight", "0",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "0",
]

ARMS = {
    # ---- 外部基线（论文对照）----
    "fedavg": {
        "desc": "FedAvg baseline (local InfoNCE + structure, no teacher)",
        "group": "baseline",
        "extra": ["--algo", "fedavg", *_OFF_ALL],
    },
    "fedprox": {
        "desc": "FedProx (local InfoNCE + structure + proximal)",
        "group": "baseline",
        "extra": ["--algo", "fedprox", *_OFF_ALL],
    },
    "fedbyol": {
        "desc": "FedBYOL (twin online+target, ssl_runner)",
        "group": "baseline",
        "config": "config/configBYOL.yml",
        "extra": ["--algo", "byol"],
    },
    "fedu2": {
        "desc": "FedU2 (BYOL-like + FUR-UOT, ssl_runner)",
        "group": "baseline",
        "config": "config/configFedU2.yml",
        "extra": ["--algo", "fedu2"],
    },
    "orchestra": {
        "desc": "Orchestra (twin + clustering memory, ssl_runner)",
        "group": "baseline",
        "config": "config/configOrchestra.yml",
        "extra": ["--algo", "orchestra"],
    },
    "spilter_m4": {
        "desc": "Spilter top-m=4 (stitched selected scales)",
        "group": "baseline",
        "config": "config/configSpilter.yml",
        "extra": ["--algo", "spilter", "--spilter-top-m", "4"],
    },
    # ---- FedCSL 损失消融 ----
    "base": {
        "desc": "FedCSL path, base+structure only (no teacher/scale/ACF)",
        "group": "ablation",
        "extra": ["--algo", "fedcsl", *_OFF_ALL],
    },
    "acf_only": {
        "desc": "base + ACF period_score",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl", "--disable-joint-kd",
            "--disable-scale-cl", "--disable-scale-kd",
            "--loss-joint-weight", "0",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
        ],
    },
    "joint_cl": {
        "desc": "base + JointCL only (teacher forward)",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-kd",
            "--disable-scale-cl", "--disable-scale-kd", "--disable-acf",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
        ],
    },
    "joint_kd": {
        "desc": "base + JointKD only (teacher forward)",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl",
            "--disable-scale-cl", "--disable-scale-kd", "--disable-acf",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
        ],
    },
    "joint_all": {
        "desc": "base + JointCL + JointKD",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-scale-cl", "--disable-scale-kd", "--disable-acf",
            "--loss-scale-local-weight", "0",
            "--loss-scale-global-weight", "0",
        ],
    },
    "scale_local": {
        "desc": "base + per-scale local InfoNCE (no teacher)",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl", "--disable-joint-kd",
            "--disable-scale-cl", "--disable-scale-kd", "--disable-acf",
            "--loss-joint-weight", "0",
            "--loss-scale-global-weight", "0",
        ],
    },
    "scale_cl": {
        "desc": "base + ScaleCL only (teacher + scale global CL)",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl", "--disable-joint-kd",
            "--disable-scale-kd", "--disable-acf",
            "--loss-joint-weight", "0",
            "--loss-scale-local-weight", "0",
        ],
    },
    "scale_kd": {
        "desc": "base + ScaleKD only (teacher + scale global KD)",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl", "--disable-joint-kd",
            "--disable-scale-cl", "--disable-acf",
            "--loss-joint-weight", "0",
            "--loss-scale-local-weight", "0",
        ],
    },
    "scale_all": {
        "desc": "base + scale-local + ScaleCL + ScaleKD",
        "group": "ablation",
        "extra": [
            "--algo", "fedcsl",
            "--disable-joint-cl", "--disable-joint-kd", "--disable-acf",
            "--loss-joint-weight", "0",
        ],
    },
    "full_no_acf": {
        "desc": "Full FedCSL losses without ACF",
        "group": "ablation",
        "extra": ["--algo", "fedcsl", "--disable-acf"],
    },
    "full": {
        "desc": "Full FedCSL (ScaleBest + ACF)",
        "group": "ablation",
        "extra": ["--algo", "fedcsl"],
    },
}

ARM_ORDER = [
    # baselines first
    "fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "spilter_m4",
    # FedCSL ablations
    "base", "acf_only",
    "joint_cl", "joint_kd", "joint_all",
    "scale_local", "scale_cl", "scale_kd", "scale_all",
    "full_no_acf", "full",
]

# 仅跑外部基线补齐时的默认臂（复用已有 FedCSL 消融日志）
BASELINE_ARMS = ["fedprox", "fedbyol", "fedu2", "orchestra", "spilter_m4"]


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    timings = {}
    client_sums = {}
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
    totals = [parsed["timings"][r]["total_sec"] for r in rounds]
    client_max = [
        parsed["client_sums"][r]["max_sec"]
        for r in rounds if r in parsed["client_sums"]
    ]
    client_sum = [
        parsed["client_sums"][r]["sum_sec"]
        for r in rounds if r in parsed["client_sums"]
    ]
    out = {
        "n": len(rounds),
        "rounds": rounds,
        "train_mean": statistics.mean(trains),
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
        "train_min": min(trains),
        "train_max": max(trains),
        "total_mean": statistics.mean(totals),
    }
    if client_max:
        out["client_max_mean"] = statistics.mean(client_max)
        out["client_sum_mean"] = statistics.mean(client_sum)
    return out


def run_arm(name: str, rounds: int, seed: int) -> Path:
    meta = ARMS[name]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / f"timing_{name}_r{rounds}.log"
    cfg = meta.get("config", DEFAULT_CONFIG)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "HAR",
        "--config", cfg,
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", str(seed),
        "--batch-size", "32",
        "--client-workers", "1",
        "--server-gpu", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"loss_time_{name}",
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
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    wall = time.perf_counter() - t0
    print(f"===== END {name} status={proc.returncode} wall={wall:.1f}s log={log} =====", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"arm {name} failed with code {proc.returncode}; see {log}")
    return log


def _row(name: str, r: dict, base_train) -> str:
    if r.get("n", 0) == 0:
        return f"| {name} | - | - | - | 0 | {ARMS[name]['desc']} |"
    ratio = (r["train_mean"] / base_train) if base_train else float("nan")
    cmax = r.get("client_max_mean")
    cmax_s = f"{cmax:.2f}" if cmax is not None else "-"
    return (
        f"| {name} | {r['train_mean']:.2f} ± {r['train_std']:.2f} | "
        f"{ratio:.2f}× | {cmax_s} | {r['n']} | {ARMS[name]['desc']} |"
    )


def to_markdown(results: dict, baseline: str = "fedavg") -> str:
    base_train = results.get(baseline, {}).get("train_mean")
    lines = [
        "# HAR 训练时间消融（FedCSL 损失 + 外部基线）",
        "",
        f"- 协议：HAR / K=10 / α=0.1 / seed=42 / batch=32 / client-workers=1 / 跳过中途 SVM",
        f"- 统计：round≥1 的 `timing train=` 均值；倍数相对 `{baseline}`",
        f"- FedCSL 门控：教师前向仅在 Joint/Scale 全局损失开启时执行；scale-local 权重为 0 时跳过",
        f"- SSL 基线（BYOL/FedU2/Orchestra）：`ssl_runner` 的 train 段含顺序本地训练+聚合（Orchestra 还含 server clustering）",
        "",
        "## 外部基线",
        "",
        "| arm | train_mean ± std (s) | × vs fedavg | client_max_mean (s) | n | note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in ARM_ORDER:
        if name not in results or ARMS[name]["group"] != "baseline":
            continue
        lines.append(_row(name, results[name], base_train))
    lines += [
        "",
        "## FedCSL 损失消融",
        "",
        "| arm | train_mean ± std (s) | × vs fedavg | client_max_mean (s) | n | note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in ARM_ORDER:
        if name not in results or ARMS[name]["group"] != "ablation":
            continue
        lines.append(_row(name, results[name], base_train))
    lines.append("")
    return "\n".join(lines)


def load_existing_results(rounds: int) -> tuple[dict, dict]:
    results, logs = {}, {}
    if DATA_JSON.exists():
        try:
            old = json.loads(DATA_JSON.read_text(encoding="utf-8"))
            for name, row in (old.get("results") or {}).items():
                if name in ARMS:
                    results[name] = row
            for name, path in (old.get("logs") or {}).items():
                logs[name] = path
        except Exception as e:
            print(f"[warn] failed to load {DATA_JSON}: {e}", flush=True)
    for name in ARM_ORDER:
        log = OUT_DIR / f"timing_{name}_r{rounds}.log"
        if log.exists() and (name not in results or results[name].get("n", 0) == 0):
            row = summarize(parse_log(log))
            row["desc"] = ARMS[name]["desc"]
            row["log"] = str(log)
            results[name] = row
            logs[name] = str(log)
    return results, logs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--arms",
        default=",".join(BASELINE_ARMS),
        help="Comma-separated arm names (default: external baselines only)",
    )
    ap.add_argument("--skip-run", action="store_true", help="Only aggregate existing logs")
    ap.add_argument(
        "--merge-existing",
        action="store_true",
        default=True,
        help="Merge with prior results/logs (default on)",
    )
    ap.add_argument("--no-merge-existing", action="store_false", dest="merge_existing")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a}; choose from {list(ARMS)}")

    results, logs = ({}, {})
    if args.merge_existing:
        results, logs = load_existing_results(args.rounds)

    if not args.skip_run:
        for name in arms:
            log = run_arm(name, args.rounds, args.seed)
            logs[name] = str(log)
            results[name] = summarize(parse_log(log))
            results[name]["desc"] = ARMS[name]["desc"]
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
            results[name]["log"] = str(log)

    payload = {
        "protocol": {
            "dataset": "HAR",
            "num_clients": 10,
            "alpha": 0.1,
            "seed": args.seed,
            "rounds": args.rounds,
            "client_workers": 1,
            "eval": "skipped",
            "default_config": DEFAULT_CONFIG,
        },
        "results": results,
        "logs": logs,
    }
    DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATA_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(results)
    DATA_MD.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"wrote {DATA_MD}", flush=True)
    print(f"wrote {DATA_JSON}", flush=True)


if __name__ == "__main__":
    main()
