#!/usr/bin/env python3
"""Startup sweep: LSST 专项 × 6 方法 × {1,5,20,50,100,200} 轮测试精度。

Protocol:
  - dataset: LSST（论文 sensitive focus，14 类）
  - K=10, α=0.1, seed=42; Acc 1%/5%/100% = 线性探针 only（无 SVM）
  - 基线 FedAvg/FedProx/FedBYOL/FedU2/Orchestra: wd=0 momentum=0, CL/KD/ACF 全关
  - FedCSL 列统一 ScaleCL（scale_only，即论文表 +CSL+SCALA 口径）:
    configACF + ScaleCL（w_sg=2.0），JointCL 关，KD/ACF 关
  - 每个轮数独立训练；status 身份 = (dataset, method, rounds)，断点续跑
  - 2026-12-20 用户决定：原 5 数据集扫描停跑，只保留 LSST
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
OUT = ROOT / "result" / "startup_sweep"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
STRIP_DIR = OUT / "stripped"
SUMMARY = OUT / "summary.md"
DATA_MD = ROOT / "data" / "startup_sweep.md"

DATASETS = (
    "LSST",
)
METHODS = ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl_scalecl")
SHAPELET = {"fedavg", "fedprox", "fedcsl_scalecl"}
SSL = {"fedbyol", "fedu2", "orchestra"}
ROUNDS = (1, 5, 20, 50, 100, 200)
TAG = "startup"

CFG = {
    "fedavg": "config/configAVG_FT20.yml",
    "fedprox": "config/configFedProx.yml",
    "fedbyol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
    "orchestra": "config/configOrchestra.yml",
    "fedcsl_scalecl": "config/configACF.yml",
}
ALGO = {
    "fedavg": "fedavg",
    "fedprox": "fedprox",
    "fedbyol": "byol",
    "fedu2": "fedu2",
    "orchestra": "orchestra",
    "fedcsl_scalecl": "fedcsl",
}

K_BY_DS = {ds: 10 for ds in DATASETS}
LOW_MEM = {
    "LSST": {"workers": "3", "batch": "32"},
}

METHOD_LABEL = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedbyol": "FedBYOL",
    "fedu2": "FedU2",
    "orchestra": "Orchestra",
    "fedcsl_scalecl": "FedCSL+ScaleCL",
}

# 实测墙时粗估（秒/轮, 探针常量秒），用于启动前报时。
# LSST 20r: fedcsl ~281s / sax ~309s（prune_acc_best_setting）；200r: fedu2 6178s（compare_200r）。
EST_SEC = {
    ("LSST", "fedavg"): (13.0, 120),
    ("LSST", "fedprox"): (13.0, 120),
    ("LSST", "fedbyol"): (30.0, 150),
    ("LSST", "fedu2"): (30.0, 150),
    ("LSST", "orchestra"): (30.0, 150),
    ("LSST", "fedcsl_scalecl"): (14.0, 150),
}

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def done_keys() -> set[tuple[str, str, int]]:
    out: set[tuple[str, str, int]] = set()
    if not STATUS.is_file():
        return out
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft1p_mean") is not None:
            out.add((o["dataset"], o["method"], int(o["rounds"])))
    return out


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_ft(text: str) -> dict[float, tuple[float, float]]:
    out: dict[float, tuple[float, float]] = {}
    for m in FT_RE.finditer(text):
        out[round(float(m.group("pct")) / 100, 4)] = (
            float(m.group("mean")),
            float(m.group("std")),
        )
    return out


def mem(dataset: str) -> dict[str, str]:
    return LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})


def _common_env() -> dict:
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def _method_flags(method: str) -> list[str]:
    """基线 CL/KD/ACF 全关；FedCSL 列统一 ScaleCL（scale_only）。"""
    base = ["--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
            "--loss-scale-local-weight", "0"]
    if method == "fedcsl_scalecl":
        return base + [
            "--loss-scale-global-weight", "2.0",
            "--enable-scale-cl",
            "--disable-joint-cl", "--loss-joint-weight", "0",
        ]
    return base + [
        "--disable-scale-cl", "--loss-scale-global-weight", "0",
        "--disable-joint-cl", "--loss-joint-weight", "0",
    ]


def build_pretrain_cmd(dataset: str, method: str, rounds: int) -> list[str]:
    k = str(K_BY_DS[dataset])
    m = mem(dataset)
    desc = f"{TAG}_{dataset}_{method}_r{rounds}"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG[method],
        "--algo", ALGO[method],
        "--num-client", k,
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", m["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        # 不做 SVM：关掉末轮/周期下游 SVM
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--eval-skip-round0",
        "--description", desc,
        "--scale-memory-cache",
    ]
    cmd += _method_flags(method)
    if method in SHAPELET:
        cmd += [
            "--ft-ratios", "0.01,0.05,1.0",
            "--ft-seeds", "3",
            "--ft-val-split", "0.2",
        ]
    return cmd


def find_ckpt(dataset: str, desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def run_ssl_ft(dataset: str, method: str, rounds: int,
               stripped: Path) -> tuple[int, float, Path]:
    desc = f"{TAG}_{dataset}_{method}_r{rounds}_ft"
    log_path = LOG_DIR / f"{desc}.log"
    k = str(K_BY_DS[dataset])
    m = mem(dataset)
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", cfg,
        "--algo", "fedcsl",
        "--num-client", k,
        "--num-rounds", "0",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", m["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", m["workers"],
        "--load-state", str(stripped),
        "--ft-ratios", "0.01,0.05,1.0",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "0",
        "--description", desc,
        "--scale-memory-cache",
    ]
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=_common_env()
        )
    return proc.returncode, time.perf_counter() - t0, log_path


def run_one(dataset: str, method: str, rounds: int) -> dict:
    desc = f"{TAG}_{dataset}_{method}_r{rounds}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)

    cmd = build_pretrain_cmd(dataset, method, rounds)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=_common_env()
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)

    if method in SSL and proc.returncode == 0:
        ckpt = find_ckpt(dataset, desc)
        if ckpt is None:
            return {
                "ts": _now(),
                "dataset": dataset,
                "method": method,
                "rounds": rounds,
                "status": "fail",
                "returncode": proc.returncode,
                "wall_sec": round(wall, 1),
                "error": "ckpt not found after pretrain",
                "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            }
        stripped = STRIP_DIR / f"{dataset}_{method}_r{rounds}.pt"
        strip_cmd = [
            PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
            str(ckpt), str(stripped),
        ]
        print("=====", " ".join(strip_cmd), flush=True)
        subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
        rc2, wall2, ft_log = run_ssl_ft(dataset, method, rounds, stripped)
        wall += wall2
        ft = parse_ft(ft_log.read_text(encoding="utf-8", errors="replace"))
        if rc2 != 0:
            proc = type("P", (), {"returncode": rc2})()
            log_path = ft_log

    ft1, ft5, ft100 = ft.get(0.01), ft.get(0.05), ft.get(1.0)
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "rounds": rounds,
        "status": "ok" if proc.returncode == 0 and ft1 is not None else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "svm_last": None,  # 本批不做 SVM
        "ft1p_mean": None if ft1 is None else ft1[0],
        "ft1p_std": None if ft1 is None else ft1[1],
        "ft5p_mean": None if ft5 is None else ft5[0],
        "ft5p_std": None if ft5 is None else ft5[1],
        "ft100p_mean": None if ft100 is None else ft100[0],
        "ft100p_std": None if ft100 is None else ft100[1],
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "error": None if proc.returncode == 0 else "nonzero returncode",
    }
    tag = "ok" if rec["status"] == "ok" else "FAIL"
    print(
        f"[{tag}] {dataset}/{method}/r{rounds} wall={rec['wall_sec']}s "
        f"ft1={rec['ft1p_mean']} ft100={rec['ft100p_mean']}",
        flush=True,
    )
    return rec


def load_records() -> dict[tuple[str, str, int], dict]:
    best: dict[tuple[str, str, int], dict] = {}
    if not STATUS.is_file():
        return best
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") != "ok":
            continue
        best[(o["dataset"], o["method"], int(o["rounds"]))] = o
    return best


def write_summary() -> None:
    best = load_records()

    def cell(rec: dict | None, key: str) -> str:
        if rec is None or rec.get(key) is None:
            return "—"
        std = rec.get(key.replace("mean", "std"))
        if std is None:
            return f"{float(rec[key]):.4f}"
        return f"{float(rec[key]):.4f}±{float(std):.4f}"

    lines = [
        "# Startup sweep: LSST 1/5/20/50/100/200 轮测试精度",
        "",
        f"Updated: {_now()}",
        "Protocol: LSST（14 类，论文 sensitive focus），K=10, α=0.1, seed=42；Acc 1%/5%/100% = 线性探针 only（**无 SVM**）。",
        "基线 FedAvg/FedProx/FedBYOL/FedU2/Orchestra：`wd=0 momentum=0`，CL/KD/ACF 全关；",
        "FedCSL 列统一 ScaleCL（`configACF` + ScaleCL `w_sg=2.0`，JointCL 关，KD/ACF 关）= 论文表 +CSL+SCALA 口径。",
        "每个轮数独立训练；原 5 数据集扫描已停，仅保留 LSST。",
        "",
    ]
    rcols = " | ".join(f"{r}r" for r in ROUNDS)
    sep = "|---|" + "---:|" * len(ROUNDS)
    for ds in DATASETS:
        for metric_key, metric_name in (
            ("ft1p_mean", "FT 1%"),
            ("ft5p_mean", "FT 5%"),
            ("ft100p_mean", "Acc100% (LP)"),
        ):
            lines.append(f"## {ds} — {metric_name}")
            lines.append(f"| Method | {rcols} |")
            lines.append(sep)
            for method in METHODS:
                cells = [
                    cell(best.get((ds, method, r)), metric_key) for r in ROUNDS
                ]
                lines.append(f"| {METHOD_LABEL[method]} | " + " | ".join(cells) + " |")
            lines.append("")
        lines.append(f"## {ds} — wall_s")
        lines.append(f"| Method | {rcols} |")
        lines.append(sep)
        for method in METHODS:
            cells = []
            for r in ROUNDS:
                rec = best.get((ds, method, r))
                cells.append("—" if rec is None else f"{rec.get('wall_sec')}")
            lines.append(f"| {METHOD_LABEL[method]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Acc100% = 线性探针 only。", ""]
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding="utf-8")
    DATA_MD.write_text(text, encoding="utf-8")
    (ROOT / "docs" / DATA_MD.name).write_text(text, encoding="utf-8")
    print("wrote", SUMMARY, flush=True)


def est_min(dataset: str, method: str, rounds: int) -> float:
    per_round, probe = EST_SEC.get((dataset, method), (5.0, 120))
    return round((per_round * rounds + probe) / 60, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--rounds", nargs="+", type=int, default=list(ROUNDS))
    args = ap.parse_args()

    jobs = [(ds, m, r)
            for ds in args.datasets for m in args.methods for r in args.rounds]
    done = set() if args.force else done_keys()
    pending = [j for j in jobs if j not in done]
    total_est = sum(est_min(*j) for j in pending)
    print(
        f"===== ESTIMATE {len(pending)} jobs, ~{total_est:.0f} min "
        f"(~{total_est/60:.1f} h); skip={len(jobs)-len(pending)} =====",
        flush=True,
    )
    for ds, m, r in pending[:12]:
        print(f"  {ds}/{m}/r{r}  ~{est_min(ds, m, r)} min", flush=True)
    if len(pending) > 12:
        print(f"  ... +{len(pending)-12} more", flush=True)

    write_summary()
    for ds, m, r in pending:
        rec = run_one(ds, m, r)
        append(rec)
        write_summary()
    write_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
