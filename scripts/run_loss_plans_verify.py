#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""损失联邦化方案（docs/损失联邦化方案.md）验证实验运行器。

矩阵：5 论文数据集 × 3 Non-IID 程度(α) × 4 arms。
  arms:
    base          官方 CSL 本地损失（coarse 1.0 + 每尺度 fine 1.0 + λ(cca+λ_S·sdl)），FedAvg
    proto         + 全局原型软分配对比（方案二 2.1，λ_P=1.0）
    relation      + 跨客户端尺度关系对齐（方案二 2.2，λ_R=0.1）
    proto_relation + 两者（方案二完整）

协议：K=10，20 轮 × 1 epoch，seed 42，batch 8，SGD(lr=0.01, wd=0, mom=0)，
      τ=0.1，λ=0.01，λ_S=1，α_soft=0.5 —— 全部对齐官方 CSL（real2fish/CSL）。

指标：FT 1%/5%/100% 线性头（协议 A）+ last-round SVM + 客户端级精度
      （全局模型在每客户端本地数据上的 acc，均值±标准差 = 客户端性能方差）。

用法：python scripts/run_loss_plans_verify.py            # 全矩阵（跳过已完成）
      python scripts/run_loss_plans_verify.py --datasets LSST
      python scripts/run_loss_plans_verify.py --alpha 0.1 --arm proto
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASETS = [
    "LSST",
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "HandMovementDirection",
    "HAR",
]
ALPHAS = (0.1, 0.5, 1.0)
ARMS = ("base", "proto", "relation", "proto_relation")
ARM_FLAGS = {
    "base": [],
    "proto": ["--proto-weight", "1.0"],
    "relation": ["--relation-weight", "0.1"],
    "proto_relation": ["--proto-weight", "1.0", "--relation-weight", "0.1"],
}
# 对比学习基线（与论文 FedSSL/FURL 基线、startup sweep 一致）：两阶段
#   pretrain(20r, 官方配置) -> strip_ssl_ckpt -> FT(load-state, fedcsl 模型)
BASELINES = ("fedbyol", "fedu2", "orchestra")
BASELINE_CFG = {
    "fedbyol": ("config/configBYOL.yml", "byol"),
    "fedu2": ("config/configFedU2.yml", "fedu2"),
    "orchestra": ("config/configOrchestra.yml", "orchestra"),
}
BASELINE_FLAGS = [
    "--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
    "--loss-scale-local-weight", "0",
    "--disable-scale-cl", "--loss-scale-global-weight", "0",
    "--disable-joint-cl", "--loss-joint-weight", "0",
]
K = 10
ROUNDS = 20
FT_RATIOS = "0.01,0.05,1.0"
OUT = ROOT / "result" / "loss_plans_verify"
STRIP_DIR = OUT / "stripped"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"

SVM_RE = re.compile(r"testACC:([0-9.eE+-]+)")
SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
CLIENT_RE = re.compile(
    r"clientACC:([0-9.nan,]+)\s*\|\s*mean=([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)"
)
LOSS_TERM_RE = {
    name: re.compile(rf"{name}:([0-9.eE+-]+)")
    for name in ("base", "structure", "scale_local", "cca", "sdl", "proto", "relation")
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def parse_log(text: str) -> dict:
    accs = [float(m.group(1)) for m in SVM_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    ft_map = {}
    for m in FT_LINE_RE.finditer(text):
        ft_map[round(float(m.group("pct")) / 100.0, 4)] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
        }
    ft1, ft5, ft100 = ft_map.get(0.01), ft_map.get(0.05), ft_map.get(1.0)
    cw = None
    for m in CLIENT_RE.finditer(text):
        acc_list = [float(v) for v in m.group(1).split(",") if v.strip()]
        cw = {
            "per_client": acc_list,
            "mean": float(m.group(2)),
            "std": float(m.group(3)),
        }
    loss_terms = {}
    for name, pat in LOSS_TERM_RE.items():
        vals = [float(m.group(1)) for m in pat.finditer(text)]
        if vals:
            loss_terms[name] = vals[-1]
    return {
        "svm_last": accs[-1] if accs else None,
        "ft1p_mean": None if ft1 is None else ft1["mean"],
        "ft5p_mean": None if ft5 is None else ft5["mean"],
        "ft100p_mean": None if ft100 is None else ft100["mean"],
        "client_mean": None if cw is None else cw["mean"],
        "client_std": None if cw is None else cw["std"],
        "client_n": None if cw is None else len(cw["per_client"]),
        **loss_terms,
    }


def load_done() -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("status") == "ok":
            done.add((o["dataset"], o["alpha"], o["arm"]))
    return done


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_cmd(dataset: str, alpha: float, arm: str, desc: str) -> list[str]:
    return [
        sys.executable, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(ROOT / "config" / "csl_verify" / f"{dataset}.yml"),
        "--algo", "fedcsl",
        "--num-client", str(K),
        "--num-rounds", str(ROUNDS),
        "--seed", "42",
        "--dirichlet-alpha", str(alpha),
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "3",
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", FT_RATIOS,
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        # 方案一语义：每轮下发全局模型，客户端从全局状态开始本地训练（标准 FedAvg 同步）
        "--sync-global-each-round",
        *ARM_FLAGS[arm],
    ]


def jobs() -> list[dict]:
    """顺序：先 5 个数据集的全部 job（arms 已跑完会跳过，基线 45 个），
    最后才是 HAR 的全部（失败重试 + 基线 9 个）。"""
    out = []
    for ds in DATASETS[:-1]:
        for a in ALPHAS:
            for arm in ARMS:
                out.append({"dataset": ds, "alpha": a, "arm": arm})
        for a in ALPHAS:
            for bl in BASELINES:
                out.append({"dataset": ds, "alpha": a, "arm": bl})
    for a in ALPHAS:
        for arm in ARMS:
            out.append({"dataset": DATASETS[-1], "alpha": a, "arm": arm})
    for a in ALPHAS:
        for bl in BASELINES:
            out.append({"dataset": DATASETS[-1], "alpha": a, "arm": bl})
    return out


def _find_pretrain_ckpt(dataset: str, desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def run_baseline(job: dict) -> dict:
    """对比学习基线：pretrain -> strip -> FT 两阶段。"""
    ds, a, bl = job["dataset"], job["alpha"], job["arm"]
    cfg, algo = BASELINE_CFG[bl]
    # 基线（batch 32）在 8GB 笔记本 GPU 上反复触发 NVIDIA 驱动 TDR 重置
    #（事件日志 nvlddmkm 153 频发，显存顶到 7898/8188 MiB），导致进程静默死亡。
    # 全部基线统一 2 workers 留显存余量。
    workers = "2"
    desc = f"verify_{ds}_a{a:g}_{bl}"
    log_path = LOG_DIR / f"{ds}_a{a:g}_{bl}.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    t0 = datetime.now(timezone.utc).astimezone()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)

    # 阶段 1：pretrain（20r，官方基线配置，无下游评估）
    pretrain_cmd = [
        sys.executable, "-u", "FedCSL_All.py",
        "-dataset", ds, "--config", str(ROOT / cfg), "--algo", algo,
        "--num-client", str(K), "--num-rounds", str(ROUNDS),
        "--dirichlet-alpha", str(a), "--seed", "42",
        "--batch-size", "32",
        "--server-gpu", "0", "--client-gpus", "0", "--client-workers", workers,
        "--eval-every-n-rounds", "10000", "--eval-last-n-rounds", "0",
        "--eval-skip-round0",
        "--description", desc, "--scale-memory-cache",
        *BASELINE_FLAGS,
    ]
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc1 = subprocess.run(pretrain_cmd, cwd=str(ROOT), stdout=fh,
                               stderr=subprocess.STDOUT, env=env)
    text1 = log_path.read_text(encoding="utf-8", errors="replace")
    ckpt = _find_pretrain_ckpt(ds, desc)
    if proc1.returncode != 0 or ckpt is None:
        wall = (datetime.now(timezone.utc).astimezone() - t0).total_seconds()
        rec = {"ts": _now(), "dataset": ds, "alpha": a, "arm": bl,
               "method_id": f"{ds}_a{a:g}_{bl}", "status": "fail",
               "rc": proc1.returncode if proc1.returncode != 0 else -2,
               "error": "pretrain failed" if proc1.returncode != 0 else "no ckpt",
               "wall_sec": wall, "log": str(log_path.relative_to(ROOT)),
               "stage": "pretrain"}
        append(rec)
        print(f"[{ds}_a{a:g}_{bl}] PRETRAIN FAIL rc={proc1.returncode}", flush=True)
        return rec

    # 阶段 2：strip + FT（--load-state，fedcsl 模型 + 1%/5%/100% 线性头 + clientwise）
    stripped = STRIP_DIR / f"{ds}_a{a:g}_{bl}.pt"
    strip_cmd = [sys.executable, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
                 str(ckpt), str(stripped)]
    sp = subprocess.run(strip_cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL,
                        stderr=subprocess.STDOUT)
    if sp.returncode != 0:
        rec = {"ts": _now(), "dataset": ds, "alpha": a, "arm": bl,
               "method_id": f"{ds}_a{a:g}_{bl}", "status": "fail", "rc": sp.returncode,
               "error": "strip failed", "wall_sec": 0.0, "log": str(log_path.relative_to(ROOT)),
               "stage": "strip"}
        append(rec)
        print(f"[{ds}_a{a:g}_{bl}] STRIP FAIL rc={sp.returncode}", flush=True)
        return rec

    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{ds}.yml"
    cfg2 = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    ft_desc = desc + "_ft"
    ft_log = LOG_DIR / f"{ds}_a{a:g}_{bl}_ft.log"
    ft_cmd = [
        sys.executable, "-u", "FedCSL_All.py",
        "-dataset", ds, "--config", cfg2, "--algo", "fedcsl",
        "--num-client", str(K), "--num-rounds", "0",
        "--dirichlet-alpha", str(a), "--seed", "42",
        "--batch-size", "32",
        "--server-gpu", "0", "--client-gpus", "0", "--client-workers", workers,
        "--load-state", str(stripped),
        "--ft-ratios", FT_RATIOS, "--ft-seeds", "3", "--ft-val-split", "0.2",
        "--eval-every-n-rounds", "10000", "--eval-last-n-rounds", "0",
        "--description", ft_desc, "--scale-memory-cache",
        "--clientwise",
    ]
    with ft_log.open("w", encoding="utf-8", errors="replace") as fh:
        proc2 = subprocess.run(ft_cmd, cwd=str(ROOT), stdout=fh,
                               stderr=subprocess.STDOUT, env=env)
    wall = (datetime.now(timezone.utc).astimezone() - t0).total_seconds()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    text += "\n" + ft_log.read_text(encoding="utf-8", errors="replace")
    stats = parse_log(text)
    ok = proc2.returncode == 0 and stats["ft1p_mean"] is not None
    rec = {
        "ts": _now(), "dataset": ds, "alpha": a, "arm": bl,
        "method_id": f"{ds}_a{a:g}_{bl}", "status": "ok" if ok else "fail",
        "rc": proc2.returncode, "wall_sec": wall,
        "log": str(log_path.relative_to(ROOT)),
        "stage": "pretrain+ft", **stats,
    }
    append(rec)
    print(
        f"[{ds}_a{a:g}_{bl}] rc={proc2.returncode} ok={ok} wall={wall/60:.1f}min "
        f"ft1={stats['ft1p_mean']} ft100={stats['ft100p_mean']} "
        f"client={stats['client_mean']}±{stats['client_std']}",
        flush=True,
    )
    return rec


def run_one(job: dict) -> dict:
    ds, a, arm = job["dataset"], job["alpha"], job["arm"]
    tag = f"{ds}_a{a:g}_{arm}"
    desc = f"verify_{tag}"
    log_path = LOG_DIR / f"{tag}.log"
    cmd = build_cmd(ds, a, arm, desc)
    t0 = datetime.now(timezone.utc).astimezone()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env,
        )
    wall = (datetime.now(timezone.utc).astimezone() - t0).total_seconds()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # 附上 FedCSL 内部的 per-round txt 日志（testACC / avg_loss 分解项 / FT 冗余）
    for p in (ROOT / "result" / ds).glob(f"*alphadir{str(a)}_{desc}*.txt"):
        try:
            text += "\n" + p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    stats = parse_log(text)
    ok = proc.returncode == 0 and (
        stats["ft1p_mean"] is not None or stats["svm_last"] is not None
    )
    rec = {
        "ts": _now(),
        "dataset": ds,
        "alpha": a,
        "arm": arm,
        "method_id": tag,
        "status": "ok" if ok else "fail",
        "rc": proc.returncode,
        "wall_sec": wall,
        "log": str(log_path.relative_to(ROOT)),
        **stats,
    }
    append(rec)
    print(
        f"[{tag}] rc={proc.returncode} ok={ok} wall={wall/60:.1f}min "
        f"ft1={stats['ft1p_mean']} svm={stats['svm_last']} "
        f"client={stats['client_mean']}±{stats['client_std']}",
        flush=True,
    )
    return rec


def write_summary() -> None:
    if not STATUS.is_file():
        return
    rows = [json.loads(l) for l in STATUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return
    lines = [
        "# 损失联邦化方案验证 — 汇总",
        "",
        f"生成：{_now()}；协议：K={K}，{ROUNDS}r×1ep，官方 CSL 本地损失，seed 42",
        "",
    ]
    for ds in DATASETS:
        sub = [r for r in ok if r["dataset"] == ds]
        if not sub:
            continue
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| α | arm | FT1% | FT5% | FT100% | SVM | clientAcc mean | clientAcc std | proto | relation | wall(min) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for a in ALPHAS:
            for arm in list(ARMS) + list(BASELINES):
                r = next((x for x in sub if x["alpha"] == a and x["arm"] == arm), None)
                if r is None:
                    lines.append(f"| {a:g} | {arm} | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                    continue
                def f(v, nd=4):
                    return "---" if v is None else f"{v:.{nd}f}"
                lines.append(
                    f"| {a:g} | {arm} | {f(r.get('ft1p_mean'))} | {f(r.get('ft5p_mean'))} | "
                    f"{f(r.get('ft100p_mean'))} | {f(r.get('svm_last'))} | "
                    f"{f(r.get('client_mean'))} | {f(r.get('client_std'))} | "
                    f"{f(r.get('proto'))} | {f(r.get('relation'))} | "
                    f"{f(r.get('wall_sec', 0) / 60, 1)} |"
                )
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] wrote {OUT / 'summary.md'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=None, help="comma list, default = all 5")
    ap.add_argument("--alpha", default=None, type=float, help="single alpha override")
    ap.add_argument("--arm", default=None, help="single arm override")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    todo = jobs()
    if args.datasets:
        ds_set = {x.strip() for x in args.datasets.split(",") if x.strip()}
        todo = [j for j in todo if j["dataset"] in ds_set]
    if args.alpha is not None:
        todo = [j for j in todo if abs(j["alpha"] - args.alpha) < 1e-9]
    if args.arm is not None:
        todo = [j for j in todo if j["arm"] == args.arm]
    done = load_done()
    pending = [j for j in todo if (j["dataset"], j["alpha"], j["arm"]) not in done]
    print(f"jobs: total={len(todo)} done={len(todo) - len(pending)} pending={len(pending)}", flush=True)
    if args.dry_run:
        for j in pending:
            print("  ", j)
        return 0
    for j in pending:
        if j["arm"] in BASELINES:
            run_baseline(j)
        else:
            run_one(j)
        write_summary()
    write_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
