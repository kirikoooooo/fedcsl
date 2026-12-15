# -*- coding: utf-8 -*-
"""用正式 FedCSL 筛选 30 个 UEA 数据集对 non-IID 是否敏感。

正式模型，不是统计量线性探针:
  config/configACF.yml, algo=fedcsl, local epoch=1, gamma=0.5
  K=10, seed=42, 客户端选择关闭, SVM 评估
  alpha = 0.05 与 10.0

筛选轮次: 10 轮，只在最后一轮做 SVM。
InsectWingbeat 上一次 SVM 约 56 分钟；若每个数据集都评最后 10 轮，
30 个数据集两端要数天。训练过程与主表 FedCSL 相同，评的次数少。
这不是 200 轮主表，也不能和 20 轮最后 10 轮均值直接比。
gap = acc(alpha=10) - acc(alpha=0.05)。
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
STATUS = os.path.join(ROOT, "result", "uea_fedcsl_screen_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "UEA_noniid_screen_fedcsl.md")
DATA = os.path.join(ROOT, "Multivariate_ts")
ALPHAS = (0.05, 10.0)


def _last_acc(text):
    pairs = re.findall(r"round:(\d+) server aggregation\s+testACC:([0-9.eE+-]+)", text)
    vals = [(int(r), float(a)) for r, a in pairs]
    if not vals:
        return None, vals
    return vals[-1][1], vals


def _datasets():
    names = []
    for name in os.listdir(DATA):
        train = os.path.join(DATA, name, name + "_TRAIN.ts")
        if os.path.isfile(train):
            names.append((os.path.getsize(train), name))
    names.sort()
    return [name for _, name in names]


def _write_md(rows):
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)
    lines = [
        "# UEA non-IID 筛选（正式 FedCSL）",
        "",
        "configACF，K=10，seed=42，本地 1 epoch，10 轮，只评最后一轮测试 SVM。",
        "gap = acc(α=10) − acc(α=0.05)。这是筛选，不是 200 轮主表。",
        "",
        "| dataset | acc α=0.05 | acc α=10 | gap | minutes |",
        "|---|---:|---:|---:|---:|",
    ]
    ranked = []
    for dataset, items in by_ds.items():
        acc = {it["alpha"]: it.get("svm_last") for it in items}
        mins = sum(it.get("minutes") or 0 for it in items)
        a0, a10 = acc.get(0.05), acc.get(10.0)
        gap = None if a0 is None or a10 is None else a10 - a0
        ranked.append((-(gap if gap is not None else -999), dataset, a0, a10, gap, mins, items))
    ranked.sort()
    for _, dataset, a0, a10, gap, mins, items in ranked:
        if any(it.get("returncode") not in (0, None) for it in items):
            lines.append(f"| {dataset} | | | error | {mins:.1f} |")
            continue
        if gap is None:
            lines.append(
                f"| {dataset} | {'' if a0 is None else f'{a0:.4f}'} | "
                f"{'' if a10 is None else f'{a10:.4f}'} | | {mins:.1f} |"
            )
            continue
        lines.append(f"| {dataset} | {a0:.4f} | {a10:.4f} | {gap:+.4f} | {mins:.1f} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    done = set()
    if os.path.isfile(STATUS):
        with open(STATUS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append(rec)
                done.add(rec["desc"])
    datasets = _datasets()
    print(f"datasets={len(datasets)} skip={len(done)}", flush=True)
    for dataset in datasets:
        for alpha in ALPHAS:
            desc = f"{dataset}10_fedcsl_a{alpha}"
            if desc in done:
                continue
            cmd = [
                PY, "-u", "FedCSL_All.py",
                "-dataset", dataset,
                "--config", "config/configACF.yml",
                "--dirichlet-alpha", str(alpha),
                "--num-client", "10",
                "--num-rounds", "10",
                "--seed", "42",
                "--server-gpu", "0",
                "--client-gpus", "0",
                "--client-workers", "3",
                "--eval-protocol", "svm",
                "--eval-last-rounds", "1",
                "--description", desc,
            ]
            print("\n===== " + " ".join(cmd), flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=ROOT)
            elapsed = time.perf_counter() - t0
            log = None
            acc = None
            result_dir = os.path.join(ROOT, "result", dataset)
            cands = []
            if os.path.isdir(result_dir):
                for name in os.listdir(result_dir):
                    if desc in name and name.endswith(".txt"):
                        cands.append(os.path.join(result_dir, name))
            if cands:
                log = max(cands, key=os.path.getmtime)
                text = open(log, encoding="utf-8", errors="replace").read()
                acc, _ = _last_acc(text)
            rec = {
                "dataset": dataset,
                "alpha": alpha,
                "desc": desc,
                "returncode": proc.returncode,
                "minutes": round(elapsed / 60, 2),
                "log": None if log is None else os.path.relpath(log, ROOT).replace("\\", "/"),
                "svm_last": None if acc is None else round(acc, 6),
            }
            rows.append(rec)
            with open(STATUS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _write_md(rows)
            print(
                f"===== JOBDONE {desc} rc={proc.returncode} {elapsed/60:.1f} min svm={rec['svm_last']}",
                flush=True,
            )
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
