# -*- coding: utf-8 -*-
"""LSST 10 轮、K=50 的异质性探针。

和主表对齐的部分: seed=42, configACF (FedCSL, epoch=1, gamma=0.5),
batch=32, lr=0.01, SVM, 不做客户端选择。
不同的部分: 10 轮而不是 200 轮; 主队列 K=50; 另跑 K=10 的 α=0.05 与 α=10 作同轮次对照。
下游 SVM 只评最后 3 轮, 指标是这 3 轮 testACC 的均值。
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
STATUS = os.path.join(ROOT, "result", "lsst_k50_hetero10_status.jsonl")

JOBS = []
for alpha in (0.05, 0.1, 0.3, 0.5, 1.0, 10.0):
    JOBS.append((50, alpha))
for alpha in (0.05, 10.0):
    JOBS.append((10, alpha))


def _mean_last(text, n=3):
    pairs = re.findall(r"round:(\d+) server aggregation\s+testACC:([0-9.eE+-]+)", text)
    vals = [(int(r), float(a)) for r, a in pairs]
    last = [a for r, a in vals if r >= 10 - n]
    if len(last) < n:
        return None, vals
    return sum(last) / len(last), vals


def main():
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    for k, alpha in JOBS:
        desc = f"LSST10_K{k}_fedcsl_a{alpha}"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", "LSST",
            "--config", "config/configACF.yml",
            "--dirichlet-alpha", str(alpha),
            "--num-client", str(k),
            "--num-rounds", "10",
            "--seed", "42",
            "--server-gpu", "0",
            "--client-gpus", "0",
            "--client-workers", "3",
            "--eval-protocol", "svm",
            "--eval-last-rounds", "3",
            "--scale-memory-cache",
            "--description", desc,
        ]
        print("\n===== " + " ".join(cmd), flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=ROOT)
        elapsed = time.perf_counter() - t0
        log = None
        mean = None
        rounds = []
        cands = []
        result_dir = os.path.join(ROOT, "result", "LSST")
        if os.path.isdir(result_dir):
            for name in os.listdir(result_dir):
                if desc in name and name.endswith(".txt"):
                    cands.append(os.path.join(result_dir, name))
        if cands:
            log = max(cands, key=os.path.getmtime)
            text = open(log, encoding="utf-8", errors="replace").read()
            mean, rounds = _mean_last(text)
        rec = {
            "desc": desc,
            "K": k,
            "alpha": alpha,
            "returncode": proc.returncode,
            "minutes": round(elapsed / 60, 2),
            "log": None if log is None else os.path.relpath(log, ROOT).replace("\\", "/"),
            "svm_last3": None if mean is None else round(mean, 6),
            "svm_rounds": rounds,
        }
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"===== JOBDONE {desc} rc={proc.returncode} {elapsed/60:.1f} min last3={rec['svm_last3']}",
            flush=True,
        )
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
