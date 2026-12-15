# -*- coding: utf-8 -*-
"""SpokenArabicDigits / PenDigits / InsectWingbeat，20 轮 FedAvg 与 FedCSL。

和异质性主表对齐的部分:
  K=10, seed=42, 客户端选择关闭, client_workers=3, GPU 0
  FedCSL: config/configACF.yml, local epoch=1, gamma=0.5, wd=1e-4
  FedAvg: config/configAVG.yml, local epoch=3, wd=0
  下游是测试集 SVM。这里只训 20 轮，SVM 只评最后 10 轮，指标是这 10 轮 testACC 均值。
  20 轮不能和主表 200 轮比。

α 只取 0.05 和 10.0。InsectWingbeat 有 25000 条训练样本，SVM 要在全体训练嵌入上
对 9 个 C 各拟合一次；六个 α 会把这张表拉到数天。两端足够看 non-IID 有没有把
FedAvg 和 FedCSL 拉开。
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
STATUS = os.path.join(ROOT, "result", "uea_noniid20_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "UEA_noniid_fed_20r.md")

DATASETS = ("PenDigits", "SpokenArabicDigits", "InsectWingbeat")
ALPHAS = (0.05, 10.0)
METHODS = (
    ("fedcsl", "config/configACF.yml"),
    ("fedavg", "config/configAVG.yml"),
)


def _mean_last(text, n=10, total=20):
    pairs = re.findall(r"round:(\d+) server aggregation\s+testACC:([0-9.eE+-]+)", text)
    vals = [(int(r), float(a)) for r, a in pairs]
    last = [a for r, a in vals if r >= total - n]
    if len(last) < n:
        return None, vals
    return sum(last) / len(last), vals


def _write_md(rows):
    lines = [
        "# 20 轮 FedAvg / FedCSL non-IID",
        "",
        "K=10，seed=42，20 轮，最后 10 轮测试 SVM 均值。",
        "FedCSL 用 `config/configACF.yml`（epoch=1）。FedAvg 用 `config/configAVG.yml`（epoch=3，wd=0）。",
        "这是 20 轮快速对比，不能和 200 轮主表放在一起。",
        "",
        "| dataset | method | alpha | last10 SVM | minutes | rc |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        acc = "" if r.get("svm_last10") is None else f"{r['svm_last10']:.4f}"
        lines.append(
            f"| {r['dataset']} | {r['method']} | {r['alpha']} | {acc} | {r.get('minutes', '')} | {r.get('returncode', '')} |"
        )
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    for dataset in DATASETS:
        for alpha in ALPHAS:
            for method, config in METHODS:
                desc = f"{dataset}20_{method}_a{alpha}"
                cmd = [
                    PY, "-u", "FedCSL_All.py",
                    "-dataset", dataset,
                    "--config", config,
                    "--dirichlet-alpha", str(alpha),
                    "--num-client", "10",
                    "--num-rounds", "20",
                    "--seed", "42",
                    "--server-gpu", "0",
                    "--client-gpus", "0",
                    "--client-workers", "3",
                    "--eval-protocol", "svm",
                    "--eval-last-rounds", "10",
                    "--description", desc,
                ]
                print("\n===== " + " ".join(cmd), flush=True)
                t0 = time.perf_counter()
                proc = subprocess.run(cmd, cwd=ROOT)
                elapsed = time.perf_counter() - t0
                log = None
                mean = None
                rounds = []
                result_dir = os.path.join(ROOT, "result", dataset)
                cands = []
                if os.path.isdir(result_dir):
                    for name in os.listdir(result_dir):
                        if desc in name and name.endswith(".txt"):
                            cands.append(os.path.join(result_dir, name))
                if cands:
                    log = max(cands, key=os.path.getmtime)
                    text = open(log, encoding="utf-8", errors="replace").read()
                    mean, rounds = _mean_last(text)
                rec = {
                    "dataset": dataset,
                    "method": method,
                    "alpha": alpha,
                    "desc": desc,
                    "returncode": proc.returncode,
                    "minutes": round(elapsed / 60, 2),
                    "log": None if log is None else os.path.relpath(log, ROOT).replace("\\", "/"),
                    "svm_last10": None if mean is None else round(mean, 6),
                    "n_scored": len(rounds),
                }
                rows.append(rec)
                with open(STATUS, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                _write_md(rows)
                print(
                    f"===== JOBDONE {desc} rc={proc.returncode} {elapsed/60:.1f} min last10={rec['svm_last10']}",
                    flush=True,
                )
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
