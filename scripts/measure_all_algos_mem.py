# -*- coding: utf-8 -*-
"""统一协议重测所有算法的显存峰值（HAR，K=10，2 轮，α=0.1，batch=32，跳过中途 eval）。

- 主路径算法（FedAvg/FedProx/FedCSL/Spilter-m1/2/4）：解析每轮
  "[round N] GPU 显存峰值(实测): c0:XXMB ... | 最大=X MB" 行，
  取客户端峰值均值（mean）与最大值（max）。
- ssl_runner 算法（FedBYOL/FedU2/Orchestra）：SSL_MEM_LOG=1，
  解析 "[ssl-mem] round=N n_clients=K mean_client_peak=X MB round_max=Y MB"。

产物：data/memory_all_algos.json + task_logs/memcheck_*.log
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))

COMMON = [
    "-dataset", "HAR", "--num-client", "10", "--num-rounds", "2",
    "--dirichlet-alpha", "0.1", "--seed", "42",
    "--server-gpu", "0", "--client-workers", "1",
    "--eval-every-n-rounds", "10000",
]

MAIN = [
    ("fedavg", "config/configAVG.yml", []),
    ("fedprox", "config/configFedProx.yml", []),
    ("fedcsl", "config/configACF.yml", []),
    ("spilter-m1", "config/configSpilter.yml", ["--spilter-top-m", "1"]),
    ("spilter-m2", "config/configSpilter.yml", ["--spilter-top-m", "2"]),
    ("spilter-m4", "config/configSpilter.yml", ["--spilter-top-m", "4"]),
]
SSL = [
    ("fedbyol", "config/configBYOL.yml"),
    ("fedu2", "config/configFedU2.yml"),
    ("orchestra", "config/configOrchestra.yml"),
]

MAIN_RE = re.compile(r"c(\d+):([\d.]+)MB")
SSL_RE = re.compile(
    r"\[ssl-mem\] round=\d+ n_clients=\d+ mean_client_peak=([\d.]+)MB round_max=([\d.]+)MB"
)


def parse_main(text: str):
    vals = []
    for line in text.splitlines():
        if "显存峰值" in line and "最大=" in line:
            for m in MAIN_RE.finditer(line):
                vals.append(float(m.group(2)))
    if not vals:
        return None
    return {"mean": round(sum(vals) / len(vals), 1), "max": round(max(vals), 1)}


def parse_ssl(text: str):
    means, maxs = [], []
    for line in text.splitlines():
        m = SSL_RE.search(line)
        if m:
            means.append(float(m.group(1)))
            maxs.append(float(m.group(2)))
    if not means:
        return None
    return {"mean": round(sum(means) / len(means), 1), "max": round(max(maxs), 1)}


def main() -> None:
    results = {}
    for name, cfg, extra in MAIN:
        log = ROOT / "task_logs" / f"memcheck_{name}.log"
        cmd = [PY, "-u", "FedCSL_All.py", *COMMON, "--config", cfg,
               *extra, "--description", f"memcheck_{name}"]
        print(f"===== {name} =====", flush=True)
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        text = log.read_text(encoding="utf-8", errors="replace")
        r = parse_main(text)
        results[name] = r
        print(f"  {name}: {r}", flush=True)

    for name, cfg in SSL:
        log = ROOT / "task_logs" / f"memcheck_{name}.log"
        cmd = [PY, "-u", "FedCSL_All.py", *COMMON, "--config", cfg,
               "--description", f"memcheck_{name}"]
        print(f"===== {name} (SSL_MEM_LOG=1) =====", flush=True)
        env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8",
               "PYTHONUTF8": "1", "SSL_MEM_LOG": "1"}
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
        text = log.read_text(encoding="utf-8", errors="replace")
        r = parse_ssl(text)
        results[name] = r
        print(f"  {name}: {r}", flush=True)

    (ROOT / "data" / "memory_all_algos.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===== SUMMARY (mean / max, MB) =====")
    for k, v in results.items():
        print(f"  {k:<12} {v}")


if __name__ == "__main__":
    main()
