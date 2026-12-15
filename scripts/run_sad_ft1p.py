# -*- coding: utf-8 -*-
"""1% linear-head fine-tune on saved SpokenArabicDigits 20-round checkpoints.

Protocol A: frozen encoder, stratified 1% of the full training labels, 3 seeds.
The checkpoints are the best-round weights from the 20-round FedAvg / FedCSL runs,
not the 200-round main table. Heterogeneity is already inside those weights.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
CKPT = os.path.join(ROOT, "checkpoint", "SpokenArabicDigits")

JOBS = (
    ("fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-05SpokenArabicDigits20_fedcsl_a0.05_SpokenArabicDigits_model.pt"),
    ("fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-06SpokenArabicDigits20_fedcsl_a10.0_SpokenArabicDigits_model.pt"),
    ("fedavg", "0.05", "config/configAVG.yml",
     "2026-12-05-05SpokenArabicDigits20_fedavg_a0.05_SpokenArabicDigits_model.pt"),
    ("fedavg", "10.0", "config/configAVG.yml",
     "2026-12-05-07SpokenArabicDigits20_fedavg_a10.0_SpokenArabicDigits_model.pt"),
)


def main():
    os.chdir(ROOT)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for algo, alpha, config, name in JOBS:
        path = os.path.join(CKPT, name)
        desc = f"sad_ft1p_{algo}_a{alpha}"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", "SpokenArabicDigits",
            "--config", config,
            "--dirichlet-alpha", alpha,
            "--num-client", "10",
            "--num-rounds", "0",
            "--seed", "42",
            "--ft-ratios", "0.01",
            "--load-state", path,
            "--description", desc,
        ]
        print("===== " + " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, env=env)
        print(f"===== JOBDONE {desc} rc={proc.returncode}", flush=True)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
