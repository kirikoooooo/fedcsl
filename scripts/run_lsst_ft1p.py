# -*- coding: utf-8 -*-
"""1% linear-head fine-tune on LSST FedCSL K=10 10-round checkpoints.

Only alpha 0.05 and 10.0 were saved for this protocol. FedAvg at those
alphas was not checkpointed. Protocol matches the SpokenArabicDigits run:
frozen encoder, stratified 1% of the full training labels, 3 seeds.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
CKPT = os.path.join(ROOT, "checkpoint", "LSST")

JOBS = (
    ("0.05", "2026-12-05-01LSST10_K10_fedcsl_a0.05_LSST_model.pt"),
    ("10.0", "2026-12-05-01LSST10_K10_fedcsl_a10.0_LSST_model.pt"),
)


def main():
    os.chdir(ROOT)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for alpha, name in JOBS:
        path = os.path.join(CKPT, name)
        desc = f"lsst_ft1p_fedcsl_a{alpha}"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", "LSST",
            "--config", "config/configACF.yml",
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
