#!/usr/bin/env python3
"""Run extra partial-participation seeds for the small-dataset diagnosis."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_heterogeneity_small_datasets import Job, run_job, write_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["RacketSports"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    for dataset in args.datasets:
        for seed in args.seeds:
            for alpha in args.alphas:
                job = Job(
                    dataset,
                    "fedavg_sup_e5_join30",
                    "fedavg_sup",
                    "diagnosis_fedavg_sup_e5_join30.yml",
                    5,
                    alpha,
                    seed=seed,
                    batch_size=args.batch_size,
                )
                run_job(job, timeout=args.timeout)
                write_summary()


if __name__ == "__main__":
    main()
