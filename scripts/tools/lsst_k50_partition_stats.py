# -*- coding: utf-8 -*-
"""Print LSST Dirichlet partition skew for K=50 and K=10, seed 42."""
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from dataset_utils import LoadDataset_UEA


def stats(k, alpha):
    random.seed(42)
    np.random.seed(43)
    _, _, _, _, _, y_fed = LoadDataset_UEA("LSST", k, alpha)
    rows = []
    for y in y_fed:
        y = np.asarray(y)
        # labels may be strings
        classes, counts = np.unique(y, return_counts=True)
        share = counts.max() / counts.sum()
        rows.append((len(y), len(classes), float(share)))
    n = np.array([r[0] for r in rows])
    c = np.array([r[1] for r in rows])
    s = np.array([r[2] for r in rows])
    print(
        f"K={k} alpha={alpha} n_clients={len(rows)} "
        f"samples min/med/max={n.min()}/{int(np.median(n))}/{n.max()} "
        f"classes min/med/max={c.min()}/{np.median(c):.0f}/{c.max()} "
        f"majority_share med/max={np.median(s):.2f}/{s.max():.2f} "
        f"single_class_clients={(c == 1).sum()}",
        flush=True,
    )


if __name__ == "__main__":
    for k in (50, 10):
        for alpha in (0.05, 0.1, 1.0, 10.0):
            stats(k, alpha)
