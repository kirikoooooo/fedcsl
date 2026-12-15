# -*- coding: utf-8 -*-
"""Check the Dirichlet split actually used by FedCSL_All on SpokenArabicDigits.

Same seed path as FedCSL_All.py: random.seed(42); np.random.seed(43) before the split.
K=10. Reports per-client sample count, class count, majority share, and how far
each client's label distribution is from the global training distribution.
"""
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from dataset_utils import LoadDataset_UEA
from fedutil import dirichlet_split_noniid

K = 10
SEED = 42
ALPHAS = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)


def main():
    random.seed(SEED)
    np.random.seed(SEED + 1)
    _, y_all, _, _, _, _ = LoadDataset_UEA("SpokenArabicDigits", K, 1.0)
    y_all = np.asarray(y_all)
    # labels may be strings
    classes, global_counts = np.unique(y_all, return_counts=True)
    global_p = global_counts / global_counts.sum()
    print(
        f"n={len(y_all)} classes={len(classes)} "
        f"global_counts={dict(zip(classes.tolist(), global_counts.tolist()))}",
        flush=True,
    )
    label_to_i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([label_to_i[v] for v in y_all], dtype=np.int64)

    for alpha in ALPHAS:
        random.seed(SEED)
        np.random.seed(SEED + 1)
        idcs = dirichlet_split_noniid(y_idx, alpha, K)
        tvs = []
        n_cls = []
        maj = []
        sizes = []
        missing = 0
        print(f"\n=== alpha={alpha} ===", flush=True)
        for cid, ix in enumerate(idcs):
            ix = np.asarray(ix, dtype=np.int64)
            counts = np.bincount(y_idx[ix], minlength=len(classes)).astype(np.float64)
            p = counts / max(counts.sum(), 1.0)
            tv = 0.5 * np.abs(p - global_p).sum()
            tvs.append(tv)
            n_cls.append(int((counts > 0).sum()))
            maj.append(float(counts.max() / counts.sum()) if counts.sum() else 0.0)
            sizes.append(int(counts.sum()))
            if (counts == 0).any():
                missing += 1
            present = ",".join(str(int(c)) for c in counts.astype(int))
            print(
                f"  c{cid:02d} n={int(counts.sum()):4d} classes={(counts > 0).sum()} "
                f"majority={maj[-1]:.2f} TV={tv:.2f} counts=[{present}]",
                flush=True,
            )
        print(
            f"  summary size min/med/max={min(sizes)}/{int(np.median(sizes))}/{max(sizes)} "
            f"classes min/med/max={min(n_cls)}/{np.median(n_cls):.0f}/{max(n_cls)} "
            f"majority med={np.median(maj):.2f} "
            f"TV mean={np.mean(tvs):.2f} "
            f"clients_missing_a_class={missing}/{K}",
            flush=True,
        )


if __name__ == "__main__":
    main()
