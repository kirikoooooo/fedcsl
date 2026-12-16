# -*- coding: utf-8 -*-
import re
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "result" / "ssl_capacity_plug_lsst" / "logs"
pat_train = re.compile(r"\[round (\d+)\] timing train=([0-9.]+)s")
pat_mem = re.compile(r"最大=(\d+)MB")

for p in sorted(root.glob("*_pretrain.log")):
    text = p.read_text(encoding="utf-8", errors="ignore")
    trains = [(int(a), float(b)) for a, b in pat_train.findall(text)]
    mems = [int(x) for x in pat_mem.findall(text)]
    t1 = [t for r, t in trains if r >= 1]
    mean_t = round(statistics.mean(t1), 2) if t1 else None
    peak = max(mems) if mems else None
    mean_peak = round(statistics.mean(mems), 1) if mems else None
    print(
        f"{p.name}: n={len(t1)} train_s/r={mean_t} "
        f"peak_maxMB={peak} peak_meanMB={mean_peak} n_mem={len(mems)}"
    )
