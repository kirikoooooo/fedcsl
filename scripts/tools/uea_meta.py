# -*- coding: utf-8 -*-
import os

root = "Multivariate_ts"
print("name C T train test MB nclass")
for name in sorted(os.listdir(root)):
    p = os.path.join(root, name, name + "_TRAIN.ts")
    if not os.path.isfile(p):
        continue
    meta = {}
    n = 0
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("@"):
                parts = line.split()
                if parts and parts[0] in ("@dimensions", "@seriesLength", "@classLabel", "@equalLength"):
                    meta[parts[0]] = parts[1:]
            elif line.strip() and not line.startswith("#"):
                n += 1
    tp = os.path.join(root, name, name + "_TEST.ts")
    nt = 0
    with open(tp, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() and not line.startswith("#") and not line.startswith("@"):
                nt += 1
    dims = meta.get("@dimensions", ["?"])[0]
    sl = meta.get("@seriesLength", ["?"])[0]
    labels = meta.get("@classLabel", [])
    nclass = max(0, len(labels) - 1)
    mb = os.path.getsize(p) / 1e6
    print(f"{name} {dims} {sl} {n} {nt} {mb:.1f} {nclass}")
