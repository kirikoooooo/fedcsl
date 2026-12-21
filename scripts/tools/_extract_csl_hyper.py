# -*- coding: utf-8 -*-
"""Extract epochs / augmentation details from local CSL paper PDF."""
import fitz
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
doc = fitz.open(r"C:/Users/lxf/Nutstore/1/我的坚果云/Golang ReStudy/论文/draw/fedcsl/.tmp_figs/csl.pdf")
full = "\n".join(doc[p].get_text() for p in range(len(doc)))
for kw in ["epochs", "epoch", "augmentation", "tsaug", "warp", "jitter", "TimeWarp", "scaling"]:
    hits = [m for m in re.finditer(kw, full, re.I)]
    print(f"=== {kw}: {len(hits)} hits")
    seen = set()
    for m in hits[:5]:
        s = max(0, m.start() - 100)
        e = min(len(full), m.end() + 260)
        snip = re.sub(r"\s+", " ", full[s:e])
        key = snip[:80]
        if key in seen:
            continue
        seen.add(key)
        print("   ...", snip[:360], "...")
