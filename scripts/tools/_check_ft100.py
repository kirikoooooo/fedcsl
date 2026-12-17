#!/usr/bin/env python3
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_scap_alloc_compare import DATASETS, METHODS, ROOT as R, STATUS, mid, parse_log

rows = {}
for line in STATUS.read_text(encoding="utf-8").splitlines():
    o = json.loads(line)
    if o.get("status") != "ok":
        continue
    rows[(o["dataset"], o["method_id"])] = o

for ds in DATASETS:
    for m in METHODS:
        o = rows.get((ds, mid(m)))
        if not o:
            print(ds, m, "MISSING")
            continue
        log = o.get("log")
        stats = {}
        if log and (R / log).is_file():
            stats = parse_log((R / log).read_text(encoding="utf-8", errors="replace"))
        print(
            f"{ds:22} {m:12} ft1={stats.get('ft1p_mean')} "
            f"ft5={stats.get('ft5p_mean')} ft100={stats.get('ft100p_mean')} "
            f"svm={stats.get('svm_last')} log={log}"
        )
