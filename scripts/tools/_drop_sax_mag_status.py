#!/usr/bin/env python3
import json
from pathlib import Path

p = Path("result/scap_alloc_compare/status.jsonl")
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
keep = []
dropped = 0
for r in rows:
    mid = str(r.get("method_id", ""))
    m = str(r.get("method", ""))
    if m in ("sax_spread", "magnitude") or mid.startswith("sax_spread") or mid.startswith("magnitude"):
        dropped += 1
        continue
    keep.append(r)
p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
print("kept", len(keep), "dropped", dropped)
for r in keep:
    print(r.get("dataset"), r.get("method_id"), "ft100", r.get("ft100p_mean"))
