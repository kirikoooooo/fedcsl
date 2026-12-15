# -*- coding: utf-8 -*-
import json
from pathlib import Path

rows = [
    json.loads(l)
    for l in Path("result/discover_prune_rank/status.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
methods = [
    "fedcsl_full", "acfstft_topm4", "lengthig_topm4", "sax_topk2", "sax_topk4",
    "sax_spread_r50", "sax_joint_r50", "sax_mass75_r50", "mp_topk4",
]
order = [
    "RacketSports", "Epilepsy", "NATOPS", "HandMovementDirection", "DuckDuckGeese",
    "PenDigits", "StandWalkJump", "SelfRegulationSCP1", "Heartbeat", "UWaveGestureLibrary",
]
best = {}
for r in rows:
    if float(r.get("alpha", 0.1)) != 0.1:
        continue
    k = (r["dataset"], r["method_id"])
    if r.get("skipped") or (r.get("mean") is not None and r.get("returncode", 0) == 0):
        best[k] = r
    elif k not in best:
        best[k] = r

# measured minutes by dataset from successful jobs
mins = {}
for r in rows:
    if r.get("mean") is None or r.get("returncode", 1) != 0:
        continue
    mins.setdefault(r["dataset"], []).append(float(r.get("minutes") or 0))

est = {
    "DuckDuckGeese": 55.0,
    "PenDigits": 25.0,
    "StandWalkJump": 2.0,
    "SelfRegulationSCP1": 10.0,
    "Heartbeat": 6.0,
    "UWaveGestureLibrary": 4.0,
}
for ds, vals in mins.items():
    if vals:
        est[ds] = sorted(vals)[len(vals) // 2]

pending = []
for ds in order:
    for m in methods:
        r = best.get((ds, m))
        ok = r is not None and (r.get("skipped") or (r.get("mean") is not None and r.get("returncode", 0) == 0))
        if not ok:
            pending.append((ds, m, "fail" if r and r.get("mean") is None else "todo", est.get(ds, 5.0)))

print(f"pending_cells={len(pending)}")
total = 0.0
by = {}
for ds, m, kind, e in pending:
    by.setdefault(ds, []).append((m, kind, e))
    total += e
    print(f"{ds:24s} {m:16s} {kind:4s} ~{e:.1f}min")
print(f"estimated_total_min={total:.0f} (~{total/60:.1f}h)")
print("median_minutes_by_dataset=", {k: round(est.get(k, 0), 1) for k in order if k in est or k in by})
