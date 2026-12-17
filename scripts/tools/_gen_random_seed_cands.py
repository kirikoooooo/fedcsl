#!/usr/bin/env python3
"""Generate high-L1 random capacity plan candidates for Acc seed screening."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import discover_capacity as dc  # noqa: E402
import export_prune_baseline_plans as exp  # noqa: E402

DATASETS = ("UWaveGestureLibrary", "Epilepsy")
POOL = list(range(1, 200)) + [2024, 999, 7, 42, 123, 777, 1337, 4096]
N_CANDS = 8


def main() -> None:
    for ds in DATASETS:
        scales, sax = exp._read_sax_plan(
            ROOT / "result/discovery_plans" / f"{ds}_K10_alpha0.1" / "sax" / "spread_r50.csv"
        )
        base = 42 + (abs(hash(ds)) % 10000)
        scored = []
        seen: set[int] = set()
        for s in [base] + [base + x for x in POOL] + POOL:
            s = int(s)
            if s in seen:
                continue
            seen.add(s)
            rng = np.random.default_rng(s)
            plans = []
            dist = 0
            for sp in sax:
                B = sum(int(sp[x]) for x in scales)
                w = {x: float(rng.random() + 1e-6) for x in scales}
                plan, _ = dc.allocate_by_weight(w, scales, 40, B)
                d = dict(plan)
                plans.append(d)
                dist += sum(abs(int(sp[x]) - int(d[x])) for x in scales)
            scored.append((dist, s, plans))
        scored.sort(key=lambda t: (-t[0], t[1]))

        outdir = (
            ROOT / "result/discovery_plans" / f"{ds}_K10_alpha0.1" / "baseline" / "random_cands"
        )
        outdir.mkdir(parents=True, exist_ok=True)
        kept = []
        last_l1 = None
        for dist, s, plans in scored:
            if last_l1 is not None and dist == last_l1:
                continue
            last_l1 = dist
            kept.append((dist, s, plans))
            if len(kept) >= N_CANDS:
                break
        base_row = next(t for t in scored if t[1] == base)
        if not any(s == base for _, s, _ in kept):
            kept.append((base_row[0], base, base_row[2]))

        info = []
        for dist, s, plans in kept:
            p = outdir / f"random_r50_seed{s}.csv"
            exp._write_plan(p, scales, plans)
            info.append({"seed": s, "l1": dist, "path": str(p.relative_to(ROOT))})
            print(f"{ds}: seed={s} L1={dist} -> {p.name}", flush=True)
        (outdir / "candidates.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
