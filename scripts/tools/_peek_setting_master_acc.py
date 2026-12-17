#!/usr/bin/env python3
import json
from pathlib import Path

m = json.loads(
    Path("data/setting_master_table_a0.1_20r.json").read_text(encoding="utf-8")
)
for ds in ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]:
    print("==", ds)
    for r in m["tables"].get(ds, []):
        if r.get("method") not in {
            "FedAvg",
            "FedProx",
            "FedBYOL",
            "FedU2",
            "Orchestra",
            "FedCSL",
        }:
            continue
        keys = sorted(r.keys())
        print(
            r.get("method"),
            {k: r.get(k) for k in keys if "acc" in k.lower() or k in ("source", "artifact", "log", "ckpt")},
        )
