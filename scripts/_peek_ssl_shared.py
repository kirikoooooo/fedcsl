# -*- coding: utf-8 -*-
import json
from pathlib import Path

j = json.loads(Path("data/setting_master_table_a0.1_20r.json").read_text(encoding="utf-8"))
ds_map = {
    "UWave": "UWaveGestureLibrary",
    "SCP1": "SelfRegulationSCP1",
    "Epilepsy": "Epilepsy",
    "LSST": "LSST",
}
# from table3 paper
t3 = {
    ("UWave", "FedBYOL"): (0.6542, 0.6542, 0.9000),
    ("UWave", "FedU2"): (0.6562, 0.6562, 0.9000),
    ("UWave", "Orchestra"): (0.6552, 0.6552, 0.8969),
    ("SCP1", "FedBYOL"): (0.5472, 0.7611, 0.8123),
    ("SCP1", "FedU2"): (0.6166, 0.7907, 0.8259),
    ("SCP1", "Orchestra"): (0.6052, 0.7702, 0.8089),
    ("Epilepsy", "FedBYOL"): (0.5097, 0.5773, 0.8551),
    ("Epilepsy", "FedU2"): (0.5097, 0.5749, 0.8623),
    ("Epilepsy", "Orchestra"): (0.5121, 0.5797, 0.8551),
}
for (short, m), a in t3.items():
    key = ds_map[short]
    row = next(r for r in j["tables"][key] if r["method"] == m)
    b = (row["acc_1pct"], row["acc_5pct"], row["acc_svm"])
    print(f"{short:8s} {m:10s} T3={a} master={b} same={a==b}")
