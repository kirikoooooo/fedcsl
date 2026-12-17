# -*- coding: utf-8 -*-
from pathlib import Path

md = Path("docs/paper.MD").read_text(encoding="utf-8")
t3 = md.split("**表 3.**")[1].split("### 6.2")[0]
t5 = md.split("**表 5.**")[1].split("### 6.4")[0]


def grab_t3(ds, method, arm):
    for line in t3.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 6 and parts[0] == ds and parts[1] == method and parts[2] == arm:
            return parts[3], parts[4], parts[5]
    return None


def grab_t5(ds, method):
    cur = ""
    for line in t5.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 5 or parts[0] == "数据集":
            continue
        if parts[0] and parts[0] != "---":
            cur = parts[0]
        if cur == ds and parts[1] == method:
            return parts[2], parts[3], parts[4]
    return None


pairs = [
    ("UWave", "FedAvg", "baseline", "FedAvg"),
    ("UWave", "FedProx", "baseline", "FedProx"),
    ("UWave", "FedBYOL", "baseline", "FedBYOL"),
    ("UWave", "FedU2", "baseline", "FedU2"),
    ("UWave", "Orchestra", "baseline", "Orchestra"),
    ("UWave", "FedCSL", "+SCALA", "FedCSL (full)"),
    ("SCP1", "FedAvg", "baseline", "FedAvg"),
    ("SCP1", "FedProx", "baseline", "FedProx"),
    ("SCP1", "FedBYOL", "baseline", "FedBYOL"),
    ("SCP1", "FedU2", "baseline", "FedU2"),
    ("SCP1", "Orchestra", "baseline", "Orchestra"),
    ("SCP1", "FedCSL", "+SCALA", "FedCSL (full)"),
    ("Epilepsy", "FedAvg", "baseline", "FedAvg"),
    ("Epilepsy", "FedProx", "baseline", "FedProx"),
    ("Epilepsy", "FedBYOL", "baseline", "FedBYOL"),
    ("Epilepsy", "FedU2", "baseline", "FedU2"),
    ("Epilepsy", "Orchestra", "baseline", "Orchestra"),
    ("Epilepsy", "FedCSL", "+SCALA", "FedCSL (full)"),
    ("LSST", "FedAvg", "baseline", "FedAvg"),
    ("LSST", "FedProx", "baseline", "FedProx"),
    ("LSST", "FedCSL", "+SCALA", "FedCSL (full)"),
]
print("T3 vs T5 shared Acc:")
bad = 0
for ds, m, arm, t5m in pairs:
    a = grab_t3(ds, m, arm)
    b = grab_t5(ds, t5m)
    def norm(t):
        if t is None:
            return None
        return tuple(
            x.replace("**", "").replace("—", "---") if isinstance(x, str) else x
            for x in t
        )

    ok = norm(a) == norm(b)
    if not ok:
        bad += 1
    print(f"{ds:8s} {m:7s} T3={a} T5={b}  {'OK' if ok else 'DIFF'}")
raise SystemExit(bad)
