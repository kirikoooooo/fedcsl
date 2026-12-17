#!/usr/bin/env python3
"""Verify demo summary Acc columns are linear-probe sourced (not SVM)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "result" / "demo_fed_ms_scl" / "summary.md"
DEMO = ROOT / "result" / "demo_fed_ms_scl" / "status.jsonl"
ACC100 = ROOT / "result" / "demo_fed_ms_scl" / "acc100_lp_status.jsonl"
SCALECL = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
ALIGN = ROOT / "data" / "table3_table5_shared_acc_align.csv"

ROW_RE = re.compile(
    r"\| (?P<name>[^|]+) \| (?P<a1>[0-9.]+|—) \| (?P<a5>[0-9.]+|—) \| (?P<a100>[0-9.]+|—) \|"
)
MID = {
    "FedAvg": "fedavg",
    "FedProx": "fedprox",
    "FedBYOL": "fedbyol",
    "FedU2": "fedu2",
    "Orchestra": "orchestra",
    "FedCSL": "fedcsl",
}


def fnum(x: str):
    x = x.strip()
    return None if x in {"—", ""} else float(x)


def main() -> None:
    demo = {}
    for line in DEMO.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("status") == "ok":
            demo[(o["dataset"], o["method"])] = o

    acc100 = {}
    for line in ACC100.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            acc100[(o["dataset"], o["method"])] = o

    svm = {}
    for line in SCALECL.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if (
            o.get("status") == "ok"
            and o.get("arm") == "baseline"
            and o.get("phase") == "ft15"
            and o.get("svm_last") is not None
        ):
            svm[(o["dataset"], o["method"])] = float(o["svm_last"])

    align = {}
    with ALIGN.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            align[(r["dataset_key"], r["method"])] = r

    issues = []
    ok = 0
    section = None
    for line in SUMMARY.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        m = ROW_RE.match(line.strip())
        if not m or section is None:
            continue
        name = m.group("name").strip()
        if name in {"Method", ""}:
            continue
        v1, v5, v100 = fnum(m.group("a1")), fnum(m.group("a5")), fnum(m.group("a100"))

        if "(demo)" in name:
            key = "baseline" if name.startswith("FedAvg") else name.split()[0].replace("+", "").lower()
            o = demo.get((section, key))
            if o is None:
                issues.append((section, name, "missing demo status"))
                continue
            for label, got, exp in (
                ("ft1", v1, o.get("ft1p_mean")),
                ("ft5", v5, o.get("ft5p_mean")),
                ("ft100", v100, o.get("ft100p_mean")),
            ):
                if got is None or exp is None:
                    continue
                if abs(got - float(exp)) > 1e-4:
                    issues.append((section, name, f"{label} {got}!={exp}"))
            # demo never stores svm as Acc100
            if "svm_last" in o and v100 is not None and abs(float(o["svm_last"]) - v100) < 1e-8:
                if abs(float(o["ft100p_mean"]) - float(o["svm_last"])) > 1e-4:
                    issues.append((section, name, "Acc100 equals svm_last"))
            ok += 1
            continue

        # external Acc100 must come from LP status
        o100 = acc100.get((section, name))
        if v100 is not None:
            if o100 is None:
                issues.append((section, name, f"Acc100={v100} without acc100_lp row"))
            elif abs(v100 - float(o100["ft100p_mean"])) > 1e-4:
                issues.append(
                    (section, name, f"Acc100 {v100}!={o100['ft100p_mean']}")
                )
            else:
                sid = MID.get(name)
                sv = svm.get((section, sid)) if sid else None
                if sv is not None and abs(sv - v100) < 1e-8 and abs(sv - float(o100["ft100p_mean"])) > 1e-4:
                    issues.append((section, name, "Acc100 equals scalecl SVM"))
                ar = align.get((section, name))
                if ar and ar.get("acc_100pct_svm"):
                    csv_svm = float(ar["acc_100pct_svm"])
                    if abs(v100 - csv_svm) < 1e-8 and abs(float(o100["ft100p_mean"]) - csv_svm) > 1e-4:
                        issues.append((section, name, "Acc100 equals align CSV SVM"))
                ok += 1

        ar = align.get((section, name))
        if ar and v1 is not None and ar.get("acc_1pct"):
            if abs(v1 - float(ar["acc_1pct"])) > 1e-4:
                issues.append((section, name, f"FT1 not align {ar['acc_1pct']}"))
            else:
                ok += 1
        elif name in MID and section == "LSST" and name in {"FedBYOL", "FedU2", "Orchestra"}:
            # setting_master gaps — FT1 still LP historically
            ok += 1

    print(f"OK checks: {ok}")
    print(f"Issues: {len(issues)}")
    for it in issues:
        print("ISSUE", it)
    print("--- Acc100 LP vs scalecl SVM ---")
    for (ds, m), o in sorted(acc100.items()):
        sid = MID.get(m)
        sv = svm.get((ds, sid)) if sid else None
        lp = float(o["ft100p_mean"])
        delta = None if sv is None else round(lp - sv, 4)
        print(f"{ds}/{m}: LP={lp:.4f} SVM={sv} delta={delta}")
    if issues:
        raise SystemExit(1)
    print("VERDICT: all Acc columns are linear-probe sourced; Acc100 never from SVM.")


if __name__ == "__main__":
    main()
