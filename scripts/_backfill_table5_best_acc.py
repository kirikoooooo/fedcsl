# -*- coding: utf-8 -*-
"""Backfill Table5 FedCSL Acc from prune_acc_best_setting (joint_scale).

Also updates shared FedCSL(full) Acc in Table3 / align CSV / setting_master.
Does not touch baseline Acc or Train/Mem/Comm.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_prune_acc_best_setting import (  # noqa: E402
    DATASETS,
    RHOS,
    parse_log,
    _spread_id,
)

STATUS = ROOT / "result" / "prune_acc_best_setting" / "status.jsonl"
MASTER = ROOT / "data" / "setting_master_table_a0.1_20r.json"
CSV_PATH = ROOT / "data" / "table3_table5_shared_acc_align.csv"
PAPER = ROOT / "docs" / "paper.MD"
TEX = ROOT / "docs" / "fedcsl_acm.tex"

METHOD_MAP = {
    "fedcsl_full": "FedCSL (full)",
    "sax_spread_r00": "FedCSL spread ρ=0.00",
    "sax_spread_r25": "FedCSL spread ρ=0.25",
    "sax_spread_r50": "FedCSL spread ρ=0.50",
    "sax_spread_r75": "FedCSL spread ρ=0.75",
    "sax_spread_r875": "FedCSL spread ρ=0.875",
}
SHORT = {
    "UWaveGestureLibrary": "UWave",
    "SelfRegulationSCP1": "SCP1",
    "Epilepsy": "Epilepsy",
    "LSST": "LSST",
}


def load_new_acc() -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("status") != "ok":
            continue
        log = ROOT / o["log"]
        stats = parse_log(log.read_text(encoding="utf-8", errors="replace"))
        mid = o["method_id"]
        label = METHOD_MAP[mid]
        rows[(o["dataset"], label)] = {
            "acc_1pct": stats["ft1p_mean"],
            "acc_5pct": stats["ft5p_mean"],
            "acc_svm": stats["svm_last"],
            "ft1p_std": stats.get("ft1p_std"),
            "log": o["log"],
            "method_id": mid,
        }
    return rows


def patch_master(acc: dict) -> None:
    j = json.loads(MASTER.read_text(encoding="utf-8"))
    for ds in DATASETS:
        for row in j["tables"][ds]:
            key = (ds, row["method"])
            if key not in acc:
                continue
            a = acc[key]
            row["acc_1pct"] = a["acc_1pct"]
            row["acc_5pct"] = a["acc_5pct"]
            row["acc_svm"] = a["acc_svm"]
            row["acc_source"] = "prune_acc_best_setting_joint_scale"
            row["acc_log"] = a["log"]
    MASTER.write_text(json.dumps(j, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("patched", MASTER)


def patch_align_csv(acc: dict) -> None:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    fieldnames = list(rows[0].keys()) if rows else []
    out = []
    for r in rows:
        if r.get("method") == "FedCSL" and r.get("dataset_key") in DATASETS:
            ds = r["dataset_key"]
            a = acc[(ds, "FedCSL (full)")]
            alt = None
            # keep previous chosen as alt if different
            if r.get("chosen_source") and r["chosen_source"] != "prune_best_joint_scale":
                alt = (
                    r["chosen_source"],
                    r.get("acc_1pct"),
                    r.get("acc_5pct"),
                    r.get("acc_100pct_svm"),
                )
            r["rule"] = "best_setting_joint_scale_rerun"
            r["chosen_source"] = "prune_best_joint_scale"
            r["acc_1pct"] = f"{a['acc_1pct']:.4f}"
            r["acc_5pct"] = (
                "" if a["acc_5pct"] is None else f"{a['acc_5pct']:.4f}"
            )
            r["acc_100pct_svm"] = f"{a['acc_svm']:.4f}"
            r["config"] = (
                "config/configACF.yml; joint_scale (w_j=1,w_sg=2,KD/ACF off); "
                "K=10,20r,α=0.1,seed=42; result/prune_acc_best_setting/"
            )
            r["artifact"] = a["log"]
            r["note"] = (
                "Table5 FedCSL Acc from joint_scale prune re-run; "
                "Table3 +SCALA Acc aligned to same full."
            )
            if alt:
                r["alt_source"] = alt[0]
                r["alt_acc_1pct"] = alt[1]
        out.append(r)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out)
    print("patched", CSV_PATH)


def _fmt(x) -> str:
    if x is None:
        return "—"
    return f"{float(x):.4f}"


def patch_table3_fedcsl(acc: dict) -> None:
    """Replace FedCSL +SCALA Acc cells in paper.MD and tex to match Table5 full."""
    for ds in DATASETS:
        a = acc[(ds, "FedCSL (full)")]
        short = SHORT[ds]
        a1, a5, a100 = _fmt(a["acc_1pct"]), _fmt(a["acc_5pct"]), _fmt(a["acc_svm"])
        # paper.MD
        md = PAPER.read_text(encoding="utf-8")
        pat_md = re.compile(
            rf"(\| {re.escape(short)} \| FedCSL \| \+SCALA \| )([0-9.]+|—)( \| )([0-9.]+|—)( \| )([0-9.]+|—)( \|)"
        )
        md2, n = pat_md.subn(rf"\g<1>{a1}\g<3>{a5}\g<5>{a100}\g<7>", md, count=1)
        if n:
            PAPER.write_text(md2, encoding="utf-8")
            print(f"paper.MD Table3 {short} FedCSL -> {a1}/{a5}/{a100}")
        else:
            print(f"WARN paper.MD miss {short}")
        # tex
        tex = TEX.read_text(encoding="utf-8")
        a5t = "---" if a5 == "—" else a5
        pat_tex = re.compile(
            rf"(    {re.escape(short)} & FedCSL & \+SCALA & )([0-9.]+|---)( & )([0-9.]+|---)( & )([0-9.]+|---)( \\\\)"
        )
        tex2, n2 = pat_tex.subn(rf"\g<1>{a1}\g<3>{a5t}\g<5>{a100}\g<7>", tex, count=1)
        if n2:
            TEX.write_text(tex2, encoding="utf-8")
            print(f"tex Table3 {short} FedCSL -> {a1}/{a5t}/{a100}")
        else:
            print(f"WARN tex miss {short}")


def main() -> int:
    acc = load_new_acc()
    expect = len(DATASETS) * (1 + len(RHOS))
    if len(acc) != expect:
        print(f"WARN expected {expect} Acc rows, got {len(acc)}")
        for k in sorted(acc):
            print(" ", k, acc[k]["acc_1pct"])
    patch_master(acc)
    patch_align_csv(acc)
    patch_table3_fedcsl(acc)
    # regenerate Table5 body
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts" / "_patch_exp3_table5.py")],
        cwd=str(ROOT),
    )
    # refresh Acc caption note
    for path in (PAPER, TEX):
        t = path.read_text(encoding="utf-8")
        t2 = t.replace(
            "Acc＝设定总表；Train/Mem＝串行干净重测",
            "Acc＝FedCSL 为 joint_scale 剪枝重测、基线仍为对齐后设定总表；Train/Mem＝串行干净重测",
        )
        t2 = t2.replace(
            "Acc from setting master; Train/Mem from serial clean",
            "FedCSL Acc from joint\\_scale prune remesasure, baselines from aligned master; Train/Mem from serial clean",
        )
        if t2 != t:
            path.write_text(t2, encoding="utf-8")
            print("caption note", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
