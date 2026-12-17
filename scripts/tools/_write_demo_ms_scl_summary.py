#!/usr/bin/env python3
"""Merge demo Fed-MS-SCL results with external baselines into summary.md.

Acc 1%/5%/100% columns are linear probe only. Never put last-round SVM into Acc100%.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "result" / "demo_fed_ms_scl" / "status.jsonl"
ACC100_LP = ROOT / "result" / "demo_fed_ms_scl" / "acc100_lp_status.jsonl"
ALIGN = ROOT / "data" / "table3_table5_shared_acc_align.csv"
SCALECL_STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
OUT = ROOT / "result" / "demo_fed_ms_scl" / "summary.md"

DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
]
DEMO_METHODS = ["baseline", "mirc", "fpdc", "mcpc", "fcsc", "mscc"]
BASE_ORDER = ["FedAvg", "FedProx", "FedBYOL", "FedU2", "Orchestra", "FedCSL"]
METHOD_TO_SCALECL = {
    "FedAvg": "fedavg",
    "FedProx": "fedprox",
    "FedBYOL": "fedbyol",
    "FedU2": "fedu2",
    "Orchestra": "orchestra",
    "FedCSL": "fedcsl",
}


def fmt(x) -> str:
    return "—" if x is None else f"{float(x):.4f}"


def _load_scalecl_ft100() -> dict[tuple[str, str], float]:
    """Prefer newest baseline arm with ft100p_mean (linear probe)."""
    best: dict[tuple[str, str], dict] = {}
    if not SCALECL_STATUS.is_file():
        return {}
    for line in SCALECL_STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") != "ok" or o.get("arm") != "baseline":
            continue
        if o.get("ft100p_mean") is None:
            continue
        key = (o["dataset"], o["method"])
        prev = best.get(key)
        if prev is None or float(o.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0):
            best[key] = o
    return {k: float(v["ft100p_mean"]) for k, v in best.items()}


def _load_demo_acc100_lp() -> dict[tuple[str, str], float]:
    """Display-name keys (FedAvg, …) from dedicated Acc100 LP backfill."""
    best: dict[tuple[str, str], dict] = {}
    if not ACC100_LP.is_file():
        return {}
    for line in ACC100_LP.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") != "ok" or o.get("ft100p_mean") is None:
            continue
        key = (o["dataset"], o["method"])
        best[key] = o
    return {k: float(v["ft100p_mean"]) for k, v in best.items()}


def _lp100_for(ds: str, method: str, demo_lp: dict, scalecl_lp: dict) -> float | None:
    if (ds, method) in demo_lp:
        return demo_lp[(ds, method)]
    sid = METHOD_TO_SCALECL.get(method)
    if sid is None:
        return None
    return scalecl_lp.get((ds, sid))


def main() -> None:
    demo: dict[tuple[str, str], dict] = {}
    if STATUS.is_file():
        for line in STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("status") == "ok":
                demo[(o["dataset"], o["method"])] = o

    ft100_lp = _load_scalecl_ft100()
    demo_lp = _load_demo_acc100_lp()

    ext: dict[str, dict[str, dict]] = {ds: {} for ds in DATASETS}
    with ALIGN.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds = r["dataset_key"]
            if ds not in ext:
                continue
            m = r["method"]
            # Acc100% only from linear probe sources; CSV acc_100pct_svm is legacy.
            ext[ds][m] = {
                "ft1": float(r["acc_1pct"]) if r["acc_1pct"] else None,
                "ft5": float(r["acc_5pct"]) if r["acc_5pct"] else None,
                "acc100": _lp100_for(ds, m, demo_lp, ft100_lp),
                "src": "ext",
            }

    master = json.loads(
        (ROOT / "data" / "setting_master_table_a0.1_20r.json").read_text(encoding="utf-8")
    )
    for ds in DATASETS:
        for r in master.get("tables", {}).get(ds, []):
            m = r.get("method")
            if m not in BASE_ORDER:
                continue
            if m in ext[ds] and ext[ds][m].get("ft1") is not None:
                # Keep align FT1/5; only fill Acc100 LP if still missing.
                if ext[ds][m].get("acc100") is None:
                    ext[ds][m]["acc100"] = _lp100_for(ds, m, demo_lp, ft100_lp)
                continue
            ft1 = r.get("acc_1pct")
            ft5 = r.get("acc_5pct")
            if ft1 is None:
                continue
            ext[ds][m] = {
                "ft1": float(ft1),
                "ft5": None if ft5 is None else float(ft5),
                "acc100": _lp100_for(ds, m, demo_lp, ft100_lp),
                "src": "ext · setting_master",
            }

    lines = [
        "# Demo: FedAvg + Fed-MS-SCL losses vs external baselines",
        "",
        "Protocol: K=10, 20r, α=0.1, seed=42; **Acc 1%/5%/100% = linear probe only**.",
        "Isolation: `demo/fed_ms_scl` monkey-patch; formal `train.py` untouched.",
        "",
        "External FT1%/5% from `data/table3_table5_shared_acc_align.csv` (+ setting_master gaps).",
        "- **Acc100%**：只填线性探针（`--ft-ratios` 含 `1.0`）。旧 SVM **不再**写入此列。",
        "- 外部 Acc100% 优先 `acc100_lp_status.jsonl`（对齐表同 ckpt FT-only），否则 scalecl `ft100p_mean`；仍缺则 `—`。",
        "- LSST 外部部分源为 K=50；本 demo 为 K=10（见 align CSV note）。",
        "",
    ]

    for ds in DATASETS:
        lines += [
            f"## {ds}",
            "",
            "| Method | FT 1% | FT 5% | Acc100% | source |",
            "|---|---:|---:|---:|---|",
        ]
        for m in BASE_ORDER:
            e = ext.get(ds, {}).get(m)
            if not e or e["ft1"] is None:
                lines.append(f"| {m} | — | — | — | ext (missing) |")
                continue
            src = e.get("src", "ext")
            if m == "FedCSL":
                src = "ext · joint_scale full"
            if e.get("acc100") is None:
                src = f"{src} · Acc100 pending LP"
            lines.append(
                f"| {m} | {fmt(e['ft1'])} | {fmt(e['ft5'])} | {fmt(e['acc100'])} | {src} |"
            )
        lines.append("| | | | | |")
        for m in DEMO_METHODS:
            o = demo.get((ds, m))
            label = "FedAvg (demo)" if m == "baseline" else f"+{m.upper()} (demo)"
            if not o:
                lines.append(f"| {label} | — | — | — | pending |")
                continue
            lines.append(
                f"| {label} | {fmt(o.get('ft1p_mean'))} | {fmt(o.get('ft5p_mean'))} | "
                f"{fmt(o.get('ft100p_mean'))} | demo |"
            )
        lines.append("")

    lines.append(
        "Acc100% = frozen-encoder linear probe at ratio 1.0. SVM is not used for this column."
    )
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
