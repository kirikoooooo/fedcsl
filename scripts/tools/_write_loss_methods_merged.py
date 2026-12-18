#!/usr/bin/env python3
"""Merge FedSSL / MS-SCL / FedAvg+SCALA Acc tables into one markdown (+ CSV)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = [
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
]
ACC100_STATUS = ROOT / "result/scalecl_transfer/acc100_lp_fedavg/status.jsonl"


def _f(x: str | None) -> str:
    if x is None:
        return "—"
    x = x.strip()
    if not x or x in {"—", "-", "–", "null", "None"}:
        return "—"
    # strip ± std if present
    m = re.match(r"^([0-9.]+)", x)
    return m.group(1) if m else x


def parse_md_tables(path: Path) -> dict[str, list[dict]]:
    """Parse ## Dataset sections with | Method | FT 1% | FT 5% | Acc100% ... |"""
    text = path.read_text(encoding="utf-8")
    out: dict[str, list[dict]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out.setdefault(cur, [])
            continue
        if cur is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        if cells[0].lower() in {"method", "combo", "---"} or set(cells[0]) <= {"-", ":"}:
            continue
        if not cells[0] or cells[0] == "":
            continue
        name, ft1, ft5, acc = cells[0], cells[1], cells[2], cells[3]
        out[cur].append(
            {
                "method": name,
                "ft1": _f(ft1),
                "ft5": _f(ft5),
                "acc100": _f(acc),
            }
        )
    return out


def load_fedavg_scala_acc100() -> dict[tuple[str, str], str]:
    """(dataset, arm) -> Acc100% LP mean from FT-only backfill."""
    out: dict[tuple[str, str], str] = {}
    if not ACC100_STATUS.is_file():
        return out
    for line in ACC100_STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft100p_mean") is not None:
            out[(o["dataset"], o["arm"])] = f"{float(o['ft100p_mean']):.4f}"
    return out


def parse_scalecl_fedavg(path: Path, acc100: dict[tuple[str, str], str]) -> dict[str, dict]:
    """Return {scale_only|joint_scale: {ft1, ft5, svm, acc100}} for fedavg row."""
    text = path.read_text(encoding="utf-8")
    ds = path.stem.replace("scalecl_transfer_", "")
    arms: dict[str, dict] = {}
    arm = None
    for line in text.splitlines():
        if "scale_only vs baseline" in line:
            arm = "scale_only"
            continue
        if "joint_scale vs baseline" in line or "Joint+ScaleCL" in line:
            arm = "joint_scale"
            continue
        if arm is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells or cells[0].lower() != "fedavg":
            continue
        # Method | Base SVM | +Arm SVM | Δ | Base FT1 | +Arm FT1 | Δ | Base FT5 | +Arm FT5 | Δ
        if len(cells) < 10:
            continue
        arms[arm] = {
            "ft1": _f(cells[5]),
            "ft5": _f(cells[8]),
            "svm": _f(cells[2]),
            "acc100": acc100.get((ds, arm), "—"),
        }
    return arms


def main() -> None:
    fedssl = parse_md_tables(ROOT / "result/fedssl_extra/summary.md")
    singles = parse_md_tables(ROOT / "result/demo_fed_ms_scl/summary.md")
    combos = parse_md_tables(ROOT / "result/demo_fed_ms_scl_combos/summary.md")
    acc100 = load_fedavg_scala_acc100()

    rows: list[dict] = []
    sections: dict[str, list[tuple[str, str, str, str, str, str]]] = {d: [] for d in DATASETS}

    for ds in DATASETS:
        # --- FedSSL ---
        for r in fedssl.get(ds, []):
            item = ("FedSSL", r["method"], r["ft1"], r["ft5"], r["acc100"], "fedssl_extra")
            sections[ds].append(item)
            rows.append({"dataset": ds, "group": item[0], "method": item[1],
                         "ft1": item[2], "ft5": item[3], "acc100": item[4], "source": item[5]})

        # --- FedAvg + SCALA (FT1/5 from scalecl md; Acc100 from LP backfill) ---
        sc = parse_scalecl_fedavg(ROOT / f"data/scalecl_transfer_{ds}.md", acc100)
        for arm, label in (
            ("scale_only", "FedAvg+SCALA"),
            ("joint_scale", "FedAvg+Joint+SCALA"),
        ):
            a = sc.get(arm)
            if not a:
                continue
            note = (
                "scalecl_transfer + acc100_lp_fedavg"
                if a["acc100"] != "—"
                else "scalecl_transfer · Acc100%=LP pending"
            )
            item = ("FedAvg+SCALA", label, a["ft1"], a["ft5"], a["acc100"], note)
            sections[ds].append(item)
            rows.append({"dataset": ds, "group": item[0], "method": item[1],
                         "ft1": item[2], "ft5": item[3], "acc100": item[4], "source": item[5]})

        # paper FedCSL full (from demo ext row) if present
        for r in singles.get(ds, []):
            if r["method"] == "FedCSL":
                item = ("FedCSL", "FedCSL (joint_scale full)", r["ft1"], r["ft5"], r["acc100"],
                        "demo_fed_ms_scl · ext")
                sections[ds].append(item)
                rows.append({"dataset": ds, "group": item[0], "method": item[1],
                             "ft1": item[2], "ft5": item[3], "acc100": item[4], "source": item[5]})
                break

        # --- MS-SCL singles (demo only) ---
        for r in singles.get(ds, []):
            name = r["method"]
            if not (name.startswith("FedAvg (demo)") or name.startswith("+")):
                continue
            nice = name.replace(" (demo)", "")
            item = ("MS-SCL single", nice, r["ft1"], r["ft5"], r["acc100"], "demo_fed_ms_scl")
            sections[ds].append(item)
            rows.append({"dataset": ds, "group": item[0], "method": item[1],
                         "ft1": item[2], "ft5": item[3], "acc100": item[4], "source": item[5]})

        # --- MS-SCL combos ---
        for r in combos.get(ds, []):
            item = ("MS-SCL combo", r["method"], r["ft1"], r["ft5"], r["acc100"],
                    "demo_fed_ms_scl_combos")
            sections[ds].append(item)
            rows.append({"dataset": ds, "group": item[0], "method": item[1],
                         "ft1": item[2], "ft5": item[3], "acc100": item[4], "source": item[5]})

    md_lines = [
        "# Merged loss / SSL Acc table",
        "",
        "Protocol: K=10, 20r, α=0.1, seed=42（LSST 上 FedAvg+SCALA 转移臂为 K=50，见 `data/scalecl_transfer_LSST.md`）。",
        "**Acc 1%/5%/100% = 线性探针**。FedAvg+SCALA 的 Acc100% 来自 "
        "`result/scalecl_transfer/acc100_lp_fedavg/`（FT-only 回填）；缺则 `—`。",
        "",
        "Sources:",
        "- FedSSL → `result/fedssl_extra/summary.md`",
        "- FedAvg+SCALA / FedAvg+Joint+SCALA → `data/scalecl_transfer_*.md` + Acc100 LP backfill",
        "- FedCSL full → `result/demo_fed_ms_scl/summary.md`（ext · joint_scale）",
        "- MS-SCL 单损失 → `result/demo_fed_ms_scl/summary.md`（demo）",
        "- MS-SCL 组合 → `result/demo_fed_ms_scl_combos/summary.md`",
        "- 配置差异说明 → `docs/fedcsl_vs_fedavg_scala_config.md`",
        "",
        "Regenerate: `python scripts/tools/_write_loss_methods_merged.py`",
        "",
    ]

    for ds in DATASETS:
        md_lines.append(f"## {ds}")
        md_lines.append("")
        md_lines.append("| Group | Method | FT 1% | FT 5% | Acc100% | source |")
        md_lines.append("|---|---|---:|---:|---:|---|")
        prev_g = None
        for g, m, a, b, c, src in sections[ds]:
            if prev_g is not None and g != prev_g:
                md_lines.append("| | | | | | |")
            md_lines.append(f"| {g} | {m} | {a} | {b} | {c} | {src} |")
            prev_g = g
        md_lines.append("")

    body = "\n".join(md_lines) + "\n"
    for rel in (
        "data/loss_methods_merged.md",
        "docs/loss_methods_merged.md",
        "result/loss_methods_merged/summary.md",
    ):
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        print("wrote", p.relative_to(ROOT))

    csv_path = ROOT / "data/loss_methods_merged.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "group", "method", "ft1", "ft5", "acc100", "source"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", csv_path.relative_to(ROOT), "rows=", len(rows))


if __name__ == "__main__":
    main()
