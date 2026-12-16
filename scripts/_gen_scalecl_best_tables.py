# -*- coding: utf-8 -*-
"""Append best-arm tables to scalecl_transfer_*.md (scale_only vs joint_scale)."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOCS = ROOT / "docs"
TZ = timezone(timedelta(hours=8))

METHODS = ["fedavg", "fedprox", "fedcsl", "fedbyol", "fedu2", "orchestra"]
SECTION_MARK = "## Best arm（scale_only vs joint_scale by FT 1%）"


def parse_mean(cell: str):
    cell = cell.strip()
    if cell in {"—", "-", "---", ""}:
        return None, None
    m = re.match(r"([+-]?\d+(?:\.\d+)?)\s*(?:±\s*([+-]?\d+(?:\.\d+)?))?", cell)
    if not m:
        return None, None
    mean = float(m.group(1))
    std = float(m.group(2)) if m.group(2) else None
    return mean, std


def fmt_acc(mean, std=None):
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def fmt_delta(d):
    if d is None:
        return "—"
    return f"{d:+.4f}"


def parse_arm_table(text: str, header_key: str):
    idx = None
    for line in text.splitlines():
        if line.startswith("## ") and header_key in line:
            idx = text.find(line)
            break
    if idx is None:
        return {}
    chunk = text[idx:]
    nxt = chunk.find("\n## ", 3)
    if nxt > 0:
        chunk = chunk[:nxt]
    rows = {}
    for line in chunk.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if not parts or parts[0].lower() in {"method"} or parts[0].startswith("---"):
            continue
        if parts[0] not in METHODS:
            continue
        while len(parts) < 10:
            parts.append("—")
        base_svm, _ = parse_mean(parts[1])
        plug_svm, _ = parse_mean(parts[2])
        d_svm, _ = parse_mean(parts[3])
        base_ft1, _ = parse_mean(parts[4])
        plug_ft1, std_ft1 = parse_mean(parts[5])
        d_ft1, _ = parse_mean(parts[6])
        base_ft5, _ = parse_mean(parts[7])
        plug_ft5, std_ft5 = parse_mean(parts[8])
        d_ft5, _ = parse_mean(parts[9])
        rows[parts[0]] = {
            "base_svm": base_svm,
            "plug_svm": plug_svm,
            "d_svm": d_svm,
            "base_ft1": base_ft1,
            "plug_ft1": plug_ft1,
            "std_ft1": std_ft1,
            "d_ft1": d_ft1,
            "base_ft5": base_ft5,
            "plug_ft5": plug_ft5,
            "std_ft5": std_ft5,
            "d_ft5": d_ft5,
        }
    return rows


def better(a, b) -> bool:
    def key(r):
        if r is None or r.get("plug_ft1") is None:
            return (-1e9, -1e9, -1e9)
        return (
            r["plug_ft1"],
            r["plug_ft5"] if r["plug_ft5"] is not None else -1e9,
            r["plug_svm"] if r["plug_svm"] is not None else -1e9,
        )

    return key(a) >= key(b)


def strip_old_best(text: str) -> str:
    if SECTION_MARK in text:
        i = text.find(SECTION_MARK)
        text = text[:i].rstrip() + "\n"
    return text.rstrip() + "\n"


def build_best_section(scale_rows, joint_rows):
    lines = [
        SECTION_MARK,
        "",
        "选型：对每个 Method，在 `scale_only`（ScaleCL 代替 Joint）与 `joint_scale`（Joint+ScaleCL）中按 **FT 1%** 取优；并列看 FT 5%，再看 SVM。",
        "",
        "| Method | Best arm | Baseline SVM | Best SVM | ΔSVM | Baseline FT 1% | Best FT 1% | ΔFT 1% | Baseline FT 5% | Best FT 5% | ΔFT 5% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overview_rows = []
    for m in METHODS:
        s = scale_rows.get(m)
        j = joint_rows.get(m)
        if s is None and j is None:
            continue
        if s is None:
            pick, arm = j, "joint_scale"
        elif j is None:
            pick, arm = s, "scale_only"
        elif better(s, j):
            pick, arm = s, "scale_only"
        else:
            pick, arm = j, "joint_scale"
        if pick.get("plug_ft1") is None:
            lines.append(f"| {m} | — | — | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {m} | {arm} | {fmt_acc(pick['base_svm'])} | {fmt_acc(pick['plug_svm'])} | {fmt_delta(pick['d_svm'])} | "
            f"{fmt_acc(pick['base_ft1'])} | {fmt_acc(pick['plug_ft1'], pick['std_ft1'])} | {fmt_delta(pick['d_ft1'])} | "
            f"{fmt_acc(pick['base_ft5'])} | {fmt_acc(pick['plug_ft5'], pick['std_ft5'])} | {fmt_delta(pick['d_ft5'])} |"
        )
        overview_rows.append(
            {
                "method": m,
                "arm": arm,
                "base_ft1": pick["base_ft1"],
                "best_ft1": pick["plug_ft1"],
                "d_ft1": pick["d_ft1"],
                "base_svm": pick["base_svm"],
                "best_svm": pick["plug_svm"],
                "d_svm": pick["d_svm"],
            }
        )
    return "\n".join(lines) + "\n", overview_rows


def process_file(path: Path):
    text = path.read_text(encoding="utf-8")
    scale = parse_arm_table(text, "+ScaleCL only")
    joint = parse_arm_table(text, "+Joint+ScaleCL")
    if not scale and not joint:
        return None
    section, overview_rows = build_best_section(scale, joint)
    text = strip_old_best(text) + "\n" + section
    path.write_text(text, encoding="utf-8")
    (DOCS / path.name).write_text(text, encoding="utf-8")
    return overview_rows


def main():
    overview_all = []
    for path in sorted(DATA.glob("scalecl_transfer_*.md")):
        if path.name == "scalecl_transfer_overview.md":
            continue
        ds = path.stem.replace("scalecl_transfer_", "")
        rows = process_file(path)
        if rows is None:
            print("skip", path.name)
            continue
        for r in rows:
            overview_all.append({"dataset": ds, **r})
        print("updated", path.name, "methods", len(rows))

    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z")
    ov_path = DATA / "scalecl_transfer_overview.md"
    ov = ov_path.read_text(encoding="utf-8")
    ov = re.sub(r"- 更新：.*", f"- 更新：{now}", ov, count=1)
    best_hdr = "## Best arm（按 FT 1% 选型）"
    if best_hdr in ov:
        ov = ov[: ov.find(best_hdr)].rstrip() + "\n"

    lines = [
        "",
        best_hdr,
        "",
        "每个数据集 × Method：在 `scale_only` 与 `joint_scale` 中按 FT 1% 取优（并列看 FT 5% → SVM）。分表见 `data/scalecl_transfer_<DS>.md` 末节。",
        "",
        "| Dataset | Method | Best arm | base FT1% | Best FT1% | ΔFT 1% | Best SVM | ΔSVM |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in overview_all:
        if r["best_ft1"] is None:
            continue
        lines.append(
            f"| {r['dataset']} | {r['method']} | {r['arm']} | "
            f"{fmt_acc(r['base_ft1'])} | {fmt_acc(r['best_ft1'])} | {fmt_delta(r['d_ft1'])} | "
            f"{fmt_acc(r['best_svm'])} | {fmt_delta(r['d_svm'])} |"
        )
    ov = ov.rstrip() + "\n" + "\n".join(lines) + "\n"
    ov_path.write_text(ov, encoding="utf-8")
    (DOCS / "scalecl_transfer_overview.md").write_text(ov, encoding="utf-8")
    print("overview updated,", len(overview_all), "rows")


if __name__ == "__main__":
    main()
