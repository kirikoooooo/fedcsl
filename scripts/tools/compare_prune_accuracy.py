#!/usr/bin/env python
"""Compare capacity-prune accuracy vs full FedCSL from discover_prune status."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
OUT = ROOT / "data" / "prune_accuracy_compare.md"


def main() -> None:
    by = defaultdict(dict)
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("alpha") != 0.1 or o.get("mean") is None:
            continue
        by[o["dataset"]][o["method_id"]] = float(o["mean"])

    prune_arms = ["sax_spread_r50", "sax_joint_r50", "sax_mass75_r50"]
    rows = []
    for ds, m in by.items():
        if "fedcsl_full" not in m:
            continue
        full = m["fedcsl_full"]
        best_name = None
        best = None
        for a in prune_arms:
            if a not in m:
                continue
            if best is None or m[a] > best:
                best = m[a]
                best_name = a
        rows.append(
            {
                "dataset": ds,
                "fedavg": m.get("fedavg"),
                "full": full,
                "spread": m.get("sax_spread_r50"),
                "joint": m.get("sax_joint_r50"),
                "mass": m.get("sax_mass75_r50"),
                "best": best,
                "best_name": best_name,
                "delta_best": None if best is None else best - full,
                "delta_spread": None
                if "sax_spread_r50" not in m
                else m["sax_spread_r50"] - full,
            }
        )
    rows.sort(
        key=lambda r: (
            r["delta_best"] is None,
            -(r["delta_best"] if r["delta_best"] is not None else -999),
        )
    )

    def f(x):
        return "---" if x is None else f"{x:.4f}"

    lines = []
    lines.append("# 剪枝后精度对照")
    lines.append("")
    lines.append("## 1. Discover-prune（有精度；主表）")
    lines.append("")
    lines.append("- 协议：K=50，α=0.1，20 轮，冻结 encoder，**1% 线性头**（3 seeds）。")
    lines.append("- 来源：`result/discover_prune_rank/status.jsonl`。")
    lines.append("- 剪枝臂：`sax_spread_r50` / `sax_joint_r50` / `sax_mass75_r50`。")
    lines.append("- Δ = 剪枝 − `fedcsl_full`。")
    lines.append("")
    lines.append(
        "| dataset | fedavg | fedcsl_full | spread_r50 | joint_r50 | mass75_r50 | "
        "best prune | Δbest | Δspread |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {f(r['fedavg'])} | {f(r['full'])} | "
            f"{f(r['spread'])} | {f(r['joint'])} | {f(r['mass'])} | "
            f"{r['best_name'] or '---'} | {f(r['delta_best'])} | {f(r['delta_spread'])} |"
        )

    scored = [r for r in rows if r["delta_best"] is not None]
    better = [r for r in scored if r["delta_best"] > 0]
    lines.append("")
    lines.append(
        f"相对 full，至少一种 SAX 剪枝更好：**{len(better)}/{len(scored)}**。"
    )
    lines.append("")
    lines.append("### 剪枝精度相对 full 最好")
    lines.append("")
    for i, r in enumerate(scored[:8], 1):
        lines.append(
            f"{i}. **{r['dataset']}**：{r['best_name']}={r['best']:.4f}，"
            f"full={r['full']:.4f}，Δ={r['delta_best']:+.4f}"
        )

    lines.append("")
    lines.append("## 2. HAR 容量研究 last-10 SVM（K=50，α=0.1，20 轮）")
    lines.append("")
    lines.append("论文 Table 3 所用；matched full-slot ≈ 0.9212。")
    lines.append("")
    lines.append("| variant | Acc | vs full |")
    lines.append("|---|---:|---:|")
    for name, acc in [
        ("spread ρ=0.25", 0.9231),
        ("spread ρ=0.50", 0.9163),
        ("spread ρ=0.75", 0.9203),
        ("spread ρ=0.875", None),
    ]:
        if acc is None:
            lines.append(f"| {name} | --- | --- |")
        else:
            lines.append(f"| {name} | {acc:.4f} | {acc - 0.9212:+.4f} |")

    lines.append("")
    lines.append("## 3. 没有 / 不要混用的数据")
    lines.append("")
    lines.append(
        "- `sax_prune_timing_*`：**只有时间，无 Acc**（6 轮、跳过 SVM）。"
    )
    lines.append(
        "- 近一周 zip 的 `phase_n_capacity_sweep`：随机 shapelet + head-only，"
        "**不是** SAX 槽位剪枝精度。"
    )
    lines.append(
        "- 多 ρ（0.25/0.75/0.875）的跨数据集 1% FT：目前几乎没有；"
        "筛选用的是 ρ≈0.5 三解码器。"
    )

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print("best prune-vs-full:")
    for r in scored[:10]:
        print(
            f"  {r['dataset']:24s} {r['best_name']:16s} "
            f"{r['best']:.4f} full={r['full']:.4f} Δ={r['delta_best']:+.4f}"
        )
    print(f"better {len(better)}/{len(scored)}")


if __name__ == "__main__":
    main()
