#!/usr/bin/env python
"""Rank FedCSL vs FedAvg using the recent-week results zip summaries."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMDIR = ROOT / "result" / "_week_summaries"
OUT_MD = ROOT / "data" / "noniid_week_fedcsl_best.md"
OUT_JSON = ROOT / "data" / "noniid_week_fedcsl_best.json"
ZIP_NAME = "result/fedcsl_recent_week_results_2026-12-07_to_2026-12-14.zip"


def ratio_mean(ratios, target: float = 0.01):
    if not ratios:
        return None
    for k, v in ratios.items():
        if abs(float(k) - target) < 1e-9:
            if v is None:
                return None
            if isinstance(v, dict):
                out = v.get("mean", v.get("accuracy"))
                return None if out is None else float(out)
            return float(v)
    return None


def fmt(x):
    return "---" if x is None else f"{x:.4f}"


def get_acc(block, a: float):
    if block is None:
        return None
    for k, v in block.items():
        if abs(float(k) - a) < 1e-9:
            if isinstance(v, dict):
                return v.get("mean") or v.get("accuracy") or v.get("acc")
            return float(v)
    return None


def main() -> None:
    j_avg = json.loads((SUMDIR / "uea30_fedavg_alpha_all30" / "summary.json").read_text(encoding="utf-8"))
    j_csl = json.loads((SUMDIR / "uea30_ft_ratios" / "summary.json").read_text(encoding="utf-8"))
    j_har = json.loads((SUMDIR / "har_sleepedf_baselines" / "summary.json").read_text(encoding="utf-8"))

    fa = {}
    fa_sens = {}
    for item in j_avg["datasets"]:
        ds = item["dataset"]
        row = {}
        for a, cell in item.get("alphas", {}).items():
            r = cell.get("ratios") or {}
            row[float(a)] = {
                "1%": ratio_mean(r, 0.01),
                "5%": ratio_mean(r, 0.05),
                "100%": ratio_mean(r, 1.0),
            }
        fa[ds] = row
        a01 = row.get(0.1, {}).get("1%")
        a10 = row.get(10.0, {}).get("1%")
        if a01 is not None and a10 is not None:
            fa_sens[ds] = a01 - a10

    fc = {}
    for item in j_csl["datasets"]:
        ds = item["dataset"]
        r = item.get("ratios") or {}
        fc[ds] = {
            "1%": ratio_mean(r, 0.01),
            "5%": ratio_mean(r, 0.05),
            "10%": ratio_mean(r, 0.1),
            "20%": ratio_mean(r, 0.2),
            "50%": ratio_mean(r, 0.5),
            "100%": ratio_mean(r, 1.0),
        }

    rows = []
    for ds in sorted(set(fa) | set(fc)):
        c = fc.get(ds, {})
        a = fa.get(ds, {}).get(0.1, {})
        if c.get("1%") is None or a.get("1%") is None:
            continue
        d1 = c["1%"] - a["1%"]
        d5 = (
            c["5%"] - a["5%"]
            if c.get("5%") is not None and a.get("5%") is not None
            else None
        )
        d100 = (
            c["100%"] - a["100%"]
            if c.get("100%") is not None and a.get("100%") is not None
            else None
        )
        rows.append(
            {
                "dataset": ds,
                "fedcsl_1": c["1%"],
                "fedavg_1": a["1%"],
                "delta_1": d1,
                "fedcsl_5": c.get("5%"),
                "fedavg_5": a.get("5%"),
                "delta_5": d5,
                "fedcsl_100": c.get("100%"),
                "fedavg_100": a.get("100%"),
                "delta_100": d100,
                "fa_sens_1": fa_sens.get(ds),
            }
        )
    rows.sort(key=lambda x: x["delta_1"], reverse=True)
    wins = [r for r in rows if r["delta_1"] > 0]

    lines = []
    lines.append("# 近一周归档：non-IID 下 FedCSL 相对优势数据集")
    lines.append("")
    lines.append(f"数据源：`{ZIP_NAME}`")
    lines.append("")
    lines.append("## 协议")
    lines.append("")
    lines.append(
        "- **UEA30**：K=10，seed=42，20 轮预训练，Dirichlet `α=0.1`，"
        "冻结 encoder + 分层标签线性头（3 seeds），全测试集。"
    )
    lines.append("- FedCSL：`uea30_ft_ratios`（α=0.1 checkpoint）。")
    lines.append("- FedAvg：`uea30_fedavg_alpha_all30` 同协议同 α 的 ratio 表。")
    lines.append(
        "- **HAR / SleepEDF**：`har_sleepedf_baselines`，1% 线性头，α 扫描；"
        "SleepEDF 为诊断子集（train 10% / test 20%）。"
    )
    lines.append("- 主排序：`Δ@1% = FedCSL − FedAvg`（最稀缺标签）。")
    lines.append("")
    lines.append("## A. UEA30 @ α=0.1：按 FedCSL−FedAvg（1%）排序")
    lines.append("")
    lines.append(
        "| rank | dataset | FedCSL 1% | FedAvg 1% | Δ1% | FedCSL 5% | FedAvg 5% | Δ5% | "
        "FedCSL 100% | FedAvg 100% | Δ100% | FedAvg(1%:α0.1−α10) |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['dataset']} | {fmt(r['fedcsl_1'])} | {fmt(r['fedavg_1'])} | "
            f"{fmt(r['delta_1'])} | {fmt(r['fedcsl_5'])} | {fmt(r['fedavg_5'])} | "
            f"{fmt(r['delta_5'])} | {fmt(r['fedcsl_100'])} | {fmt(r['fedavg_100'])} | "
            f"{fmt(r['delta_100'])} | {fmt(r['fa_sens_1'])} |"
        )

    lines.append("")
    lines.append(f"1% 上 FedCSL > FedAvg：**{len(wins)}/{len(rows)}** 个数据集。")
    lines.append("")
    lines.append("### 相对最好（建议优先用于 non-IID 叙事）")
    lines.append("")
    # Prefer clear wins; also keep strong absolute CSL with non-negative margin.
    top = [r for r in rows if r["delta_1"] >= 0.02][:8]
    if len(top) < 5:
        top = [r for r in rows if r["delta_1"] >= 0.0][:8]
    for i, r in enumerate(top, 1):
        bits = [f"Δ1%={r['delta_1']:+.4f}"]
        if r["delta_5"] is not None:
            bits.append(f"Δ5%={r['delta_5']:+.4f}")
        if r["delta_100"] is not None:
            bits.append(f"Δ100%={r['delta_100']:+.4f}")
        if r["fa_sens_1"] is not None:
            bits.append(f"FedAvg异质差(α0.1−α10)={r['fa_sens_1']:+.4f}")
        lines.append(f"{i}. **{r['dataset']}**：{'；'.join(bits)}")

    lines.append("")
    lines.append("## B. HAR / SleepEDF：1% 线性头 × Dirichlet α")
    lines.append("")

    har_items = j_har.get("datasets") or []
    har_rank = []
    for item in har_items:
        ds = item["dataset"]
        meths = item.get("points") or {}
        note = item.get("protocol_note") or ""
        lines.append(f"### {ds}")
        if note:
            lines.append("")
            lines.append(f"协议备注：{note}")
        lines.append("")
        als = sorted({float(a) for m in meths.values() for a in m.keys()})
        lines.append(
            "| Method | "
            + " | ".join(f"α={a:g}" for a in als)
            + " | meanΔ vs FedAvg |"
        )
        lines.append("|---|" + "---:|" * len(als) + "---:|")
        fa_key = next((k for k in meths if k.lower() == "fedavg"), None)
        csl_key = next((k for k in meths if "fedcsl" in k.lower()), None)
        # stable display order
        order = ["fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"]
        keys = [k for k in order if k in meths] + [k for k in meths if k not in order]
        for m in keys:
            block = meths[m]
            vals = [get_acc(block, a) for a in als]
            mean_d = None
            if fa_key and m != fa_key:
                deltas = []
                for a in als:
                    c = get_acc(block, a)
                    f = get_acc(meths[fa_key], a)
                    if c is not None and f is not None:
                        deltas.append(c - f)
                if deltas:
                    mean_d = sum(deltas) / len(deltas)
            elif m == fa_key:
                mean_d = 0.0
            lines.append(
                "| "
                + m
                + " | "
                + " | ".join(fmt(v) for v in vals)
                + " | "
                + fmt(mean_d)
                + " |"
            )
        lines.append("")
        if csl_key and fa_key:
            pairs = []
            for a in als:
                c = get_acc(meths[csl_key], a)
                f = get_acc(meths[fa_key], a)
                if c is not None and f is not None:
                    pairs.append((a, c - f, c, f))
            pairs.sort(key=lambda x: x[1], reverse=True)
            lines.append("FedCSL − FedAvg 最好的 α：")
            for a, d, c, f in pairs[:3]:
                lines.append(
                    f"- α={a:g}: Δ={d:+.4f}（FedCSL {c:.4f} vs FedAvg {f:.4f}）"
                )
                har_rank.append(
                    {
                        "dataset": ds,
                        "alpha": a,
                        "delta": d,
                        "fedcsl": c,
                        "fedavg": f,
                    }
                )
            lines.append("")
            lines.append("FedCSL 相对全体基线的名次（1=最优）：")
            for a in als:
                scores = []
                for m, block in meths.items():
                    v = get_acc(block, a)
                    if v is not None:
                        scores.append((m, v))
                scores.sort(key=lambda x: x[1], reverse=True)
                rank = next(
                    (i for i, (m, _) in enumerate(scores, 1) if m == csl_key),
                    None,
                )
                csl_v = get_acc(meths[csl_key], a)
                best_m, best_v = scores[0]
                lines.append(
                    f"- α={a:g}: rank {rank}/{len(scores)}，"
                    f"FedCSL={fmt(csl_v)}，best={best_m} {fmt(best_v)}"
                )
            lines.append("")

    lines.append("## C. 综合挑选结论")
    lines.append("")
    lines.append(
        "结合 UEA30（α=0.1，1% FT）与 HAR/SleepEDF α 扫描，"
        "**FedCSL 相对最好、建议优先用于 non-IID 实验叙事**的数据集："
    )
    lines.append("")
    pick = []
    for r in top[:5]:
        pick.append(r["dataset"])
    # HAR strong non-IID cell
    har_best = [x for x in har_rank if x["dataset"] == "HAR"]
    if har_best:
        har_best.sort(key=lambda x: x["delta"], reverse=True)
        if har_best[0]["delta"] > 0:
            pick.append(f"HAR@α={har_best[0]['alpha']:g}")
    sleep_best = [x for x in har_rank if x["dataset"] == "SleepEDF"]
    if sleep_best:
        sleep_best.sort(key=lambda x: x["delta"], reverse=True)
        if sleep_best[0]["delta"] > 0:
            pick.append(f"SleepEDF@α={sleep_best[0]['alpha']:g}")
    for i, name in enumerate(dict.fromkeys(pick), 1):
        lines.append(f"{i}. {name}")
    lines.append("")
    lines.append(
        "说明：UEA30 对比是同一协议的 1% 线性头；"
        "HAR/SleepEDF 是同协议 α 矩阵。未混入 200 轮 SVM 主表。"
    )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "source_zip": ZIP_NAME,
                "uea30_alpha0.1_rank_by_delta1pct": rows,
                "har_sleepedf_fedcsl_minus_fedavg": har_rank,
                "recommended": list(dict.fromkeys(pick)),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {OUT_MD}")
    print("TOP Δ1%:")
    for r in rows[:10]:
        print(
            f"  {r['dataset']:28s} Δ1%={r['delta_1']:+.4f} "
            f"CSL={r['fedcsl_1']:.4f} AVG={r['fedavg_1']:.4f}"
        )
    print(f"wins {len(wins)}/{len(rows)}")
    print("recommended:", pick)


if __name__ == "__main__":
    main()
