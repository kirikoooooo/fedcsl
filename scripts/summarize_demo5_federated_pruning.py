#!/usr/bin/env python3
"""Summarize post-fix Demo5 federated Shapelet pruning experiments."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "result" / "demo5_federated_pruning"
MATRIX_SUMMARY = ROOT / "result" / "demo5_shapelet_knapsack" / "summary.json"
DATA_MD = ROOT / "data" / "demo5_federated_pruning_postfix_summary.md"
DOCS_MD = ROOT / "docs" / "demo5_federated_pruning_postfix_summary.md"
OUT_JSON = OUT_ROOT / "postfix_summary.json"

DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
    "HAR",
)
BACKBONES = ("fedavg", "fedu2")
POSTFIX_PREFIXES = (
    "cosfix_v1",
    "cig_v1",
    "mig_v1",
    "fuse_v1",
    "ens_v1",
    "ln_v1",
    "peak_v1",
    "std_v1",
    "balign_v1",
    "cos_v1",
    "top3_v1",
    "abl_v1",
    "branchfuse_v1",
    "cos_v2",
    "div_v1",
    "struct_v1",
    "alleq_v1",
    "branchfuse_v2",
    "pos_v1",
    "branchstruct_v1",
    "ens_v2",
    "cos_v3",
    "novar_v",
    "bank_",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def fmt3(value: Any) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def fmt_ft(rec: Mapping[str, Any]) -> str:
    return "/".join(fmt3(rec.get(k)) for k in ("ft1p_mean", "ft5p_mean", "ft100p_mean"))


def fmt_delta(rec: Mapping[str, Any], base: Mapping[str, Any] | None) -> str:
    if not base:
        return "-"
    parts = []
    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"):
        if rec.get(key) is None or base.get(key) is None:
            parts.append("-")
        else:
            parts.append(f"{100.0 * (float(rec[key]) - float(base[key])):+.2f}pp")
    return "/".join(parts)


def load_full_baselines() -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not MATRIX_SUMMARY.is_file():
        return {}
    data = json.loads(MATRIX_SUMMARY.read_text(encoding="utf-8"))
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in data.get("records", []):
        if rec.get("stage") == "full_r20_ft" and rec.get("status") == "ok":
            out[(str(rec["dataset"]), str(rec["method"]))] = rec
    return out


def load_records() -> List[Dict[str, Any]]:
    records: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]] = {}
    if not OUT_ROOT.is_dir():
        return []
    for path in sorted(OUT_ROOT.rglob("status.jsonl")):
        tag = path.parent.name if path.parent != OUT_ROOT else "main"
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec["_tag"] = tag
            key = (
                tag,
                str(rec.get("dataset")),
                str(rec.get("method")),
                str(rec.get("variant")),
                str(rec.get("allocation")),
                str(rec.get("stage")),
            )
            records[key] = rec
    return list(records.values())


def is_postfix(rec: Mapping[str, Any]) -> bool:
    tag = str(rec.get("tag", rec.get("_tag", "")))
    if rec.get("stage") != "ft" or rec.get("status") != "ok":
        return False
    if tag == "main":
        return str(rec.get("variant")) == "param_magnitude"
    return any(tag.startswith(prefix) for prefix in POSTFIX_PREFIXES)


def family(variant: str) -> str:
    variant = str(variant)
    if variant == "param_magnitude":
        return "param_magnitude"
    if "peak" in variant:
        return "peak"
    if variant.startswith("fed_hybrid") or variant.startswith("fed_fuse"):
        return "fusion"
    if "mig" in variant:
        return "sax_mig"
    if "cig" in variant:
        return "sax_cig"
    if "ig" in variant:
        return "sax_ig"
    if "freq" in variant:
        return "sax_freq"
    return "other"


def sort_key(rec: Mapping[str, Any]) -> Tuple[float, float, float]:
    return (
        float(rec.get("ft100p_mean") or -1.0),
        float(rec.get("ft5p_mean") or -1.0),
        float(rec.get("ft1p_mean") or -1.0),
    )


def render(records: List[Dict[str, Any]], full: Mapping[Tuple[str, str], Dict[str, Any]]) -> str:
    for rec in records:
        path_tag = rec.get("_tag")
        rec["_postfix"] = bool(path_tag) and (
            (path_tag == "main" and rec.get("variant") == "param_magnitude")
            or any(str(path_tag).startswith(prefix) for prefix in POSTFIX_PREFIXES)
        )
    postfix = [r for r in records if r.get("_postfix") and r.get("stage") == "ft" and r.get("status") == "ok"]
    pre = [r for r in records if not r.get("_postfix") and r.get("stage") == "ft" and r.get("status") == "ok"]
    tags = sorted({str(r.get("_tag")) for r in records if r.get("_tag")})
    post_tags = sorted(
        {str(r.get("_tag")) for r in postfix if str(r.get("_tag")) != "main"}
    )
    if any(str(r.get("_tag")) == "main" for r in postfix):
        post_tags.append("main(param_magnitude)")
    pre_tags = sorted({str(r.get("_tag")) for r in pre})

    lines = [
        "# Demo5 联邦无前向 Shapelet 剪枝：Post-fix 汇总",
        "",
        f"- 更新：{now_utc()}",
        f"- 协议：`p=0.5`，`K=10`，`α=0.1`，`seed=42`；FT 1%/5%/100%（3 seeds，`val_split=0.2`）；`load_balanced` 分配。",
        "- SAX cosine 修复：descriptor 与 motif prototype 均先 z-score 再 L2 归一化后计算 cosine；pre-fix 结果不再用于结论。",
        "- `param_magnitude` 不依赖 SAX cosine，因此 `main` 中的该基线仍视为有效。",
        f"- 已发现 tag：{', '.join(f'`{t}`' for t in tags) if tags else '-'}",
        f"- Post-fix tags：{', '.join(f'`{t}`' for t in post_tags) if post_tags else '-'}",
        f"- Pre-fix/excluded tags：{', '.join(f'`{t}`' for t in pre_tags) if pre_tags else '-'}",
        "",
        "## 1. 最佳结果（按 FT 100% 排序）",
        "",
        "数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`。",
        "",
        "| Dataset | Backbone | Rank | Tag | Variant | Full@20 | Arm FT | Δ vs Full@20 |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            base = full.get((dataset, backbone), {})
            rows = sorted(
                [r for r in postfix if r.get("dataset") == dataset and r.get("method") == backbone],
                key=sort_key,
                reverse=True,
            )
            for rank, rec in enumerate(rows[:5], start=1):
                lines.append(
                    f"| {dataset} | {backbone} | {rank} | `{rec['_tag']}` | `{rec['variant']}` | "
                    f"{fmt_ft(base)} | {fmt_ft(rec)} | {fmt_delta(rec, base)} |"
                )
            if not rows:
                lines.append(f"| {dataset} | {backbone} | - | - | - | {fmt_ft(base)} | - | - |")

    lines += [
        "",
        "## 2. 方法族最佳对比",
        "",
        "每格为该 dataset/backbone 下该评分族中 FT 100% 最好的 post-fix 臂；括号内为相对 Full@20 的 Δ100。",
        "",
        "| Dataset | Backbone | Full@20 | param_magnitude | sax_freq | sax_ig | sax_cig | sax_mig | fusion | peak |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    families = ("param_magnitude", "sax_freq", "sax_ig", "sax_cig", "sax_mig", "fusion", "peak")
    for dataset in DATASETS:
        for backbone in BACKBONES:
            base = full.get((dataset, backbone), {})
            cells = []
            for fam in families:
                rows = [
                    r
                    for r in postfix
                    if r.get("dataset") == dataset
                    and r.get("method") == backbone
                    and family(str(r.get("variant"))) == fam
                ]
                if not rows:
                    cells.append("-")
                else:
                    best = max(rows, key=sort_key)
                    delta = ""
                    if base.get("ft100p_mean") is not None and best.get("ft100p_mean") is not None:
                        delta = f" ({100.0 * (float(best['ft100p_mean']) - float(base['ft100p_mean'])):+.2f}pp)"
                    cells.append(f"`{best['variant']}` {fmt3(best.get('ft100p_mean'))}{delta}")
            lines.append(
                f"| {dataset} | {backbone} | {fmt3(base.get('ft100p_mean'))} | " + " | ".join(cells) + " |"
            )

    lines += [
        "",
        "## 3. 全部 Post-fix 结果",
        "",
        "| Dataset | Backbone | Tag | Variant | Allocation | FT 1%/5%/100% | Δ vs Full@20 |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            base = full.get((dataset, backbone), {})
            rows = sorted(
                [r for r in postfix if r.get("dataset") == dataset and r.get("method") == backbone],
                key=sort_key,
                reverse=True,
            )
            for rec in rows:
                lines.append(
                    f"| {dataset} | {backbone} | `{rec['_tag']}` | `{rec['variant']}` | "
                    f"`{rec.get('allocation')}` | {fmt_ft(rec)} | {fmt_delta(rec, base)} |"
                )

    lines += [
        "",
        "## 4. Pre-fix 归档说明",
        "",
        f"- 共 {len(pre)} 条 pre-fix FT 记录，涉及 tags：{', '.join(f'`{t}`' for t in pre_tags) if pre_tags else '-'}。",
        "- 其中 SAX/hybrid 记录均受修复前 cosine 饱和问题影响，不参与最佳结果排序；仅 `param_magnitude` 作为有效基线保留。",
        "",
        "## 5. 产物",
        "",
        f"- 汇总 JSON：`{OUT_JSON.relative_to(ROOT).as_posix()}`",
        f"- 状态流水：`{(OUT_ROOT / 'status.jsonl').relative_to(ROOT).as_posix()}` 及各 tag 子目录。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    records = load_records()
    full = load_full_baselines()
    text = render(records, full)
    DATA_MD.parent.mkdir(parents=True, exist_ok=True)
    DOCS_MD.parent.mkdir(parents=True, exist_ok=True)
    DATA_MD.write_text(text, encoding="utf-8")
    DOCS_MD.write_text(text, encoding="utf-8")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"updated_at": now_utc(), "records": records}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {DATA_MD} ({len(records)} status records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
