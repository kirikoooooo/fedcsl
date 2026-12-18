#!/usr/bin/env python3
"""Build UEA MTS dataset specs CSV + effect/index notes from repo tables.

Reads Multivariate_ts/*/*.ts headers for geometry; joins Acc from
setting_master / loss_methods / compare_200r where available.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS_ROOT = ROOT / "Multivariate_ts"
OUT_CSV = ROOT / "data" / "uea_dataset_specs.csv"
OUT_MD = ROOT / "data" / "uea_dataset_specs.md"
DOCS_CSV = ROOT / "docs" / "uea_dataset_specs.csv"
DOCS_MD = ROOT / "docs" / "uea_dataset_specs.md"

SETTING_MASTER = {
    "FaceDetection",
    "LSST",
    "Epilepsy",
    "RacketSports",
    "NATOPS",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
}
# paper Exp1 / loss focus (HAR is not UEA archive; listed separately if present)
LOSS_FOCUS = {
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "Epilepsy",
    "LSST",
}
COMPARE_200R = LOSS_FOCUS.copy()

SHORT = {
    "UWaveGestureLibrary": "UWave",
    "SelfRegulationSCP1": "SCP1",
    "SelfRegulationSCP2": "SCP2",
    "FaceDetection": "FD",
    "RacketSports": "Racket",
    "SpokenArabicDigits": "ArabicDigits",
    "ArticularyWordRecognition": "AWR",
    "EthanolConcentration": "Ethanol",
    "HandMovementDirection": "HMD",
    "InsectWingbeat": "InsectWB",
    "JapaneseVowels": "JVowels",
    "PhonemeSpectra": "Phoneme",
    "StandWalkJump": "SWJ",
    "DuckDuckGeese": "DDG",
    "CharacterTrajectories": "CharTraj",
    "FingerMovements": "FingerMov",
    "MotorImagery": "MotorImg",
}


def parse_ts(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    meta: dict = {
        "dimensions": None,
        "series_length": None,
        "n_classes": None,
        "equal_length": None,
        "missing": None,
        "desc": "",
    }
    desc_lines: list[str] = []
    in_data = False
    n = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            # keep archive prose (drop empty comment-only)
            body = s.lstrip("#% ").strip()
            if body:
                desc_lines.append(body)
            continue
        if s.startswith("@"):
            key, _, val = s[1:].partition(" ")
            key = key.strip()
            val = val.strip()
            if key == "dimensions":
                meta["dimensions"] = int(val)
            elif key == "seriesLength":
                meta["series_length"] = int(val)
            elif key == "equalLength":
                meta["equal_length"] = val.lower() == "true"
            elif key == "missing":
                meta["missing"] = val.lower() == "true"
            elif key == "classLabel":
                parts = val.split()
                # "true 1.0 2.0 ..." or "true classA classB"
                if parts and parts[0].lower() == "true":
                    meta["n_classes"] = len(parts) - 1
            elif key == "data":
                in_data = True
            continue
        if in_data:
            n += 1
    meta["n_series"] = n
    # short desc: first informative comment sentence
    desc = " ".join(desc_lines)
    desc = re.sub(r"\s+", " ", desc).strip()
    if len(desc) > 220:
        desc = desc[:217].rstrip() + "..."
    meta["desc"] = desc
    return meta


def load_setting_master() -> dict[str, dict[str, dict]]:
    path = ROOT / "data" / "setting_master_table_a0.1_20r.json"
    if not path.is_file():
        return {}
    tables = json.loads(path.read_text(encoding="utf-8")).get("tables", {})
    out: dict[str, dict[str, dict]] = {}
    for ds, rows in tables.items():
        out[ds] = {}
        for r in rows:
            m = r.get("method") or ""
            if m in ("FedAvg", "FedProx", "FedBYOL", "FedU2", "Orchestra"):
                out[ds][m] = r
            elif m.startswith("FedCSL (full)"):
                out[ds]["FedCSL"] = r
    return out


def load_compare_200r() -> dict[str, dict[str, dict]]:
    path = ROOT / "result" / "compare_fedcsl_fedu2_200r" / "status.jsonl"
    out: dict[str, dict[str, dict]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") != "ok":
            continue
        out.setdefault(o["dataset"], {})[o["method"]] = o
    return out


def load_loss_merged_ft1() -> dict[str, dict[str, float]]:
    """Best-effort: parse FedCSL / FedAvg rows from loss_methods_merged.md sections."""
    path = ROOT / "data" / "loss_methods_merged.md"
    out: dict[str, dict[str, float]] = {}
    if not path.is_file():
        return out
    ds = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            ds = line[3:].strip()
            out.setdefault(ds, {})
            continue
        if not ds or not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 4 or parts[0] in ("Group", ""):
            continue
        method = parts[1]
        try:
            ft1 = float(parts[2])
        except ValueError:
            continue
        if method in (
            "FedAvg+SCALA",
            "FedAvg+Joint+SCALA",
            "FedCSL (joint_scale full)",
            "FedAvg",
        ):
            out[ds][method] = ft1
    return out


def fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def analyze(
    ds: str,
    sm: dict,
    cmp200: dict,
    loss: dict,
) -> tuple[str, str]:
    """Return (effect_note, table_index)."""
    notes: list[str] = []
    idxs: list[str] = []

    roles = []
    if ds in SETTING_MASTER:
        roles.append("setting_master_8")
        idxs.append("data/setting_master_table_a0.1_20r.md")
    if ds in LOSS_FOCUS:
        roles.append("loss_focus_4")
        idxs.append("data/loss_methods_merged.md")
        idxs.append("data/scalecl_transfer_*.md")
    if ds in COMPARE_200R:
        idxs.append("data/compare_fedcsl_fedu2_200r.md")
    if ds in (
        "UWaveGestureLibrary",
        "SelfRegulationSCP1",
        "Epilepsy",
        "LSST",
    ):
        idxs.append("data/table3_table5_shared_acc_align.csv")

    row_sm = sm.get(ds, {})
    if row_sm:
        fa = row_sm.get("FedAvg", {}).get("acc_1pct")
        u2 = row_sm.get("FedU2", {}).get("acc_1pct")
        csl = row_sm.get("FedCSL", {}).get("acc_1pct")
        bits = []
        if fa is not None:
            bits.append(f"FedAvg1%={fa:.4f}")
        if u2 is not None:
            bits.append(f"FedU21%={u2:.4f}")
        if csl is not None:
            bits.append(f"FedCSL1%={csl:.4f}")
        if bits:
            notes.append("setting_master(20r): " + ", ".join(bits))
        # who wins FT1 among available
        scores = {
            k: row_sm[k]["acc_1pct"]
            for k in ("FedAvg", "FedProx", "FedBYOL", "FedU2", "Orchestra", "FedCSL")
            if k in row_sm and row_sm[k].get("acc_1pct") is not None
        }
        if scores:
            best = max(scores, key=scores.get)
            worst = min(scores, key=scores.get)
            gap = scores[best] - scores[worst]
            notes.append(
                f"FT1% best={best}({scores[best]:.4f}) "
                f"worst={worst}({scores[worst]:.4f}) gap={gap:.4f}"
            )
            if csl is not None and u2 is not None:
                if csl + 1e-6 < u2:
                    notes.append("20r: FedCSL FT1% 低于 FedU2（少标签 SSL 更强）")
                elif csl > u2 + 1e-6:
                    notes.append("20r: FedCSL FT1% 高于 FedU2")
                else:
                    notes.append("20r: FedCSL≈FedU2 FT1%")

    row200 = cmp200.get(ds, {})
    if row200:
        u2 = row200.get("fedu2", {})
        csl = row200.get("fedcsl", {})
        if u2 or csl:
            notes.append(
                "compare_200r: "
                f"FedU2 FT1%={fmt(u2.get('ft1p_mean'))}/Acc100%={fmt(u2.get('ft100p_mean'))}; "
                f"FedCSL FT1%={fmt(csl.get('ft1p_mean'))}/Acc100%={fmt(csl.get('ft100p_mean'))}"
            )
            if u2.get("ft1p_mean") is not None and csl.get("ft1p_mean") is not None:
                if csl["ft1p_mean"] + 1e-6 < u2["ft1p_mean"]:
                    notes.append("200r: 少标签仍偏 FedU2；看 Acc100% 是否 FedCSL 更强")
            if u2.get("ft100p_mean") is not None and csl.get("ft100p_mean") is not None:
                if csl["ft100p_mean"] > u2["ft100p_mean"] + 1e-6:
                    notes.append("200r: Acc100% FedCSL>FedU2")
                elif csl["ft100p_mean"] + 1e-6 < u2["ft100p_mean"]:
                    notes.append("200r: Acc100% FedCSL<FedU2")

    lm = loss.get(ds, {})
    if lm:
        idxs.append("data/loss_methods_merged.md")
        if "FedCSL (joint_scale full)" in lm and "FedAvg" in lm:
            notes.append(
                f"loss_merged: FedCSL={lm['FedCSL (joint_scale full)']:.4f} "
                f"vs FedAvg={lm['FedAvg']:.4f} (FT1%)"
            )

    if not notes:
        notes.append("尚无本仓库主表 Acc；仅规格可用")
        idxs.append("Multivariate_ts/<name>/*.ts")

    # unique index preserving order
    seen = set()
    idx_u = []
    for x in idxs:
        if x not in seen:
            seen.add(x)
            idx_u.append(x)

    role = ",".join(roles) if roles else "uea_archive_only"
    return role, " | ".join(notes), "; ".join(idx_u)


def main() -> None:
    sm = load_setting_master()
    cmp200 = load_compare_200r()
    loss = load_loss_merged_ft1()

    rows = []
    for ds_dir in sorted(TS_ROOT.iterdir()):
        if not ds_dir.is_dir():
            continue
        name = ds_dir.name
        train_p = ds_dir / f"{name}_TRAIN.ts"
        test_p = ds_dir / f"{name}_TEST.ts"
        if not train_p.is_file() or not test_p.is_file():
            continue
        tr = parse_ts(train_p)
        te = parse_ts(test_p)
        role, effect, index = analyze(name, sm, cmp200, loss)
        dims = tr["dimensions"] if tr["dimensions"] is not None else te["dimensions"]
        length = (
            tr["series_length"]
            if tr["series_length"] is not None
            else te["series_length"]
        )
        n_cls = tr["n_classes"] if tr["n_classes"] else te["n_classes"]
        rows.append(
            {
                "dataset": name,
                "short": SHORT.get(name, name),
                "role": role,
                "n_channels": dims,
                "series_length": length,
                "n_classes": n_cls,
                "n_train": tr["n_series"],
                "n_test": te["n_series"],
                "n_total": tr["n_series"] + te["n_series"],
                "equal_length": tr.get("equal_length"),
                "missing": tr.get("missing"),
                "description": tr["desc"] or te["desc"],
                "sm_fedavg_ft1": fmt(sm.get(name, {}).get("FedAvg", {}).get("acc_1pct")),
                "sm_fedu2_ft1": fmt(sm.get(name, {}).get("FedU2", {}).get("acc_1pct")),
                "sm_fedcsl_ft1": fmt(sm.get(name, {}).get("FedCSL", {}).get("acc_1pct")),
                "cmp200_fedu2_ft1": fmt(
                    cmp200.get(name, {}).get("fedu2", {}).get("ft1p_mean")
                ),
                "cmp200_fedcsl_ft1": fmt(
                    cmp200.get(name, {}).get("fedcsl", {}).get("ft1p_mean")
                ),
                "cmp200_fedu2_acc100": fmt(
                    cmp200.get(name, {}).get("fedu2", {}).get("ft100p_mean")
                ),
                "cmp200_fedcsl_acc100": fmt(
                    cmp200.get(name, {}).get("fedcsl", {}).get("ft100p_mean")
                ),
                "effect_note": effect,
                "table_index": index,
            }
        )

    fields = list(rows[0].keys()) if rows else []
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    DOCS_CSV.write_text(OUT_CSV.read_text(encoding="utf-8"), encoding="utf-8")

    # markdown preview: focus + setting first
    def sort_key(r):
        pri = 0 if "loss_focus" in r["role"] else 1 if "setting_master" in r["role"] else 2
        return (pri, r["dataset"])

    rows_s = sorted(rows, key=sort_key)
    lines = [
        "# UEA MTS dataset specs",
        "",
        "Regenerate: `python scripts/tools/_write_uea_dataset_specs.py`",
        "",
        "Source geometry: `Multivariate_ts/<Dataset>/*_{TRAIN,TEST}.ts`.",
        "Acc columns: `setting_master` = α=0.1 20r FT1%；`cmp200` = FedCSL vs FedU2 @200r。",
        "",
        "| dataset | C | T | cls | train | test | role | effect_note | table_index |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows_s:
        lines.append(
            f"| {r['dataset']} | {r['n_channels']} | {r['series_length']} | "
            f"{r['n_classes']} | {r['n_train']} | {r['n_test']} | {r['role']} | "
            f"{r['effect_note']} | {r['table_index']} |"
        )
    lines.append("")
    text = "\n".join(lines)
    OUT_MD.write_text(text, encoding="utf-8")
    DOCS_MD.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_CSV} ({len(rows)} datasets)")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
