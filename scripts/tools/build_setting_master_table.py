#!/usr/bin/env python
"""Build one master table per federated setting (Acc / time / theory comm).

Backfills historical sources with explicit protocol tags in the markdown header.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "setting_master_table_a0.1_20r.md"
OUT_JSON = ROOT / "data" / "setting_master_table_a0.1_20r.json"

COMM = {
    "FedAvg": ("2|θ|", "0"),
    "FedProx": ("2|θ|", "0"),
    "FedBYOL": ("2|θ_agg|", "0"),
    "FedU2": ("2|θ_agg|", "0"),
    "Orchestra": ("2|θ_agg|", "K_ℓ·d ↑"),
    "FedCSL (full)": ("2|θ|", "0"),
    # Theory: active-slot payload shrinks with ρ (up/down both use |θ^(ρ)|).
    "FedCSL spread ρ=0.00": ("2|θ^(ρ)|", "O(R) once ≈0"),
    "FedCSL spread ρ=0.25": ("2|θ^(ρ)|", "O(R) once ≈0"),
    "FedCSL spread ρ=0.50": ("2|θ^(ρ)|", "O(R) once ≈0"),
    "FedCSL spread ρ=0.75": ("2|θ^(ρ)|", "O(R) once ≈0"),
    "FedCSL spread ρ=0.875": ("2|θ^(ρ)|", "O(R) once ≈0"),
}

ORDER = [
    "FedAvg",
    "FedProx",
    "FedBYOL",
    "FedU2",
    "Orchestra",
    "FedCSL (full)",
    "FedCSL spread ρ=0.00",
    "FedCSL spread ρ=0.25",
    "FedCSL spread ρ=0.50",
    "FedCSL spread ρ=0.75",
    "FedCSL spread ρ=0.875",
]

# Acc(SVM) — **only 20-round** sources (no 200r HAR/FD/LSST_results matrices).
# HAR/LSST: last-10 SVM from fine_tuning_* (20r, K=50, α=0.1).
# FaceDetection: last-round SVM only (20r skipped per-round eval).
# HAR prune rows: capacity study last-10 SVM (20r, K=50).
SVM_A01_20R = {
    "HAR": {
        "FedAvg": 0.9240,
        "FedBYOL": 0.9221,
        "FedCSL (full)": 0.9179,
        "FedCSL spread ρ=0.25": 0.9231,
        "FedCSL spread ρ=0.50": 0.9163,
        "FedCSL spread ρ=0.75": 0.9203,
    },
    "FaceDetection": {
        "FedAvg": 0.5718,  # last-round @20r
        "FedBYOL": 0.5576,
        "FedCSL (full)": 0.5778,
    },
    "LSST": {
        "FedAvg": 0.5704,
        "FedU2": 0.5906,
        "FedCSL (full)": 0.5736,
    },
}


# 5% FT from data/fine_tuning_*.md (20 rounds, K=50, α=0.1) — curated paper sets
FT5_20R_K50 = {
    "HAR": {
        "FedAvg": 0.8828,
        "FedBYOL": 0.8906,
        "FedCSL (full)": 0.8649,
    },
    "FaceDetection": {
        "FedAvg": 0.5114,
        "FedBYOL": 0.5227,
        "FedCSL (full)": 0.5315,
    },
    "LSST": {
        "FedAvg": 0.3539,
        "FedU2": 0.3512,
        "FedCSL (full)": 0.3343,
    },
}

# 1% FT from data/fine_tuning_*.md (20 rounds, K=50, α=0.1)
FT1_20R_K50 = {
    "HAR": {
        "FedAvg": 0.7843,
        "FedBYOL": 0.8176,
        "FedU2": 0.8136,
        "Orchestra": 0.8113,
        "FedCSL (full)": 0.7688,
    },
    "FaceDetection": {
        "FedAvg": 0.4987,
        "FedBYOL": 0.5205,
        "FedU2": 0.5049,
        "Orchestra": 0.5015,
        "FedCSL (full)": 0.5104,
    },
    "LSST": {
        # LSST main FT table starts at 5%; 1% from fill_update / orchestra patch
        "FedAvg": 0.2297,
        "FedU2": 0.2443,
        "Orchestra": 0.2497,
        "FedCSL (full)": 0.2330,
    },
}


def f4(x):
    return "---" if x is None else f"{float(x):.4f}"


def f2(x):
    return "---" if x is None else f"{float(x):.2f}"


METHOD_ID_MAP = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedbyol": "FedBYOL",
    "fedu2": "FedU2",
    "orchestra": "Orchestra",
    "fedcsl": "FedCSL (full)",
    "fedcsl_full": "FedCSL (full)",
    "sax_spread_r00": "FedCSL spread ρ=0.00",
    "sax_spread_r25": "FedCSL spread ρ=0.25",
    "sax_spread_r50": "FedCSL spread ρ=0.50",
    "sax_spread_r75": "FedCSL spread ρ=0.75",
    "sax_spread_r875": "FedCSL spread ρ=0.875",
    "spread_r00": "FedCSL spread ρ=0.00",
    "spread_r25": "FedCSL spread ρ=0.25",
    "spread_r50": "FedCSL spread ρ=0.50",
    "spread_r75": "FedCSL spread ρ=0.75",
    "spread_r875": "FedCSL spread ρ=0.875",
}

SVM_TESTACC_RE = re.compile(r"testACC:([0-9.eE+-]+)")
SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)


SSL_TEST_RE = re.compile(r"test_acc=([0-9.eE+-]+)")


def _svm_last_from_text(text: str) -> float | None:
    accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SVM_TESTACC_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SSL_TEST_RE.finditer(text)]
    return accs[-1] if accs else None

def load_discover_1pct():
    by = defaultdict(dict)
    path = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
    if not path.exists():
        return by
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("alpha") != 0.1 or o.get("mean") is None:
            continue
        by[o["dataset"]][o["method_id"]] = float(o["mean"])
    return by


def load_discover_svm_last():
    """Last-round SVM from discover-prune logs (round0 + final eval)."""
    by = defaultdict(dict)
    path = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
    if not path.exists():
        return by
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("alpha") != 0.1 or o.get("mean") is None:
            continue
        if o.get("returncode", 1) != 0:
            continue
        mid = o.get("method_id")
        name = METHOD_ID_MAP.get(mid)
        if name is None:
            continue
        log = o.get("log")
        if not log:
            continue
        p = ROOT / log
        if not p.is_file():
            continue
        svm = _svm_last_from_text(p.read_text(encoding="utf-8", errors="replace"))
        if svm is not None:
            by[o["dataset"]][name] = svm
    return by


def load_fill_results():
    """Acc/timing from result/setting_table_fill/status.jsonl (+ log SVM parse)."""
    path = ROOT / "result" / "setting_table_fill" / "status.jsonl"
    svm = defaultdict(dict)
    ft = defaultdict(dict)
    ft5 = defaultdict(dict)
    train = defaultdict(dict)
    if not path.exists():
        return svm, ft, ft5, train
    best = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") != "ok":
            continue
        key = (o["dataset"], o["kind"], o["method_id"])
        prev = best.get(key)
        if prev is None or float(o.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0):
            best[key] = o
    for o in best.values():
        ds = o["dataset"]
        name = METHOD_ID_MAP.get(o["method_id"])
        if name is None:
            continue
        kind = o["kind"]
        if kind in {"acc", "ssl_ft", "ft_repair", "ft5_gap"}:
            if o.get("ft1p_mean") is not None:
                # ssl_ft / ft_repair overwrite; acc setdefault-like later via update order
                ft[ds][name] = float(o["ft1p_mean"])
            if o.get("ft5p_mean") is not None:
                ft5[ds][name] = float(o["ft5p_mean"])
            svm_v = o.get("svm_last")
            if svm_v is None and o.get("log") and kind == "acc":
                lp = ROOT / o["log"]
                if lp.is_file():
                    svm_v = _svm_last_from_text(
                        lp.read_text(encoding="utf-8", errors="replace")
                    )
            if svm_v is None and o.get("pretrain_log"):
                lp = ROOT / o["pretrain_log"]
                if lp.is_file():
                    svm_v = _svm_last_from_text(
                        lp.read_text(encoding="utf-8", errors="replace")
                    )
            if svm_v is not None:
                svm[ds][name] = float(svm_v)
        elif kind == "timing":
            if o.get("train_mean") is not None:
                train[ds][name] = float(o["train_mean"])
    return svm, ft, ft5, train


def load_prune_timing():
    path = ROOT / "data" / "sax_prune_vs_baselines.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["train_mean"]


def load_stable_timing():
    """Parse data/stable_round_timing.md summary table."""
    path = ROOT / "data" / "stable_round_timing.md"
    if not path.exists():
        return {}
    cols = None
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == "#":
            # header: # | dataset | proxy | fedavg | ...
            cols = cells
            continue
        if cols is None or cells[0] == "---:" or set(cells[0]) <= set("-:"):
            continue
        if not cells[0].isdigit():
            continue
        ds = cells[1]
        row = {}
        name_map = {
            "fedavg": "FedAvg",
            "fedprox": "FedProx",
            "fedbyol": "FedBYOL",
            "fedu2": "FedU2",
            "orchestra": "Orchestra",
            "fedcsl": "FedCSL (full)",
        }
        for i, col in enumerate(cols):
            key = col.lower()
            if key in name_map and i < len(cells):
                v = cells[i]
                if v not in {"-", "---", ""}:
                    try:
                        row[name_map[key]] = float(v)
                    except ValueError:
                        pass
        out[ds] = row
    return out


def load_har_week_1pct():
    path = (
        ROOT
        / "result"
        / "_week_summaries"
        / "har_sleepedf_baselines"
        / "summary.json"
    )
    if not path.exists():
        return {}
    j = json.loads(path.read_text(encoding="utf-8"))
    for item in j.get("datasets", []):
        if item.get("dataset") == "HAR":
            pts = item.get("points", {})
            return {
                "FedAvg": pts.get("fedavg", {}).get("0.1"),
                "FedProx": pts.get("fedprox", {}).get("0.1"),
                "FedBYOL": pts.get("fedbyol", {}).get("0.1"),
                "FedU2": pts.get("fedu2", {}).get("0.1"),
                "Orchestra": pts.get("orchestra", {}).get("0.1"),
                "FedCSL (full)": pts.get("fedcsl", {}).get("0.1"),
            }
    return {}


def load_uea_fedavg_1pct():
    path = (
        ROOT
        / "result"
        / "_week_summaries"
        / "uea30_fedavg_alpha_all30"
        / "summary.json"
    )
    if not path.exists():
        return {}
    j = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for item in j.get("datasets", []):
        cell = (item.get("alphas") or {}).get("0.1") or {}
        ratios = cell.get("ratios") or {}
        for k, val in ratios.items():
            if abs(float(k) - 0.01) < 1e-9:
                out[item["dataset"]] = (
                    val.get("mean") if isinstance(val, dict) else val
                )
                break
    return out


def row(method, svm, ft1, ft5, train, base_train):
    model, extra = COMM[method]
    return {
        "method": method,
        "acc_svm": svm,
        "acc_1pct": ft1,
        "acc_5pct": ft5,
        "train_s": train,
        "x_fedavg": None
        if train is None or base_train in (None, 0)
        else train / base_train,
        "comm_model": model,
        "comm_extra": extra,
    }


def md_table(rows):
    out = [
        "| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        x = "---" if r["x_fedavg"] is None else f"{r['x_fedavg']:.2f}×"
        out.append(
            f"| {r['method']} | {f4(r['acc_svm'])} | {f4(r['acc_1pct'])} | {f4(r.get('acc_5pct'))} | "
            f"{f2(r['train_s'])} | {x} | {r['comm_model']} | {r['comm_extra']} |"
        )
    return "\n".join(out)


def merge_train(ds, prune_t, stable_t, fill_train):
    """Prefer prune-merge table (has spread ρ); else stable_round; fill overlays."""
    out = {}
    st = stable_t.get(ds, {})
    out.update(st)
    pt = prune_t.get(ds, {})
    if pt:
        out["FedAvg"] = pt.get("fedavg", out.get("FedAvg"))
        out["FedProx"] = pt.get("fedprox", out.get("FedProx"))
        out["FedBYOL"] = pt.get("fedbyol", out.get("FedBYOL"))
        out["FedU2"] = pt.get("fedu2", out.get("FedU2"))
        out["Orchestra"] = pt.get("orchestra", out.get("Orchestra"))
        out["FedCSL (full)"] = pt.get("fedcsl_full", out.get("FedCSL (full)"))
        out["FedCSL spread ρ=0.00"] = pt.get("spread_r00")
        out["FedCSL spread ρ=0.25"] = pt.get("spread_r25")
        out["FedCSL spread ρ=0.50"] = pt.get("spread_r50")
        out["FedCSL spread ρ=0.75"] = pt.get("spread_r75")
        out["FedCSL spread ρ=0.875"] = pt.get("spread_r875")
    for k, v in fill_train.get(ds, {}).items():
        if v is not None:
            out[k] = v
    return out


def build_dataset(ds, disc, disc_svm, prune_t, stable_t, fa1, week_har, fill_svm, fill_ft, fill_ft5, fill_train):
    train = merge_train(ds, prune_t, stable_t, fill_train)
    base = train.get("FedAvg")
    # Prefer curated fine_tuning SVM for paper sets; else discover/fill last-round.
    svm = dict(disc_svm.get(ds, {}))
    svm.update(fill_svm.get(ds, {}))
    svm.update(SVM_A01_20R.get(ds, {}))  # curated wins
    ft = {}
    # fine_tuning 20r K50
    ft.update(FT1_20R_K50.get(ds, {}))
    # HAR: FedProx from week baselines if missing
    if ds == "HAR":
        for k, v in week_har.items():
            ft.setdefault(k, v)
        d = disc.get("HAR", {})
        if d.get("sax_spread_r50") is not None:
            ft.setdefault("FedCSL spread ρ=0.50", d["sax_spread_r50"])
    else:
        d = disc.get(ds, {})
        if "FedAvg" not in ft:
            if "fedavg" in d:
                ft["FedAvg"] = d["fedavg"]
            elif ds in fa1:
                ft["FedAvg"] = fa1[ds]
        if "FedCSL (full)" not in ft and "fedcsl_full" in d:
            ft["FedCSL (full)"] = d["fedcsl_full"]
        if "sax_spread_r50" in d:
            ft.setdefault("FedCSL spread ρ=0.50", d["sax_spread_r50"])
    # fill Acc overlays: overwrite discover/sweep; keep curated fine_tuning K50.
    curated = set(FT1_20R_K50.get(ds, {}))
    for k, v in fill_ft.get(ds, {}).items():
        if k in curated:
            continue
        ft[k] = v
    ft5 = dict(FT5_20R_K50.get(ds, {}))
    for k, v in fill_ft5.get(ds, {}).items():
        ft5.setdefault(k, v)  # curated fine_tuning 5% wins
    return [row(m, svm.get(m), ft.get(m), ft5.get(m), train.get(m), base) for m in ORDER]


def main():
    disc = load_discover_1pct()
    disc_svm = load_discover_svm_last()
    fill_svm, fill_ft, fill_ft5, fill_train = load_fill_results()
    prune_t = load_prune_timing()
    stable_t = load_stable_timing()
    fa1 = load_uea_fedavg_1pct()
    week_har = load_har_week_1pct()

    datasets = [
        "HAR",
        "FaceDetection",
        "LSST",
        "Epilepsy",
        "RacketSports",
        "NATOPS",
        "UWaveGestureLibrary",
        "SelfRegulationSCP1",
    ]
    tables = {
        ds: build_dataset(
            ds, disc, disc_svm, prune_t, stable_t, fa1, week_har,
            fill_svm, fill_ft, fill_ft5, fill_train,
        )
        for ds in datasets
    }

    lines = []
    lines.append("# Setting 总表：Dirichlet α=0.1（多源回填版）")
    lines.append("")
    lines.append("> 审计说明见 `data/setting_table_data_audit.md`。")
    lines.append("> **不是所有列同一 run**：SVM / 1% FT / 计时来源不同，已在设定表标明。")
    lines.append("")
    lines.append("## 设定与来源")
    lines.append("")
    lines.append("| 列 | 主协议 | 主要来源 |")
    lines.append("|---|---|---|")
    lines.append(
        "| Acc (SVM) | **仅 20 轮**；HAR/LSST=last-10（`fine_tuning_*`）；"
        "FD=last-round；小 UEA/discover/fill=last-round（`Classification: test=`）。"
        " **不用** 200r 矩阵 | "
        "`fine_tuning_*`；`discover_prune_rank` 日志；`setting_table_fill` |"
    )
    lines.append(
        "| Acc (1% FT) | 冻结 encoder，1% 线性头；"
        "**HAR/FD/LSST 优先 fine_tuning（20r, K=50）**；"
        "小 UEA + spread ρ：discover / `setting_table_fill`（K=10） | "
        "`fine_tuning_*`；`discover_prune_rank`；`setting_table_fill` |"
    )
    lines.append(
        "| Acc (5% FT) | 同 1% 协议，标注比例 5%；"
        "由已有权重 `ft_repair` / SSL `ssl_ft`（strip+FT）补齐 | "
        "`result/setting_table_fill` |"
    )
    lines.append(
        "| Train (s/r) | K=10，α=0.1，6 轮，跳过 SVM，active-slot | "
        "`sax_prune_vs_baselines` + `stable_round_timing` + fill timing |"
    )
    lines.append("| Comm | 理论每客户端每轮 | `fed_comm_complexity.md` |")
    lines.append("")
    lines.append("### 仍然真缺 / 进行中")
    lines.append("")
    lines.append(
        "- **FedBYOL / FedU2 / Orchestra** 的 fill Acc 多格 fail（SSL 下游未写出 1%/SVM），待修后重跑。"
    )
    lines.append(
        "- HAR / FaceDetection / SelfRegulationSCP1 的剩余 Acc 与计时仍在 `setting_table_fill` 队列中。"
    )
    lines.append(
        "- 总表 **Epilepsy** ≠ `fine_tuning_Epilepsy.md` 的 **Epilepsy-TSTCC**，故未混填。"
    )
    lines.append(
        "- joint / mass：暂不展示（落地路径为 spread）。"
    )
    lines.append("")

    lines.append("## 覆盖一览")
    lines.append("")
    lines.append(
        "| Dataset | SVM 基线 | 1% 基线 | spread ρ=0.50 1% | 时间基线 | spread ρ 时间 |"
    )
    lines.append("|---|---|---|---|---|---|")
    for ds, rows in tables.items():
        def has(pred):
            return any(pred(r) for r in rows)

        lines.append(
            f"| {ds} | "
            f"{'Y' if has(lambda r: r['method']=='FedAvg' and r['acc_svm'] is not None) else 'N'} | "
            f"{'Y' if has(lambda r: r['method'] in {'FedAvg','FedBYOL','FedU2'} and r['acc_1pct'] is not None) else 'partial/N'} | "
            f"{'Y' if has(lambda r: r['method']=='FedCSL spread ρ=0.50' and r['acc_1pct'] is not None) else 'N'} | "
            f"{'Y' if has(lambda r: r['method']=='FedAvg' and r['train_s'] is not None) else 'N'} | "
            f"{'Y' if has(lambda r: r['method']=='FedCSL spread ρ=0.875' and r['train_s'] is not None) else 'N'} |"
        )
    lines.append("")

    notes = {
        "HAR": (
            "SVM：**20r** last-10（`fine_tuning_HAR`）+ 剪枝容量研究；"
            "FedProx/U2/Orchestra 的 20r SVM 补跑中。"
            "1%：`fine_tuning_HAR` + 周归档 FedProx；Train：prune 合并表。"
        ),
        "FaceDetection": (
            "SVM：**20r last-round**；1%：`fine_tuning_FaceDetection`；Train：队列中。"
        ),
        "LSST": (
            "SVM：**20r** last-10（`fine_tuning_LSST`）+ fill last-round；"
            "1%：fill/orchestra + fill Prox/spread；Train：stable + fill spread ρ。"
        ),
        "Epilepsy": (
            "UEA Epilepsy；SVM/1% 来自 discover last-round + fill；Train：timing；"
            "**不要**与 Epilepsy-TSTCC 混淆。"
        ),
        "RacketSports": (
            "SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。"
        ),
        "NATOPS": (
            "SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。"
        ),
        "UWaveGestureLibrary": (
            "SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。"
        ),
        "SelfRegulationSCP1": (
            "1%：discover；SVM：discover last-round；Train：队列中。"
        ),
    }

    for ds, rows in tables.items():
        lines.append(f"## {ds}")
        lines.append("")
        lines.append(notes.get(ds, "多源回填；见设定表。"))
        lines.append("")
        lines.append(md_table(rows))
        lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps({"tables": tables}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {OUT}")
    for ds in ["HAR", "FaceDetection", "LSST", "Epilepsy"]:
        rmap = {r["method"]: r for r in tables[ds]}
        print(
            ds,
            "FedAvg svm/1%/t=",
            rmap["FedAvg"]["acc_svm"],
            rmap["FedAvg"]["acc_1pct"],
            rmap["FedAvg"]["train_s"],
            "FedProx 1%=",
            rmap["FedProx"]["acc_1pct"],
        )


if __name__ == "__main__":
    main()
