#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 论文撰写/有效数据/ from existing experiment status files.

每行附「来源」列：log 链接 + 配置链接（相对路径 markdown 链接），
方便核对同一数据集+方法在多次实验中数值不一致的出处。

Sources (all K=10 after the unification):
  - FedCSL arms: result/scala_cross_scale_negatives (baseline, cross_scale)
                  result/paper_four_scale_idea_ab (cross_scale_positive, scale_reg)
                  result/paper_four_scale_dep (scale_dep_kernel)
  - Same-protocol SSL: result/p4d4060/ssl (fedbyol, fedu2)
  - FedSSL 10 methods: result/fedssl_extra (demo-protocol FT, noted)
  - Demo paper table: tab:uea_selected (hardcoded, 5 datasets)
  - UWave collapse correction: result/ft_collapse_backfill
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "论文撰写" / "有效数据"
OUT.mkdir(parents=True, exist_ok=True)

DS4 = ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]

SSL_CFG = {
    "fedbyol": ("config/configBYOL.yml", "config/uea30_fedcsl_tuned/{ds}.yml"),
    "fedu2": ("config/configFedU2.yml", "config/uea30_fedcsl_tuned/{ds}.yml"),
}
FEDSSL_CFG = ("config/configFedSSLExtra.yml", "config/uea30_fedcsl_tuned/{ds}.yml")


def load(f: str, key: str) -> dict:
    out = {}
    for line in (ROOT / f).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("status") == "ok":
            out[(r["dataset"], r.get(key))] = r
    return out


recs = {}
recs.update(load("result/scala_cross_scale_negatives/status.jsonl", "arm"))
recs.update(load("result/paper_four_scale_idea_ab/status.jsonl", "arm"))
recs.update(load("result/paper_four_scale_dep/status.jsonl", "arm"))
recs.update(load("result/p4d4060/ssl/status.jsonl", "method"))
recs.update(load("result/fedssl_extra/status.jsonl", "method"))
backfill = load("result/ft_collapse_backfill/status.jsonl", "method")


def link(rel: str | None, label: str) -> str:
    if not rel:
        return "—"
    rel = str(rel).replace("\\", "/")
    # 绝对路径归一为仓库相对路径，纯文本（非路径）原样展示
    try:
        p = Path(rel)
        if p.is_absolute() and ROOT in p.parents:
            rel = p.relative_to(ROOT).as_posix()
    except Exception:
        pass
    if not (ROOT / rel).exists():
        return f"{rel}"
    return f"[{label}]({rel})"


ARM_STATUS = {
    "baseline": "result/scala_cross_scale_negatives/status.jsonl",
    "cross_scale": "result/scala_cross_scale_negatives/status.jsonl",
    "cross_scale_positive": "result/paper_four_scale_idea_ab/status.jsonl",
    "scale_reg": "result/paper_four_scale_idea_ab/status.jsonl",
    "scale_dep_kernel": "result/paper_four_scale_dep/status.jsonl",
}


def prov_arm(r: dict) -> str:
    """dep 家族 arm 行：status 记录 + log + 生成配置 yml。

    远端跑的行本地无 log/cfg 文件时，log/cfg 以纯文本路径展示，
    点击链接指向本地存在的 status.jsonl 记录。
    """
    arm = str(r.get("arm") or "")
    parts = [link(ARM_STATUS.get(arm), "status")]
    lg = link(r.get("log"), "log")
    cfg = link(r.get("config"), "cfg")
    if lg:
        parts.append(lg)
    if cfg:
        parts.append(cfg)
    return " · ".join(parts)


def prov_ssl(r: dict, method: str) -> str:
    ds = r["dataset"]
    pre, ft = SSL_CFG[method]
    lg = link(r.get("log"), "log")
    return f"{lg} · [{pre}]({pre}) · [{ft.format(ds=ds)}]({ft.format(ds=ds)})"


def prov_fedssl(r: dict) -> str:
    ds = r["dataset"]
    pre, ft = FEDSSL_CFG
    lg = link(r.get("log"), "ft-log")
    prelg = link(r.get("pretrain_log"), "pretrain-log")
    return f"{lg} · {prelg} · [{pre}]({pre}) · [{ft.format(ds=ds)}]({ft.format(ds=ds)})"


def prov_backfill(r: dict) -> str:
    """回填行：新采样 probe log + 原始 status 出处 + 原 ckpt。"""
    lg = link(r.get("log"), "probe-log")
    src = link(r.get("source"), "src-status")
    ck = link(r.get("ckpt"), "ckpt")
    return f"{lg} · {src} · {ck}"


ARMS = [
    ("baseline", "FedCSL"),
    ("cross_scale", "FedCSL+neg"),
    ("cross_scale_positive", "FedCSL+pos"),
    ("scale_reg", "FedCSL+scale_reg"),
    ("scale_dep_kernel", "FedCSL+dep_kernel"),
    ("fedbyol", "FedBYOL"),
    ("fedu2", "FedU2"),
]
SSL10 = [
    ("fedsimclr", "FedSimCLR"), ("fedmoco", "FedMoCo"), ("fedsimsiam", "FedSimSiam"),
    ("fedu", "FedU"), ("fedema", "FedEMA"), ("fedx", "FedX"), ("specloss", "SpecLoss"),
    ("fedca", "FedCA"), ("ldawa", "L-DAWA"), ("fedprotocl", "FedProtoCL"),
]


def fmt(x):
    return "—" if x is None else f"{float(x):.4f}"


def mean4(key, mkey):
    vals = []
    for d in DS4:
        r = recs.get((d, key))
        if r is None or r.get(mkey) is None:
            return None
        vals.append(r[mkey])
    return statistics.mean(vals) if vals else None


def prov_for(key, r):
    if key in ("fedbyol", "fedu2"):
        return prov_ssl(r, key)
    if key in dict(SSL10):
        return prov_fedssl(r)
    return prov_arm(r)


def params_arm(r: dict) -> str:
    """挖出影响数值对比的主要参数（K/轮数/FT 采样口径/优化器/CL 权重/arm 特有开关）。"""
    eff = r.get("effective_config") or {}
    k = r.get("k") or "?"
    rr = r.get("rounds") or "?"
    alpha = r.get("alpha") or "0.1"
    mode = r.get("ft_sampling_mode") or "?"
    sizes = r.get("ft_subset_sizes") or {}
    n1, n5 = sizes.get("0.01", "?"), sizes.get("0.05", "?")
    wd = eff.get("wd", "?")
    mom = eff.get("momentum", "?")
    j, s = int(eff.get("use_joint_cl", 0)), int(eff.get("use_scale_cl", 0))
    wj = eff.get("loss_joint_weight", "?")
    wsg = eff.get("loss_scale_global_weight", "?")
    parts = [
        f"K={k}", f"{rr}r", f"α={alpha}",
        f"FT={mode}(1%:{n1}样本/5%:{n5}样本)",
        f"wd={wd}/mom={mom}",
        f"CL=J{j}S{s} w_j={wj} w_sg={wsg}",
    ]
    sc = eff.get("scale_cl") or {}
    if isinstance(sc, dict) and sc.get("cross_scale_mode"):
        parts.append(f"neg-pool={sc.get('cross_scale_mode')}")
    sr = eff.get("scale_reg") or {}
    if isinstance(sr, dict) and sr.get("global_direction_diversity"):
        parts.append(f"scale_reg w={sr.get('weight')}")
    sd = eff.get("scale_dep") or {}
    if isinstance(sd, dict) and sd.get("enabled"):
        parts.append(f"dep_kernel mode={sd.get('mode')} t={sd.get('temperature')} w={sd.get('weight')}")
    return " · ".join(parts)


def params_ssl(r: dict, method: str) -> str:
    pre, _ = SSL_CFG[method]
    sizes = r.get("ft_subset_sizes") or {}
    n1, n5 = sizes.get("0.01", "?"), sizes.get("0.05", "?")
    return (
        f"K={r.get('k', '?')} · {r.get('rounds', '?')}r · α=0.1 · "
        f"FT=quota(1%:{n1}/5%:{n5}) · wd=0/mom=0 · {pre} + tuned-FT"
    )


def params_fedssl(r: dict) -> str:
    return "K=10 · 20r · α=0.1 · FT=旧采样(UWave 1%≈5% 塌缩) · wd=0/mom=0 · configFedSSLExtra"


def params_demo(d: str, m: str) -> str:
    if d == "UWaveGestureLibrary":
        return "K=10 · 20r · α=0.1 · FT=旧采样(1%==5% 塌缩，论文沿用)"
    return "K=10 · 20r · α=0.1 · FT=旧采样(1%/5% 分列)"


def params_backfill(r: dict) -> str:
    # 全部为 UWave（n_train=120，8 类）：新 quota 1% -> 1 样本，5% -> 6 样本
    return "旧FT=每类≥1样本(8样本,1%==5%塌缩) → 新FT=quota(1%:1样本/5%:6样本) · 同ckpt"


# ---------------------------------------------------------------------------
# 01 同协议对比（7 方法 × 4 数据集）
# ---------------------------------------------------------------------------
lines = [
    "# 01 同协议对比：四数据集 × 7 方法（K=10, 20r, seed=42）",
    "",
    "协议：configACF 系（FedCSL 各臂 wd=1e-4/mom=0.9，JointCL+ScaleCL；FedBYOL/FedU2 wd=0/mom=0），"
    "α=0.1，FT 1%/5%/100% 线性探针（3 seeds, val_split=0.2, min-samples 50，新 quota 采样）。",
    "硬件：NVIDIA GeForce RTX 4060 Laptop 8GB。所有行同机同协议，可直接互比。",
    "「来源」列：log = 训练日志，cfg = 该次运行生成的配置 yml（逐行可追溯）。",
    "",
]
for d in DS4:
    lines.append(f"## {d}")
    lines.append("| Method | FT 1% | FT 5% | Acc100% | 主要参数 | 来源 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for key, lab in ARMS:
        r = recs.get((d, key))
        if r is None:
            lines.append(f"| {lab} | — | — | — | — | — |")
        else:
            lines.append(
                f"| {lab} | {fmt(r.get('ft1p_mean'))} | {fmt(r.get('ft5p_mean'))} | "
                f"{fmt(r.get('ft100p_mean'))} | {params_arm(r) if key not in ('fedbyol', 'fedu2') else params_ssl(r, key)} | {prov_for(key, r)} |"
            )
    lines.append("")
lines += [
    "## 四数据集平均",
    "| Method | FT 1% | FT 5% | Acc100% |",
    "|---|---:|---:|---:|",
]
for key, lab in ARMS:
    f1, f5, f100 = mean4(key, "ft1p_mean"), mean4(key, "ft5p_mean"), mean4(key, "ft100p_mean")
    lines.append(f"| {lab} | {fmt(f1)} | {fmt(f5)} | {fmt(f100)} |")
(OUT / "01_同协议对比_四数据集.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 02 FedSSL 10 方法
# ---------------------------------------------------------------------------
lines = [
    "# 02 FedSSL 十方法 × 四数据集",
    "",
    "口径说明：FedSSL 10 方法（fedssl_extra）的 FT 1%/5% 为 demo 表旧采样口径",
    "（UWave 上 1%≈5%≈0.65 是每类 1 样本的塌缩值）；**Acc100% 与 01 表同口径可比**。",
    "「来源」列：ft-log / pretrain-log + 配置。",
    "",
]
for d in DS4:
    lines.append(f"## {d}")
    lines.append("| Method | FT 1%* | FT 5%* | Acc100% | 主要参数 | 来源 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for key, lab in SSL10:
        r = recs.get((d, key))
        if r is None:
            lines.append(f"| {lab} | — | — | — | — | — |")
        else:
            lines.append(
                f"| {lab} | {fmt(r.get('ft1p_mean'))} | {fmt(r.get('ft5p_mean'))} | "
                f"{fmt(r.get('ft100p_mean'))} | {params_fedssl(r)} | {prov_fedssl(r)} |"
            )
    lines.append("")
(OUT / "02_FedSSL十方法_四数据集.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 03 FedCSL 优化方法（5 臂 + Δ vs baseline）
# ---------------------------------------------------------------------------
BASE = "baseline"
lines = [
    "# 03 FedCSL 优化方法精度与涨点（相对 baseline）",
    "",
    "协议同 01 表。每格为 精度 (Δ vs FedCSL baseline)。「来源」列同 01。",
    "",
]
for d in DS4:
    b = recs.get((d, BASE))
    lines.append(f"## {d}")
    lines.append("| Arm | FT 1% (Δ) | FT 5% (Δ) | Acc100% (Δ) | 主要参数 | 来源 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for key, lab in ARMS[:5]:
        r = recs.get((d, key))
        if r is None or b is None:
            lines.append(f"| {lab} | — | — | — | — | — |")
            continue

        def cell(mk):
            v = r.get(mk)
            if v is None:
                return "—"
            dlt = float(v) - float(b.get(mk))
            return f"{float(v):.4f} ({dlt:+.4f})"
        lines.append(
            f"| {lab} | {cell('ft1p_mean')} | {cell('ft5p_mean')} | {cell('ft100p_mean')} | "
            f"{params_arm(r)} | {prov_arm(r)} |"
        )
    lines.append("")
(OUT / "03_FedCSL优化方法_精度与涨点.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 04 demo 论文表五数据集（论文表口径 + UWave 修正）
# ---------------------------------------------------------------------------
demo_src = {
    "Epilepsy": {
        "FedAvg": "result/scalecl_transfer/status.jsonl · scalecl_UWave…（见 data/scalecl_transfer_overview.md）",
    },
}
demo = {
    "Epilepsy": {"FedAvg": (0.3816, 0.4130, 0.8478), "FedProx": (0.3551, 0.4130, 0.8551),
                 "FedBYOL": (0.5097, 0.5773, 0.8551), "FedU2": (0.5097, 0.5749, 0.8623),
                 "Orchestra": (0.5121, 0.5797, 0.8551), "FedCSL(+SCALA)": (0.5072, 0.5507, 0.8623)},
    "SelfRegulationSCP1": {"FedAvg": (0.5233, 0.7076, 0.7952), "FedProx": (0.5313, 0.7088, 0.7952),
                 "FedBYOL": (0.5472, 0.7611, 0.8123), "FedU2": (0.6166, 0.7907, 0.8259),
                 "Orchestra": (0.6052, 0.7702, 0.8089), "FedCSL(+SCALA)": (0.5916, 0.7713, 0.8089)},
    "UWaveGestureLibrary": {"FedAvg": (0.6010, 0.6010, 0.8688), "FedProx": (0.6094, 0.6094, 0.8656),
                 "FedBYOL": (0.6542, 0.6542, 0.9000), "FedU2": (0.6562, 0.6562, 0.9000),
                 "Orchestra": (0.6552, 0.6552, 0.8969), "FedCSL(+SCALA)": (0.6646, 0.6646, 0.8688)},
    "NATOPS": {"FedAvg": (0.4241, 0.4963, 0.7833), "FedProx": (0.4056, 0.4889, 0.7722),
                 "FedBYOL": (0.4907, 0.5815, 0.7833), "FedU2": (0.4481, 0.5593, 0.8111),
                 "Orchestra": (0.4685, 0.5574, 0.7944), "FedCSL(+SCALA)": (0.4630, 0.5130, 0.7667)},
    "RacketSports": {"FedAvg": (0.4101, 0.5351, 0.8553), "FedProx": (0.4057, 0.5351, 0.8618),
                 "FedBYOL": (0.4079, 0.5175, 0.8882), "FedU2": (0.3575, 0.4868, 0.8553),
                 "Orchestra": (0.3728, 0.4825, 0.8684), "FedCSL(+SCALA)": (0.4342, 0.5285, 0.8684)},
}
UW_SRC = {
    "FedAvg": "result/setting_table_fill/logs/fill_ft5gap_UWaveGestureLibrary_fedavg.log",
    "FedProx": "result/setting_table_fill/logs/fill_ft5_UWaveGestureLibrary_fedprox_k10.log",
    "FedBYOL": "result/setting_table_fill/logs/fill_ft5_UWaveGestureLibrary_fedbyol_k10.log",
    "FedU2": "result/setting_table_fill/logs/fill_ft5_UWaveGestureLibrary_fedu2_k10.log",
    "Orchestra": "result/setting_table_fill/logs/fill_ft5_UWaveGestureLibrary_orchestra_k10.log",
    "FedCSL(+SCALA)": "result/setting_table_fill/logs/fill_ft5_UWaveGestureLibrary_sax_spread_r875_k10.log",
}
DEMO_TEX = "论文撰写/sigmod_demo/fedcsl_demo.tex"
# SIGMOD demo tab:demo：五个 focus 数据集 × {FedAvg, FedU2, TimeCSL 2.0, ρ arms}，1%/5%/100% + Train(s/round)
demo_tab = {
    "UWave": {"FedAvg": (0.601, 0.601, 0.821, 1.29), "FedU2": (0.656, 0.656, 0.851, 1.98),
              "TimeCSL 2.0": (0.670, 0.670, 0.843, 2.07), "ρ=0.25": (0.701, 0.701, 0.856, 2.09),
              "ρ=0.50": (0.694, 0.694, 0.869, 1.80), "ρ=0.75": (0.682, 0.682, 0.851, 1.54),
              "ρ=0.875": (0.563, 0.563, 0.789, 1.48)},
    "SCP1": {"FedAvg": (0.520, 0.711, 0.737, 5.31), "FedU2": (0.617, 0.791, 0.832, 9.03),
             "TimeCSL 2.0": (0.583, 0.740, 0.786, 8.24), "ρ=0.25": (0.649, 0.707, 0.786, 7.06),
             "ρ=0.50": (0.651, 0.713, 0.777, 5.68), "ρ=0.75": (0.663, 0.710, 0.796, 4.27),
             "ρ=0.875": (0.606, 0.702, 0.769, 3.68)},
    "Epilepsy": {"FedAvg": (0.382, 0.413, 0.751, 1.33), "FedU2": (0.510, 0.575, 0.773, 1.99),
                 "TimeCSL 2.0": (0.502, 0.527, 0.792, 1.97), "ρ=0.25": (0.490, 0.544, 0.838, 1.95),
                 "ρ=0.50": (0.461, 0.536, 0.865, 1.71), "ρ=0.75": (0.469, 0.517, 0.773, 1.52),
                 "ρ=0.875": (0.534, 0.507, 0.807, 1.39)},
    "LSST": {"FedAvg": (0.229, 0.357, 0.532, 6.09), "FedU2": (0.244, 0.351, 0.533, 10.55),
             "TimeCSL 2.0": (0.262, 0.378, 0.542, 10.78), "ρ=0.25": (0.267, 0.383, 0.557, 9.88),
             "ρ=0.50": (0.267, 0.387, 0.549, 8.39), "ρ=0.75": (0.288, 0.371, 0.543, 7.05),
             "ρ=0.875": (0.256, 0.357, 0.518, 5.86)},
    "HMD": {"FedAvg": (0.270, 0.275, 0.315, 2.41), "FedU2": (0.279, 0.284, 0.293, 7.25),
            "TimeCSL 2.0": (0.315, 0.261, 0.401, 6.23), "ρ=0.25": (0.293, 0.284, 0.365, 5.16),
            "ρ=0.50": (0.261, 0.252, 0.324, 4.21), "ρ=0.75": (0.297, 0.266, 0.365, 2.89),
            "ρ=0.875": (0.288, 0.266, 0.338, 2.43)},
}
# SIGMOD demo tab:decode：ρ=0.50 三种剪枝，1%/5%/100%
decode_tab = {
    "UWave": {"SAX": (0.694, 0.694, 0.869), "Random": (0.690, 0.690, 0.878), "Magnitude": (0.645, 0.645, 0.846)},
    "SCP1": {"SAX": (0.651, 0.713, 0.777), "Random": (0.594, 0.678, 0.771), "Magnitude": (0.645, 0.696, 0.792)},
    "Epilepsy": {"SAX": (0.461, 0.536, 0.865), "Random": (0.459, 0.534, 0.836), "Magnitude": (0.430, 0.461, 0.739)},
    "LSST": {"SAX": (0.267, 0.387, 0.549), "Random": (0.260, 0.387, 0.540), "Magnitude": (0.224, 0.318, 0.507)},
    "HMD": {"SAX": (0.261, 0.252, 0.324), "Random": (0.356, 0.297, 0.320), "Magnitude": (0.360, 0.275, 0.428)},
}
lines = [
    "# 04 Demo 论文表（SIGMOD demo：tab:demo + tab:decode）与 ACM 研究稿 tab:uea_selected",
    "",
    f"主出处：[{DEMO_TEX}]({DEMO_TEX})（20r, K=10, α=0.1）。",
    "**UWave/HMD 的 1%/5% 为旧采样塌缩值**（论文沿用，修正见 05）。",
    "",
    "## A. SIGMOD demo tab:demo（五 focus 数据集 × FedAvg/FedU2/TimeCSL 2.0 + ρ 臂）",
    "",
    "| Dataset | Method | FT 1% | FT 5% | Acc100% | Train(s/round) | 主要参数 | 来源 |",
    "|---|---|---:|---:|---:|---:|---|---|",
]
for d, meths in demo_tab.items():
    for m, (f1, f5, f100, tr) in meths.items():
        if m in ("FedAvg", "FedU2", "TimeCSL 2.0"):
            if d == "UWave":
                src = link(UW_SRC[m], "log") if m != "TimeCSL 2.0" else link("result/prune_acc_best_setting/status.jsonl", "status")
            else:
                src = "[fedcsl_demo.tex](论文撰写/sigmod_demo/fedcsl_demo.tex)"
            params = "K=10 · 20r · FT=旧采样" + ("(1%==5%塌缩)" if d in ("UWave", "HMD") else "")
        else:
            src = "[fedcsl_demo.tex](论文撰写/sigmod_demo/fedcsl_demo.tex) · [prune status](result/prune_acc_best_setting/status.jsonl)"
            params = "K=10 · 20r · FT=旧采样" + ("(1%==5%塌缩)" if d in ("UWave", "HMD") else "")
        lines.append(f"| {d} | {m} | {f1:.3f} | {f5:.3f} | {f100:.3f} | {tr:.2f} | {params} | {src} |")
lines += [
    "",
    "## B. SIGMOD demo tab:decode（ρ=0.50 三种剪枝，每客户端保留槽数相同）",
    "",
    "| Dataset | Prune | FT 1% | FT 5% | Acc100% | 主要参数 | 来源 |",
    "|---|---|---:|---:|---:|---|---|",
]
for d, meths in decode_tab.items():
    for m, (f1, f5, f100) in meths.items():
        src = "[fedcsl_demo.tex](论文撰写/sigmod_demo/fedcsl_demo.tex) · [scap status](result/scap_alloc_compare/status.jsonl)"
        params = "K=10 · 20r · ρ=0.50 · FT=旧采样" + ("(1%==5%塌缩)" if d in ("UWave", "HMD") else "")
        lines.append(f"| {d} | {m} | {f1:.3f} | {f5:.3f} | {f100:.3f} | {params} | {src} |")
lines += [
    "",
    "## C. ACM 研究稿 tab:uea_selected（五数据集 6 方法）",
    "",
    "| Dataset | Method | FT 1% | FT 5% | Acc100% | 主要参数 | 来源 |",
    "|---|---|---:|---:|---:|---|---|",
]
for d, meths in demo.items():
    for m, (f1, f5, f100) in meths.items():
        if d == "UWaveGestureLibrary":
            src = link(UW_SRC[m], "log")
        else:
            src = "[data/scalecl_transfer_overview.md](data/scalecl_transfer_overview.md)"
        lines.append(f"| {d} | {m} | {f1:.4f} | {f5:.4f} | {f100:.4f} | {params_demo(d, m)} | {src} |")
lines.append("")
(OUT / "04_Demo五数据集_论文表口径.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 05 UWave 塌缩修正
# ---------------------------------------------------------------------------
lines = [
    "# 05 UWave FT 1%/5% 塌缩修正对照",
    "",
    "旧采样下 UWave（n_train=223, 8 类）1% 与 5% 每类取数都落到 1，子集相同（FT1==FT5）。",
    "新 quota 采样（总量 round(n×ratio)）修正，同一 checkpoint 重跑。来源 result/ft_collapse_backfill/。",
    "",
    "**决策（2026-12-20）：论文原文沿用塌缩旧值、不做任何改动（不加脚注、不改文字），本文件仅存档备用。**",
    "",
    "| Method | 旧 FT1=FT5 | 新 FT 1% | 新 FT 5% | Acc100% | 主要参数 | 来源 |",
    "|---|---:|---:|---:|---:|---|---|",
]
rows = sorted(backfill.values(), key=lambda r: (str(r.get("source")), str(r.get("method"))))
for r in rows:
    if r.get("status") != "ok":
        continue
    lines.append(
        f"| {r.get('method')} | {fmt(r.get('old_ft1_ft5'))} | {fmt(r.get('ft1p_mean'))} | "
        f"{fmt(r.get('ft5p_mean'))} | {fmt(r.get('ft100p_mean'))} | "
        f"{params_backfill(r)} | {prov_backfill(r)} |"
    )
(OUT / "05_UWave塌缩修正对照.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
lines = [
    "# 有效数据（论文撰写用）",
    "",
    "整理时间：2026-12-20。全部为 K=10、20r、α=0.1、seed=42、FT 1%/5%/100% 线性探针。",
    "**每行带「来源」列**（log + 配置 yml 的相对链接），同一数据集+方法多次出现数值不同时以此追溯。",
    "",
    "| 文件 | 内容 | 口径 |",
    "|---|---|---|",
    "| 01_同协议对比_四数据集.md | UWave/SCP1/Epilepsy/LSST × 7 方法（FedCSL 5 臂 + FedBYOL + FedU2） | **同机同协议（RTX 4060），可直接互比** |",
    "| 02_FedSSL十方法_四数据集.md | 10 个 FedSSL 方法 × 4 数据集 | FT1/5 为 demo 旧采样口径；Acc100% 可比 |",
    "| 03_FedCSL优化方法_精度与涨点.md | FedCSL baseline vs +neg/+pos/+scale_reg/+dep_kernel | 同 01，含 Δ |",
    "| 04_Demo五数据集_论文表口径.md | SIGMOD demo tab:demo/tab:decode（UWave/SCP1/Epilepsy/LSST/HMD）+ ACM tab:uea_selected | 论文表现口径（UWave/HMD 1%/5% 有塌缩） |",
    "| 05_UWave塌缩修正对照.md | UWave 21 行塌缩修正（旧 FT1=FT5 → 新 1%/5% 分列） | 同一 ckpt 新采样重跑 |",
    "",
    "## 重要注意",
    "",
    "1. **LSST 已全仓库统一 K=10**（原 Table 3 口径 K=50 数据已删），本地 4060 重跑。",
    "2. **UWave 的 1%/5% 旧数据是采样塌缩**（每类 1 样本的 8 样本探针），修正值在 05。",
    "   **论文原文决定沿用塌缩值、不做任何改动**（2026-12-20 用户决策）：tab:uea_selected /",
    "   demo Table 1/2 的 UWave 1%/5% 行保持 FT1=FT5 旧值，**不加脚注、不改文字**；05 仅存档备用。",
    "3. FedSSL 10 方法的 FT1/FT5 是 demo 旧口径，与 01/03 表不可直接比；需要同口径时按 dep 协议重跑。",
    "4. 数据源目录：result/scala_cross_scale_negatives、result/paper_four_scale_idea_ab、",
    "   result/paper_four_scale_dep、result/p4d4060/ssl、result/fedssl_extra、result/ft_collapse_backfill。",
    "",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print("regenerated:")
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
