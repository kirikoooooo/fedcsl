# -*- coding: utf-8 -*-
"""Generate Exp3 Table 5 from Acc master + clean6 timing/peak remesasure.

Train / Mem come from result/exp3_clean_timing/summary.json (serial, K=10,
6r, workers=1). Mem = peak / peak_FedAvg × 100% (FedAvg = 100%).
Acc columns stay from setting_master_table.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
j = json.loads((ROOT / "data/setting_master_table_a0.1_20r.json").read_text(encoding="utf-8"))
_align = ROOT / "result/exp3_align_timing/summary.json"
_clean = ROOT / "result/exp3_clean_timing/summary.json"
clean = json.loads((_align if _align.is_file() else _clean).read_text(encoding="utf-8"))

order = [
    ("UWave", "UWaveGestureLibrary"),
    ("SCP1", "SelfRegulationSCP1"),
    ("Epilepsy", "Epilepsy"),
    ("LSST", "LSST"),
]
ROWS = [
    ("FedAvg", "FedAvg", None, "fedavg"),
    ("FedProx", "FedProx", None, "fedprox"),
    ("FedBYOL", "FedBYOL", None, "fedbyol"),
    ("FedU2", "FedU2", None, "fedu2"),
    ("Orchestra", "Orchestra", None, "orchestra"),
    ("FedCSL (full)", "FedCSL (full)", None, "fedcsl"),
    # ρ=0.00 omitted: redundant with FedCSL (full) under same Acc protocol
    ("FedCSL spread ρ=0.25", "FedCSL ρ=0.25", 0.25, "sax_spread_r25"),
    ("FedCSL spread ρ=0.50", "FedCSL ρ=0.50", 0.50, "sax_spread_r50"),
    ("FedCSL spread ρ=0.75", "FedCSL ρ=0.75", 0.75, "sax_spread_r75"),
    ("FedCSL spread ρ=0.875", "FedCSL ρ=0.875", 0.875, "sax_spread_r875"),
]


def fmt4(x):
    if x is None or x == "" or x == "—":
        return "—"
    return f"{float(x):.4f}"


def fmt2(x):
    return f"{float(x):.2f}"


def fmtx(x):
    return f"{float(x):.2f}×"


def fmt_mem(ratio, latex=False):
    """ratio = peak / peak_FedAvg; FedAvg → 100%."""
    if ratio is None:
        return "---" if latex else "—"
    pct = 100.0 * ratio
    if abs(pct - round(pct)) < 0.05:
        s = f"{int(round(pct))}%"
    else:
        s = f"{pct:.1f}%"
    return s.replace("%", r"\%") if latex else s


def fmt_comm(row, rho):
    """Theory Comm: full 2|θ|; pruned arms 2|θ^(ρ)| (active slots; ↓ as ρ↑)."""
    model = row.get("comm_model", "2|θ|")
    extra = (row.get("comm_extra") or "0").strip()
    model = model.replace("2|θ^(ρ)|", r"$2|\theta^{(\rho)}|$")
    model = model.replace("2|θ|", r"$2|\theta|$")
    model = model.replace("2|θ_agg|", r"$2|\theta_{\mathrm{agg}}|$")
    if rho is not None:
        # Active-slot bidirectional payload + one-shot capacity plan.
        return r"$2|\theta^{(\rho)}|{+}O(R){\approx}0$"
    if "K" in extra and "d" in extra:
        return r"$2|\theta_{\mathrm{agg}}|{+}K_\ell d$"
    if extra in {"0", ""}:
        return model
    return f"{model}+{extra}"


def clean_method(ds_key: str, mid: str):
    block = (clean.get("datasets") or {}).get(ds_key) or {}
    return (block.get("methods") or {}).get(mid)


def fedavg_peak(ds_key: str):
    m = clean_method(ds_key, "fedavg")
    if m and m.get("peak_max_mean"):
        return float(m["peak_max_mean"])
    return None


def mem_ratio(ds_key, mid, peak_fa):
    """peak / peak_FedAvg; SSL without peak → None."""
    if peak_fa is None or peak_fa <= 0:
        return None
    if mid == "fedavg":
        return 1.0
    m = clean_method(ds_key, mid)
    if not m or m.get("peak_max_mean") is None:
        return None
    return float(m["peak_max_mean"]) / peak_fa


md_rows = []
tex_rows = []
for di, (short, key) in enumerate(order):
    if di > 0:
        tex_rows.append("    \\midrule")
    rows = {r["method"]: r for r in j["tables"][key]}
    fedavg_c = clean_method(key, "fedavg")
    fedavg_train = (
        float(fedavg_c["train_mean"])
        if fedavg_c and fedavg_c.get("train_mean") is not None
        else float(rows["FedAvg"]["train_s"])
    )
    peak_fa = fedavg_peak(key)
    picked = []
    for src, disp, rho, mid in ROWS:
        r = rows[src]
        c = clean_method(key, mid)
        train = float(c["train_mean"]) if c and c.get("train_mean") is not None else float(r["train_s"])
        xfa = train / fedavg_train if fedavg_train > 0 else float(r["x_fedavg"])
        picked.append((src, disp, rho, mid, r, train, xfa))
    max_svm = max(
        float(p[4]["acc_svm"]) for p in picked if p[4].get("acc_svm") is not None
    )
    min_train = min(p[5] for p in picked)
    first = True
    for src, disp, rho, mid, r, train, xfa in picked:
        a1, a5, a100 = fmt4(r["acc_1pct"]), fmt4(r["acc_5pct"]), fmt4(r["acc_svm"])
        tr, xf = fmt2(train), fmtx(xfa)
        ratio = mem_ratio(key, mid, peak_fa)
        mem_md = fmt_mem(ratio, latex=False)
        mem_tex = fmt_mem(ratio, latex=True)
        comm = fmt_comm(r, rho)
        bold100 = (
            r["acc_svm"] is not None
            and abs(float(r["acc_svm"]) - max_svm) < 1e-12
        )
        boldtr = abs(train - min_train) < 1e-12
        a100m = f"**{a100}**" if bold100 else a100
        trm = f"**{tr}**" if boldtr else tr
        a1t = a1 if a1 != "—" else "---"
        a5t = a5 if a5 != "—" else "---"
        a100t = f"\\textbf{{{a100}}}" if bold100 else (a100 if a100 != "—" else "---")
        trt = f"\\textbf{{{tr}}}" if boldtr else tr
        ds = short if first else ""
        first = False
        disp_tex = disp.replace("ρ=", "$\\rho{=}$")
        xf_tex = xf.replace("×", "$\\times$")
        md_rows.append(
            f"| {ds or ' '} | {disp} | {a1} | {a5} | {a100m} | {trm} | {xf} | {comm} | {mem_md} |"
        )
        tex_rows.append(
            f"    {ds} & {disp_tex} & {a1t} & {a5t} & {a100t} & {trt} & {xf_tex} & {comm} & {mem_tex} \\\\"
        )

print("\n".join(md_rows))
print("---TEX---")
print("\n".join(tex_rows))
