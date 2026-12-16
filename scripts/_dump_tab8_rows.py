# -*- coding: utf-8 -*-
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "data" / "setting_master_table_a0.1_20r.json"
tabs = json.loads(p.read_text(encoding="utf-8"))["tables"]

MEM = {
    ("HAR", "FedCSL"): 1039,
    ("HAR", "FedAvg"): 1004,
    ("HAR", "FedBYOL"): 606,
    ("HAR", "FedU2"): 613,
    ("HAR", "Orchestra"): 552,
    ("FaceDetection", "FedCSL"): 4327,
    ("FaceDetection", "FedAvg"): 4153,
    ("FaceDetection", "FedBYOL"): 2356,
    ("FaceDetection", "FedU2"): 2384,
    ("FaceDetection", "Orchestra"): 2268,
    ("Epilepsy", "FedCSL"): 292,
    ("Epilepsy", "FedAvg"): 286,
    ("Epilepsy", "FedBYOL"): 327,
    ("Epilepsy", "FedU2"): 327,
    ("Epilepsy", "Orchestra"): 255,
    ("LSST", "FedCSL"): 176,
    ("LSST", "FedAvg"): 170,
    ("LSST", "FedU2"): 305,
    ("LSST", "Orchestra"): 226,
}

ORDER = [
    "FedAvg",
    "FedProx",
    "FedBYOL",
    "FedU2",
    "Orchestra",
    "FedCSL (full)",
    "FedCSL spread ρ=0.50",
]


def short_method(m: str) -> str:
    if m == "FedCSL (full)":
        return "FedCSL"
    if m == "FedCSL spread ρ=0.50":
        return "FedCSL"
    return m


def arm(m: str) -> str:
    if m == "FedCSL spread ρ=0.50":
        return "ρ=0.50"
    return "full"


def fmt4(x):
    if x is None:
        return "---"
    return f"{float(x):.4f}"


def fmt2(x):
    if x is None:
        return "---"
    return f"{float(x):.2f}"


def comm_tex(m: str, comm: str) -> str:
    c = (comm or "").replace("|", r"|")
    if "θ_agg" in c or "theta_agg" in c:
        base = r"$2|\theta_{\mathrm{agg}}|$"
    else:
        base = r"$2|\theta|$"
    if "K" in (comm or "") or "↑" in (comm or ""):
        return base + r"${+}K_\ell d$"
    return base


md_lines = []
tex_lines = []
for ds, rows in tabs.items():
    by = {r["method"]: r for r in rows}
    for m in ORDER:
        if m not in by:
            continue
        r = by[m]
        meth = short_method(m)
        a = arm(m)
        mem_key = (ds, "FedCSL" if meth == "FedCSL" else meth)
        # only attach mem to full arms
        mem = MEM.get(mem_key) if a == "full" else None
        mem_s = str(mem) if mem is not None else "—"
        train = fmt2(r.get("train_s"))
        # bold train for rho if smaller than full fedcsl when both exist
        svm = fmt4(r.get("acc_svm"))
        ft1 = fmt4(r.get("acc_1pct"))
        ft5 = fmt4(r.get("acc_5pct"))
        comm = r.get("comm_model") or "2|θ|"
        extra = str(r.get("comm_extra") or "")
        if "θ_agg" in comm:
            comm_md = r"$2|\theta_{\mathrm{agg}}|$"
        else:
            comm_md = r"$2|\theta|$"
        if "K" in extra or "↑" in extra:
            comm_md = comm_md[:-1] + r"{+}K_\ell d$"
        ds_show = ds
        md_lines.append(
            f"| {ds_show} | {meth} | {a} | {ft1} | {ft5} | {svm} | {mem_s} | {train} | {comm_md} |"
        )
        ds_tex = {
            "UWaveGestureLibrary": "UWave",
            "SelfRegulationSCP1": "SCP1",
            "FaceDetection": "FaceDet.",
            "RacketSports": "Racket",
        }.get(ds, ds)
        mem_tex = str(mem) if mem is not None else "---"
        a_tex = r"$\rho{=}0.50$" if a == "ρ=0.50" else "full"
        ctex = comm_tex(m, comm)
        if "K" in extra or "↑" in extra:
            ctex = ctex.rstrip("$") + r"{+}K_\ell d$"
        tex_lines.append(
            f"    {ds_tex} & {meth} & {a_tex} & {ft1} & {ft5} & {svm} & {mem_tex} & {train} & {ctex} \\\\"
        )

print("MD")
for x in md_lines:
    print(x)
print("TEX")
for x in tex_lines:
    print(x)
