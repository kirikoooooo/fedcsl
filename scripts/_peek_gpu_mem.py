"""Parse logged GPU peak mem and Mem↓ vs FedCSL(full)."""
from __future__ import annotations

import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
FILL = ROOT / "result" / "setting_table_fill" / "logs"
SCALE = ROOT / "result" / "scalecl_transfer" / "logs"

PAT = re.compile(r"\[round (\d+)\] GPU 显存峰值\(实测\): (.*?) \| 最大=(\d+)MB")


def parse(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    rounds = []
    for m in PAT.finditer(text):
        r = int(m.group(1))
        mx = int(m.group(3))
        clients = [int(x) for x in re.findall(r"c\d+:(\d+)MB", m.group(2))]
        if clients:
            rounds.append((r, mx, mean(clients)))
    if not rounds:
        return None
    use = [x for x in rounds if x[0] >= 1] or rounds
    return {
        "peak_max_mean": mean(x[1] for x in use),
        "client_mean_mean": mean(x[2] for x in use),
        "n": len(use),
    }


CANDIDATES = {
    "SelfRegulationSCP1": {
        "FedAvg": ["fill6_time_SelfRegulationSCP1_fedavg.log"],
        "FedProx": ["fill6_time_SelfRegulationSCP1_fedprox.log"],
        "FedBYOL": ["fill6_time_SelfRegulationSCP1_fedbyol.log"],
        "FedU2-Mean": ["fill6_time_SelfRegulationSCP1_fedu2mean.log"],
        "Orchestra": ["fill6_time_SelfRegulationSCP1_orchestra.log"],
        "FedCSL (full)": [
            "fill6_time_SelfRegulationSCP1_fedcsl.log",
            "fill6_time_SelfRegulationSCP1_sax_spread_r00.log",
        ],
        "FedCSL (ρ=0.25)": ["fill6_time_SelfRegulationSCP1_sax_spread_r25.log"],
        "FedCSL (ρ=0.50)": ["fill6_time_SelfRegulationSCP1_sax_spread_r50.log"],
        "FedCSL (ρ=0.75)": ["fill6_time_SelfRegulationSCP1_sax_spread_r75.log"],
        "FedCSL (ρ=0.875)": ["fill6_time_SelfRegulationSCP1_sax_spread_r875.log"],
    },
    "LSST": {
        "FedAvg": ["fill6_time_LSST_fedavg.log", "fill20_acc_LSST_fedavg_k10.log"],
        "FedProx": ["fill6_time_LSST_fedprox.log", "fill20_acc_LSST_fedprox_k50.log"],
        "FedBYOL": ["fill6_time_LSST_fedbyol.log", "fill20_acc_LSST_fedbyol_k10.log"],
        "FedU2-Mean": ["fill6_time_LSST_fedu2mean.log"],
        "Orchestra": ["fill6_time_LSST_orchestra.log"],
        "FedCSL (full)": [
            "fill6_time_LSST_fedcsl.log",
            "fill6_time_LSST_sax_spread_r00.log",
            "fill20_acc_LSST_sax_spread_r00_k10.log",
        ],
        "FedCSL (ρ=0.25)": [
            "fill6_time_LSST_sax_spread_r25.log",
            "fill20_acc_LSST_sax_spread_r25_k10.log",
        ],
        "FedCSL (ρ=0.50)": [
            "fill6_time_LSST_sax_spread_r50.log",
            "fill20_acc_LSST_sax_spread_r50_k10.log",
        ],
        "FedCSL (ρ=0.75)": [
            "fill6_time_LSST_sax_spread_r75.log",
            "fill20_acc_LSST_sax_spread_r75_k10.log",
        ],
        "FedCSL (ρ=0.875)": [
            "fill6_time_LSST_sax_spread_r875.log",
            "fill20_acc_LSST_sax_spread_r875_k10.log",
        ],
    },
    "Epilepsy": {
        "FedAvg": ["fill20_acc_Epilepsy_fedavg_k10.log"],
        "FedProx": ["fill20_acc_Epilepsy_fedprox_k10.log"],
        "FedBYOL": ["fill20_acc_Epilepsy_fedbyol_k10.log"],
        "FedU2-Mean": [],
        "Orchestra": [],
        "FedCSL (full)": [
            "fill20_acc_Epilepsy_sax_spread_r00_k10.log",
            "fill20_acc_Epilepsy_fedcsl_k10.log",
        ],
        "FedCSL (ρ=0.25)": ["fill20_acc_Epilepsy_sax_spread_r25_k10.log"],
        "FedCSL (ρ=0.50)": ["fill20_acc_Epilepsy_sax_spread_r50_k10.log"],
        "FedCSL (ρ=0.75)": ["fill20_acc_Epilepsy_sax_spread_r75_k10.log"],
        "FedCSL (ρ=0.875)": ["fill20_acc_Epilepsy_sax_spread_r875_k10.log"],
    },
    "UWaveGestureLibrary": {
        "FedAvg": ["fill20_acc_UWaveGestureLibrary_fedavg_k10.log"],
        "FedProx": ["fill20_acc_UWaveGestureLibrary_fedprox_k10.log"],
        "FedBYOL": ["fill20_acc_UWaveGestureLibrary_fedbyol_k10.log"],
        "FedU2-Mean": [],
        "Orchestra": [],
        "FedCSL (full)": ["fill20_acc_UWaveGestureLibrary_sax_spread_r00_k10.log"],
        "FedCSL (ρ=0.25)": ["fill20_acc_UWaveGestureLibrary_sax_spread_r25_k10.log"],
        "FedCSL (ρ=0.50)": ["fill20_acc_UWaveGestureLibrary_sax_spread_r50_k10.log"],
        "FedCSL (ρ=0.75)": ["fill20_acc_UWaveGestureLibrary_sax_spread_r75_k10.log"],
        "FedCSL (ρ=0.875)": ["fill20_acc_UWaveGestureLibrary_sax_spread_r875_k10.log"],
    },
}


def resolve(ds: str, method: str, names: list[str]):
    for n in names:
        p = FILL / n
        if p.exists():
            st = parse(p)
            if st:
                st["src"] = n
                return st
    sc_map = {
        "FedAvg": f"scalecl_{ds}_fedavg_baseline_ft1.log",
        "FedProx": f"scalecl_{ds}_fedprox_baseline_ft1.log",
        "FedCSL (full)": f"scalecl_{ds}_fedcsl_baseline_ft1.log",
    }
    if method in sc_map:
        p = SCALE / sc_map[method]
        if p.exists():
            st = parse(p)
            if st:
                st["src"] = sc_map[method]
                return st
    return None


def main():
    rows = {}
    for ds, methods in CANDIDATES.items():
        rows[ds] = {}
        for method, names in methods.items():
            rows[ds][method] = resolve(ds, method, names)

    for ds, methods in rows.items():
        print("====", ds)
        ref = methods.get("FedCSL (full)")
        ref_peak = ref["peak_max_mean"] if ref else None
        ref_cm = ref["client_mean_mean"] if ref else None
        src = ref["src"] if ref else None
        print(
            f"  REF FedCSL full: peak_max={ref_peak:.1f} client_mean={ref_cm:.1f} src={src}"
            if ref
            else "  REF MISSING"
        )
        for m, st in methods.items():
            if not st:
                print(f"  {m}: MISSING")
                continue
            mem_max = st["peak_max_mean"]
            mem_cm = st["client_mean_mean"]
            dmax = (1 - mem_max / ref_peak) * 100 if ref_peak else float("nan")
            dcm = (1 - mem_cm / ref_cm) * 100 if ref_cm else float("nan")
            print(
                f"  {m}: peak={mem_max:.0f}MB meancli={mem_cm:.0f}MB  "
                f"Mem↓max={dmax:.1f}% Mem↓cli={dcm:.1f}%  [{st['src']}]"
            )


if __name__ == "__main__":
    main()
