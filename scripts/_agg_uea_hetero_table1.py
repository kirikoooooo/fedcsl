# -*- coding: utf-8 -*-
"""Aggregate UEA Dirichlet heterogeneity tables: FedAvg + SSL (last-10 SVM)."""
from __future__ import annotations

import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Curated 200r last-10 SVM tables already audited in data/*_results.md
CURATED = {
    "FaceDetection": {
        "FedAvg": [0.5594, 0.5633, 0.5459, 0.5386, 0.5501, 0.5376],
        "FedBYOL": [0.5530, 0.5592, 0.5627, 0.5616, 0.5763, 0.5578],
        "FedU2": [0.5621, 0.5634, 0.5463, 0.5630, 0.5550, 0.5618],
        "Orchestra": [0.5609, 0.5530, 0.5646, 0.5620, 0.5591, 0.5632],
        "FedCSL": [0.5710, 0.5646, 0.5701, 0.5737, 0.5770, 0.5626],
    },
    "LSST": {
        "FedAvg": [0.5857, 0.5833, 0.5901, 0.5716, 0.5770, 0.5739],
        "FedBYOL": [0.6033, 0.6092, 0.6071, 0.6056, 0.6051, 0.6025],
        "FedU2": [0.6103, 0.6102, 0.6115, 0.6185, 0.6201, 0.6138],
        "Orchestra": [0.6068, 0.6066, 0.6084, 0.6095, 0.6020, 0.6018],
        "FedCSL": [0.5978, 0.6054, 0.5992, 0.5926, 0.6008, 0.5968],
    },
}

ALPHAS = ["0.05", "0.1", "0.3", "0.5", "1.0", "10.0"]
ALPHA_DIRS = {
    "0.05": ["alpha_0.05"],
    "0.1": ["alpha_0.1"],
    "0.3": ["alpha_0.3"],
    "0.5": ["alpha_0.5"],
    "1.0": ["alpha_1.0", "alpha_1"],
    "10.0": ["alpha_10.0"],
}
METHOD_KEYS = [
    ("fedavg", "FedAvg"),
    ("fedbyol", "FedBYOL"),
    ("fedu2", "FedU2"),
    ("orchestra", "Orchestra"),
    ("fedcsl", "FedCSL"),
]
TEST_ACC = re.compile(r"testACC:([0-9.]+)", re.I)


def last10_from_log(path: Path) -> float | None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    vals = [float(x) for x in TEST_ACC.findall(text)]
    if len(vals) >= 10:
        return mean(vals[-10:])
    if vals:
        return vals[-1]
    return None


def pick_log(folder: Path, method_key: str) -> Path | None:
    files = sorted(folder.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    hits = [p for p in files if method_key in p.name.lower()]
    return hits[0] if hits else None


def parse_dataset(name: str) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {m: [] for _, m in METHOD_KEYS}
    for a in ALPHAS:
        for _, method in METHOD_KEYS:
            out[method].append(None)
        for dname in ALPHA_DIRS[a]:
            folder = DATA / name / dname
            if not folder.is_dir():
                continue
            for key, method in METHOD_KEYS:
                path = pick_log(folder, key)
                if path is None:
                    continue
                val = last10_from_log(path)
                out[method][ALPHAS.index(a)] = val
            break
    return out


def fmt_row(method: str, vals: list[float]) -> str:
    cells = " | ".join(f"{v:.4f}" for v in vals)
    rng = max(vals) - min(vals)
    return f"| {method} | {cells} | {rng:.4f} |"


def main() -> None:
    # Prefer curated for FD/LSST; parse Phoneme + Spoken
    tables = dict(CURATED)
    for ds in ["PhonemeSpectra", "SpokenArabicDigits"]:
        parsed = parse_dataset(ds)
        # keep only if FedAvg and at least one SSL complete
        ok = all(parsed["FedAvg"][i] is not None for i in range(6))
        ssl_ok = any(
            all(parsed[m][i] is not None for i in range(6))
            for m in ("FedBYOL", "FedU2", "Orchestra")
        )
        print(f"## {ds} complete FedAvg={ok} ssl={ssl_ok}")
        for m, vals in parsed.items():
            print(m, vals)
        if ok and ssl_ok:
            tables[ds] = {
                m: [float(v) for v in vals]  # type: ignore[arg-type]
                for m, vals in parsed.items()
                if all(x is not None for x in vals)
            }

    methods = ["FedAvg", "FedBYOL", "FedU2", "Orchestra", "FedCSL"]
    # mean over datasets that have the method fully
    print("\n# Per-dataset tables used:", sorted(tables))
    print("\n# Aggregate mean (UEA datasets with full alpha×method)")
    print(
        "| Method | α=0.05 | α=0.1 | α=0.3 | α=0.5 | α=1.0 | α=10.0 | range |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    agg = {}
    for method in methods:
        cols = []
        for i in range(6):
            vals = [
                tables[ds][method][i]
                for ds in tables
                if method in tables[ds] and tables[ds][method][i] is not None
            ]
            cols.append(mean(vals) if vals else None)
        if any(v is None for v in cols):
            print(f"| {method} | incomplete {cols} |")
            continue
        agg[method] = [float(v) for v in cols]  # type: ignore[misc]
        print(fmt_row(method, agg[method]))

    print("\n# Also report range (max-min across alpha) per method")
    for m, vals in agg.items():
        print(m, f"range={max(vals)-min(vals):.4f}", vals)

    # Sensitivity narrative: FedAvg range vs SSL mean range
    if "FedAvg" in agg:
        ssl_ranges = [
            max(agg[m]) - min(agg[m])
            for m in ("FedBYOL", "FedU2", "Orchestra")
            if m in agg
        ]
        print(
            "FedAvg range",
            max(agg["FedAvg"]) - min(agg["FedAvg"]),
            "SSL mean range",
            mean(ssl_ranges) if ssl_ranges else None,
        )


if __name__ == "__main__":
    main()
