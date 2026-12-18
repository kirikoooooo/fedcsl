#!/usr/bin/env python3
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
OUT = ROOT / "result" / "verify_fedu2" / "summary.md"
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def fmt(x):
    return "—" if x is None else f"{float(x):.4f}"


def main() -> None:
    rows = [
        json.loads(l)
        for l in STATUS.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    best: dict[str, tuple[int, dict]] = {}
    for i, o in enumerate(rows):
        if (
            o.get("method") == "fedu2"
            and o.get("arm") == "baseline"
            and o.get("phase") == "ft15"
            and o.get("status") == "ok"
        ):
            best[o["dataset"]] = (i, o)

    print("dataset | FT1% | FT5% | Acc100%(LP) | SVM")
    for ds, (i, o) in sorted(best.items()):
        log = ROOT / o["log"]
        ft = {}
        if log.is_file():
            for m in FT_RE.finditer(log.read_text(encoding="utf-8", errors="replace")):
                ft[round(float(m.group("pct")) / 100, 4)] = (
                    float(m.group("mean")),
                    float(m.group("std")),
                )
        if 1.0 in ft:
            o["ft100p_mean"], o["ft100p_std"] = ft[1.0]
            rows[i] = o
        print(
            f"{ds}: 1%={o.get('ft1p_mean')} 5%={o.get('ft5p_mean')} "
            f"100%={o.get('ft100p_mean')} svm={o.get('svm_last')}"
        )

    STATUS.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    prior = {
        "UWaveGestureLibrary": 0.6562,
        "SelfRegulationSCP1": 0.6166,
        "Epilepsy": 0.5097,
        "LSST": None,
    }
    lines = [
        "# FedU2 baseline verify (rerun 2026-12-18, no mom/wd)",
        "",
        "Protocol: `configFedU2` **wd=0, momentum=0**, 20r, α=0.1, seed=42; FT 1%/5%/100% = linear probe.",
        "LSST uses K=50 (scalecl default). UWave/SCP1/Epilepsy K=10.",
        "",
        "| Dataset | FT 1% | FT 5% | Acc100% (LP) | SVM (not Acc100) | vs prior FT1 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for ds, (_, o) in sorted(best.items()):
        p = prior.get(ds)
        ft1 = o.get("ft1p_mean")
        if p is None:
            same = "n/a (new/K=50)"
        elif ft1 is not None and abs(float(ft1) - p) < 1e-6:
            same = "match"
        else:
            same = f"was {p}"
        lines.append(
            f"| {ds} | {fmt(ft1)} | {fmt(o.get('ft5p_mean'))} | "
            f"{fmt(o.get('ft100p_mean'))} | {fmt(o.get('svm_last'))} | {same} |"
        )
    lines += [
        "",
        "对照协议：训练侧禁止 momentum/wd（仅本文 FedCSL 可用）。",
        "vs prior：对比的是 2026-12-17 带 momentum=0.9/wd=1e-4 的旧 FedU2。",
        "Acc100% linear probe is below SVM where both exist — do not mix columns.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
