#!/usr/bin/env python3
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*[^|]+\|\s*(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
WANT = {"fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"}
DS = ["UWaveGestureLibrary", "SelfRegulationSCP1", "Epilepsy", "LSST"]


def main() -> None:
    rows = [
        json.loads(l)
        for l in STATUS.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    best = {}
    for o in rows:
        if o.get("phase") != "ft15" or o.get("status") != "ok":
            continue
        if o.get("method") not in WANT:
            continue
        k = (o["dataset"], o["method"], o.get("arm", "baseline"))
        best[k] = o

    print("ds | method/arm | ft1 | ft5 | ft100_status | ft100_in_log | svm | has_stripped")
    for ds in DS:
        for m in sorted(WANT):
            for arm in ["baseline", "joint_scale"]:
                o = best.get((ds, m, arm))
                if not o:
                    continue
                log = ROOT / o.get("log", "")
                ft100_log = None
                if log.is_file():
                    text = log.read_text(encoding="utf-8", errors="replace")
                    for match in FT_RE.finditer(text):
                        if abs(float(match.group("pct")) - 100.0) < 1e-6:
                            ft100_log = float(match.group("mean"))
                stripped = (
                    ROOT
                    / "result"
                    / "scalecl_transfer"
                    / "stripped"
                    / f"{ds}_{m}_{arm}_ft15.pt"
                )
                # also try without arm suffix variants
                alts = list(
                    (ROOT / "result" / "scalecl_transfer" / "stripped").glob(
                        f"{ds}_{m}_*_ft15.pt"
                    )
                )
                print(
                    f"{ds} {m}/{arm}: ft1={o.get('ft1p_mean')} ft5={o.get('ft5p_mean')} "
                    f"status100={o.get('ft100p_mean')} log100={ft100_log} "
                    f"svm={o.get('svm_last')} stripped={stripped.is_file()} alts={len(alts)}"
                )


if __name__ == "__main__":
    main()
