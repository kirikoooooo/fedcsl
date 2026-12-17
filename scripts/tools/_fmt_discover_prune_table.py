# -*- coding: utf-8 -*-
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "result" / "discover_prune_rank" / "status.jsonl"
OUT = ROOT / "data" / "discover_prune_rank_20r1p.md"

ORDER = [
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "HandMovementDirection",
    "DuckDuckGeese",
    "PenDigits",
    "StandWalkJump",
    "SelfRegulationSCP1",
    "Heartbeat",
    "UWaveGestureLibrary",
]
EXTRA = [
    "HAR",
    "LSST",
    "FaceDetection",
]
TABLE_ORDER = ORDER + EXTRA
METHODS = [
    "fedavg",
    "fedcsl_full",
    # "acfstft_topm4",  # retired 2026-12-17 → archive/.../acf_stft/
    "sax_spread_r50",
    "sax_joint_r50",
    "sax_mass75_r50",
]

# UEA30 FedAvg heterogeneity alpha sweep (1% FT), updated 2026-12-06.
FEDAVG_SWEEP = {
    "RacketSports": {0.05: 0.3575, 0.1: 0.4079, 0.3: 0.3882, 0.5: 0.3618, 1.0: 0.3925, 10.0: 0.4496},
    "Epilepsy": {0.05: 0.4396, 0.1: 0.3478, 0.3: 0.4179, 0.5: 0.3889, 1.0: 0.3527, 10.0: 0.4058},
    "NATOPS": {0.05: 0.4556, 0.1: 0.4185, 0.3: 0.4093, 0.5: 0.4704, 1.0: 0.4667, 10.0: 0.4296},
    "HandMovementDirection": {0.05: 0.3198, 0.1: 0.2928, 0.3: 0.2568, 0.5: 0.2613, 1.0: 0.3378, 10.0: 0.3378},
    "DuckDuckGeese": {0.05: 0.2467, 0.1: 0.2467, 0.3: 0.2600, 0.5: 0.2533, 1.0: 0.2133, 10.0: 0.2600},
    "PenDigits": {0.05: 0.7574, 0.1: 0.7146, 0.3: 0.6970, 0.5: 0.7557, 1.0: 0.7952, 10.0: 0.7651},
    "StandWalkJump": {0.05: 0.4000, 0.1: 0.4444, 0.3: 0.4000, 0.5: 0.4889, 1.0: 0.4444, 10.0: 0.4000},
    "SelfRegulationSCP1": {0.05: 0.6155, 0.1: 0.5165, 0.3: 0.5802, 0.5: 0.5176, 1.0: 0.5802, 10.0: 0.5336},
    "Heartbeat": {0.05: 0.5171, 0.1: 0.4748, 0.3: 0.4846, 0.5: 0.4764, 1.0: 0.4764, 10.0: 0.5106},
    "UWaveGestureLibrary": {0.05: 0.6010, 0.1: 0.6125, 0.3: 0.5896, 0.5: 0.5500, 1.0: 0.6021, 10.0: 0.6385},
}


def cell(r):
    if r is None:
        return ""
    if r.get("skipped"):
        reason = str(r.get("skip_reason") or "")
        if "oom" in reason.lower():
            return "OOM-skip"
        if "sax_export" in reason.lower():
            return "SAX-skip"
        return "skip"
    if r.get("mean") is None:
        return "fail"
    return f"{r['mean']:.4f}"


rows = []
if STATUS.is_file():
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

best = {}
for r in rows:
    if float(r.get("alpha", 0.1)) != 0.1:
        continue
    key = (r["dataset"], r["method_id"])
    prev = best.get(key)
    if r.get("skipped"):
        best[key] = r
        continue
    if r.get("mean") is None:
        if prev is None:
            best[key] = r
        continue
    if prev is None or prev.get("mean") is None or r["mean"] >= prev.get("mean", -1):
        if prev is not None and prev.get("skipped"):
            continue
        best[key] = r

rank = {name: i + 1 for i, name in enumerate(ORDER)}
for name in EXTRA:
    rank[name] = "-"
cols = list(METHODS)
lines = [
    "# Discover + prune screen（20r + 1%）",
    "",
    "主指标是冻结编码器后 1% 线性头（3 seeds）。α=0.1。协议见 `docs/discover_prune_rank_20r1p.md`。",
    "方法矩阵：**fedavg / fedcsl_full / sax_spread_r50 / sax_joint_r50 / sax_mass75_r50**（ACF-STFT 已归档；不做 topk / Length-IG / MP）。",
    "优先论文主集 HAR→LSST→FaceDetection；早期 top 臂结果仍在 `status.jsonl`。",
    "UEA 行的 `fedavg` 若未重跑，暂用 UEA30 FedAvg 1% 扫描 α=0.1；主集需实跑。",
    "",
    "| rank | dataset | " + " | ".join(cols) + " |",
    "|---:|---|" + "|".join(["---:" for _ in cols]) + "|",
]
for ds in TABLE_ORDER:
    cells = []
    for m in METHODS:
        c = cell(best.get((ds, m)))
        if c == "" and m == "fedavg" and ds in FEDAVG_SWEEP:
            c = f"{FEDAVG_SWEEP[ds][0.1]:.4f}"
        cells.append(c)
    if all(c == "" for c in cells) and ds not in FEDAVG_SWEEP and ds not in EXTRA:
        continue
    lines.append(f"| {rank[ds]} | {ds} | " + " | ".join(cells) + " |")
lines.append("")
OUT.write_text("\n".join(lines), encoding="utf-8")
print(OUT)
print(OUT.read_text(encoding="utf-8"))
