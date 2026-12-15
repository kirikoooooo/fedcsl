# -*- coding: utf-8 -*-
"""LSST pilot: plug SAX spread prune into FedBYOL / FedU2 / Orchestra.

Prune is treated as a shared-encoder capacity module:
  --capacity-csv → shrink shapelets_size_and_len to per-scale max m (see FedCSL_All).

Protocol (fair vs prune plan K=10):
  LSST, K=10, α=0.1, seed=42, 20 rounds, batch=32
  Acc: last-round SVM + strip + FT 1%/5%

Arms: {byol,fedu2,orchestra} × {full, spread_r50}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT = ROOT / "result" / "ssl_capacity_plug_lsst"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
STRIP_DIR = OUT / "stripped"
TABLE = ROOT / "data" / "ssl_capacity_plug_LSST.md"
DOC = ROOT / "docs" / "ssl_capacity_plug_LSST.md"
PLAN = ROOT / "result" / "discovery_plans" / "LSST_K10_alpha0.1" / "sax" / "spread_r50.csv"

SSL_METHODS = ("byol", "fedu2", "orchestra")
# FedCSL reference (same LSST / α=0.1 / sax spread_r50 plan; native slot-mask capacity).
# Acc from data/setting_master_table_a0.1_20r.md — not re-pretrained in this pilot.
FEDCSL_REF = {
    "full": {
        "method": "fedcsl",
        "arm": "full",
        "status": "ok",
        "svm_last": 0.5736,
        "ft1p_mean": 0.2330,
        "ft5p_mean": 0.3343,
        "wall_sec": None,
        "slots": 320,
        "source": "setting_master_table_a0.1_20r",
    },
    "spread_r50": {
        "method": "fedcsl",
        "arm": "spread_r50",
        "status": "ok",
        "svm_last": 0.5989,
        "ft1p_mean": 0.1983,
        "ft5p_mean": 0.3026,
        "wall_sec": None,
        "slots": "320mask",
        "source": "setting_master_table_a0.1_20r",
    },
}
TABLE_METHODS = ("fedcsl",) + SSL_METHODS
CFG = {
    "byol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
    "orchestra": "config/configOrchestra.yml",
}
ALGO = {"byol": "byol", "fedu2": "fedu2", "orchestra": "orchestra"}

SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
SSL_TEST_RE = re.compile(r"test_acc=([0-9.eE+-]+)")
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _done() -> set[tuple[str, str]]:
    done = set()
    if not STATUS.is_file():
        return done
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("status") == "ok" and o.get("ft1p_mean") is not None:
            done.add((o["method"], o["arm"]))
    return done


def parse_svm(text: str) -> float | None:
    accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    if not accs:
        accs = [float(m.group(1)) for m in SSL_TEST_RE.finditer(text)]
    return accs[-1] if accs else None


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_LINE_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        out[ratio] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
        }
    return out


def find_ckpt(desc: str) -> Path | None:
    folder = ROOT / "checkpoint" / "LSST"
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def write_table(rows: list[dict]) -> None:
    best = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        key = (r["method"], r["arm"])
        prev = best.get(key)
        if prev is None or float(r.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0):
            best[key] = r
    # Always include FedCSL reference arms.
    for arm, ref in FEDCSL_REF.items():
        best.setdefault(("fedcsl", arm), ref)
    lines = [
        "# SSL × capacity-prune plug（LSST 试点）",
        "",
        f"- 更新：{datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}",
        "- 协议：K=10 / α=0.1 / seed=42 / 20r / batch=32；SSL Acc=last-round SVM + strip + FT 1%/5%",
        "- FedCSL：同计划下的 **原生 capacity slot-mask**（`setting_master_table_a0.1_20r`），非 arch-shrink",
        "- SSL Prune：`--capacity-csv` → 共享 encoder **均匀槽宽**（mean max_m，对齐×3）收窄",
        f"- 计划：`{PLAN.relative_to(ROOT).as_posix()}`（spread ρ=0.50；SSL→168 slots）",
        "",
        "| Method | Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | wall (s) | slots |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method in TABLE_METHODS:
        for arm in ("full", "spread_r50"):
            r = best.get((method, arm))
            if r is None:
                lines.append(f"| {method} | {arm} | --- | --- | --- | --- | --- |")
            else:
                svm = "---" if r.get("svm_last") is None else f"{float(r['svm_last']):.4f}"
                ft1 = "---" if r.get("ft1p_mean") is None else f"{float(r['ft1p_mean']):.4f}"
                ft5 = "---" if r.get("ft5p_mean") is None else f"{float(r['ft5p_mean']):.4f}"
                wall = r.get("wall_sec")
                wall_s = "---" if wall is None else f"{float(wall):.0f}"
                lines.append(
                    f"| {method} | {arm} | {svm} | {ft1} | {ft5} | "
                    f"{wall_s} | {r.get('slots', '---')} |"
                )
    # delta block
    lines += ["", "## Δ (spread_r50 − full)", "",
              "| Method | ΔSVM | Δ1% | Δ5% |",
              "|---|---:|---:|---:|"]
    for method in TABLE_METHODS:
        a = best.get((method, "full"))
        b = best.get((method, "spread_r50"))
        if not a or not b:
            lines.append(f"| {method} | --- | --- | --- |")
            continue

        def d(k):
            if a.get(k) is None or b.get(k) is None:
                return "---"
            return f"{float(b[k]) - float(a[k]):+.4f}"

        lines.append(f"| {method} | {d('svm_last')} | {d('ft1p_mean')} | {d('ft5p_mean')} |")
    lines.append("")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines), encoding="utf-8")
    DOC.write_text(
        "\n".join([
            "# SSL × capacity prune plug（LSST）",
            "",
            "驱动：`scripts/run_ssl_capacity_plug_lsst.py`",
            "结果：`data/ssl_capacity_plug_LSST.md`",
            "日志：`result/ssl_capacity_plug_lsst/`",
            "",
            "容量剪枝作为可插拔模块：对共享 shapelet encoder 按 discovery CSV 收窄槽位，",
            "再接到 FedBYOL / FedU2 / Orchestra；表内同时放入 FedCSL（原生 slot-mask）作对照。",
            "",
        ]),
        encoding="utf-8",
    )


def run_pretrain(method: str, arm: str, capacity_csv: Path | None) -> tuple[int, float, Path]:
    desc = f"sslplug_LSST_{method}_{arm}"
    log_path = LOG_DIR / f"{desc}_pretrain.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "LSST",
        "--config", CFG[method],
        "--algo", ALGO[method],
        "--num-client", "10",
        "--num-rounds", "20",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", "32",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "3",
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", desc,
        "--scale-memory-cache",
        "--disable-joint-cl", "--disable-joint-kd",
        "--disable-scale-cl", "--disable-scale-kd",
        "--disable-acf",
        "--loss-joint-weight", "0",
        "--loss-scale-local-weight", "0",
        "--loss-scale-global-weight", "0",
    ]
    if capacity_csv is not None:
        cmd += ["--capacity-csv", str(capacity_csv), "--capacity-eval", "union"]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - t0, log_path


def run_ft(
    method: str, arm: str, stripped: Path, capacity_csv: Path | None = None
) -> tuple[int, float, Path]:
    desc = f"sslplug_LSST_{method}_{arm}_ft"
    log_path = LOG_DIR / f"{desc}.log"
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / "LSST.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "LSST",
        "--config", cfg,
        "--algo", "fedcsl",
        "--num-client", "10",
        "--num-rounds", "0",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", "32",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", "3",
        "--load-state", str(stripped),
        "--ft-ratios", "0.01,0.05",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--description", desc,
        "--scale-memory-cache",
    ]
    if capacity_csv is not None:
        # Match pruned SSL encoder width when loading stripped ckpt.
        cmd += ["--capacity-csv", str(capacity_csv), "--capacity-arch-plug"]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - t0, log_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--methods", default=",".join(SSL_METHODS))
    ap.add_argument("--arms", default="full,spread_r50")
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "spread_r50" in arms and not PLAN.is_file():
        raise SystemExit(f"missing capacity plan: {PLAN}")

    jobs = [(m, a) for m in methods for a in arms]
    # ~8–12 min/job measured on LSST SSL K10-ish
    est = len(jobs) * 10
    print(f"===== ESTIMATE {len(jobs)} jobs ~{est} min (LSST SSL±prune) =====", flush=True)
    for m, a in jobs:
        print(f"  {m}/{a}", flush=True)
    if args.estimate_only:
        return

    done = set() if args.force else _done()
    rows = []
    if STATUS.is_file():
        rows = [json.loads(l) for l in STATUS.read_text(encoding="utf-8").splitlines() if l.strip()]

    for method, arm in jobs:
        if (method, arm) in done:
            print(f"SKIP {method}/{arm}", flush=True)
            continue
        csv = PLAN if arm == "spread_r50" else None
        print(f"RUN {method}/{arm}", flush=True)
        rec = {
            "ts": _now(),
            "dataset": "LSST",
            "method": method,
            "arm": arm,
            "k": 10,
            "slots": None if arm == "full" else 168,  # LSST r50 uniform 21×8
        }
        try:
            rc, wall1, pre_log = run_pretrain(method, arm, csv)
            text = pre_log.read_text(encoding="utf-8", errors="replace")
            # parse slots from capacity-plug line if present
            m = re.search(r"slots\s+(\d+)->(\d+)", text)
            if m:
                rec["slots"] = int(m.group(2))
            elif arm == "full":
                rec["slots"] = 320
            svm = parse_svm(text)
            ckpt = find_ckpt(f"sslplug_LSST_{method}_{arm}")
            if rc != 0 or ckpt is None:
                rec.update({
                    "status": "fail",
                    "returncode": rc,
                    "wall_sec": round(wall1, 1),
                    "log": str(pre_log.relative_to(ROOT)).replace("\\", "/"),
                    "error": "pretrain_fail" if rc != 0 else "ckpt_missing",
                    "svm_last": svm,
                })
            else:
                stripped = STRIP_DIR / f"{method}_{arm}.pt"
                stripped.parent.mkdir(parents=True, exist_ok=True)
                strip_cmd = [
                    PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
                    str(ckpt), str(stripped),
                ]
                print("=====", " ".join(strip_cmd), flush=True)
                subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
                rc2, wall2, ft_log = run_ft(method, arm, stripped, capacity_csv=csv)
                ft = parse_ft(ft_log.read_text(encoding="utf-8", errors="replace"))
                ok = rc2 == 0 and (0.01 in ft or 0.05 in ft)
                rec.update({
                    "status": "ok" if ok else "fail",
                    "returncode": rc2,
                    "wall_sec": round(wall1 + wall2, 1),
                    "log": str(ft_log.relative_to(ROOT)).replace("\\", "/"),
                    "pretrain_log": str(pre_log.relative_to(ROOT)).replace("\\", "/"),
                    "ckpt": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
                    "svm_last": svm,
                    "ft1p_mean": None if 0.01 not in ft else ft[0.01]["mean"],
                    "ft5p_mean": None if 0.05 not in ft else ft[0.05]["mean"],
                    "error": None if ok else f"ft_rc={rc2}",
                })
        except Exception as e:
            rec.update({"status": "fail", "error": f"{type(e).__name__}:{e}"})
        _append(rec)
        rows.append(rec)
        write_table(rows)
        print(
            f"DONE {method}/{arm} status={rec.get('status')} "
            f"svm={rec.get('svm_last')} ft1={rec.get('ft1p_mean')} ft5={rec.get('ft5p_mean')}",
            flush=True,
        )
    write_table(rows)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
