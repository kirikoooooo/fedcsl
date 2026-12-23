# -*- coding: utf-8 -*-
"""Pluggable ScaleCL transfer onto FedAvg/FedProx/FedCSL and SSL baselines.

Reference table format (LSST ScaleCL transfer summary):
  Method | Baseline | +ScaleCL | Δ | (+Joint+Scale columns)

Plug arms
  baseline     : no JointCL / no ScaleCL
  scale_only   : ScaleCL replaces Joint (UseScaleCL=1, UseJointCL=0)
  joint_scale  : JointCL + ScaleCL together

Phase policy (this driver)
  1) small setting-master datasets first
  2) FT 1% first (--ft-ratios 0.01); ft15 = 1%/5%/100% linear probe (Acc100% ≠ SVM)

Shapelet-path: fedavg / fedprox / fedcsl (in-process FT).
SSL: fedbyol / fedu2 / orchestra (pretrain → strip_ssl_ckpt → FT).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
OUT = ROOT / "result" / "scalecl_transfer"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
TABLE_DIR = ROOT / "data"

# setting_master_table_a0.1_20r.md datasets, small → large (proxy / timing)
DATASETS_SMALL_FIRST = (
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "UWaveGestureLibrary",
    "LSST",
    "SelfRegulationSCP1",
    "HAR",
    "FaceDetection",
    "FingerMovements",
    "ArticularyWordRecognition",
    "SelfRegulationSCP2",
)

# K matches setting-master convention for Acc columns
K_BY_DS = {
    "HAR": 50,
    "FaceDetection": 50,
    "LSST": 10,
    "SelfRegulationSCP1": 10,
    "RacketSports": 10,
    "Epilepsy": 10,
    "NATOPS": 10,
    "UWaveGestureLibrary": 10,
}

METHODS = ("fedavg", "fedprox", "fedcsl", "fedbyol", "fedu2", "orchestra")
SHAPELET_METHODS = ("fedavg", "fedprox", "fedcsl")
SSL_METHODS = ("fedbyol", "fedu2", "orchestra")
ARMS = ("baseline", "scale_only", "joint_scale")

CFG = {
    "fedavg": "config/configAVG_FT20.yml",
    "fedprox": "config/configFedProx.yml",
    "fedcsl": "config/configACF.yml",
    "fedbyol": "config/configBYOL.yml",
    "fedu2": "config/configFedU2.yml",
    "orchestra": "config/configOrchestra.yml",
}
ALGO = {
    "fedavg": "fedavg",
    "fedprox": "fedprox",
    "fedcsl": "fedcsl",
    "fedbyol": "byol",
    "fedu2": "fedu2",
    "orchestra": "orchestra",
}
STRIP_DIR = OUT / "stripped"

# Rough wall minutes / job (20r + FT1%, measured-ish from stable timing ×3 + FT)
EST_MIN = {
    "FingerMovements": 3,
    "ArticularyWordRecognition": 3,
    "SelfRegulationSCP2": 6,
    "RacketSports": 6,
    "Epilepsy": 6,
    "NATOPS": 7,
    "UWaveGestureLibrary": 7,
    "LSST": 25,
    "SelfRegulationSCP1": 20,
    "HAR": 35,
    "FaceDetection": 90,
}

# Match setting_table_fill LOW_MEM to avoid thrashing on wide MTS.
LOW_MEM = {
    "FingerMovements": {"workers": "2", "batch": "32"},
    "ArticularyWordRecognition": {"workers": "2", "batch": "32"},
    "SelfRegulationSCP2": {"workers": "1", "batch": "32"},
    "SelfRegulationSCP1": {"workers": "2", "batch": "16"},
    "FaceDetection": {"workers": "2", "batch": "16"},
    "HAR": {"workers": "3", "batch": "32"},
}

SVM_CLASS_RE = re.compile(
    r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)"
)
# SSL runner prints train_acc=... test_acc=... (no Classification: line)
SSL_TEST_ACC_RE = re.compile(r"test_acc=([0-9.eE+-]+)")
SSL_BEST_ACC_RE = re.compile(r"best_acc=([0-9.eE+-]+)")
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
LAST10_RE = re.compile(
    r"last[-_ ]?10.*?test[=:\s]+([0-9.eE+-]+)", re.IGNORECASE
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_rows() -> list[dict]:
    if not STATUS.is_file():
        return []
    rows = []
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _done(phase: str) -> set[tuple[str, str, str]]:
    done = set()
    for o in _load_rows():
        if o.get("status") != "ok":
            continue
        if o.get("phase") != phase:
            continue
        if phase == "ft1" and o.get("ft1p_mean") is None:
            continue
        # Acc100% = linear probe (ratio 1.0); do not treat SVM as done for ft15.
        if phase == "ft15" and (
            o.get("ft1p_mean") is None
            or o.get("ft5p_mean") is None
            or o.get("ft100p_mean") is None
        ):
            continue
        done.add((o["dataset"], o["method"], o["arm"]))
    return done


def parse_svm(text: str) -> float | None:
    accs = [float(m.group(2)) for m in SVM_CLASS_RE.finditer(text)]
    if accs:
        return accs[-1]
    best = list(SSL_BEST_ACC_RE.finditer(text))
    if best:
        return float(best[-1].group(1))
    ssl = list(SSL_TEST_ACC_RE.finditer(text))
    if ssl:
        return float(ssl[-1].group(1))
    m = list(LAST10_RE.finditer(text))
    if m:
        return float(m[-1].group(1))
    return None


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_LINE_RE.finditer(text):
        ratio = round(float(m.group("pct")) / 100.0, 4)
        out[ratio] = {
            "mean": float(m.group("mean")),
            "std": float(m.group("std")),
            "raw": m.group(0).strip(),
        }
    return out


def _fmt_ft(cell: dict | None) -> str:
    if not cell:
        return "—"
    return f"{cell['mean']:.4f} ± {cell['std']:.4f}"


def _fmt_acc(v: float | None) -> str:
    return "—" if v is None else f"{float(v):.4f}"


def _fmt_delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "—"
    return f"{float(b) - float(a):+.4f}"


def write_table(dataset: str, phase: str) -> Path:
    rows = [
        r for r in _load_rows()
        if r.get("dataset") == dataset and r.get("status") == "ok"
    ]
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["method"], r["arm"])
        prev = best.get(key)
        if prev is None:
            best[key] = r
            continue
        # Prefer rows that already have FT5%; then newer/longer wall.
        prev_ft100 = prev.get("ft100p_mean") is not None
        cur_ft100 = r.get("ft100p_mean") is not None
        prev_ft5 = prev.get("ft5p_mean") is not None
        cur_ft5 = r.get("ft5p_mean") is not None
        if cur_ft100 and not prev_ft100:
            best[key] = r
        elif cur_ft100 == prev_ft100 and cur_ft5 and not prev_ft5:
            best[key] = r
        elif (
            cur_ft100 == prev_ft100
            and cur_ft5 == prev_ft5
            and float(r.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0)
        ):
            best[key] = r

    k = K_BY_DS.get(dataset, 10)
    path = TABLE_DIR / f"scalecl_transfer_{dataset}.md"
    ft_note = (
        "FT ratios=0.01,0.05,1.0 linear probe (Acc100%=FT100%, not SVM)"
        if phase != "ft1"
        else "FT ratios=0.01 (phase=ft1; 5%/100% later)"
    )
    lines = [
        f"# ScaleCL transfer summary ({dataset})",
        f"Generated: {_now()}",
        f"Protocol: K={k}, rounds=20, α=0.1, seed=42, batch=32, "
        f"SVM optional-only, {ft_note} (3 seeds, val_split=0.2)",
        "ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` "
        "(effective ζ·0.1·w), reduction=mean, temperature=T, "
        "normalize on embeddings, KD=False",
        "Arms: baseline | scale_only (=ScaleCL replaces Joint) | "
        "joint_scale (=JointCL+ScaleCL)",
        "",
        "## +ScaleCL only（scale_only vs baseline）",
        "",
        "| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | "
        "Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | "
        "Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% | "
        "Baseline FT 100% | +ScaleCL FT 100% | ΔFT 100% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def g(row, key):
        return None if row is None else row.get(key)

    def gft(row, which: str):
        if row is None:
            return None
        mean_k = {
            "1": "ft1p_mean",
            "5": "ft5p_mean",
            "100": "ft100p_mean",
        }[which]
        std_k = {
            "1": "ft1p_std",
            "5": "ft5p_std",
            "100": "ft100p_std",
        }[which]
        if row.get(mean_k) is None:
            return None
        return {"mean": row[mean_k], "std": row.get(std_k) or 0.0}

    for method in METHODS:
        b = best.get((method, "baseline"))
        s = best.get((method, "scale_only"))
        if not any((b, s)):
            lines.append("| {0} | — | — | — | — | — | — | — | — | — | — | — | — |".format(method))
            continue
        bs, ss = g(b, "svm_last"), g(s, "svm_last")
        bf1, sf1 = gft(b, "1"), gft(s, "1")
        bf5, sf5 = gft(b, "5"), gft(s, "5")
        bf100, sf100 = gft(b, "100"), gft(s, "100")
        lines.append(
            f"| {method} | {_fmt_acc(bs)} | {_fmt_acc(ss)} | {_fmt_delta(bs, ss)} | "
            f"{_fmt_ft(bf1)} | {_fmt_ft(sf1)} | "
            f"{_fmt_delta(None if bf1 is None else bf1['mean'], None if sf1 is None else sf1['mean'])} | "
            f"{_fmt_ft(bf5)} | {_fmt_ft(sf5)} | "
            f"{_fmt_delta(None if bf5 is None else bf5['mean'], None if sf5 is None else sf5['mean'])} | "
            f"{_fmt_ft(bf100)} | {_fmt_ft(sf100)} | "
            f"{_fmt_delta(None if bf100 is None else bf100['mean'], None if sf100 is None else sf100['mean'])} |"
        )

    lines += [
        "",
        "## +Joint+ScaleCL（joint_scale vs baseline）",
        "",
        "| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | "
        "Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | "
        "Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% | "
        "Baseline FT 100% | +Joint+Scale FT 100% | ΔFT 100% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        b = best.get((method, "baseline"))
        j = best.get((method, "joint_scale"))
        if not any((b, j)):
            lines.append("| {0} | — | — | — | — | — | — | — | — | — | — | — | — |".format(method))
            continue
        bs, js = g(b, "svm_last"), g(j, "svm_last")
        bf1, jf1 = gft(b, "1"), gft(j, "1")
        bf5, jf5 = gft(b, "5"), gft(j, "5")
        bf100, jf100 = gft(b, "100"), gft(j, "100")
        lines.append(
            f"| {method} | {_fmt_acc(bs)} | {_fmt_acc(js)} | {_fmt_delta(bs, js)} | "
            f"{_fmt_ft(bf1)} | {_fmt_ft(jf1)} | "
            f"{_fmt_delta(None if bf1 is None else bf1['mean'], None if jf1 is None else jf1['mean'])} | "
            f"{_fmt_ft(bf5)} | {_fmt_ft(jf5)} | "
            f"{_fmt_delta(None if bf5 is None else bf5['mean'], None if jf5 is None else jf5['mean'])} | "
            f"{_fmt_ft(bf100)} | {_fmt_ft(jf100)} | "
            f"{_fmt_delta(None if bf100 is None else bf100['mean'], None if jf100 is None else jf100['mean'])} |"
        )
    lines.append("")
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    # Keep docs/ mirror in sync (same pattern as setting_master_table).
    doc = ROOT / "docs" / path.name
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8")
    return path


def write_overview(phase: str = "ft15") -> Path:
    best: dict[tuple[str, str, str], dict] = {}
    for r in _load_rows():
        if r.get("status") != "ok":
            continue
        key = (r["dataset"], r["method"], r["arm"])
        prev = best.get(key)
        if prev is None or float(r.get("wall_sec") or 0) >= float(prev.get("wall_sec") or 0):
            best[key] = r

    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")

    def fmt(v):
        return "—" if v is None else f"{v:+.4f}"

    def acc(v):
        return "—" if v is None else f"{v:.4f}"

    lines = [
        "# ScaleCL transfer overview（FT 1%）",
        "",
        f"- 更新：{now}",
        "- Δ = plug − baseline；臂：`scale_only` / `joint_scale`",
        "- 分表：`data/scalecl_transfer_<DS>.md`（同步 `docs/`）",
        "",
        "## 进度",
        "",
        "| Dataset | done (ok) | note |",
        "|---|---:|---|",
    ]
    total = len(METHODS) * (len(ARMS) if phase != "ft1" else 1)
    for ds in DATASETS_SMALL_FIRST:
        n = sum(1 for (d, _, _) in best if d == ds)
        note = f"完整 {n}/{total}" if n >= total else ("未跑" if n == 0 else f"部分 {n}/{total}")
        lines.append(f"| {ds} | {n} | {note} |")

    lines += [
        "",
        "## Δ FT 1%（scale_only / joint_scale）",
        "",
        "| Dataset | Method | base FT1% | Δ scale_only | Δ joint_scale |",
        "|---|---|---:|---:|---:|",
    ]
    for ds in DATASETS_SMALL_FIRST:
        for meth in METHODS:
            b = best.get((ds, meth, "baseline"))
            s = best.get((ds, meth, "scale_only"))
            j = best.get((ds, meth, "joint_scale"))
            if not b:
                continue
            bm = b.get("ft1p_mean")
            sm = None if s is None else s.get("ft1p_mean")
            jm = None if j is None else j.get("ft1p_mean")
            ds_s = sm - bm if sm is not None and bm is not None else None
            dj = jm - bm if jm is not None and bm is not None else None
            lines.append(f"| {ds} | {meth} | {acc(bm)} | {fmt(ds_s)} | {fmt(dj)} |")

    lines += [
        "",
        "## Δ SVM（scale_only / joint_scale）",
        "",
        "| Dataset | Method | base SVM | Δ scale_only | Δ joint_scale |",
        "|---|---|---:|---:|---:|",
    ]
    for ds in DATASETS_SMALL_FIRST:
        for meth in METHODS:
            b = best.get((ds, meth, "baseline"))
            s = best.get((ds, meth, "scale_only"))
            j = best.get((ds, meth, "joint_scale"))
            if not b:
                continue
            bm = b.get("svm_last")
            sm = None if s is None else s.get("svm_last")
            jm = None if j is None else j.get("svm_last")
            ds_s = sm - bm if sm is not None and bm is not None else None
            dj = jm - bm if jm is not None and bm is not None else None
            lines.append(f"| {ds} | {meth} | {acc(bm)} | {fmt(ds_s)} | {fmt(dj)} |")
    lines.append("")
    text = "\n".join(lines)
    path = TABLE_DIR / "scalecl_transfer_overview.md"
    path.write_text(text, encoding="utf-8")
    doc = ROOT / "docs" / path.name
    doc.write_text(text, encoding="utf-8")
    return path


def _arm_flags(arm: str) -> list[str]:
    cmd = ["--disable-joint-kd", "--disable-scale-kd", "--disable-acf",
           "--loss-scale-local-weight", "0"]
    if arm in ("scale_only", "joint_scale"):
        cmd += ["--loss-scale-global-weight", "2.0", "--enable-scale-cl"]
    else:
        cmd += ["--disable-scale-cl", "--loss-scale-global-weight", "0"]
    if arm == "joint_scale":
        cmd += ["--enable-joint-cl", "--loss-joint-weight", "1.0"]
    else:
        cmd += ["--disable-joint-cl", "--loss-joint-weight", "0"]
    return cmd


def build_cmd(
    dataset: str,
    method: str,
    arm: str,
    phase: str,
    *,
    with_ft: bool = True,
) -> list[str]:
    k = str(K_BY_DS.get(dataset, 10))
    mem = LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})
    desc = f"scalecl_{dataset}_{method}_{arm}_{phase}"
    ft = "0.01" if phase == "ft1" else "0.01,0.05,1.0"  # 100% = linear probe
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", CFG[method],
        "--algo", ALGO[method],
        "--num-client", k,
        "--num-rounds", "20",
        "--num-epoch", "1",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", mem["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--description", desc,
        "--scale-memory-cache",
    ]
    cmd += _arm_flags(arm)
    if method == "fedavg":
        cmd.append("--sync-global-each-round")
    if with_ft and method in SHAPELET_METHODS:
        cmd += ["--ft-ratios", ft, "--ft-seeds", "3", "--ft-val-split", "0.2"]
    return cmd


def find_ckpt(dataset: str, desc: str, min_mtime: float = 0.0) -> Path | None:
    folder = ROOT / "checkpoint" / dataset
    if not folder.is_dir():
        return None
    cands = [
        p for p in folder.glob(f"*{desc}*_model.pt")
        if "final_round" not in p.name
        and p.stat().st_mtime >= min_mtime - 2.0
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def run_ssl_ft(
    dataset: str,
    method: str,
    arm: str,
    phase: str,
    stripped: Path,
) -> tuple[int, float, Path]:
    desc = f"scalecl_{dataset}_{method}_{arm}_{phase}_ft"
    log_path = LOG_DIR / f"{desc}.log"
    k = str(K_BY_DS.get(dataset, 10))
    mem = LOW_MEM.get(dataset, {"workers": "3", "batch": "32"})
    ft = "0.01" if phase == "ft1" else "0.01,0.05,1.0"  # 100% = linear probe
    tuned = ROOT / "config" / "uea30_fedcsl_tuned" / f"{dataset}.yml"
    cfg = str(tuned) if tuned.is_file() else "config/configAVG.yml"
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", cfg,
        "--algo", "fedcsl",
        "--num-client", k,
        "--num-rounds", "0",
        "--dirichlet-alpha", "0.1",
        "--seed", "42",
        "--batch-size", mem["batch"],
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", mem["workers"],
        "--load-state", str(stripped),
        "--ft-ratios", ft,
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--description", desc,
        "--scale-memory-cache",
    ]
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
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    return proc.returncode, time.perf_counter() - t0, log_path


def run_one(dataset: str, method: str, arm: str, phase: str) -> dict:
    desc = f"scalecl_{dataset}_{method}_{arm}_{phase}"
    log_path = LOG_DIR / f"{desc}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }

    if method in SSL_METHODS:
        # SSL: pretrain (no in-process FT) → strip encoder → FT ratios.
        cmd = build_cmd(dataset, method, arm, phase, with_ft=False)
        print("=====", " ".join(cmd), flush=True)
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8", errors="replace") as fh:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
            )
        wall1 = time.perf_counter() - t0
        text = log_path.read_text(encoding="utf-8", errors="replace")
        svm = parse_svm(text)
        ckpt = find_ckpt(dataset, desc, min_mtime=t0)
        if proc.returncode != 0 or ckpt is None:
            rec = {
                "ts": _now(),
                "dataset": dataset,
                "method": method,
                "arm": arm,
                "phase": phase,
                "status": "fail",
                "returncode": proc.returncode,
                "wall_sec": round(wall1, 1),
                "svm_last": svm,
                "ft1p_mean": None,
                "ft1p_std": None,
                "ft5p_mean": None,
                "ft5p_std": None,
                "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
                "error": "pretrain_fail" if proc.returncode != 0 else "ckpt_missing",
                "cmd": cmd,
            }
            _append(rec)
            write_table(dataset, phase)
            return rec
        STRIP_DIR.mkdir(parents=True, exist_ok=True)
        stripped = STRIP_DIR / f"{dataset}_{method}_{arm}_{phase}.pt"
        strip_cmd = [
            PY, str(ROOT / "scripts" / "strip_ssl_ckpt.py"),
            str(ckpt), str(stripped),
        ]
        print("=====", " ".join(strip_cmd), flush=True)
        subprocess.run(strip_cmd, cwd=str(ROOT), check=True)
        rc2, wall2, ft_log = run_ssl_ft(dataset, method, arm, phase, stripped)
        ft = parse_ft(ft_log.read_text(encoding="utf-8", errors="replace"))
        if phase == "ft1":
            ok = rc2 == 0 and 0.01 in ft
        else:
            ok = rc2 == 0 and 0.01 in ft and 0.05 in ft and 1.0 in ft
        rec = {
            "ts": _now(),
            "dataset": dataset,
            "method": method,
            "arm": arm,
            "phase": phase,
            "status": "ok" if ok else "fail",
            "returncode": rc2,
            "wall_sec": round(wall1 + wall2, 1),
            "svm_last": svm,
            "ft1p_mean": None if 0.01 not in ft else ft[0.01]["mean"],
            "ft1p_std": None if 0.01 not in ft else ft[0.01]["std"],
            "ft5p_mean": None if 0.05 not in ft else ft[0.05]["mean"],
            "ft5p_std": None if 0.05 not in ft else ft[0.05]["std"],
            "ft100p_mean": None if 1.0 not in ft else ft[1.0]["mean"],
            "ft100p_std": None if 1.0 not in ft else ft[1.0]["std"],
            "log": str(ft_log.relative_to(ROOT)).replace("\\", "/"),
            "pretrain_log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            "cmd": cmd,
        }
        _append(rec)
        write_table(dataset, phase)
        return rec

    # Shapelet-path methods: one-shot pretrain + in-process FT.
    cmd = build_cmd(dataset, method, arm, phase, with_ft=True)
    print("=====", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env
        )
    wall = time.perf_counter() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ft = parse_ft(text)
    rec = {
        "ts": _now(),
        "dataset": dataset,
        "method": method,
        "arm": arm,
        "phase": phase,
        "status": "ok" if proc.returncode == 0 else "fail",
        "returncode": proc.returncode,
        "wall_sec": round(wall, 1),
        "svm_last": parse_svm(text),
        "ft1p_mean": (ft.get(0.01) or {}).get("mean"),
        "ft1p_std": (ft.get(0.01) or {}).get("std"),
        "ft5p_mean": (ft.get(0.05) or {}).get("mean"),
        "ft5p_std": (ft.get(0.05) or {}).get("std"),
        "ft100p_mean": (ft.get(1.0) or {}).get("mean"),
        "ft100p_std": (ft.get(1.0) or {}).get("std"),
        "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "cmd": cmd,
    }
    if proc.returncode != 0:
        rec["status"] = "fail"
    elif phase == "ft15" and rec.get("ft100p_mean") is None:
        rec["status"] = "fail"
        rec["error"] = "missing_ft100_linear_probe"
    _append(rec)
    write_table(dataset, phase)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="ft1", choices=("ft1", "ft15"))
    ap.add_argument(
        "--datasets",
        default="RacketSports,Epilepsy,NATOPS,UWaveGestureLibrary",
        help="Comma list; default = 4 smallest setting-master sets",
    )
    ap.add_argument(
        "--methods",
        default="fedavg,fedprox,fedcsl",
        help="Comma list: shapelet (fedavg/fedprox/fedcsl) and/or SSL (fedbyol/fedu2/orchestra)",
    )
    ap.add_argument("--arms", default="baseline,scale_only,joint_scale")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument(
        "--refresh-md-only",
        action="store_true",
        help="Rewrite all dataset md tables + overview from status.jsonl (no training)",
    )
    args = ap.parse_args()

    if args.refresh_md_only:
        for ds in DATASETS_SMALL_FIRST:
            p = write_table(ds, args.phase)
            print(f"[md] {p}", flush=True)
        ov = write_overview(args.phase)
        print(f"[md] {ov}", flush=True)
        return

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m}; use one of {METHODS}")
        if m not in CFG:
            raise SystemExit(f"missing config for {m}")

    def _est_min(ds: str, method: str) -> int:
        base = EST_MIN.get(ds, 15)
        # SSL = pretrain + strip + FT; Epilepsy measured ~50–72s + ~6s FT,
        # SCALA aux ≈×1.3 → ~2–3 min/job. Use 3 for small sets.
        if method in SSL_METHODS:
            return max(base, 3) if ds in ("RacketSports", "Epilepsy", "NATOPS", "UWaveGestureLibrary") else max(base, 12)
        return base

    jobs = [(ds, m, a) for ds in datasets for m in methods for a in arms]
    est = sum(_est_min(ds, m) for ds, m, _ in jobs)
    print(
        f"===== ESTIMATE {len(jobs)} jobs, ~{est} min total "
        f"(phase={args.phase}; small-first) =====",
        flush=True,
    )
    for ds, m, a in jobs:
        print(f"  {ds}/{m}/{a}  ~{_est_min(ds, m)} min", flush=True)
    if args.estimate_only:
        for ds in datasets:
            write_table(ds, args.phase)
        write_overview(args.phase)
        return

    done = set() if args.force else _done(args.phase)
    for ds, m, a in jobs:
        key = (ds, m, a)
        if key in done:
            print(f"[skip] {ds}/{m}/{a}", flush=True)
            write_table(ds, args.phase)
            continue
        rec = run_one(ds, m, a, args.phase)
        print(
            f"[{rec['status']}] {ds}/{m}/{a} wall={rec['wall_sec']}s "
            f"ft1={rec.get('ft1p_mean')} ft100={rec.get('ft100p_mean')} "
            f"svm={rec.get('svm_last')}",
            flush=True,
        )
        write_overview(args.phase)
    write_overview(args.phase)


if __name__ == "__main__":
    main()
