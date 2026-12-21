#!/usr/bin/env python3
"""HAR queue: pure FedAvg + five Fed-MS-SCL losses (one loss per arm).

The remote demo runner covers four paper datasets and uses a local model
without per-round global sync.  This HAR queue keeps the same loss definitions
and FT protocol, but uses standard FedAvg (`--sync-global-each-round`) and
requires all three linear-probe ratios (1%, 5%, 100%) before marking an arm OK.

Writes only under result/demo_fed_ms_scl_har/.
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
PY = str(sys.executable)
OUT = ROOT / "result" / "demo_fed_ms_scl_har"
RUNS = OUT / "runs"
CHECKPOINTS = OUT / "checkpoints"
LOG_DIR = OUT / "logs"
STATUS = OUT / "status.jsonl"
STATE = OUT / "state.json"
SUMMARY = OUT / "summary.md"
PROGRESS = OUT / "progress.md"
PID_FILE = OUT / "queue.pid"

CFG = "config/configDemoFedAvg.yml"
RUN_ONE = ROOT / "demo" / "fed_ms_scl" / "run_one.py"

DATASET = "HAR"
METHODS = ["baseline", "mirc", "fpdc", "mcpc", "fcsc", "mscc"]
K = 10
ROUNDS = 20
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
CLIENT_WORKERS = 1
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
DEMO_WEIGHT = 1.0
EST_PER_ARM_SEC = 900.0

REQUIRED_FT_KEYS = ("ft1p_mean", "ft5p_mean", "ft100p_mean")
FT_LINE_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
SVM_RE = re.compile(r"Classification:\s*train=([0-9.eE+-]+)\s+test=([0-9.eE+-]+)")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _utc_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def parse_log(text: str) -> dict:
    ft_map: dict[float, dict] = {}
    for match in FT_LINE_RE.finditer(text):
        pct = float(match.group("pct"))
        ft_map[pct / 100.0] = {
            "mean": float(match.group("mean")),
            "std": float(match.group("std")),
            "seeds": match.group("seeds").strip(),
        }
    svm_matches = SVM_RE.findall(text)
    svm_last = float(svm_matches[-1][1]) if svm_matches else None
    return {
        "ft1p_mean": None if 0.01 not in ft_map else ft_map[0.01]["mean"],
        "ft1p_std": None if 0.01 not in ft_map else ft_map[0.01]["std"],
        "ft5p_mean": None if 0.05 not in ft_map else ft_map[0.05]["mean"],
        "ft5p_std": None if 0.05 not in ft_map else ft_map[0.05]["std"],
        "ft100p_mean": None if 1.0 not in ft_map else ft_map[1.0]["mean"],
        "ft100p_std": None if 1.0 not in ft_map else ft_map[1.0]["std"],
        "svm_last_aux": svm_last,
    }


def _is_ok(rec: dict) -> bool:
    return rec.get("status") == "ok" and all(rec.get(k) is not None for k in REQUIRED_FT_KEYS)


def load_latest() -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not STATUS.is_file():
        return latest
    for line in STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        method = rec.get("method")
        if method in METHODS:
            latest[method] = rec
    return latest


def append_status(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_cmd(method: str, log_path: Path) -> tuple[list[str], dict[str, str]]:
    desc = f"demo_har_ms_scl_{method}"
    cmd = [
        PY, "-u", str(RUN_ONE),
        "-dataset", DATASET,
        "--config", CFG,
        "--algo", "fedavg",
        "--num-client", str(K),
        "--num-rounds", str(ROUNDS),
        "--seed", str(SEED),
        "--dirichlet-alpha", str(ALPHA),
        "--description", desc,
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(CLIENT_WORKERS),
        "--batch-size", str(BATCH_SIZE),
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        "--ft-ratios", FT_RATIOS,
        "--ft-seeds", str(FT_SEEDS),
        "--ft-val-split", str(FT_VAL_SPLIT),
        "--sync-global-each-round",
        "--scale-memory-cache",
        "--disable-joint-kd", "--disable-scale-kd",
        "--disable-joint-cl", "--disable-scale-cl",
        "--disable-acf",
        "--loss-scale-local-weight", "0",
        "--loss-joint-weight", "0",
        "--loss-scale-global-weight", "0",
    ]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": str(ROOT),
        "FEDCSL_RESULT_ROOT": str(RUNS),
        "FEDCSL_CHECKPOINT_ROOT": str(CHECKPOINTS),
    }
    env.pop("FEDCSL_DEMO_MS_SCL_LOSS", None)
    env.pop("FEDCSL_DEMO_MS_SCL_WEIGHT", None)
    if method != "baseline":
        env["FEDCSL_DEMO_MS_SCL_LOSS"] = method
        env["FEDCSL_DEMO_MS_SCL_WEIGHT"] = str(DEMO_WEIGHT)
    return cmd, env


def _fmt(value) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _fmt_delta(value, baseline) -> str:
    if value is None or baseline is None:
        return "—"
    return f"{float(value) - float(baseline):+.4f}"


def write_summary() -> None:
    latest = load_latest()
    baseline = latest.get("baseline")
    base_ft1 = baseline.get("ft1p_mean") if _is_ok(baseline or {}) else None
    base_ft5 = baseline.get("ft5p_mean") if _is_ok(baseline or {}) else None
    base_ft100 = baseline.get("ft100p_mean") if _is_ok(baseline or {}) else None
    lines = [
        "# HAR: FedAvg + Fed-MS-SCL five losses",
        "",
        f"Protocol: `{CFG}`, K={K}, 20r, α={ALPHA}, seed={SEED}, "
        "`--sync-global-each-round` (standard FedAvg), batch=32, workers=1.",
        f"Loss weight: {DEMO_WEIGHT:g}; each non-baseline arm adds exactly one loss.",
        f"FT: linear probe on frozen encoder, ratios={FT_RATIOS}, seeds={FT_SEEDS}, val_split={FT_VAL_SPLIT}.",
        "Acc100% is `ft100p_mean` only; SVM is auxiliary and never used as Acc100%.",
        "All rows are 20-round results; do not mix them with 200-round tables.",
        "",
        "| Arm | Status | FT 1% | FT 5% | Acc100% (LP) | ΔFT1% vs FedAvg | SVM (aux) | wall_s | log |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for method in METHODS:
        rec = latest.get(method)
        label = "FedAvg baseline" if method == "baseline" else f"FedAvg + {method.upper()}"
        if rec is None:
            lines.append(f"| {label} | pending | — | — | — | — | — | — | — |")
            continue
        log_rel = rec.get("log") or "—"
        lines.append(
            f"| {label} | {rec.get('status', 'pending')} | "
            f"{_fmt(rec.get('ft1p_mean'))} | {_fmt(rec.get('ft5p_mean'))} | "
            f"{_fmt(rec.get('ft100p_mean'))} | "
            f"{_fmt_delta(rec.get('ft1p_mean'), base_ft1)} | "
            f"{_fmt(rec.get('svm_last_aux'))} | {rec.get('wall_sec', '—')} | `{log_rel}` |"
        )
    lines.append("")

    ok_methods = [m for m in METHODS if _is_ok(latest.get(m, {}))]
    if base_ft1 is not None and len(ok_methods) > 1:
        candidates = [m for m in METHODS if m != "baseline" and _is_ok(latest.get(m, {}))]
        if candidates:
            best_ft1 = max(candidates, key=lambda m: float(latest[m]["ft1p_mean"]))
            lines.append(
                f"- Current best by FT 1%: **{best_ft1.upper()}** "
                f"({_fmt(latest[best_ft1]['ft1p_mean'])}, Δ={_fmt_delta(latest[best_ft1]['ft1p_mean'], base_ft1)})."
            )
    if base_ft5 is not None:
        candidates = [m for m in METHODS if m != "baseline" and _is_ok(latest.get(m, {}))]
        if candidates:
            best_ft5 = max(candidates, key=lambda m: float(latest[m]["ft5p_mean"]))
            lines.append(
                f"- Current best by FT 5%: **{best_ft5.upper()}** "
                f"({_fmt(latest[best_ft5]['ft5p_mean'])}, Δ={_fmt_delta(latest[best_ft5]['ft5p_mean'], base_ft5)})."
            )
    if base_ft100 is not None:
        candidates = [m for m in METHODS if m != "baseline" and _is_ok(latest.get(m, {}))]
        if candidates:
            best_ft100 = max(candidates, key=lambda m: float(latest[m]["ft100p_mean"]))
            lines.append(
                f"- Current best by Acc100% LP: **{best_ft100.upper()}** "
                f"({_fmt(latest[best_ft100]['ft100p_mean'])}, "
                f"Δ={_fmt_delta(latest[best_ft100]['ft100p_mean'], base_ft100)})."
            )
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_state(
    started_at: str,
    start_monotonic: float,
    current: str | None,
    current_started_at: str | None,
) -> None:
    latest = load_latest()
    done = [m for m in METHODS if _is_ok(latest.get(m, {}))]
    failed = [m for m in METHODS if m in latest and not _is_ok(latest[m])]
    pending = [m for m in METHODS if m not in done]
    walls = [float(latest[m].get("wall_sec") or 0.0) for m in done if latest[m].get("wall_sec")]
    per_arm = (sum(walls) / len(walls)) if walls else EST_PER_ARM_SEC
    remaining_count = len([m for m in pending if m != current])
    elapsed = round(time.monotonic() - start_monotonic, 1)
    state = {
        "queue_pid": os.getpid(),
        "dataset": DATASET,
        "protocol": {
            "config": CFG,
            "algo": "fedavg",
            "k": K,
            "rounds": ROUNDS,
            "alpha": ALPHA,
            "seed": SEED,
            "sync_global_each_round": True,
            "batch_size": BATCH_SIZE,
            "client_workers": CLIENT_WORKERS,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "demo_loss_weight": DEMO_WEIGHT,
        },
        "started_at": started_at,
        "updated_at": _now(),
        "current": current,
        "current_started_at": current_started_at,
        "done": done,
        "failed": failed,
        "pending": pending,
        "elapsed_sec": elapsed,
        "avg_completed_arm_sec": round(per_arm, 1),
        "eta_sec": round(per_arm * remaining_count, 1),
        "status_jsonl": str(STATUS.relative_to(ROOT)),
        "summary_md": str(SUMMARY.relative_to(ROOT)),
        "launcher_log": str((OUT / "launcher.log").relative_to(ROOT)),
    }
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress_lines = [
        "# HAR Fed-MS-SCL real-time progress",
        "",
        f"- Updated: {state['updated_at']}",
        f"- Queue PID: {state['queue_pid']}",
        f"- Current arm: {current or 'none'}",
        f"- Current started: {current_started_at or '—'}",
        f"- Done: {', '.join(done) if done else 'none'}",
        f"- Failed: {', '.join(failed) if failed else 'none'}",
        f"- Pending: {', '.join(pending) if pending else 'none'}",
        f"- Elapsed: {elapsed:.1f}s; ETA: {state['eta_sec']:.1f}s",
        f"- Summary: `{state['summary_md']}`",
        f"- Raw status: `{state['status_jsonl']}`",
    ]
    PROGRESS.write_text("\n".join(progress_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in selected:
        if method not in METHODS:
            raise SystemExit(f"unknown method: {method}")

    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()}\n", encoding="utf-8")

    latest = load_latest()
    todo = [m for m in METHODS if m in selected and not _is_ok(latest.get(m, {}))]
    print(f"HAR demo queue: todo={todo} done={[m for m in METHODS if _is_ok(latest.get(m, {}))]}", flush=True)
    if args.dry_run:
        for method in todo:
            probe_log = LOG_DIR / f"dry_run_{method}.log"
            cmd, env = build_cmd(method, probe_log)
            loss = env.get("FEDCSL_DEMO_MS_SCL_LOSS", "baseline")
            print(f"[{method}] loss={loss}", flush=True)
            print("  " + " ".join(cmd), flush=True)
        return 0

    started_at = _now()
    start_monotonic = time.monotonic()
    write_summary()
    write_state(started_at, start_monotonic, None, None)

    failures = 0
    for method in todo:
        current_started_at = _now()
        write_state(started_at, start_monotonic, method, current_started_at)
        desc = f"demo_har_ms_scl_{method}"
        log_path = LOG_DIR / f"{desc}_{_utc_tag()}.log"
        cmd, env = build_cmd(method, log_path)
        print(f"===== start {method} ({desc})", flush=True)
        print(" ".join(cmd), flush=True)
        print(f"DEMO_LOSS={env.get('FEDCSL_DEMO_MS_SCL_LOSS', '') or 'baseline'}", flush=True)
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8", errors="replace") as handle:
            rc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            ).returncode
        wall = round(time.perf_counter() - t0, 1)
        stats = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
        missing = [key for key in REQUIRED_FT_KEYS if stats.get(key) is None]
        ok = rc == 0 and not missing
        if rc != 0:
            error = f"rc={rc}"
        elif missing:
            error = "missing " + ",".join(missing)
        else:
            error = None

        official_logs = sorted((RUNS / DATASET).glob(f"*_{desc}.txt"))
        rec = {
            "ts": _now(),
            "dataset": DATASET,
            "method": method,
            "demo_loss": None if method == "baseline" else method,
            "demo_loss_weight": 0.0 if method == "baseline" else DEMO_WEIGHT,
            "status": "ok" if ok else "fail",
            "returncode": rc,
            "wall_sec": wall,
            "log": str(log_path.relative_to(ROOT)),
            "official_log": (
                str(official_logs[-1].relative_to(ROOT)) if official_logs else None
            ),
            "k": K,
            "rounds": ROUNDS,
            "alpha": ALPHA,
            "seed": SEED,
            "sync_global_each_round": True,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "error": error,
            **stats,
        }
        append_status(rec)
        if not ok:
            failures += 1
        print(
            f">>> {method}: status={rec['status']} ft1={stats.get('ft1p_mean')} "
            f"ft5={stats.get('ft5p_mean')} ft100={stats.get('ft100p_mean')} "
            f"svm_aux={stats.get('svm_last_aux')} wall={wall}s error={error}",
            flush=True,
        )
        write_summary()
        write_state(started_at, start_monotonic, None, None)

    print(f"summary -> {write_summary() or SUMMARY}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
