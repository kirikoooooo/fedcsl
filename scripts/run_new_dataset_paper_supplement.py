#!/usr/bin/env python3
"""Serial queue for paper supplementary experiments on new UEA datasets.

Runs the missing Exp1/Exp2 federated SSL arms (FedBYOL/FedU2/Orchestra x
baseline/scale_only/joint_scale) on FingerMovements,
ArticularyWordRecognition and SelfRegulationSCP2, and keeps live progress in
data/new_dataset_paper_experiments_progress.md and
data/scale_loss_transfer_all.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
OUT_ROOT = ROOT / "result" / "new_dataset_paper_supplement"
PROGRESS_JSON = OUT_ROOT / "progress.json"
LOG_DIR = ROOT / "task_logs" / "new_dataset_paper_supplement"
QUEUE_LOG = LOG_DIR / "queue.log"
QUEUE_PID = LOG_DIR / "queue.pid"
OUT_MD = ROOT / "data" / "new_dataset_paper_experiments_progress.md"
DOCS_MD = ROOT / "docs" / "new_dataset_paper_experiments_progress.md"
ALL_MD = ROOT / "data" / "scale_loss_transfer_all.md"
STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
PRUNE_ROOT = ROOT / "result" / "prune_acc_new_datasets"
MARKER_START = "<!-- PAPER_SUPPLEMENT_START -->"
MARKER_END = "<!-- PAPER_SUPPLEMENT_END -->"

DATASETS = (
    "FingerMovements",
    "ArticularyWordRecognition",
    "SelfRegulationSCP2",
)
SHAPELET_METHODS = ("fedavg", "fedprox", "fedcsl")
SSL_METHODS = ("fedbyol", "fedu2", "orchestra")
ALL_METHODS = (*SHAPELET_METHODS, *SSL_METHODS)
ARMS = ("baseline", "scale_only", "joint_scale")
PHASE = "ft15"
PRUNE_ARMS = (
    "fedcsl_full",
    "sax_spread_r00",
    "sax_spread_r25",
    "sax_spread_r50",
    "sax_spread_r75",
    "sax_spread_r875",
)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _latest_ok_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    done: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("phase") != PHASE or row.get("status") != "ok":
            continue
        if row.get("ft1p_mean") is None or row.get("ft5p_mean") is None or row.get("ft100p_mean") is None:
            continue
        key = (str(row.get("dataset")), str(row.get("method")), str(row.get("arm")))
        done[key] = row
    return done


def _job_key(job: dict[str, Any]) -> tuple[str, str, str]:
    return (str(job["dataset"]), str(job["method"]), str(job["arm"]))


def _apply_row_to_job(job: dict[str, Any], row: dict[str, Any] | None) -> None:
    if row is None:
        return
    job["status"] = "ok"
    job["wall_sec"] = row.get("wall_sec")
    job["svm"] = row.get("svm_last")
    job["ft1"] = row.get("ft1p_mean")
    job["ft5"] = row.get("ft5p_mean")
    job["ft100"] = row.get("ft100p_mean")
    job["log"] = row.get("log") or row.get("pretrain_log")


def _refresh_jobs_from_status(state: dict[str, Any]) -> None:
    done = _latest_ok_rows(_read_jsonl(STATUS))
    for job in state["jobs"]:
        if job.get("status") in {"running", "fail"}:
            continue
        row = done.get(_job_key(job))
        if row is not None:
            _apply_row_to_job(job, row)


def _build_state() -> dict[str, Any]:
    done = _latest_ok_rows(_read_jsonl(STATUS))
    jobs: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for method in SSL_METHODS:
            for arm in ARMS:
                job = {
                    "dataset": dataset,
                    "method": method,
                    "arm": arm,
                    "status": "pending",
                    "attempts": 0,
                    "wall_sec": None,
                    "svm": None,
                    "ft1": None,
                    "ft5": None,
                    "ft100": None,
                    "log": None,
                    "error": None,
                }
                row = done.get((dataset, method, arm))
                if row is not None:
                    _apply_row_to_job(job, row)
                jobs.append(job)
    return {
        "updated_at": _now(),
        "queue": {
            "pid": os.getpid(),
            "status": "starting",
            "phase": "initializing",
            "current_job": None,
            "total_jobs": len(jobs),
            "completed_jobs": sum(1 for job in jobs if job["status"] == "ok"),
        },
        "jobs": jobs,
    }


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _tail_lines(path: Path, max_bytes: int = 131072) -> list[str]:
    if not path.is_file():
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return text.splitlines()


def _last_progress_line(lines: list[str]) -> str | None:
    for line in reversed(lines):
        text = line.strip()
        if not text:
            continue
        if (
            "[round " in text
            or "Classification:" in text
            or "test_acc=" in text
            or "[ft-sampling]" in text
            or ("%" in text and "|" in text and "±" in text)
        ):
            return text[:500]
    for line in reversed(lines):
        text = line.strip()
        if text:
            return text[:500]
    return None


def _active_trainer() -> dict[str, Any] | None:
    self_pid = os.getpid()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid == self_pid:
            continue
        cmd = _cmdline(pid)
        if "FedCSL_All.py" not in cmd:
            continue
        parts = cmd.split()

        def arg(*names: str) -> str | None:
            for index, part in enumerate(parts):
                if part in names and index + 1 < len(parts):
                    return parts[index + 1]
            return None

        log_path: Path | None = None
        try:
            target = os.readlink(f"/proc/{pid}/fd/1")
            candidate = Path(target)
            if candidate.is_file():
                log_path = candidate
        except OSError:
            log_path = None
        last_line = _last_progress_line(_tail_lines(log_path)) if log_path else None
        return {
            "pid": pid,
            "dataset": arg("-dataset", "--dataset"),
            "algo": arg("--algo"),
            "description": arg("--description"),
            "log": str(log_path) if log_path else None,
            "last_line": last_line,
        }
    return None


def _fmt_metrics(row: dict[str, Any] | None) -> str:
    if row is None:
        return "—"
    values = [row.get("ft1p_mean"), row.get("ft5p_mean"), row.get("ft100p_mean")]
    if any(value is None for value in values):
        return "—"
    return "/".join(f"{float(value):.4f}" for value in values)


def _fmt_delta(after: float | None, before: float | None) -> str:
    if after is None or before is None:
        return "—"
    return f"{float(after) - float(before):+.4f}"


def _best_arm_delta(rows: dict[tuple[str, str, str], dict[str, Any]], dataset: str, method: str) -> str:
    base = rows.get((dataset, method, "baseline"))
    if base is None or base.get("ft1p_mean") is None:
        return "—"
    candidates = []
    for arm in ("scale_only", "joint_scale"):
        row = rows.get((dataset, method, arm))
        if row is None or row.get("ft1p_mean") is None:
            continue
        candidates.append((float(row["ft1p_mean"]), float(row.get("ft5p_mean") or -1.0), row))
    if not candidates:
        return "—"
    best = max(candidates, key=lambda item: (item[0], item[1]))[2]
    return _fmt_delta(best.get("ft1p_mean"), base.get("ft1p_mean"))


def _prune_status(dataset: str) -> str:
    status_path = PRUNE_ROOT / dataset / "status.jsonl"
    rows = _latest_ok_rows_for_prune(status_path)
    done = sum(1 for arm in PRUNE_ARMS if arm in rows)
    return f"{done}/{len(PRUNE_ARMS)}"


def _latest_ok_rows_for_prune(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        if row.get("status") != "ok":
            continue
        arm = str(row.get("method_id") or row.get("arm") or row.get("variant") or "")
        if row.get("ft1p_mean") is not None and row.get("ft100p_mean") is not None:
            out[arm] = row
    return out


def _queue_counts(state: dict[str, Any], rows: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    completed_jobs = sum(1 for job in state["jobs"] if job.get("status") == "ok")
    total_jobs = len(state["jobs"])
    dataset_rows: list[dict[str, Any]] = []
    total_overall = 0
    expected_overall = len(DATASETS) * len(ALL_METHODS) * len(ARMS)
    for dataset in DATASETS:
        sh = sum(
            1
            for method in SHAPELET_METHODS
            for arm in ARMS
            if (dataset, method, arm) in rows
        )
        ssl = sum(
            1
            for method in SSL_METHODS
            for arm in ARMS
            if (dataset, method, arm) in rows
        )
        total = sh + ssl
        total_overall += total
        dataset_rows.append(
            {
                "dataset": dataset,
                "shapelet": f"{sh}/{len(SHAPELET_METHODS) * len(ARMS)}",
                "ssl": f"{ssl}/{len(SSL_METHODS) * len(ARMS)}",
                "total": f"{total}/{len(ALL_METHODS) * len(ARMS)}",
                "prune": _prune_status(dataset),
            }
        )
    return {
        "completed_jobs": completed_jobs,
        "total_jobs": total_jobs,
        "overall": f"{total_overall}/{expected_overall}",
        "datasets": dataset_rows,
    }


def _render_detailed(state: dict[str, Any], rows: dict[tuple[str, str, str], dict[str, Any]], trainer: dict[str, Any] | None) -> str:
    queue = state.get("queue") or {}
    counts = _queue_counts(state, rows)
    lines = [
        "# 新数据集论文补实验实时进度",
        "",
        f"- 更新时间：{_now()}",
        f"- 队列 PID：{queue.get('pid')}；状态：`{queue.get('status')}`；阶段：{queue.get('phase')}",
        f"- 本次 SSL 补实验：`{counts['completed_jobs']}/{counts['total_jobs']}`；6 方法总计：`{counts['overall']}`",
    ]
    if trainer:
        lines.append(
            f"- 当前训练器：PID {trainer.get('pid')} / dataset={trainer.get('dataset')} / "
            f"algo={trainer.get('algo')} / `{trainer.get('description')}`"
        )
        if trainer.get("log"):
            lines.append(f"- 当前日志：`{trainer.get('log')}`")
        if trainer.get("last_line"):
            lines.append(f"- 最新进度：`{trainer.get('last_line')}`")
    else:
        lines.append("- 当前训练器：无活跃 `FedCSL_All.py` 进程")
    lines.extend(
        [
            "",
            "## 完成度",
            "",
            "| Dataset | Exp1 shapelet | Exp1/Exp2 SSL | 6 方法总计 | Prune |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in counts["datasets"]:
        lines.append(
            f"| {item['dataset']} | {item['shapelet']} | {item['ssl']} | {item['total']} | {item['prune']} |"
        )

    lines.extend(
        [
            "",
            "## SSL 27 项任务明细",
            "",
            "| Dataset | Method | baseline | scale_only | joint_scale |",
            "|---|---|---|---|---|",
        ]
    )
    job_map = {_job_key(job): job for job in state.get("jobs") or []}
    for dataset in DATASETS:
        for method in SSL_METHODS:
            statuses = []
            for arm in ARMS:
                job = job_map.get((dataset, method, arm))
                statuses.append((job or {}).get("status") or "pending")
            lines.append(
                f"| {dataset} | {method} | {statuses[0]} | {statuses[1]} | {statuses[2]} |"
            )

    lines.extend(
        [
            "",
            "## 6 方法结果（FT 1%/5%/100%，3 seeds）",
            "",
            "每格为 `FT1 / FT5 / FT100`。",
        ]
    )
    for dataset in DATASETS:
        lines.extend(
            [
                "",
                f"### {dataset}",
                "",
                "| Method | baseline | scale_only | joint_scale | best ΔFT1 |",
                "|---|---|---|---|---:|",
            ]
        )
        for method in ALL_METHODS:
            lines.append(
                f"| {method} | {_fmt_metrics(rows.get((dataset, method, 'baseline')))} | "
                f"{_fmt_metrics(rows.get((dataset, method, 'scale_only')))} | "
                f"{_fmt_metrics(rows.get((dataset, method, 'joint_scale')))} | "
                f"{_best_arm_delta(rows, dataset, method)} |"
            )

    lines.extend(
        [
            "",
            "## 文件位置",
            "",
            "- 队列日志：`task_logs/new_dataset_paper_supplement/queue.log`",
            "- 状态 JSON：`result/new_dataset_paper_supplement/progress.json`",
            "- 原始状态：`result/scalecl_transfer/status.jsonl`",
            "- 分数据集报告：`data/scalecl_transfer_<Dataset>.md`",
            "- 总表镜像：`data/scale_loss_transfer_all.md`",
            "",
        ]
    )
    return "\n".join(lines)


def _render_master_section(state: dict[str, Any], rows: dict[tuple[str, str, str], dict[str, Any]], trainer: dict[str, Any] | None) -> str:
    queue = state.get("queue") or {}
    counts = _queue_counts(state, rows)
    lines = [
        MARKER_START,
        "## 新数据集论文补实验（Exp1/Exp2 联邦 SSL）",
        "",
        f"- 更新时间：{_now()}",
        f"- 队列 PID：{queue.get('pid')}；状态：`{queue.get('status')}`；阶段：{queue.get('phase')}",
        f"- 本次 SSL 补实验：`{counts['completed_jobs']}/{counts['total_jobs']}`；6 方法总计：`{counts['overall']}`",
        "- 明细进度：`data/new_dataset_paper_experiments_progress.md`",
    ]
    if trainer:
        lines.append(
            f"- 当前训练器：{trainer.get('dataset')} / {trainer.get('algo')} / `{trainer.get('description')}`"
        )
        if trainer.get("last_line"):
            lines.append(f"- 最新日志：`{trainer.get('last_line')}`")
    lines.extend(
        [
            "",
            "| Dataset | Exp1 shapelet | Exp1/Exp2 SSL | 6 方法总计 | Prune |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in counts["datasets"]:
        lines.append(
            f"| {item['dataset']} | {item['shapelet']} | {item['ssl']} | {item['total']} | {item['prune']} |"
        )
    lines.append(MARKER_END)
    return "\n".join(lines)


def _replace_block(existing: str, block: str) -> str:
    if MARKER_START in existing and MARKER_END in existing:
        start = existing.index(MARKER_START)
        end = existing.index(MARKER_END, start) + len(MARKER_END)
        prefix = existing[:start].rstrip()
        suffix = existing[end:].lstrip()
        parts = [part for part in (prefix, block, suffix) if part]
        return "\n\n".join(parts) + "\n"
    if not existing.strip():
        return block + "\n"
    return existing.rstrip() + "\n\n" + block + "\n"


def _write_progress_files(state_snapshot: dict[str, Any]) -> None:
    rows = _latest_ok_rows(_read_jsonl(STATUS))
    trainer = _active_trainer()
    detailed = _render_detailed(state_snapshot, rows, trainer)
    _atomic_write_text(OUT_MD, detailed)
    _atomic_write_text(DOCS_MD, detailed)
    master = _render_master_section(state_snapshot, rows, trainer)
    existing = ALL_MD.read_text(encoding="utf-8") if ALL_MD.is_file() else ""
    _atomic_write_text(ALL_MD, _replace_block(existing, master))


def _snapshot_loop(state: dict[str, Any], lock: threading.Lock, stop: threading.Event, interval: float) -> None:
    while not stop.is_set():
        try:
            with lock:
                snapshot = copy.deepcopy(state)
            _write_progress_files(snapshot)
        except Exception as exc:
            print(f"[progress] update failed: {exc}", flush=True)
        stop.wait(max(1.0, float(interval)))


def _log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{_now()}] {message}"
    print(line, flush=True)
    with QUEUE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _wait_for_idle_gpu(poll_sec: float = 10.0) -> None:
    last_report = 0.0
    while True:
        trainer = _active_trainer()
        if trainer is None:
            return
        now = time.monotonic()
        if now - last_report >= 60.0:
            _log(
                "waiting for active GPU trainer: "
                f"pid={trainer.get('pid')} dataset={trainer.get('dataset')} "
                f"description={trainer.get('description')}"
            )
            last_report = now
        time.sleep(max(2.0, float(poll_sec)))


def _run_one_job(job: dict[str, Any], attempt: int) -> tuple[int, float]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "run_scalecl_transfer.py"),
        "--phase",
        PHASE,
        "--datasets",
        job["dataset"],
        "--methods",
        job["method"],
        "--arms",
        job["arm"],
    ]
    _log(
        f"START attempt={attempt} {job['dataset']}/{job['method']}/{job['arm']} "
        f"cmd={' '.join(cmd)}"
    )
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    wall = time.perf_counter() - started
    _log(
        f"END attempt={attempt} {job['dataset']}/{job['method']}/{job['arm']} "
        f"rc={proc.returncode} wall={wall:.1f}s"
    )
    return proc.returncode, wall


def _find_latest_row(key: tuple[str, str, str]) -> dict[str, Any] | None:
    latest = None
    for row in _read_jsonl(STATUS):
        if row.get("phase") != PHASE:
            continue
        if (row.get("dataset"), row.get("method"), row.get("arm")) != key:
            continue
        latest = row
    return latest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--interval", type=float, default=10.0)
    args = parser.parse_args()

    state = _build_state()
    pending = [job for job in state["jobs"] if job["status"] != "ok"]
    _log(
        f"queue check: {len(state['jobs']) - len(pending)}/{len(state['jobs'])} SSL jobs already done; "
        f"{len(pending)} pending"
    )
    for job in pending:
        _log(f"PENDING {job['dataset']}/{job['method']}/{job['arm']}")
    if args.dry_run or not pending:
        PROGRESS_JSON.parent.mkdir(parents=True, exist_ok=True)
        if not pending:
            state["queue"]["status"] = "done"
            state["queue"]["phase"] = "all SSL jobs already complete"
            state["queue"]["completed_jobs"] = len(state["jobs"])
        else:
            state["queue"]["status"] = "dry_run"
            state["queue"]["phase"] = "dry run"
        _atomic_write_json(PROGRESS_JSON, state)
        _write_progress_files(state)
        return 0

    _wait_for_idle_gpu()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    QUEUE_PID.write_text(f"{os.getpid()}\n", encoding="utf-8")

    lock = threading.Lock()
    stop = threading.Event()
    watcher = threading.Thread(
        target=_snapshot_loop,
        args=(state, lock, stop, args.interval),
        daemon=True,
    )
    watcher.start()

    failed = 0
    try:
        with lock:
            state["queue"]["status"] = "running"
            state["queue"]["phase"] = "starting"
            _atomic_write_json(PROGRESS_JSON, state)

        for job in state["jobs"]:
            if job["status"] == "ok":
                continue
            key = _job_key(job)
            final_rc = 1
            attempts = max(1, int(args.retries) + 1)
            for attempt in range(1, attempts + 1):
                with lock:
                    job["status"] = "running"
                    job["attempts"] = int(job.get("attempts") or 0) + 1
                    job["error"] = None
                    state["queue"]["current_job"] = "/".join(key)
                    state["queue"]["phase"] = f"{key[0]} / {key[1]} / {key[2]}"
                    _atomic_write_json(PROGRESS_JSON, state)
                try:
                    final_rc, wall = _run_one_job(job, attempt)
                except Exception as exc:
                    final_rc = 1
                    wall = 0.0
                    job["error"] = repr(exc)
                    _log(f"EXCEPTION {key}: {exc}")
                row = _find_latest_row(key)
                ok = (
                    final_rc == 0
                    and row is not None
                    and row.get("status") == "ok"
                    and row.get("ft1p_mean") is not None
                    and row.get("ft5p_mean") is not None
                    and row.get("ft100p_mean") is not None
                )
                with lock:
                    if ok:
                        _apply_row_to_job(job, row)
                        job["wall_sec"] = round(float(wall), 1)
                        job["error"] = None
                        state["queue"]["completed_jobs"] = sum(
                            1 for item in state["jobs"] if item.get("status") == "ok"
                        )
                        _atomic_write_json(PROGRESS_JSON, state)
                        break
                    job["status"] = "fail" if attempt == attempts else "running"
                    job["wall_sec"] = round(float(wall), 1)
                    job["error"] = (
                        f"rc={final_rc}; status={(row or {}).get('status')}; "
                        f"error={(row or {}).get('error')}"
                    )
                    _atomic_write_json(PROGRESS_JSON, state)
            if job["status"] != "ok":
                failed += 1
                _log(f"FAILED {key} after {attempts} attempt(s): {job.get('error')}")

        with lock:
            state["queue"]["status"] = "failed" if failed else "done"
            state["queue"]["phase"] = f"finished; failed={failed}"
            state["queue"]["current_job"] = None
            state["queue"]["completed_jobs"] = sum(
                1 for item in state["jobs"] if item.get("status") == "ok"
            )
            _atomic_write_json(PROGRESS_JSON, state)
        _log(f"queue finished status={state['queue']['status']} failed={failed}")
    finally:
        stop.set()
        watcher.join(timeout=30.0)
        try:
            with lock:
                snapshot = copy.deepcopy(state)
            _write_progress_files(snapshot)
        except Exception as exc:
            _log(f"final progress write failed: {exc}")
        try:
            if QUEUE_PID.is_file() and QUEUE_PID.read_text(encoding="utf-8").strip() == str(os.getpid()):
                QUEUE_PID.unlink()
        except OSError:
            pass
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
