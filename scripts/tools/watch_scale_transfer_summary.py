#!/usr/bin/env python3
"""Continuously refresh the ScaleCL transfer progress summary while the queue runs."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = ROOT / "scripts" / "tools" / "build_scale_transfer_summary.py"
QUEUE_PID_FILE = ROOT / "task_logs" / "full_experiment_queue.pid"
HAR_JOINTCL_PID_FILE = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_jointcl_queue.pid"
HAR_SLEEPEDF_PID_FILE = ROOT / "task_logs" / "har_sleepedf_scale_prune" / "queue.pid"
WATCHER_PID_FILE = ROOT / "task_logs" / "scale_transfer_summary_watcher.pid"
WATCHER_LOG = ROOT / "task_logs" / "scale_transfer_summary_watcher.log"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _process_matches(pid: int | None, needle: str) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return needle in _cmdline(pid)


def _queue_alive() -> bool:
    if _process_matches(_read_pid(QUEUE_PID_FILE), "run_pending_experiments_queue.py"):
        return True
    if _process_matches(_read_pid(HAR_JOINTCL_PID_FILE), "run_har_k10_jointcl_tune.sh"):
        return True
    return _process_matches(
        _read_pid(HAR_SLEEPEDF_PID_FILE), "har_sleepedf_scale_prune/queue.sh"
    )


def _other_watcher_alive() -> bool:
    pid = _read_pid(WATCHER_PID_FILE)
    return pid is not None and pid != os.getpid() and _process_matches(
        pid, "watch_scale_transfer_summary.py"
    )


def _log(message: str) -> None:
    WATCHER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with WATCHER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[{now()}] {message}\n")


def _refresh() -> bool:
    proc = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        _log(f"summary refresh failed rc={proc.returncode}: {proc.stdout.strip()[-500:]}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if not args.once and _other_watcher_alive():
        _log("another summary watcher is already running; exiting")
        return 0

    WATCHER_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    WATCHER_PID_FILE.write_text(f"{os.getpid()}\n", encoding="utf-8")
    _log(f"watcher started pid={os.getpid()} interval={args.interval}s")
    try:
        while True:
            started = time.monotonic()
            _refresh()
            if args.once or not _queue_alive():
                break
            time.sleep(max(0.0, args.interval - (time.monotonic() - started)))
    finally:
        if _read_pid(WATCHER_PID_FILE) == os.getpid():
            try:
                WATCHER_PID_FILE.unlink()
            except OSError:
                pass
        _log(f"watcher stopped pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
