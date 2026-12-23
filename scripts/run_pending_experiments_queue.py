#!/usr/bin/env python3
"""Resumable single-GPU queue for the remaining Experiment 1 and 2 jobs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PY = "/opt/conda/envs/fedcsl/bin/python"
STATE_DIR = ROOT / "result" / "queue_state"

SETTING_DATASETS = [
    "PenDigits",
    "Heartbeat",
    "HandMovementDirection",
    "PEMS-SF",
    "UWaveGestureLibrary",
    "RacketSports",
    "Epilepsy",
    "NATOPS",
    "LSST",
    "HAR",
    "SelfRegulationSCP1",
    "FaceDetection",
]

SCALE_METHODS = [
    "fedavg",
    "fedprox",
    "fedbyol",
    "fedu2",
    "orchestra",
    "fedcsl",
    "scaffold",
    "fedproto",
    "moon",
    "fedavg_sup",
]

# Ordered by setting-table baseline strength. LSST is included first as a
# resumability check because its 20 cells are already complete.
SCALE_DATASETS = [
    {"dataset": "LSST", "k": 50, "batch": 32, "workers": 2},
    {"dataset": "PenDigits", "k": 10, "batch": 32, "workers": 1},
    {"dataset": "HAR", "k": 10, "batch": 32, "workers": 2},
    {"dataset": "UWaveGestureLibrary", "k": 10, "batch": 32, "workers": 1},
    {"dataset": "RacketSports", "k": 10, "batch": 32, "workers": 1},
    {"dataset": "Epilepsy", "k": 10, "batch": 32, "workers": 1},
    {"dataset": "SelfRegulationSCP1", "k": 10, "batch": 16, "workers": 1},
    {"dataset": "NATOPS", "k": 10, "batch": 32, "workers": 1},
    {"dataset": "PEMS-SF", "k": 10, "batch": 16, "workers": 1},
    {"dataset": "Heartbeat", "k": 10, "batch": 16, "workers": 1},
    {"dataset": "FaceDetection", "k": 50, "batch": 16, "workers": 2},
    {"dataset": "HandMovementDirection", "k": 10, "batch": 32, "workers": 1},
]

SCALE_OUT = ROOT / "result" / "scale_loss_transfer_all"
SCALE_STATUS = SCALE_OUT / "status.jsonl"
LEGACY_SCALE_STATUS = ROOT / "result" / "scale_loss_transfer" / "status_all.jsonl"
SUM_SCRIPT = ROOT / "scripts" / "tools" / "build_scale_transfer_summary.py"
TUNE_SCRIPT = ROOT / "scripts" / "run_scale_transfer_tuning.py"
SUMMARY_WATCHER = ROOT / "scripts" / "tools" / "watch_scale_transfer_summary.py"
SUMMARY_WATCHER_PID = ROOT / "task_logs" / "scale_transfer_summary_watcher.pid"
SUMMARY_WATCHER_LOG = ROOT / "task_logs" / "scale_transfer_summary_watcher.log"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def _pid_matches(pid: int | None, needle: str) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", "replace"
        )
    except OSError:
        return False
    return needle in raw


def ensure_summary_watcher() -> None:
    pid: int | None = None
    if SUMMARY_WATCHER_PID.is_file():
        try:
            pid = int(SUMMARY_WATCHER_PID.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = None
    if _pid_matches(pid, "watch_scale_transfer_summary.py"):
        log(f"Summary watcher already running (PID {pid})")
        return
    SUMMARY_WATCHER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_WATCHER_LOG.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [PY, "-u", str(SUMMARY_WATCHER), "--interval", "10"],
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            env=os.environ.copy(),
        )
    SUMMARY_WATCHER_PID.write_text(f"{proc.pid}\n", encoding="utf-8")
    log(f"Started summary watcher PID {proc.pid}: {SUMMARY_WATCHER_LOG.relative_to(ROOT)}")


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int | None = None) -> int:
    log("RUN " + " ".join(cmd))
    started = time.time()
    try:
        rc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            timeout=timeout,
            check=False,
        ).returncode
    except Exception as exc:
        log(f"FAILED to launch {' '.join(cmd)}: {type(exc).__name__}: {exc}")
        return 1
    log(f"END rc={rc} wall={time.time() - started:.1f}s: {cmd[1] if len(cmd) > 1 else cmd[0]}")
    return rc


def active_trainers() -> list[str]:
    found: list[str] = []
    own_pid = str(os.getpid())
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == own_pid:
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", "replace"
            )
        except OSError:
            continue
        if "FedCSL_All.py" in cmdline:
            found.append(f"{proc.name}:{cmdline[:160]}")
    return found


def wait_for_idle(poll_sec: int = 20) -> None:
    while True:
        active = active_trainers()
        if not active:
            return
        log(f"waiting for {len(active)} existing trainer process(es): {active[0]}")
        time.sleep(poll_sec)


def _setting_pending() -> list[tuple[str, str, str]]:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_setting_table_fill as fill_runner

    done = fill_runner._load_done()
    have_ft = fill_runner._discover_have_ft()
    pending: list[tuple[str, str, str]] = []
    for dataset in SETTING_DATASETS:
        for job in fill_runner.needed_acc_jobs(dataset, have_ft):
            key = (dataset, "acc", job["method_id"])
            if key not in done:
                pending.append(key)
        for job in fill_runner.needed_timing_jobs(dataset):
            key = (dataset, "timing", job["method_id"])
            if key not in done:
                pending.append(key)
    return pending


def run_setting_fill_phase() -> None:
    log("===== PHASE 1A: finish all Setting table cells =====")
    for attempt in range(1, 3):
        pending = _setting_pending()
        if not pending:
            log("Setting fill is already complete")
            break
        log(f"Setting fill attempt {attempt}: {len(pending)} pending cells")
        run_cmd(
            [
                PY,
                "-u",
                "scripts/run_setting_table_fill.py",
                "--datasets",
                ",".join(SETTING_DATASETS),
                "--kinds",
                "timing,acc",
            ]
        )
        run_cmd([PY, "scripts/tools/build_setting_master_table.py"])
        if not _setting_pending():
            log("Setting fill completed")
            break
        wait_for_idle()
    pending = _setting_pending()
    if pending:
        log(f"WARNING: {len(pending)} Setting cells remain after retries: {pending[:10]}")
    else:
        log("Setting table: 12/12 datasets complete")


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def run_uea30_phase() -> None:
    log("===== PHASE 1B: finish UEA30 FedAvg/FedCSL cells =====")
    summary_path = ROOT / "task_logs/uea30_fedavg_alpha_all30/ft_ratios/summary.json"
    for attempt in range(1, 3):
        data = _load_json(summary_path, {})
        if data.get("completed_cells", 0) >= data.get("expected_cells", 1080) and data.get("expected_cells"):
            log("UEA30 FedAvg label-ratio grid is complete")
            break
        wait_for_idle()
        run_cmd(
            [
                PY,
                "-u",
                "scripts/run_uea30_fedavg_alpha_ft_ratios.py",
                "--datasets",
                "MotorImagery",
                "--alphas",
                "0.3",
                "0.5",
                "1.0",
                "10.0",
                "--retries",
                "2",
            ]
        )

    ft_dir = ROOT / "task_logs/uea30_ft1pct"
    needed = [
        (dataset, alpha)
        for dataset in ("EigenWorms", "MotorImagery")
        for alpha in ("0.1", "10.0")
        if not (ft_dir / f"ft1pct_{dataset}_a{alpha}.done").exists()
    ]
    for attempt in range(1, 3):
        if not needed:
            break
        log(f"UEA30 FedCSL 1% retry attempt {attempt}: {len(needed)} missing cells")
        wait_for_idle()
        env = os.environ.copy()
        env.update(
            {
                "DATASETS_FILTER": "EigenWorms MotorImagery",
                "ALPHAS": "0.1 10.0",
                "SHARD_COUNT": "1",
            }
        )
        run_cmd(["bash", "scripts/run_uea30_ft1pct.sh"], env=env)
        run_cmd([PY, "scripts/aggregate_uea30_ft1pct.py"])
        needed = [
            (dataset, alpha)
            for dataset in ("EigenWorms", "MotorImagery")
            for alpha in ("0.1", "10.0")
            if not (ft_dir / f"ft1pct_{dataset}_a{alpha}.done").exists()
        ]
    if needed:
        log(f"WARNING: UEA30 FedCSL 1% still missing {needed}")
    else:
        log("UEA30 FedCSL 1% grid is complete")

    log("Verifying HAR/SleepEDF 6-method × 6-alpha baseline matrix")
    wait_for_idle()
    run_cmd([PY, "-u", "scripts/run_har_sleepedf_baselines.py", "--no-wait"])
    run_cmd([PY, "scripts/tools/build_setting_master_table.py"])


def _seed_scale_status() -> None:
    SCALE_OUT.mkdir(parents=True, exist_ok=True)
    existing: set[tuple] = set()
    if SCALE_STATUS.is_file():
        for line in SCALE_STATUS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing.add(
                (
                    record.get("dataset"),
                    record.get("method"),
                    record.get("variant"),
                    record.get("k"),
                    record.get("rounds"),
                    record.get("seed"),
                )
            )
    appended = 0
    if LEGACY_SCALE_STATUS.is_file():
        with SCALE_STATUS.open("a", encoding="utf-8") as out:
            for line in LEGACY_SCALE_STATUS.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (
                    record.get("dataset"),
                    record.get("method"),
                    record.get("variant"),
                    record.get("k"),
                    record.get("rounds"),
                    record.get("seed"),
                )
                if key in existing:
                    continue
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                existing.add(key)
                appended += 1
    if appended:
        log(f"Seeded {appended} existing LSST ScaleCL status records")


def _scale_ok_count(dataset: str) -> int:
    latest: dict[tuple, dict[str, Any]] = {}
    if not SCALE_STATUS.is_file():
        return 0
    for line in SCALE_STATUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            record.get("dataset"),
            record.get("method"),
            record.get("variant"),
            record.get("k"),
            record.get("rounds"),
            record.get("seed"),
        )
        latest[key] = record
    return sum(
        1
        for key, record in latest.items()
        if key[0] == dataset and record.get("status") == "ok"
    )


def run_scale_transfer_phase() -> None:
    log("===== PHASE 2: ScaleCL transfer across all Setting datasets =====")
    _seed_scale_status()
    run_cmd([PY, "scripts/tools/build_scale_transfer_summary.py"])
    expected = len(SCALE_METHODS) * 2

    for pass_no in range(1, 3):
        remaining: list[dict[str, Any]] = []
        for spec in SCALE_DATASETS:
            dataset = spec["dataset"]
            ok_before = _scale_ok_count(dataset)
            if ok_before >= expected:
                log(f"ScaleCL {dataset}: already complete ({ok_before}/{expected})")
                continue
            log(
                f"ScaleCL {dataset}: pass {pass_no}, {ok_before}/{expected} complete, "
                f"running K={spec['k']} batch={spec['batch']} workers={spec['workers']}"
            )
            wait_for_idle()
            cmd = [
                PY,
                "-u",
                "scripts/run_scale_loss_transfer.py",
                "--dataset",
                dataset,
                "--methods",
                ",".join(SCALE_METHODS),
                "--variants",
                "baseline,scalecl",
                "--num-clients",
                str(spec["k"]),
                "--num-rounds",
                "20",
                "--seed",
                "42",
                "--dirichlet-alpha",
                "0.1",
                "--batch-size",
                str(spec["batch"]),
                "--eval-last-n-rounds",
                "10",
                "--ft-ratios",
                "0.01,0.05",
                "--ft-seeds",
                "3",
                "--ft-val-split",
                "0.2",
                "--client-workers",
                str(spec["workers"]),
                "--out-dir",
                str(SCALE_OUT.relative_to(ROOT)),
            ]
            run_cmd(cmd)
            run_cmd([PY, "scripts/tools/build_scale_transfer_summary.py"])
            ok_after = _scale_ok_count(dataset)
            log(f"ScaleCL {dataset}: {ok_after}/{expected} complete after pass {pass_no}")
            if ok_after < expected:
                remaining.append(spec)
        if not remaining:
            log("ScaleCL transfer experiment is complete")
            break
        log(f"ScaleCL pass {pass_no} finished with {len(remaining)} incomplete dataset(s): "
            + ", ".join(item["dataset"] for item in remaining))


def run_scale_tuning_phase() -> bool:
    log("===== PHASE 2A: priority ScaleCL transfer tuning (Epilepsy -> FaceDetection) =====")
    expected = len(SCALE_METHODS) * 2
    tuning_order = [
        ("Epilepsy", STATE_DIR / "epilepsy_scale_transfer_tuning_complete.flag"),
        ("FaceDetection", STATE_DIR / "facedetection_scale_transfer_tuning_complete.flag"),
    ]
    for dataset, flag in tuning_order:
        ok_count = _scale_ok_count(dataset)
        if flag.is_file() and ok_count >= expected:
            log(f"ScaleCL tuning {dataset}: already complete ({ok_count}/{expected})")
            continue
        for attempt in range(1, 3):
            wait_for_idle()
            log(
                f"ScaleCL tuning {dataset}: attempt {attempt}, "
                f"current full-protocol completion {ok_count}/{expected}"
            )
            rc = run_cmd(
                [
                    PY,
                    "-u",
                    str(TUNE_SCRIPT.relative_to(ROOT)),
                    "--dataset",
                    dataset,
                    "--stage",
                    "all",
                ]
            )
            run_cmd([PY, "scripts/tools/build_scale_transfer_summary.py"])
            ok_count = _scale_ok_count(dataset)
            if rc == 0 and ok_count >= expected:
                flag.write_text(now() + "\n", encoding="utf-8")
                log(f"ScaleCL tuning {dataset}: complete ({ok_count}/{expected})")
                break
            log(
                f"ScaleCL tuning {dataset}: attempt {attempt} incomplete "
                f"(rc={rc}, {ok_count}/{expected})"
            )
        if ok_count < expected:
            log(
                f"ERROR: ScaleCL tuning {dataset} remains incomplete "
                f"({ok_count}/{expected}); stopping queue before lower-priority work"
            )
            return False
    return True


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ensure_summary_watcher()
    log("===== FULL PENDING EXPERIMENT QUEUE START =====")
    first_flag = STATE_DIR / "first_experiment_complete.flag"
    if first_flag.is_file():
        log(f"Experiment 1 already complete ({first_flag.read_text(encoding='utf-8').strip()}); skipping Phase 1")
    else:
        run_setting_fill_phase()
        run_uea30_phase()
        first_flag.write_text(now() + "\n", encoding="utf-8")
        log("First experiment remaining queue complete")
    log("Starting Experiment 2: Epilepsy tuning -> FaceDetection tuning -> remaining ScaleCL transfer")
    if not run_scale_tuning_phase():
        log("===== FULL PENDING EXPERIMENT QUEUE STOPPED: PRIORITY TUNING INCOMPLETE =====")
        return 1
    run_scale_transfer_phase()
    (STATE_DIR / "second_experiment_complete.flag").write_text(now() + "\n", encoding="utf-8")
    log("===== FULL PENDING EXPERIMENT QUEUE DONE =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
