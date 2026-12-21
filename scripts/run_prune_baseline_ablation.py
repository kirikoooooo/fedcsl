#!/usr/bin/env python3
"""Cross-baseline ablation for SAX capacity pruning on a shared GPU queue.

The prune arm uses ``--capacity-csv <plan> --capacity-arch-plug`` so every
baseline shares the exact slot budget from the discovered capacity plan
(aggregated per-scale widths, with the strict budget encoded by ``rXX``).
Full-encoder reference rows are reused from
``result/scale_loss_transfer_all`` when their protocol matches exactly.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
SCRIPTS_DIR = str(ROOT / "scripts")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from blocks import strict_capacity_plan_from_csv  # noqa: E402
import run_scale_loss_transfer as runner  # noqa: E402


OUT_ROOT = ROOT / "result" / "prune_baseline_ablation"
OUT_STATUS = OUT_ROOT / "status.jsonl"
OUT_STATE = OUT_ROOT / "state.json"
TABLE = ROOT / "data" / "prune_baseline_ablation.md"
DOC = ROOT / "docs" / "prune_baseline_ablation.md"
MAIN_OUT = ROOT / "result" / "scale_loss_transfer_all"
MAIN_STATUS = MAIN_OUT / "status.jsonl"
DEFAULT_LOCK = ROOT / "result" / "queue_state" / "prune_baseline_ablation.lock"

METHOD_ORDER = list(runner.DEFAULT_METHODS)
FULL_SLOTS_DEFAULT = 8 * 40
COMMON_PROTOCOL = {
    "num_rounds": 20,
    "eval_last_n": 10,
    "ft_ratios": "0.01,0.05",
    "ft_seeds": 3,
    "ft_val_split": 0.2,
    "alpha": 0.1,
    "seed": 42,
}
DATASET_SPECS = {
    "Epilepsy": {"k": 10, "batch_size": 32, "client_workers": 1},
    "LSST": {"k": 50, "batch_size": 32, "client_workers": 2},
    "PenDigits": {"k": 10, "batch_size": 32, "client_workers": 1},
    "HAR": {"k": 50, "batch_size": 32, "client_workers": 2},
    "UWaveGestureLibrary": {"k": 10, "batch_size": 32, "client_workers": 1},
    "RacketSports": {"k": 10, "batch_size": 32, "client_workers": 1},
    "SelfRegulationSCP1": {"k": 10, "batch_size": 16, "client_workers": 1},
    "NATOPS": {"k": 10, "batch_size": 32, "client_workers": 1},
    "PEMS-SF": {"k": 10, "batch_size": 16, "client_workers": 1},
    "Heartbeat": {"k": 10, "batch_size": 16, "client_workers": 1},
    "FaceDetection": {"k": 50, "batch_size": 16, "client_workers": 2},
    "HandMovementDirection": {"k": 10, "batch_size": 32, "client_workers": 1},
    "SleepEDF": {
        "k": 10,
        "batch_size": 32,
        "client_workers": 1,
        "extra_args": [
            "--sleepedf-train-fraction",
            "0.1",
            "--sleepedf-test-fraction",
            "0.2",
            "--sleepedf-subset-seed",
            "42",
        ],
    },
}
DATASET_PRIORITY = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
    "HAR",
    "SleepEDF",
)
KIND_LABELS = {"main": "main", "ssl": "SSL", "flbench": "FL-bench"}

CAPACITY_SLOT_RE = re.compile(r"\[capacity-plug\].*?slots\s+(\d+)->(\d+)")
CAPACITY_CAPS_RE = re.compile(r"\[capacity-plug\].*?caps=(\[[^\]]*\])")
FT_ABLATION_RE = re.compile(
    r"\[ft-ablation\]\s+enabled:\s+ratios=\[([^\]]+)\]\s+seeds=(\d+)\s+val_split=([0-9.]+)"
)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _cmdline(pid: int) -> str:
    if pid <= 0:
        return ""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", "replace"
        )
    except OSError:
        return ""


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _find_processes(needles: tuple[str, ...]) -> list[tuple[int, str]]:
    self_pid = os.getpid()
    found: list[tuple[int, str]] = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid == self_pid:
            continue
        cmd = _cmdline(pid)
        if cmd and any(needle in cmd for needle in needles):
            found.append((pid, cmd))
    return found


def _wait_for_start_flag(flag: Path, idle_sec: int, poll_sec: int = 2) -> None:
    if flag.is_file():
        log(f"wait flag already present: {_rel(flag)}")
        return
    log(f"waiting for flag: {_rel(flag)}")
    last_log = 0.0
    idle_since: float | None = None
    while not flag.is_file():
        active = _find_processes(
            (
                "run_pending_experiments_queue.py",
                "run_scale_transfer_tuning.py",
                "FedCSL_All.py",
            )
        )
        now_mono = time.monotonic()
        if not active:
            if idle_since is None:
                idle_since = now_mono
            elif now_mono - idle_since >= max(1, int(idle_sec)):
                log("wait flag absent but queue is idle; proceeding")
                return
        else:
            idle_since = None
        if now_mono - last_log >= 300.0:
            detail = f"{len(active)} active queue/trainer process(es)" if active else "queue idle"
            log(f"still waiting for {_rel(flag)} ({detail})")
            last_log = now_mono
        time.sleep(max(1, int(poll_sec)))
    log(f"wait flag satisfied: {_rel(flag)}")


def _lock_owner(lock: Path) -> int:
    try:
        return int(lock.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return -1


def _acquire_lock(lock: Path, poll_sec: int = 15) -> None:
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        if lock.is_file():
            owner = _lock_owner(lock)
            if not _pid_alive(owner) or "run_prune_baseline_ablation.py" not in _cmdline(owner):
                try:
                    lock.unlink()
                except OSError:
                    pass
                continue
            if owner == os.getpid():
                return
            log(f"waiting for existing ablation lock PID {owner}: {_rel(lock)}")
            time.sleep(max(1, int(poll_sec)))
            continue
        try:
            fd = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()} {now()}\n")
            log(f"acquired GPU turn lock: {_rel(lock)}")
            return
        except FileExistsError:
            continue


def _release_lock(lock: Path) -> None:
    try:
        if lock.is_file() and _lock_owner(lock) == os.getpid():
            lock.unlink()
            log(f"released GPU turn lock: {_rel(lock)}")
    except OSError:
        pass


def _wait_until_gpu_idle(poll_sec: int = 10) -> None:
    last_log = 0.0
    while True:
        active = _find_processes(("FedCSL_All.py", "run_scale_transfer_tuning.py"))
        if not active:
            return
        now_mono = time.monotonic()
        if now_mono - last_log >= 60.0:
            log(
                f"waiting for {len(active)} active trainer/tuning process(es) to exit "
                f"(first PID {active[0][0]})"
            )
            last_log = now_mono
        time.sleep(max(1, int(poll_sec)))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASET_PRIORITY))
    parser.add_argument("--methods", default=",".join(METHOD_ORDER))
    parser.add_argument(
        "--arms",
        default="full,spread_r50",
        help="Comma list of arms; 'full' plus decode CSV names such as spread_r50",
    )
    parser.add_argument("--wait-for-flag", default="")
    parser.add_argument("--wait-idle-sec", type=int, default=300)
    parser.add_argument("--lock-file", default=str(DEFAULT_LOCK))
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--reuse-full", action="store_true", default=True)
    parser.add_argument("--no-reuse-full", dest="reuse_full", action="store_false")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--client-workers", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--eval-last-n", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ft-ratios", default=None)
    parser.add_argument("--ft-seeds", type=int, default=None)
    parser.add_argument("--ft-val-split", type=float, default=None)
    return parser.parse_args()


def _protocol_for(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    proto = dict(COMMON_PROTOCOL)
    proto.update(DATASET_SPECS.get(dataset, {"k": 10, "batch_size": 32, "client_workers": 1}))
    if args.k is not None:
        proto["k"] = int(args.k)
    if args.batch_size is not None:
        proto["batch_size"] = int(args.batch_size)
    if args.client_workers is not None:
        proto["client_workers"] = int(args.client_workers)
    if args.rounds is not None:
        proto["num_rounds"] = int(args.rounds)
    if args.eval_last_n is not None:
        proto["eval_last_n"] = int(args.eval_last_n)
    if args.alpha is not None:
        proto["alpha"] = float(args.alpha)
    if args.seed is not None:
        proto["seed"] = int(args.seed)
    if args.ft_ratios is not None:
        proto["ft_ratios"] = str(args.ft_ratios)
    if args.ft_seeds is not None:
        proto["ft_seeds"] = int(args.ft_seeds)
    if args.ft_val_split is not None:
        proto["ft_val_split"] = float(args.ft_val_split)
    return proto


def _plan_path(dataset: str, arm: str, proto: dict[str, Any]) -> Path | None:
    if arm == "full":
        return None
    alpha = str(proto["alpha"])
    return (
        ROOT
        / "result"
        / "discovery_plans"
        / f"{dataset}_K{int(proto['k'])}_alpha{alpha}"
        / "sax"
        / f"{arm}.csv"
    )


def _plan_slot_summary(plan: Path) -> dict[str, Any] | None:
    if not plan.is_file():
        return None
    rows = list(csv.reader(plan.open(encoding="utf-8")))
    if not rows or not rows[0]:
        return None
    header = [item.strip() for item in rows[0]]
    if header[0].lower() != "client":
        return None
    full_caps = {}
    for heading in header[1:]:
        if not heading.lower().startswith("s"):
            return None
        try:
            full_caps[int(heading[1:])] = 40
        except ValueError:
            return None
    if not full_caps:
        return None
    widths, meta = strict_capacity_plan_from_csv(plan, full_caps)
    return {
        "kept_scales": len(widths),
        "dropped_scales": len(full_caps) - len(widths),
        "per_scale_widths": dict(widths),
        "slots": int(meta["target_slots"]),
        "full_slots": int(meta["full_slots"]),
        "ratio": meta.get("ratio"),
        "per_scale_max": meta.get("per_scale_max", {}),
    }


def _same_protocol(record: dict[str, Any], proto: dict[str, Any]) -> bool:
    checks = (
        (record.get("k"), int(proto["k"]), int),
        (record.get("rounds"), int(proto["num_rounds"]), int),
        (record.get("seed"), int(proto["seed"]), int),
        (record.get("batch_size"), int(proto["batch_size"]), int),
        (record.get("eval_last_n"), int(proto["eval_last_n"]), int),
        (record.get("ft_seeds"), int(proto["ft_seeds"]), int),
    )
    for observed, expected, cast in checks:
        if observed is None or cast(float(observed)) != expected:
            return False
    for observed, expected in (
        (record.get("alpha"), float(proto["alpha"])),
        (record.get("ft_val_split"), float(proto["ft_val_split"])),
    ):
        if observed is None or abs(float(observed) - expected) > 1e-9:
            return False
    expected_extra_args = [str(arg) for arg in (proto.get("extra_args") or [])]
    observed_extra_args = [str(arg) for arg in (record.get("extra_args") or [])]
    if (
        str(record.get("algo") or "").lower() == "fedavg"
        and "--sync-global-each-round" not in expected_extra_args
    ):
        expected_extra_args.append("--sync-global-each-round")
    if observed_extra_args != expected_extra_args:
        return False
    return str(record.get("ft_ratios", "")) == str(proto["ft_ratios"])


def _record_arm(record: dict[str, Any]) -> str:
    return str(record.get("arm") or record.get("variant") or "")


def _load_latest_status(path: Path) -> dict[tuple, dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            record.get("dataset"),
            record.get("method"),
            _record_arm(record),
            record.get("k"),
            record.get("rounds"),
            record.get("seed"),
            round(float(record.get("alpha", 0.1)), 6),
            record.get("batch_size"),
        )
        latest[key] = record
    return latest


def _append_status(record: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with OUT_STATUS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_ok(record: dict[str, Any] | None) -> bool:
    return bool(
        record
        and record.get("status") == "ok"
        and record.get("svm_last10") is not None
        and record.get("ft1p_mean") is not None
        and record.get("ft5p_mean") is not None
        and not runner._ft_sampling_collapsed(record)
    )


def _hydrate_protocol_metadata(record: dict[str, Any]) -> dict[str, Any]:
    hydrated = dict(record)
    log_path = hydrated.get("ft_log") or hydrated.get("pretrain_log")
    if not log_path:
        return hydrated
    path = ROOT / str(log_path)
    if not path.is_file():
        return hydrated
    match = FT_ABLATION_RE.search(path.read_text(encoding="utf-8", errors="replace"))
    if not match:
        return hydrated
    if hydrated.get("ft_ratios") is None:
        hydrated["ft_ratios"] = ",".join(
            item.strip() for item in match.group(1).split(",") if item.strip()
        )
    if hydrated.get("ft_seeds") is None:
        hydrated["ft_seeds"] = int(match.group(2))
    if hydrated.get("ft_val_split") is None:
        hydrated["ft_val_split"] = float(match.group(3))
    return hydrated


def _reusable_full_records(
    dataset: str,
    proto: dict[str, Any],
    methods: list[str],
) -> dict[str, dict[str, Any]]:
    latest = _load_latest_status(MAIN_STATUS)
    reusable: dict[str, dict[str, Any]] = {}
    for method in methods:
        key = (
            dataset,
            method,
            "baseline",
            int(proto["k"]),
            int(proto["num_rounds"]),
            int(proto["seed"]),
            round(float(proto["alpha"]), 6),
            int(proto["batch_size"]),
        )
        record = latest.get(key)
        if record is not None:
            record = _hydrate_protocol_metadata(record)
        if not _is_ok(record) or not _same_protocol(record, proto):
            continue
        if (record.get("scale_transfer") or {}).get("enabled", False):
            continue
        pretrain_log = record.get("pretrain_log")
        if not pretrain_log or not (ROOT / pretrain_log).is_file():
            continue
        text = (ROOT / pretrain_log).read_text(encoding="utf-8", errors="replace")
        if "[capacity-plug]" in text:
            continue
        reusable[method] = record
    return reusable


def _seed_reused_full(record: dict[str, Any], arm: str = "full") -> dict[str, Any]:
    seeded = dict(record)
    seeded.update(
        {
            "ts": now(),
            "variant": arm,
            "arm": arm,
            "prune_decode": "none",
            "slots": FULL_SLOTS_DEFAULT,
            "full_slots": FULL_SLOTS_DEFAULT,
            "full_source": "reused_scale_loss_transfer_all",
            "reused_from_ts": record.get("ts"),
            "capacity_csv": None,
            "capacity_arch_plug": False,
        }
    )
    return seeded


def _slots_from_log(text: str) -> tuple[int | None, int | None]:
    match = CAPACITY_SLOT_RE.search(text)
    if match:
        return int(match.group(1)), int(match.group(2))
    caps_match = CAPACITY_CAPS_RE.search(text)
    if caps_match:
        try:
            caps = json.loads(caps_match.group(1))
            return None, int(sum(int(value) for value in caps))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    return None, None


def _write_state(state: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = OUT_STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_STATE)


def _fmt_acc(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _fmt_ft(mean: Any, std: Any) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} ± {float(std):.4f}"


def _fmt_delta(value: float | None) -> str:
    return "—" if value is None else f"{float(value):+.4f}"


def _delta(after: Any, before: Any) -> float | None:
    if after is None or before is None:
        return None
    return float(after) - float(before)


def _write_summary(
    *,
    datasets: list[str],
    methods: list[str],
    arms: list[str],
    protocols: dict[str, dict[str, Any]],
    state: dict[str, Any],
    reuse_enabled: bool,
) -> None:
    latest = _load_latest_status(OUT_STATUS)
    prune_arms = [arm for arm in arms if arm != "full"]
    full_reused = any(
        record.get("full_source") == "reused_scale_loss_transfer_all"
        for record in latest.values()
    )
    lines = [
        "# SAX capacity prune × baseline ablation",
        "",
        f"- 更新：{now()}",
        f"- 状态：{state.get('message', state.get('state', 'unknown'))}",
        f"- 进度：{state.get('completed', 0)}/{state.get('total', 0)} 个执行任务完成",
    ]
    if state.get("current"):
        lines.append(f"- 当前任务：`{state['current']}`")
    dataset_labels = ", ".join(datasets)
    lines.append(f"- 数据集：{dataset_labels}")
    if len(datasets) == 1:
        proto = protocols[datasets[0]]
        lines.append(
            "- 协议："
            f"K={proto['k']} / α={proto['alpha']} / seed={proto['seed']} / "
            f"{proto['num_rounds']}r / batch={proto['batch_size']}；"
            f"SVM=last-{proto['eval_last_n']}，FT={proto['ft_ratios']} "
            f"({proto['ft_seeds']} seeds, val_split={proto['ft_val_split']})"
        )
    lines.append(
        "- 剪枝接入：`--capacity-csv <plan> --capacity-arch-plug`（共享 shapelet encoder "
        "按计划严格分配总槽数；所有 baseline 使用同一口径）"
    )
    lines.append(
        "- FT 抽样：按类别分层；若每类下限 1 导致不同比例选中完全相同的子集，"
        "自动回退为按总配额的最大余数分层（日志见 `[ft-sampling]`）"
    )
    if prune_arms:
        lines.append(f"- 剪枝臂：{', '.join(f'`{arm}`' for arm in prune_arms)}")
    if reuse_enabled and full_reused:
        lines.append(
            "- Full 对照：复用 `result/scale_loss_transfer_all` 中同协议 baseline 记录；"
            "缺失项会自动重跑"
        )
    else:
        lines.append("- Full 对照：本次同协议重跑")
    lines.append(
        "- 产物：`result/prune_baseline_ablation/`、"
        "`data/prune_baseline_ablation.md`、`docs/prune_baseline_ablation.md`"
    )

    for dataset in datasets:
        proto = protocols[dataset]
        lines.extend(["", f"## {dataset}", ""])
        for arm in prune_arms:
            plan = _plan_path(dataset, arm, proto)
            slot_info = _plan_slot_summary(plan) if plan is not None else None
            if slot_info is not None:
                lines.append(
                    f"### `{arm}`（{slot_info['slots']}/{slot_info['full_slots']} slots，"
                    f"保留 {slot_info['kept_scales']} 尺度）"
                )
            else:
                lines.append(f"### `{arm}`")
            lines.extend(
                [
                    "",
                    "| Method | Kind | Full SVM | +Prune SVM | ΔSVM | Full FT 1% | "
                    "+Prune FT 1% | ΔFT 1% | Full FT 5% | +Prune FT 5% | ΔFT 5% | Slots | Prune wall (s) |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            paired_deltas: list[tuple[str, float, float, float]] = []
            for method in methods:
                key_full = (
                    dataset,
                    method,
                    "full",
                    int(proto["k"]),
                    int(proto["num_rounds"]),
                    int(proto["seed"]),
                    round(float(proto["alpha"]), 6),
                    int(proto["batch_size"]),
                )
                key_prune = (
                    dataset,
                    method,
                    arm,
                    int(proto["k"]),
                    int(proto["num_rounds"]),
                    int(proto["seed"]),
                    round(float(proto["alpha"]), 6),
                    int(proto["batch_size"]),
                )
                full_rec = latest.get(key_full)
                prune_rec = latest.get(key_prune)
                if not _is_ok(full_rec):
                    full_rec = None
                if not _is_ok(prune_rec):
                    prune_rec = None
                if prune_rec is not None and (
                    slot_info is None or prune_rec.get("slots") != slot_info["slots"]
                ):
                    prune_rec = None
                if (
                    full_rec is not None
                    and full_rec.get("slots") is not None
                    and full_rec.get("slots") != FULL_SLOTS_DEFAULT
                ):
                    full_rec = None
                kind = KIND_LABELS.get(
                    (prune_rec or full_rec or {}).get("kind", ""),
                    str((prune_rec or full_rec or {}).get("kind", "")),
                )
                d_svm = _delta(
                    (prune_rec or {}).get("svm_last10"),
                    (full_rec or {}).get("svm_last10"),
                )
                d_ft1 = _delta(
                    (prune_rec or {}).get("ft1p_mean"),
                    (full_rec or {}).get("ft1p_mean"),
                )
                d_ft5 = _delta(
                    (prune_rec or {}).get("ft5p_mean"),
                    (full_rec or {}).get("ft5p_mean"),
                )
                if d_svm is not None and d_ft1 is not None and d_ft5 is not None:
                    paired_deltas.append((method, d_svm, d_ft1, d_ft5))
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            method,
                            kind,
                            _fmt_acc((full_rec or {}).get("svm_last10")),
                            _fmt_acc((prune_rec or {}).get("svm_last10")),
                            _fmt_delta(d_svm),
                            _fmt_ft(
                                (full_rec or {}).get("ft1p_mean"),
                                (full_rec or {}).get("ft1p_std"),
                            ),
                            _fmt_ft(
                                (prune_rec or {}).get("ft1p_mean"),
                                (prune_rec or {}).get("ft1p_std"),
                            ),
                            _fmt_delta(d_ft1),
                            _fmt_ft(
                                (full_rec or {}).get("ft5p_mean"),
                                (full_rec or {}).get("ft5p_std"),
                            ),
                            _fmt_ft(
                                (prune_rec or {}).get("ft5p_mean"),
                                (prune_rec or {}).get("ft5p_std"),
                            ),
                            _fmt_delta(d_ft5),
                            str((prune_rec or {}).get("slots", "—")),
                            (
                                "—"
                                if (prune_rec or {}).get("wall_sec") is None
                                else f"{float(prune_rec['wall_sec']):.1f}"
                            ),
                        ]
                    )
                    + " |"
                )
            lines.append("")
            if paired_deltas:
                svm_deltas = [item[1] for item in paired_deltas]
                ft1_deltas = [item[2] for item in paired_deltas]
                ft5_deltas = [item[3] for item in paired_deltas]
                improved = sum(1 for value in svm_deltas if value > 0)
                declined = sum(1 for value in svm_deltas if value < 0)
                lines.extend(
                    [
                        f"- 配对完成：{len(paired_deltas)}/{len(methods)}",
                        f"- 平均 ΔSVM：{statistics.mean(svm_deltas):+.4f} "
                        f"（提升 {improved} / 下降 {declined}）",
                        f"- 平均 ΔFT1%：{statistics.mean(ft1_deltas):+.4f}；"
                        f"平均 ΔFT5%：{statistics.mean(ft5_deltas):+.4f}",
                        "",
                    ]
                )

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines), encoding="utf-8")


def _write_doc() -> None:
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(
        "\n".join(
            [
                "# SAX capacity prune × baseline ablation",
                "",
                "驱动：`scripts/run_prune_baseline_ablation.py`",
                "进度表：`data/prune_baseline_ablation.md`",
                "状态：`result/prune_baseline_ablation/state.json` / `status.jsonl`",
                "日志：`result/prune_baseline_ablation/logs/`",
                "",
                "## 口径",
                "",
                "- 剪枝臂把 SAX discovery 的 `spread_r50.csv` 作为容量计划，通过",
                "  `--capacity-csv <csv> --capacity-arch-plug` 将共享 shapelet encoder 收窄为",
                "  计划预算对应的每尺度槽宽（总槽数严格等于 `rXX` 预算，r50 = 160/320）；",
                "  full 臂保持 320 槽。",
                "- 同一 baseline 的 full/prune 臂使用相同方法配置、客户端划分、随机种子和下游协议。",
                "- 默认数据集优先级：Epilepsy → UWaveGestureLibrary → SelfRegulationSCP1 → "
                "LSST → HAR → SleepEDF。",
                "- SleepEDF 使用固定分层子集协议：train=10%、test=20%、subset_seed=42（K=10）。",
                "- Full 对照默认复用 `result/scale_loss_transfer_all` 中同协议 baseline 记录；",
                "  缺失或协议不一致时由本脚本重跑。",
                "- FT 抽样：常规为按类别分层、每类至少 1 条；若该下限导致不同标注比例塌缩为相同子集，",
                "  自动改用总配额 `round(N*ratio)` 的最大余数分层，并在日志输出 `[ft-sampling]` 与实际样本数。",
                "- FedCSL 的 native per-client slot-mask（不带 `--capacity-arch-plug`）是另一种口径，",
                "  已在 `discover_prune_rank` 中单独研究，不与非 FedCSL baseline 混用。",
                "",
                "## 单卡排队",
                "",
                "- 可传入 `--wait-for-flag result/queue_state/facedetection_scale_transfer_tuning_complete.flag`，",
                "  等当前 FaceDetection 调优完成后再启动。",
                "- 启动后写入 `result/queue_state/prune_baseline_ablation.lock`；",
                "  `run_scale_loss_transfer._run_job` 会检查该锁，避免队列后续任务与本消融争抢 GPU。",
                "- 进程退出或异常时会清理锁；若进程被强杀，后续 runner 会识别失效 PID 并清理。",
                "",
                "## 运行",
                "",
                "```bash",
                "python scripts/run_prune_baseline_ablation.py --estimate-only",
                "python -u scripts/run_prune_baseline_ablation.py \\",
                "  --datasets Epilepsy,UWaveGestureLibrary,SelfRegulationSCP1,LSST,HAR,SleepEDF \\",
                "  --arms full,spread_r50",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _job_key(record: dict[str, Any]) -> tuple:
    return (
        record.get("dataset"),
        record.get("method"),
        _record_arm(record),
        record.get("k"),
        record.get("rounds"),
        record.get("seed"),
        round(float(record.get("alpha", 0.1)), 6),
        record.get("batch_size"),
    )


def _run_one(
    *,
    dataset: str,
    method: str,
    arm: str,
    proto: dict[str, Any],
    paths: dict[str, Path],
    plan: Path | None,
    force: bool,
) -> dict[str, Any]:
    log(f"START {dataset}/{method}/{arm} plan={_rel(plan) if plan else 'full'}")
    record = runner._run_job(
        paths=paths,
        dataset=dataset,
        method=method,
        variant=arm,
        num_clients=int(proto["k"]),
        num_rounds=int(proto["num_rounds"]),
        seed=int(proto["seed"]),
        alpha=float(proto["alpha"]),
        batch_size=int(proto["batch_size"]),
        eval_last_n=int(proto["eval_last_n"]),
        ft_ratios=str(proto["ft_ratios"]),
        ft_seeds=int(proto["ft_seeds"]),
        ft_val_split=float(proto["ft_val_split"]),
        client_workers=int(proto["client_workers"]),
        transfer_weight=0.0,
        transfer_reduction="mean",
        transfer_temperature=0.1,
        force=force,
        capacity_csv=plan,
        capacity_arch_plug=plan is not None,
        respect_gpu_lock=False,
        extra_args=list(proto.get("extra_args") or []),
    )
    pretrain_log = ROOT / str(record.get("pretrain_log") or "")
    full_slots = None
    pruned_slots = None
    if pretrain_log.is_file():
        full_slots, pruned_slots = _slots_from_log(
            pretrain_log.read_text(encoding="utf-8", errors="replace")
        )
    record["arm"] = arm
    record["prune_decode"] = "none" if arm == "full" else arm
    record["full_source"] = "run"
    record["capacity_csv"] = None if plan is None else _rel(plan)
    record["capacity_arch_plug"] = plan is not None
    record["full_slots"] = full_slots if full_slots is not None else FULL_SLOTS_DEFAULT
    record["slots"] = pruned_slots if pruned_slots is not None else (
        FULL_SLOTS_DEFAULT if arm == "full" else None
    )
    return record


def main() -> int:
    args = _parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    unknown_methods = [method for method in methods if method not in runner.METHODS]
    if unknown_methods:
        raise SystemExit(f"unknown methods: {', '.join(unknown_methods)}")
    if "full" not in arms:
        log("WARNING: 'full' is not in --arms; paired deltas require full rows")
    if not datasets:
        raise SystemExit("no datasets specified")

    protocols = {dataset: _protocol_for(dataset, args) for dataset in datasets}
    lock_path = Path(args.lock_file)
    if not lock_path.is_absolute():
        lock_path = ROOT / lock_path
    wait_flag = Path(args.wait_for_flag)
    if args.wait_for_flag and not wait_flag.is_absolute():
        wait_flag = ROOT / wait_flag

    paths = runner._paths(OUT_ROOT)
    runner._ensure_dirs(paths)
    os.environ.setdefault("FEDCSL_CAPACITY_SLOT_COMPUTE", "active")
    _write_doc()

    plan_by_key: dict[tuple[str, str], Path | None] = {}
    for dataset in datasets:
        for arm in arms:
            plan = _plan_path(dataset, arm, protocols[dataset])
            if plan is not None and not plan.is_file():
                raise SystemExit(f"missing capacity plan: {_rel(plan)}")
            plan_by_key[(dataset, arm)] = plan

    current_status = _load_latest_status(OUT_STATUS)
    reused_by_dataset: dict[str, dict[str, dict[str, Any]]] = {}
    if args.reuse_full:
        for dataset in datasets:
            reused_by_dataset[dataset] = _reusable_full_records(
                dataset, protocols[dataset], methods
            )

    planned_jobs: list[tuple[str, str, str]] = []
    stale_jobs: set[tuple[str, str, str]] = set()
    reused_count = 0
    for dataset in datasets:
        for method in methods:
            for arm in arms:
                proto = protocols[dataset]
                if arm == "full" and args.reuse_full and method in reused_by_dataset[dataset]:
                    reused_count += 1
                    seeded = _seed_reused_full(reused_by_dataset[dataset][method], "full")
                    key = _job_key(seeded)
                    if not args.force and _is_ok(current_status.get(key)):
                        continue
                    _append_status(seeded)
                    current_status[key] = seeded
                    continue
                key = (
                    dataset,
                    method,
                    arm,
                    int(proto["k"]),
                    int(proto["num_rounds"]),
                    int(proto["seed"]),
                    round(float(proto["alpha"]), 6),
                    int(proto["batch_size"]),
                )
                completed = current_status.get(key)
                if not args.force and _is_ok(completed):
                    plan = plan_by_key[(dataset, arm)]
                    expected = _plan_slot_summary(plan) if plan is not None else None
                    old_slots = completed.get("slots")
                    if expected is None or old_slots == expected["slots"]:
                        log(f"SKIP completed {dataset}/{method}/{arm}")
                        continue
                    log(
                        f"STALE {dataset}/{method}/{arm}: slots={old_slots} "
                        f"expected={expected['slots']}, rerun"
                    )
                    stale_jobs.add((dataset, method, arm))
                planned_jobs.append((dataset, method, arm))

    total_jobs = len(planned_jobs)
    log(
        f"plan: datasets={datasets} methods={len(methods)} arms={arms} "
        f"reused_full={reused_count} pending_jobs={total_jobs}"
    )
    for dataset, method, arm in planned_jobs:
        plan = plan_by_key[(dataset, arm)]
        slot_info = _plan_slot_summary(plan) if plan is not None else None
        slot_text = (
            f"{slot_info['slots']}/{slot_info['full_slots']} slots"
            if slot_info is not None
            else ("full" if plan is None else "slots=unknown")
        )
        log(f"  {dataset}/{method}/{arm} ({slot_text})")

    table_state = {
        "state": "planned",
        "message": "计划已生成",
        "completed": 0,
        "total": total_jobs,
        "current": None,
        "updated_at": now(),
    }
    _write_state(table_state)
    _write_summary(
        datasets=datasets,
        methods=methods,
        arms=arms,
        protocols=protocols,
        state=table_state,
        reuse_enabled=args.reuse_full,
    )
    if args.estimate_only:
        log(f"estimate only: {len(planned_jobs)} job(s) would run")
        return 0

    pid_file = ROOT / "task_logs" / "prune_baseline_ablation.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    def _handle_term(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    lock_acquired = False
    failures: list[str] = []
    completed = 0
    try:
        if args.wait_for_flag:
            table_state.update(
                {
                    "state": "waiting_flag",
                    "message": f"等待前置任务完成（{_rel(wait_flag)}）",
                    "updated_at": now(),
                }
            )
            _write_state(table_state)
            _write_summary(
                datasets=datasets,
                methods=methods,
                arms=arms,
                protocols=protocols,
                state=table_state,
                reuse_enabled=args.reuse_full,
            )
            _wait_for_start_flag(wait_flag, args.wait_idle_sec)

        if not args.no_lock:
            _acquire_lock(lock_path)
            lock_acquired = True
            table_state.update(
                {
                    "state": "waiting_gpu",
                    "message": "已获取 GPU 锁，等待现有训练退出",
                    "updated_at": now(),
                }
            )
            _write_state(table_state)
            _write_summary(
                datasets=datasets,
                methods=methods,
                arms=arms,
                protocols=protocols,
                state=table_state,
                reuse_enabled=args.reuse_full,
            )
            _wait_until_gpu_idle()

        for dataset, method, arm in planned_jobs:
            proto = protocols[dataset]
            plan = plan_by_key[(dataset, arm)]
            current_label = f"{dataset}/{method}/{arm}"
            table_state.update(
                {
                    "state": "running",
                    "message": "消融运行中",
                    "current": current_label,
                    "completed": completed,
                    "total": total_jobs,
                    "updated_at": now(),
                }
            )
            _write_state(table_state)
            _write_summary(
                datasets=datasets,
                methods=methods,
                arms=arms,
                protocols=protocols,
                state=table_state,
                reuse_enabled=args.reuse_full,
            )

            final_record: dict[str, Any] | None = None
            for attempt in range(1, max(1, int(args.retries)) + 1):
                record = _run_one(
                    dataset=dataset,
                    method=method,
                    arm=arm,
                    proto=proto,
                    paths=paths,
                    plan=plan,
                    force=args.force or (dataset, method, arm) in stale_jobs,
                )
                record["attempt"] = attempt
                _append_status(record)
                final_record = record
                if _is_ok(record):
                    break
                log(
                    f"RETRY {current_label} attempt={attempt}/{args.retries} "
                    f"error={record.get('error')}"
                )

            assert final_record is not None
            if _is_ok(final_record):
                completed += 1
                log(
                    f"DONE {current_label} status=ok svm={final_record.get('svm_last10')} "
                    f"ft1={final_record.get('ft1p_mean')} ft5={final_record.get('ft5p_mean')} "
                    f"slots={final_record.get('slots')} wall={final_record.get('wall_sec')}s"
                )
            else:
                failures.append(current_label)
                log(
                    f"DONE {current_label} status=fail error={final_record.get('error')} "
                    f"log={final_record.get('pretrain_log')}"
                )
            table_state.update(
                {
                    "state": "running",
                    "current": None,
                    "completed": completed,
                    "total": total_jobs,
                    "updated_at": now(),
                }
            )
            _write_state(table_state)
            _write_summary(
                datasets=datasets,
                methods=methods,
                arms=arms,
                protocols=protocols,
                state=table_state,
                reuse_enabled=args.reuse_full,
            )
    except KeyboardInterrupt as exc:
        log(f"interrupted: {exc}")
        failures.append("interrupted")
    finally:
        if lock_acquired:
            _release_lock(lock_path)

    final_state = "done" if not failures else "failed"
    table_state.update(
        {
            "state": final_state,
            "message": "全部完成" if final_state == "done" else f"存在失败/中断：{', '.join(failures)}",
            "current": None,
            "completed": completed,
            "total": total_jobs,
            "updated_at": now(),
            "failures": failures,
        }
    )
    _write_state(table_state)
    _write_summary(
        datasets=datasets,
        methods=methods,
        arms=arms,
        protocols=protocols,
        state=table_state,
        reuse_enabled=args.reuse_full,
    )
    log(
        f"ALL DONE state={final_state} completed={completed}/{total_jobs} "
        f"failures={failures}"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
