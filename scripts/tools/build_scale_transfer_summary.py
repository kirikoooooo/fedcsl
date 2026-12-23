#!/usr/bin/env python3
"""Build a combined progress table for the ScaleCL transfer experiment."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATUS = ROOT / "result" / "scale_loss_transfer_all" / "status.jsonl"
LEGACY_STATUS = ROOT / "result" / "scale_loss_transfer" / "status_all.jsonl"
DEFAULT_OUT = ROOT / "result" / "scale_loss_transfer_all" / "summary_all.md"
DEFAULT_JSON = ROOT / "result" / "scale_loss_transfer_all" / "summary_all.json"
MASTER_MD = ROOT / "data" / "scale_loss_transfer_all.md"
TUNE_ROOT = ROOT / "result" / "scale_transfer_tuning"
QUEUE_LOG = ROOT / "task_logs" / "full_experiment_queue.log"
QUEUE_PID = ROOT / "task_logs" / "full_experiment_queue.pid"
HAR_K10_QUEUE_LOG = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_queue.log"
HAR_K10_QUEUE_PID = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_queue.pid"
HAR_JOINTCL_QUEUE_LOG = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_jointcl_queue.log"
HAR_JOINTCL_QUEUE_PID = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_jointcl_queue.pid"
HAR_JOINTCL_QUEUE_SCRIPT = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_jointcl_queue.sh"
HAR_JOINTCL_ROOT = TUNE_ROOT / "HAR" / "fedavg_jointcl_scalecl_k10_screen"
HAR_SLEEPEDF_QUEUE_PID = ROOT / "task_logs" / "har_sleepedf_scale_prune" / "queue.pid"
HAR_SLEEPEDF_QUEUE_LOG = ROOT / "task_logs" / "har_sleepedf_scale_prune" / "queue.log"
ROUND_RE = re.compile(r"\[round\s+(\d+)\]")

DATASETS = [
    "LSST",
    "PenDigits",
    "HAR",
    "SleepEDF",
    "UWaveGestureLibrary",
    "RacketSports",
    "Epilepsy",
    "SelfRegulationSCP1",
    "NATOPS",
    "PEMS-SF",
    "Heartbeat",
    "FaceDetection",
    "HandMovementDirection",
]
METHODS = [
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
VARIANTS = ("baseline", "scalecl")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_latest(paths: list[Path]) -> dict[tuple, dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            continue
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
                record.get("variant"),
                record.get("k"),
                record.get("rounds"),
                record.get("seed"),
            )
            latest[key] = record
    return latest


def _delta(after: Any, before: Any) -> float | None:
    if after is None or before is None:
        return None
    return round(float(after) - float(before), 6)


def _fmt_acc(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _fmt_ft(mean: Any, std: Any) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} ± {float(std):.4f}"


def _fmt_delta(value: Any) -> str:
    return "—" if value is None else f"{float(value):+.4f}"


def _fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "—"
    if signed:
        return f"{float(value):+.{digits}f}"
    return f"{float(value):.{digits}f}"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _preserve_marked_blocks(existing: str, generated: str) -> str:
    pairs = (
        ("<!-- NEW_DATASET_QUEUE_START -->", "<!-- NEW_DATASET_QUEUE_END -->"),
        ("<!-- PAPER_SUPPLEMENT_START -->", "<!-- PAPER_SUPPLEMENT_END -->"),
    )
    for start_marker, end_marker in pairs:
        if start_marker not in existing or end_marker not in existing:
            continue
        start = existing.index(start_marker)
        end = existing.index(end_marker, start) + len(end_marker)
        block = existing[start:end]
        if start_marker in generated and end_marker in generated:
            gen_start = generated.index(start_marker)
            gen_end = generated.index(end_marker, gen_start) + len(end_marker)
            generated = generated[:gen_start] + block + generated[gen_end:]
        else:
            generated = generated.rstrip() + "\n\n" + block + "\n"
    return generated


def _read_tail(path: Path, max_bytes: int = 65536) -> list[str]:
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


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        state = stat.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state not in {"T", "t", "Z", "X"}


def _process_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _queue_state() -> dict[str, Any]:
    if HAR_SLEEPEDF_QUEUE_PID.is_file():
        try:
            active_pid = int(HAR_SLEEPEDF_QUEUE_PID.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            active_pid = None
        if (
            active_pid is not None
            and _pid_alive(active_pid)
            and "har_sleepedf_scale_prune/queue.sh" in " ".join(_process_cmdline(active_pid))
        ):
            phase = None
            for line in reversed(_read_tail(HAR_SLEEPEDF_QUEUE_LOG, 512 * 1024)):
                if "] =====" in line:
                    phase = line.strip()[:300]
                    break
            return {"pid": active_pid, "alive": True, "phase": phase}

    if HAR_JOINTCL_QUEUE_PID.is_file():
        try:
            joint_pid = int(HAR_JOINTCL_QUEUE_PID.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            joint_pid = None
        if (
            joint_pid is not None
            and _pid_alive(joint_pid)
            and "run_har_k10_jointcl_tune.sh" in " ".join(_process_cmdline(joint_pid))
        ):
            phase = None
            active = False
            for line in _read_tail(HAR_JOINTCL_QUEUE_LOG, 512 * 1024):
                if "] START " in line:
                    phase = f"HAR JointCL/ScaleCL tuning: {line.split('] START ', 1)[1].strip()[:200]}"
                    active = True
                elif "] END " in line:
                    active = False
            if not active:
                phase = "between arms"
            return {"pid": joint_pid, "alive": True, "phase": phase}

    pid: int | None = None
    if QUEUE_PID.is_file():
        try:
            pid = int(QUEUE_PID.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = None
    alive = _pid_alive(pid)
    if alive and "run_pending_experiments_queue.py" not in " ".join(_process_cmdline(pid or 0)):
        alive = False
    if not alive and HAR_K10_QUEUE_PID.is_file():
        k10_pid = int(HAR_K10_QUEUE_PID.read_text(encoding="utf-8").strip())
        k10_cmd = " ".join(_process_cmdline(k10_pid))
        if _pid_alive(k10_pid) and "run_har_k10_tune.sh" in k10_cmd:
            phase = None
            for line in reversed(_read_tail(HAR_K10_QUEUE_LOG)):
                if "] START " in line:
                    phase = f"HAR K=10 tuning: {line.split('] START ', 1)[1][:200]}"
                    break
            return {"pid": k10_pid, "alive": True, "phase": phase}
    phase = None
    for line in reversed(_read_tail(QUEUE_LOG)):
        if line.startswith("[20") and any(
            marker in line
            for marker in (
                "FULL PENDING EXPERIMENT QUEUE",
                "PHASE 2A",
                "PHASE 2:",
                "Starting Experiment 2",
                "ScaleCL tuning",
            )
        ):
            phase = line[:300]
            break
    return {"pid": pid, "alive": alive, "phase": phase}


def _active_trainer() -> dict[str, Any] | None:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        parts = _process_cmdline(int(proc.name))
        joined = " ".join(parts)
        if "FedCSL_All.py" not in joined:
            continue

        def _arg(*names: str) -> str | None:
            for index, part in enumerate(parts):
                if part in names and index + 1 < len(parts):
                    return parts[index + 1]
            return None

        return {
            "pid": int(proc.name),
            "dataset": _arg("-dataset", "--dataset"),
            "algo": _arg("--algo"),
            "description": _arg("--description"),
            "config": _arg("--config"),
        }
    return None


def _latest_training_log() -> tuple[Path, str | None, str | None] | None:
    candidates: list[Path] = []
    main_logs = ROOT / "result" / "scale_loss_transfer_all" / "logs"
    if main_logs.is_dir():
        candidates.extend(main_logs.glob("*.log"))
    if TUNE_ROOT.is_dir():
        for logs_dir in TUNE_ROOT.rglob("logs"):
            if logs_dir.is_dir():
                candidates.extend(logs_dir.glob("*.log"))
    if not candidates:
        return None
    latest = max(candidates, key=lambda item: item.stat().st_mtime)
    lines = [line.strip() for line in _read_tail(latest, 16384) if line.strip()]
    if not lines:
        return latest, None, None
    round_line = None
    for line in reversed(lines):
        if ROUND_RE.search(line):
            round_line = line[:240]
            break
    return latest, round_line or lines[-1][:240], lines[-1][:240]


def _har_fedavg_baseline() -> dict[str, Any]:
    payload = _load_json(TUNE_ROOT / "HAR" / "k10_screen" / "fedavg_baseline" / "summary.json") or {}
    results = payload.get("results") or {}
    return ((results.get("fedavg") or {}).get("baseline")) or {}


def _arm_record(arm_dir: Path) -> dict[str, Any] | None:
    summary = _load_json(arm_dir / "summary.json") or {}
    record = ((summary.get("results") or {}).get("fedavg") or {}).get("scalecl")
    if isinstance(record, dict):
        return record
    status_path = arm_dir / "status.jsonl"
    if status_path.is_file():
        for line in reversed(_read_tail(status_path, 128 * 1024)):
            if not line.strip():
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if candidate.get("method") == "fedavg" and candidate.get("variant") == "scalecl":
                return candidate
    return None


def _arm_config(arm_dir: Path, record: dict[str, Any] | None) -> dict[str, Any]:
    config_path: Path | None = None
    if record and record.get("config"):
        candidate = Path(str(record["config"]))
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.is_file():
            config_path = candidate
    if config_path is None and (arm_dir / "configs").is_dir():
        candidates = sorted((arm_dir / "configs").glob("*.yml"))
        if candidates:
            config_path = candidates[0]
    if config_path is None:
        return {}
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _extra_joint_weight(extra_args: list[Any], default: float) -> float:
    value = default
    for index, item in enumerate(extra_args):
        text = str(item)
        if text == "--loss-joint-weight" and index + 1 < len(extra_args):
            try:
                value = float(extra_args[index + 1])
            except (TypeError, ValueError):
                pass
        elif text.startswith("--loss-joint-weight="):
            try:
                value = float(text.split("=", 1)[1])
            except ValueError:
                pass
    return value


def _scale_profile(weights: Any, symmetric: bool) -> str:
    if weights is None:
        profile = "uniform"
    else:
        try:
            values = [float(w) for w in weights]
        except (TypeError, ValueError):
            values = []
        if (
            len(values) >= 5
            and all(abs(v - 1.0) < 1e-9 for v in values[:5])
            and all(abs(v) < 1e-9 for v in values[5:])
        ):
            profile = "short5"
        elif values:
            profile = ",".join(f"{v:g}" for v in values)
        else:
            profile = "custom"
    if symmetric:
        profile += "+sym"
    return profile


def _jointcl_arms_info(
    root: Path,
    queue_lines: list[str],
    script_lines: list[str],
) -> list[dict[str, Any]]:
    planned: list[str] = []
    planned_meta: dict[str, dict[str, Any]] = {}
    index = 0
    while index < len(script_lines):
        line = script_lines[index]
        match = re.match(r"\s*run_joint_(on|off)\s+(\S+)(.*)", line)
        if not match:
            index += 1
            continue
        mode, slug, tail = match.group(1), match.group(2), match.group(3)
        if slug not in planned:
            planned.append(slug)
        parts = [tail.rstrip().rstrip("\\")]
        while script_lines[index].rstrip().endswith("\\") and index + 1 < len(script_lines):
            index += 1
            parts.append(script_lines[index].rstrip().rstrip("\\"))
        try:
            tokens = shlex.split(" ".join(parts))
        except ValueError:
            tokens = []
        meta: dict[str, Any] = {"jointcl": mode == "on"}
        for token_index, token in enumerate(tokens):
            next_token = tokens[token_index + 1] if token_index + 1 < len(tokens) else None
            if token == "--scale-transfer-weight" and next_token is not None:
                try:
                    meta["weight"] = float(next_token)
                except ValueError:
                    pass
            elif token == "--scale-transfer-temperature" and next_token is not None:
                try:
                    meta["temperature"] = float(next_token)
                except ValueError:
                    pass
            elif token == "--scale-transfer-scale-weights" and next_token is not None:
                try:
                    meta["scale_weights"] = [
                        float(item) for item in next_token.split(",") if item.strip()
                    ]
                except ValueError:
                    pass
            elif token == "--scale-transfer-symmetric":
                meta["symmetric"] = True
            elif token == "--extra-arg=--loss-joint-weight" and next_token is not None:
                text = next_token
                if text.startswith("--extra-arg="):
                    text = text.split("=", 1)[1]
                try:
                    meta["joint_weight"] = float(text)
                except ValueError:
                    pass
        planned_meta[slug] = meta
        index += 1
    for line in queue_lines:
        if "] START " in line:
            slug = line.split("] START ", 1)[1].strip().split()[0]
            if slug and slug not in planned:
                planned.append(slug)
    if root.is_dir():
        for path in sorted(root.iterdir(), key=lambda item: item.name):
            if path.is_dir() and path.name not in planned:
                planned.append(path.name)

    arms: list[dict[str, Any]] = []
    for slug in planned:
        arm_dir = root / slug
        record = _arm_record(arm_dir)
        config = _arm_config(arm_dir, record)
        planned_arm = planned_meta.get(slug) or {}
        ablation = config.get("ablation") or {}
        jointcl = bool(
            ablation.get("UseJointCL", planned_arm.get("jointcl", slug.startswith("j_on")))
        )
        params = ((config.get("model") or {}).get("params")) or {}
        extra_args = list(record.get("extra_args") or []) if record else []
        has_effective_config = bool(config) or record is not None
        planned_joint_weight = float(planned_arm.get("joint_weight", 1.0))
        joint_weight = (
            _extra_joint_weight(
                extra_args,
                float(params.get("loss_joint_weight", planned_joint_weight)),
            )
            if has_effective_config
            else (planned_joint_weight if jointcl else None)
        )
        transfer = dict((record or {}).get("scale_transfer") or config.get("scale_transfer") or {})
        if not transfer and planned_arm:
            transfer = {
                "weight": planned_arm.get("weight"),
                "temperature": planned_arm.get("temperature"),
                "scale_weights": planned_arm.get("scale_weights"),
                "symmetric": bool(planned_arm.get("symmetric", False)),
            }
        if "weight" in transfer and "temperature" in transfer:
            scale_desc = (
                f"w={float(transfer['weight']):g}, T={float(transfer['temperature']):g}, "
                f"{_scale_profile(transfer.get('scale_weights'), bool(transfer.get('symmetric', False)))}"
            )
        else:
            scale_desc = "—"

        started = any(f"] START {slug}" in line for line in queue_lines)
        end_line = next(
            (line for line in reversed(queue_lines) if f"] END {slug} " in line),
            None,
        )
        if record and record.get("status") == "ok":
            status = "ok"
        elif record and record.get("status") == "fail":
            status = "failed"
        elif end_line is not None:
            status = "ok" if "rc=0" in end_line else "failed"
        elif started:
            status = "running"
        else:
            status = "pending"

        arms.append(
            {
                "slug": slug,
                "jointcl": jointcl,
                "jointcl_text": "on" if jointcl else "off",
                "joint_weight": joint_weight if jointcl else None,
                "jw_text": (
                    f"{joint_weight:g}" if jointcl and joint_weight is not None else "—"
                ),
                "scale_desc": scale_desc,
                "scale_transfer": transfer,
                "svm": (record or {}).get("svm_last10"),
                "ft1": (record or {}).get("ft1p_mean"),
                "ft5": (record or {}).get("ft5p_mean"),
                "status": status,
            }
        )
    return arms


def _tuning_info(dataset: str) -> dict[str, Any]:
    if dataset == "HAR":
        if HAR_JOINTCL_ROOT.is_dir():
            queue_lines = _read_tail(HAR_JOINTCL_QUEUE_LOG, 512 * 1024)
            script_lines = _read_tail(HAR_JOINTCL_QUEUE_SCRIPT, 512 * 1024)
            started = sum(1 for line in queue_lines if "] START " in line)
            ended = sum(1 for line in queue_lines if "] END " in line)
            arms = _jointcl_arms_info(HAR_JOINTCL_ROOT, queue_lines, script_lines)
            return {
                "status": "k10_tuning",
                "mode": "fedavg_jointcl_scalecl",
                "k10_arm_count": max(started, len(arms)),
                "k10_done_count": ended,
                "arms": arms,
                "baseline": _har_fedavg_baseline(),
            }
        refine_dir = TUNE_ROOT / dataset / "fedavg_scalecl_k10_refine1"
        fedavg_dir = TUNE_ROOT / dataset / "fedavg_scalecl_k10_screen"
        k10_dir = TUNE_ROOT / dataset / "k10_screen"
        if refine_dir.is_dir():
            lines = _read_tail(HAR_K10_QUEUE_LOG)
            started = sum(1 for line in lines if "] START " in line)
            ended = sum(1 for line in lines if "] END " in line)
            return {
                "status": "k10_tuning",
                "mode": "fedavg_scalecl_refine",
                "k10_arm_count": started,
                "k10_done_count": ended,
            }
        if fedavg_dir.is_dir():
            lines = _read_tail(HAR_K10_QUEUE_LOG)
            started = sum(1 for line in lines if "] START " in line)
            ended = sum(1 for line in lines if "] END " in line)
            return {
                "status": "k10_tuning",
                "mode": "fedavg_scalecl",
                "k10_arm_count": started,
                "k10_done_count": ended,
            }
        if k10_dir.is_dir():
            lines = _read_tail(HAR_K10_QUEUE_LOG)
            started = sum(1 for line in lines if "] START " in line)
            ended = sum(1 for line in lines if "] END " in line)
            return {
                "status": "k10_tuning",
                "mode": "fedcsl",
                "k10_arm_count": started,
                "k10_done_count": ended,
            }
    tune_dir = TUNE_ROOT / dataset
    summary = _load_json(tune_dir / "summary.json")
    selected = _load_json(tune_dir / "selected.json")
    if summary is None and selected is None:
        return {"status": "pending"}

    top = None
    ranking = (summary or {}).get("ranking") or []
    if isinstance(ranking, list) and ranking:
        top = ranking[0]
    selected_candidate = (selected or {}).get("candidate") if selected else None
    return {
        "status": "selected" if selected is not None else ("screened" if summary is not None else "running"),
        "summary": summary,
        "selected": selected,
        "top": top,
        "selected_candidate": selected_candidate,
    }


def _format_candidate(candidate: dict[str, Any]) -> str:
    weights = candidate.get("scale_weights")
    weight_text = "uniform" if weights is None else ",".join(f"{float(v):g}" for v in weights)
    return (
        f"weight={float(candidate.get('weight', 0.0)):g}, "
        f"temperature={float(candidate.get('temperature', 0.0)):g}, "
        f"symmetric={str(bool(candidate.get('symmetric', False))).lower()}, "
        f"scale_weights={weight_text}, "
        f"replace_existing={str(bool(candidate.get('replace_existing', True))).lower()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="append", default=[])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args()

    paths = [Path(p) for p in args.status] if args.status else [DEFAULT_STATUS, LEGACY_STATUS]
    latest = _load_latest(paths)
    dataset_names = list(DATASETS)
    for key in latest:
        if key[0] not in dataset_names:
            dataset_names.append(key[0])

    queue_state = _queue_state()
    active_trainer = _active_trainer()
    latest_log = _latest_training_log() if active_trainer is not None else None
    tuning = {
        dataset: _tuning_info(dataset) for dataset in ("HAR", "Epilepsy", "FaceDetection")
    }
    latest_completed = max(
        latest.values(),
        key=lambda record: str(record.get("ts") or ""),
        default=None,
    )

    lines = [
        "# ScaleCL transfer experiment progress",
        "",
        f"- Updated: {_now()}",
        "- Protocol: 10 methods × {baseline, +ScaleCL}; SVM accuracy and frozen-encoder 1%/5% linear-probe FT.",
        "- `+ScaleCL` disables joint/scale CL+KD switches and adds a per-scale global-teacher InfoNCE loss; no KD.",
        "- HAR tuning treats JointCL on/off (and `loss_joint_weight`) as tuning dimensions alongside ScaleCL; ACF/JointKD/ScaleKD stay off.",
        "",
        "## Live status",
        "",
        f"- Queue: {'running' if queue_state['alive'] else 'stopped'}"
        + (f" (PID {queue_state['pid']})" if queue_state["pid"] is not None else ""),
    ]
    if queue_state.get("phase"):
        lines.append(f"- Queue phase: {queue_state['phase']}")
    if active_trainer is not None:
        lines.append(
            f"- Active trainer: `{active_trainer.get('dataset')}` / `{active_trainer.get('algo')}` "
            f"(PID {active_trainer.get('pid')})"
        )
        if active_trainer.get("description"):
            lines.append(f"- Run description: `{active_trainer['description']}`")
    else:
        lines.append("- Active trainer: none")
    if latest_log is not None:
        log_path, progress_line, last_line = latest_log
        lines.append(f"- Latest training log: `{_relpath(log_path)}`")
        if progress_line:
            lines.append(f"- Current progress: `{progress_line}`")
        elif last_line:
            lines.append(f"- Latest log line: `{last_line}`")
    if latest_completed is not None:
        lines.append(
            f"- Last completed record: `{latest_completed.get('dataset')}` / "
            f"`{latest_completed.get('method')}` / `{latest_completed.get('variant')}` "
            f"— status={latest_completed.get('status')}"
            + (f", svm_last10={_fmt_acc(latest_completed.get('svm_last10'))}" if latest_completed.get("svm_last10") is not None else "")
            + (f", ft1={_fmt_acc(latest_completed.get('ft1p_mean'))}" if latest_completed.get("ft1p_mean") is not None else "")
            + (f", ft5={_fmt_acc(latest_completed.get('ft5p_mean'))}" if latest_completed.get("ft5p_mean") is not None else "")
            + (f", at {latest_completed.get('ts')}" if latest_completed.get("ts") else "")
        )

    lines.extend(["", "## Priority tuning", ""])
    for dataset in ("HAR", "Epilepsy", "FaceDetection"):
        info = tuning[dataset]
        lines.append(f"### {dataset}")
        lines.append("")
        if info["status"] == "pending":
            lines.append("- Status: pending (no tuning output yet)")
            lines.append("")
            continue
        if info["status"] == "k10_tuning":
            if info.get("mode") == "fedavg_jointcl_scalecl":
                arms = info.get("arms") or []
                completed = [arm for arm in arms if arm.get("status") == "ok" and arm.get("svm") is not None]
                lines.append(
                    f"- Status: running (JointCL on/off × ScaleCL joint search; K=10, R=20; "
                    f"synced FedAvg base; ACF/JointKD/ScaleKD off) — "
                    f"{info.get('k10_done_count', 0)}/{info.get('k10_arm_count', 0)} started arms completed"
                )
                lines.append(
                    "- Base: standard synced FedAvg SVM 0.9281 / FT1 0.7580 / FT5 0.8718; "
                    "existing JointCL-off reference `w010_t005_unif` 0.9304 / 0.7592 / 0.8746"
                )
                if completed:
                    best = max(
                        completed,
                        key=lambda arm: float(arm.get("svm") or 0.0)
                        + float(arm.get("ft1") or 0.0)
                        + float(arm.get("ft5") or 0.0),
                    )
                    lines.append(
                        f"- Best completed arm: `{best['slug']}` — SVM {_fmt_acc(best.get('svm'))}, "
                        f"FT1 {_fmt_acc(best.get('ft1'))}, FT5 {_fmt_acc(best.get('ft5'))}"
                    )
                else:
                    lines.append("- Completed arms: none yet")
                lines.append(
                    "- Search: JointCL on vs off, scale weight 0.05/0.10/0.20, T=0.05/0.10, "
                    "uniform vs short5, and JointCL weight 0.2/0.5/1.0/2.0"
                )
                lines.append("- Details: `result/scale_transfer_tuning/HAR/fedavg_jointcl_scalecl_k10_screen/`")
                lines.append("")
                lines.extend(
                    [
                        "| Arm | JointCL | ScaleCL | jw | SVM | FT1 | FT5 | Δ vs FedAvg (SVM / FT1 / FT5) | Status |",
                        "|---|---|---|---:|---:|---:|---:|---|---|",
                    ]
                )
                baseline = info.get("baseline") or {}
                for arm in arms:
                    dsvm = _delta(arm.get("svm"), baseline.get("svm_last10"))
                    dft1 = _delta(arm.get("ft1"), baseline.get("ft1p_mean"))
                    dft5 = _delta(arm.get("ft5"), baseline.get("ft5p_mean"))
                    delta_text = (
                        f"{_fmt_delta(dsvm)} / {_fmt_delta(dft1)} / {_fmt_delta(dft5)}"
                        if arm.get("status") == "ok"
                        else "—"
                    )
                    lines.append(
                        f"| `{arm['slug']}` | {arm['jointcl_text']} | {arm.get('scale_desc') or '—'} | "
                        f"{arm.get('jw_text', '—')} | {_fmt_acc(arm.get('svm'))} | {_fmt_acc(arm.get('ft1'))} | "
                        f"{_fmt_acc(arm.get('ft5'))} | {delta_text} | {arm['status']} |"
                    )
                lines.append("")
            elif info.get("mode") == "fedavg_scalecl_refine":
                lines.append(
                    f"- Status: running (refine round 2; K=10, R=20, FedAvg setting + ScaleCL; ACF=off, ScaleKD=off) — "
                    f"{info.get('k10_done_count', 0)}/{info.get('k10_arm_count', 0)} started arms completed"
                )
                lines.append(
                    "- Base: standard synced FedAvg SVM 0.9281 / FT1 0.7580 / FT5 0.8718; "
                    "round-1 best `w010_t005_unif` 0.9304 / 0.7592 / 0.8746"
                )
                lines.append(
                    "- Refinement: T=0.05 w=0.05/0.10/0.15/0.20 uniform; "
                    "w=0.10 T=0.02/0.03; short5 T=0.05 w=0.05/0.10/0.20; symmetric T=0.05"
                )
                lines.append("- Details: `result/scale_transfer_tuning/HAR/fedavg_scalecl_k10_refine1/`")
            elif info.get("mode") == "fedavg_scalecl":
                lines.append(
                    f"- Status: running (K=10, R=20, FedAvg setting + ScaleCL; ACF=off, ScaleKD=off) — "
                    f"{info.get('k10_done_count', 0)}/{info.get('k10_arm_count', 0)} started arms completed"
                )
                lines.append(
                    "- Base: `config/configAVG.yml` + `--sync-global-each-round`; "
                    "standard FedAvg reference SVM 0.9281 / FT1 0.7580 / FT5 0.8718"
                )
                lines.append(
                    "- Candidates: uniform w=0.02/0.05/0.10, T=0.10/0.05; "
                    "short5 w=0.05/0.10/0.20; symmetric; no-full-norm"
                )
                lines.append("- Details: `result/scale_transfer_tuning/HAR/fedavg_scalecl_k10_screen/`")
            else:
                lines.append(
                    f"- Status: running (K=10, R=20, FT 1%/5%, 20 seeds) — "
                    f"{info.get('k10_done_count', 0)}/{info.get('k10_arm_count', 0)} started arms completed"
                )
                lines.append(
                    "- Arms: FedAvg baseline; FedCSL baseline; FedCSL+ScaleCL "
                    "(`replace_existing`, w=0.02/0.05/0.10); FedCSL+ScaleCL+JointCL "
                    "(`coexist`, w=0.02/0.05/0.10/0.20)"
                )
                lines.append("- Details: `result/scale_transfer_tuning/HAR/k10_screen/`")
            lines.append("")
            continue
        summary = info.get("summary") or {}
        top = info.get("top")
        lines.append(f"- Status: {info['status']}")
        if summary.get("updated_at") or summary.get("generated_at"):
            lines.append(
                f"- Ranking updated: {summary.get('updated_at') or summary.get('generated_at')} "
                f"(stage={summary.get('stage', 'unknown')})"
            )
        if isinstance(top, dict):
            lines.append(
                f"- Best screen candidate: `{top.get('candidate_slug')}` "
                f"— complete {top.get('complete')}/{top.get('expected')}, "
                f"SVM W/L/net {top.get('wins_svm')}/{top.get('losses_svm')}/{top.get('net_wins_svm')}, "
                f"mean ΔSVM {_fmt(top.get('mean_delta_svm'), signed=True)}, "
                f"mean ΔFT5 {_fmt(top.get('mean_delta_ft5'), signed=True)}, "
                f"mean ΔFT1 {_fmt(top.get('mean_delta_ft1'), signed=True)}"
            )
        selected_candidate = info.get("selected_candidate")
        if isinstance(selected_candidate, dict):
            lines.append(
                f"- Selected config: `{selected_candidate.get('slug')}` "
                f"({_format_candidate(selected_candidate)})"
            )
        lines.append(f"- Details: `{_relpath(TUNE_ROOT / dataset / 'summary.md')}`")
        lines.append("")

    lines.extend([
        "## Completion",
        "",
        "| Dataset | K | Rounds | Completed | Total | Status |",
        "|---|---:|---:|---:|---:|---|",
    ])
    payload: dict[str, Any] = {
        "updated_at": _now(),
        "live": {
            "queue": queue_state,
            "active_trainer": active_trainer,
            "latest_log": _relpath(latest_log[0]) if latest_log is not None else None,
        },
        "tuning": tuning,
        "datasets": {},
    }
    for dataset in dataset_names:
        records = [r for k, r in latest.items() if k[0] == dataset]
        protocols = {(r.get("k"), r.get("rounds")) for r in records}
        k_value = records[-1].get("k") if records else None
        rounds_value = records[-1].get("rounds") if records else None
        ok_count = sum(1 for r in records if r.get("status") == "ok")
        total = len(METHODS) * len(VARIANTS)
        if not records:
            status = "pending"
        elif ok_count >= total:
            status = "done"
        elif any(r.get("status") == "fail" for r in records):
            status = "failed"
        else:
            status = "running"
        k_text = ",".join(str(v) for v in sorted({int(x[0]) for x in protocols if x[0] is not None}))
        display_k = k_text or k_value
        display_rounds = rounds_value
        display_status = status
        if (
            dataset == "HAR"
            and not records
            and (
                (TUNE_ROOT / dataset / "fedavg_scalecl_k10_screen").is_dir()
                or (TUNE_ROOT / dataset / "k10_screen").is_dir()
            )
        ):
            display_k = "10"
            display_rounds = 20
            display_status = "tuning (K=10)"
        lines.append(
            f"| {dataset} | {display_k} | {display_rounds} | {ok_count} | {total} | {display_status} |"
        )
        payload["datasets"][dataset] = {
            "k": k_value,
            "rounds": rounds_value,
            "completed": ok_count,
            "total": total,
            "records": {
                r.get("method"): r.get("variant")
                for r in records
                if r.get("method") and r.get("variant")
            },
        }

    lines.append("")
    for dataset in dataset_names:
        records = [r for k, r in latest.items() if k[0] == dataset]
        if not records:
            continue
        k_values = sorted({r.get("k") for r in records if r.get("k") is not None})
        rounds_values = sorted({r.get("rounds") for r in records if r.get("rounds") is not None})
        lines.extend(
            [
                f"## {dataset}",
                "",
                f"K={','.join(map(str, k_values))}, rounds={','.join(map(str, rounds_values))}",
                "",
                "| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        by_method: dict[str, dict[str, dict[str, Any]]] = {}
        for record in records:
            method = record.get("method")
            variant = record.get("variant")
            if method and variant:
                by_method.setdefault(method, {})[variant] = record
        for method in METHODS:
            pair = by_method.get(method, {})
            baseline = pair.get("baseline") or {}
            scalecl = pair.get("scalecl") or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        method,
                        _fmt_acc(baseline.get("svm_last10")),
                        _fmt_acc(scalecl.get("svm_last10")),
                        _fmt_delta(_delta(scalecl.get("svm_last10"), baseline.get("svm_last10"))),
                        _fmt_ft(baseline.get("ft1p_mean"), baseline.get("ft1p_std")),
                        _fmt_ft(scalecl.get("ft1p_mean"), scalecl.get("ft1p_std")),
                        _fmt_delta(_delta(scalecl.get("ft1p_mean"), baseline.get("ft1p_mean"))),
                        _fmt_ft(baseline.get("ft5p_mean"), baseline.get("ft5p_std")),
                        _fmt_ft(scalecl.get("ft5p_mean"), scalecl.get("ft5p_std")),
                        _fmt_delta(_delta(scalecl.get("ft5p_mean"), baseline.get("ft5p_mean"))),
                    ]
                )
                + " |"
            )
        lines.append("")

    out = Path(args.out)
    text = "\n".join(lines) + "\n"
    master_text = text
    if MASTER_MD.is_file():
        existing = MASTER_MD.read_text(encoding="utf-8", errors="replace")
        master_text = _preserve_marked_blocks(existing, text)
    out_text = master_text if out.resolve() == MASTER_MD.resolve() else text
    _atomic_write_text(out, out_text)
    _atomic_write_text(
        Path(args.json_out),
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    if out.resolve() != MASTER_MD.resolve():
        _atomic_write_text(MASTER_MD, master_text)
    print(f"wrote {out} and {MASTER_MD}")


if __name__ == "__main__":
    main()
