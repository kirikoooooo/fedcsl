#!/usr/bin/env python3
"""Build live markdown progress for the new-dataset FedCSL queue."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROGRESS_JSON = ROOT / "result" / "scale_transfer_new_datasets" / "progress.json"
OUT_MD = ROOT / "data" / "scale_transfer_new_datasets_progress.md"
DOCS_MD = ROOT / "docs" / "scale_transfer_new_datasets_progress.md"
ALL_MD = ROOT / "data" / "scale_loss_transfer_all.md"
WATCH_PID = ROOT / "task_logs" / "scale_transfer_new_datasets" / "watcher.pid"
WATCH_LOG = ROOT / "task_logs" / "scale_transfer_new_datasets" / "watcher.log"
QUEUE_PID = ROOT / "task_logs" / "scale_transfer_new_datasets" / "queue.pid"
MARKER_START = "<!-- NEW_DATASET_QUEUE_START -->"
MARKER_END = "<!-- NEW_DATASET_QUEUE_END -->"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_progress() -> dict[str, Any]:
    if not PROGRESS_JSON.is_file():
        return {}
    try:
        payload = json.loads(PROGRESS_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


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
            or "testACC:" in text
            or "[ft-sampling]" in text
            or (" ± " in text and "|" in text)
        ):
            return text[:500]
    return None


def _active_trainer() -> dict[str, Any] | None:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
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
            "config": arg("--config"),
            "log": str(log_path) if log_path else None,
            "last_line": last_line,
        }
    return None


def _legacy_watcher_alive() -> bool:
    self_pid = os.getpid()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid == self_pid:
            continue
        if "watch_scale_transfer_summary.py" in _cmdline(pid):
            return True
    return False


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


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _fmt(value: Any, signed: bool = False, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):+.{digits}f}" if signed else f"{float(value):.{digits}f}"


def _step_text(steps: dict[str, Any], key: str) -> str:
    return str(steps.get(key) or "pending")


def _overview_rows(progress: dict[str, Any]) -> list[dict[str, Any]]:
    datasets = progress.get("datasets") or {}
    rows = []
    for name, item in sorted(
        datasets.items(), key=lambda pair: int((pair[1] or {}).get("order") or 999)
    ):
        steps = item.get("steps") or {}
        best = item.get("best") or {}
        metrics = best.get("metrics") or {}
        validation = item.get("validation") or {}
        prune = item.get("prune") or {}
        prune_full = prune.get("fedcsl_full") or {}
        prune_r50 = prune.get("sax_spread_r50") or {}
        rows.append(
            {
                "order": item.get("order"),
                "dataset": name,
                "status": item.get("status") or "pending",
                "exp1": _step_text(steps, "paper_exp1"),
                "prune": _step_text(steps, "paper_prune"),
                "tuning": f"{_step_text(steps, 'tuning_screen')}/{_step_text(steps, 'tuning_refine')}",
                "best": best.get("slug") or "—",
                "ft1": metrics.get("ft1"),
                "d_ft1": metrics.get("delta_ft1"),
                "ft5": metrics.get("ft5"),
                "d_ft5": metrics.get("delta_ft5"),
                "ft100": metrics.get("ft100"),
                "d_ft100": metrics.get("delta_ft100"),
                "advantage": validation.get("advantage_status") or "pending",
                "prune_full_ft1": prune_full.get("ft1"),
                "prune_r50_ft1": prune_r50.get("ft1"),
                "prune_full_ft100": prune_full.get("ft100"),
                "prune_r50_ft100": prune_r50.get("ft100"),
            }
        )
    return rows


def _render_markdown(progress: dict[str, Any], trainer: dict[str, Any] | None) -> str:
    queue = progress.get("queue") or {}
    rows = _overview_rows(progress)
    lines = [
        "# 新数据集论文实验与 FedCSL 调优进度",
        "",
        f"- 更新时间：{_now()}",
        f"- 队列 PID：{queue.get('pid')}；状态：`{queue.get('status')}`；阶段：{queue.get('phase')}",
    ]
    if queue.get("waiting_for"):
        lines.append(f"- 等待中的前序任务：{queue.get('waiting_for')}")
    if trainer:
        lines.append(
            "- 当前训练器："
            f"PID {trainer.get('pid')} / dataset={trainer.get('dataset')} / "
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
            "## 数据集总览",
            "",
            "| # | Dataset | 状态 | Exp1 | Prune | Tuning | Best candidate | FT1 | ΔFT1 | FT5 | ΔFT5 | FT100 | ΔFT100 | 优势确认 |",
            "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['order']} | {row['dataset']} | {row['status']} | {row['exp1']} | "
            f"{row['prune']} | {row['tuning']} | `{row['best']}` | "
            f"{_fmt(row['ft1'])} | {_fmt(row['d_ft1'], True)} | "
            f"{_fmt(row['ft5'])} | {_fmt(row['d_ft5'], True)} | "
            f"{_fmt(row['ft100'])} | {_fmt(row['d_ft100'], True)} | {row['advantage']} |"
        )

    lines.extend(
        [
            "",
            "## 剪枝结果（FedCSL full vs ρ=0.50）",
            "",
            "| Dataset | Full FT1 | ρ=0.50 FT1 | Full FT100 | ρ=0.50 FT100 | Prune 状态 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['prune_full_ft1'])} | {_fmt(row['prune_r50_ft1'])} | "
            f"{_fmt(row['prune_full_ft100'])} | {_fmt(row['prune_r50_ft100'])} | {row['prune']} |"
        )

    datasets = progress.get("datasets") or {}
    for name, item in sorted(
        datasets.items(), key=lambda pair: int((pair[1] or {}).get("order") or 999)
    ):
        best = item.get("best") or {}
        params = best.get("params") or {}
        metrics = best.get("metrics") or {}
        validation = item.get("validation") or {}
        notes = item.get("notes") or []
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                f"- 状态：`{item.get('status')}`",
                f"- 步骤：`{json.dumps(item.get('steps') or {}, ensure_ascii=False)}`",
            ]
        )
        if best:
            lines.append(
                f"- 最佳配置：`{best.get('slug')}`（{best.get('kind')}），参数={json.dumps(params, ensure_ascii=False)}"
            )
            lines.append(
                f"- 种子 42：FT1={_fmt(metrics.get('ft1'))} (Δ{_fmt(metrics.get('delta_ft1'), True)})，"
                f"FT5={_fmt(metrics.get('ft5'))} (Δ{_fmt(metrics.get('delta_ft5'), True)})，"
                f"FT100={_fmt(metrics.get('ft100'))} (Δ{_fmt(metrics.get('delta_ft100'), True)})"
            )
        if validation:
            mean = validation.get("mean") or {}
            lines.append(
                f"- 多 seed（{len(validation.get('seeds') or [])}）：优势={validation.get('advantage_status')}，"
                f"mean ΔFT1={_fmt(mean.get('delta_ft1'), True)}，"
                f"mean ΔFT5={_fmt(mean.get('delta_ft5'), True)}，"
                f"mean ΔFT100={_fmt(mean.get('delta_ft100'), True)}"
            )
        if notes:
            for note in notes:
                lines.append(f"- 备注：{note}")
        lines.append(f"- 明细：`result/scale_transfer_new_datasets/{name}/summary.md`")
        lines.append(f"- 调优明细：`result/scale_transfer_new_datasets/{name}/tuning_summary.md`")
        lines.append(f"- 剪枝明细：`result/prune_acc_new_datasets/{name}/summary.md`")
        lines.append(f"- Exp1 明细：`data/scalecl_transfer_{name}.md`")

    lines.extend(
        [
            "",
            "## 文件位置",
            "",
            "- 队列日志：`task_logs/scale_transfer_new_datasets/queue.log`",
            "- 进度 JSON：`result/scale_transfer_new_datasets/progress.json`",
            "- 本进度文件：`data/scale_transfer_new_datasets_progress.md`",
            "- 总表镜像：`data/scale_loss_transfer_all.md`",
            "",
        ]
    )
    return "\n".join(lines)


def _mirror_all_summary(progress: dict[str, Any], trainer: dict[str, Any] | None) -> None:
    if _legacy_watcher_alive():
        return
    rows = _overview_rows(progress)
    queue = progress.get("queue") or {}
    section = [
        MARKER_START,
        "## 新数据集长任务（FingerMovements → ArticularyWordRecognition → SelfRegulationSCP2）",
        "",
        f"- 更新时间：{_now()}",
        f"- 队列状态：`{queue.get('status')}` / {queue.get('phase')}",
        "- 完整实时进度：`data/scale_transfer_new_datasets_progress.md`",
    ]
    if trainer:
        section.append(
            f"- 当前训练器：{trainer.get('dataset')} / {trainer.get('algo')} / `{trainer.get('description')}`"
        )
        if trainer.get("last_line"):
            section.append(f"- 最新日志：`{trainer.get('last_line')}`")
    section.extend(
        [
            "",
            "| Dataset | 状态 | Exp1 | Prune | Best | FT1 | ΔFT1 | FT5 | ΔFT5 | FT100 | ΔFT100 | 优势确认 |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        section.append(
            f"| {row['dataset']} | {row['status']} | {row['exp1']} | {row['prune']} | "
            f"`{row['best']}` | {_fmt(row['ft1'])} | {_fmt(row['d_ft1'], True)} | "
            f"{_fmt(row['ft5'])} | {_fmt(row['d_ft5'], True)} | {_fmt(row['ft100'])} | "
            f"{_fmt(row['d_ft100'], True)} | {row['advantage']} |"
        )
    section.append(MARKER_END)
    section_text = "\n".join(section)
    existing = ALL_MD.read_text(encoding="utf-8") if ALL_MD.is_file() else ""
    if MARKER_START in existing and MARKER_END in existing:
        start = existing.index(MARKER_START)
        end = existing.index(MARKER_END, start) + len(MARKER_END)
        updated = existing[:start].rstrip() + "\n\n" + section_text
        tail = existing[end:].lstrip()
        if tail:
            updated += "\n\n" + tail
        updated += "\n"
    else:
        updated = existing.rstrip() + ("\n\n" if existing.strip() else "") + section_text + "\n"
    _atomic_write(ALL_MD, updated)


def _build_once() -> None:
    progress = _load_progress()
    trainer = _active_trainer()
    markdown = _render_markdown(progress, trainer)
    _atomic_write(OUT_MD, markdown)
    _atomic_write(DOCS_MD, markdown)
    _mirror_all_summary(progress, trainer)


def _log(message: str) -> None:
    WATCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with WATCH_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[{_now()}] {message}\n")


def _queue_alive() -> bool:
    progress = _load_progress()
    pid = (progress.get("queue") or {}).get("pid")
    if isinstance(pid, int) and _pid_alive(pid):
        return True
    return _pid_alive(_read_pid(QUEUE_PID))


def _other_watcher_alive() -> bool:
    pid = _read_pid(WATCH_PID)
    if pid is None or pid == os.getpid():
        return False
    return _pid_alive(pid) and "build_new_dataset_queue_summary.py" in _cmdline(pid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=10.0)
    args = parser.parse_args()
    if not args.watch or args.once:
        _build_once()
        return 0
    if _other_watcher_alive():
        _log("another watcher is already running; exiting")
        return 0
    WATCH_PID.parent.mkdir(parents=True, exist_ok=True)
    WATCH_PID.write_text(f"{os.getpid()}\n", encoding="utf-8")
    _log(f"watcher started pid={os.getpid()} interval={args.interval}s")
    try:
        while True:
            _build_once()
            if not _queue_alive():
                progress = _load_progress()
                status = (progress.get("queue") or {}).get("status")
                if status in {"done", "failed"}:
                    break
            time.sleep(max(1.0, float(args.interval)))
    finally:
        if _read_pid(WATCH_PID) == os.getpid():
            try:
                WATCH_PID.unlink()
            except OSError:
                pass
        _log(f"watcher stopped pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
