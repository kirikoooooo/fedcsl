"""FedCSL Dashboard — 独立的轻量 FastAPI 控制台。

设计原则：
  * 只读项目根与 ``config/``、``scripts/`` 目录；写文件范围仅限 ``config/*.yml``
    与 ``dashboard/logs/*.log``、``dashboard/runs.json``，不会动其他代码。
  * 所有路径做了目录穿越防御（必须位于 ``PROJECT_ROOT`` 之内）。
  * 无数据库，使用 ``runs.json`` 以 JSON 记录任务元数据。
"""

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
LOGS_DIR = DASHBOARD_DIR / "logs"
RUNS_FILE = DASHBOARD_DIR / "runs.json"
STATIC_DIR = DASHBOARD_DIR / "static"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint"

# 进程内数据加载（SAX discover → dataset_utils）用相对路径 './Multivariate_ts'，
# 必须把工作目录固定到项目根，否则从 dashboard/ 目录启动会找不到数据。
os.chdir(str(PROJECT_ROOT))

LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
_runs_lock = threading.Lock()


def _safe_under(root: Path, target: Path) -> Path:
    """确保 ``target`` 解析后位于 ``root`` 之下，否则抛 404。"""
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="invalid path")
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="path escapes project root")
    return resolved


def _load_runs() -> List[Dict[str, Any]]:
    with _runs_lock:
        if not RUNS_FILE.exists():
            return []
        try:
            return json.loads(RUNS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []


def _save_runs(runs: List[Dict[str, Any]]) -> None:
    with _runs_lock:
        RUNS_FILE.write_text(
            json.dumps(runs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _pid_alive(pid: int) -> bool:
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _terminate_tree(pid: int, pgid: Optional[int] = None, force: bool = False) -> None:
    """跨平台终止进程树。

    POSIX 下优先 killpg（整组）；Windows 没有 getpgid/killpg，
    改用 psutil 递归终止子进程 + 父进程。
    """
    if pgid and hasattr(os, "killpg"):
        try:
            os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            raise
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    procs = children + [parent]
    for p in procs:
        try:
            p.kill() if force else p.terminate()
        except psutil.NoSuchProcess:
            pass
    if not force:
        _, alive = psutil.wait_procs(procs, timeout=5)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass


def _refresh_run_status(run: Dict[str, Any]) -> Dict[str, Any]:
    """根据 pid 是否存活更新 run 的 status 字段（in-place）。"""
    if run.get("status") == "running":
        pid = run.get("pid")
        if pid and not _pid_alive(pid):
            run["status"] = "exited"
            run["ended_at"] = run.get("ended_at") or time.time()
    return run


# ---------------------------------------------------------------------------
# nvidia-smi 解析
# ---------------------------------------------------------------------------
def _run_nvidia_smi(fields: str, *, mode: str = "gpu") -> Optional[List[List[str]]]:
    """``mode``: ``"gpu"`` -> --query-gpu, ``"apps"`` -> --query-compute-apps。"""
    flag = "--query-gpu" if mode == "gpu" else "--query-compute-apps"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"{flag}={fields}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return [
        [c.strip() for c in line.split(",")]
        for line in out.strip().splitlines()
        if line.strip()
    ]


def gpu_snapshot() -> Dict[str, Any]:
    gpus_raw = _run_nvidia_smi(
        "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
    )
    procs_raw = _run_nvidia_smi(
        "gpu_uuid,pid,process_name,used_memory", mode="apps"
    )
    if gpus_raw is None:
        return {"available": False, "gpus": []}

    uuid_map_raw = _run_nvidia_smi("index,uuid")
    index_by_uuid: Dict[str, int] = {}
    if uuid_map_raw:
        for row in uuid_map_raw:
            if len(row) >= 2:
                try:
                    index_by_uuid[row[1]] = int(row[0])
                except ValueError:
                    pass

    procs_by_idx: Dict[int, List[Dict[str, Any]]] = {}
    if procs_raw:
        for row in procs_raw:
            if len(row) < 4:
                continue
            gpu_uuid, pid, pname, mem = row
            idx = index_by_uuid.get(gpu_uuid)
            if idx is None:
                continue
            try:
                pid_int = int(pid)
                mem_mb = int(mem.split()[0]) if mem else 0
            except ValueError:
                continue
            user = "?"
            try:
                user = psutil.Process(pid_int).username()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            procs_by_idx.setdefault(idx, []).append(
                {"pid": pid_int, "name": pname, "mem_mb": mem_mb, "user": user}
            )

    gpus: List[Dict[str, Any]] = []
    for row in gpus_raw:
        if len(row) < 6:
            continue
        try:
            idx = int(row[0])
            util = int(row[2])
            mem_used = int(row[3])
            mem_total = int(row[4])
            temp = int(row[5])
        except ValueError:
            continue
        gpus.append(
            {
                "index": idx,
                "name": row[1],
                "utilization": util,
                "memory_used_mb": mem_used,
                "memory_total_mb": mem_total,
                "temperature_c": temp,
                "processes": procs_by_idx.get(idx, []),
            }
        )

    return {"available": True, "gpus": gpus}


# ---------------------------------------------------------------------------
# 脚本扫描
# ---------------------------------------------------------------------------
_DESC_RE = re.compile(r"^\s*#\s?(.*)$")


def _extract_script_doc(path: Path, max_lines: int = 30) -> str:
    """抽取脚本首部连续注释块作为说明（跳过 shebang）。"""
    lines: List[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for i, raw in enumerate(f):
                if i == 0 and raw.startswith("#!"):
                    continue
                m = _DESC_RE.match(raw)
                if not m:
                    if lines:
                        break
                    if raw.strip() == "":
                        continue
                    break
                lines.append(m.group(1).rstrip())
                if len(lines) >= max_lines:
                    break
    except OSError:
        return ""
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def list_scripts() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    patterns = [
        (SCRIPTS_DIR, "**/*.sh"),
        (PROJECT_ROOT, "*.py"),
    ]
    allowed_root_py = {"run_tasks.py", "generate_tasks.py"}
    for root, pat in patterns:
        if not root.exists():
            continue
        for p in sorted(root.glob(pat)):
            if p.suffix == ".py" and p.name not in allowed_root_py:
                continue
            if p.name.startswith("_") and p.suffix == ".sh":
                continue  # 跳过 _common.sh 等仅被 source 的脚本
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            # dashboard 里不再暴露按 alpha 拆开的 har_baselines 批量脚本；
            # 改为展示单算法脚本，并在前端弹窗里提供固定 alpha 选项。
            if rel.startswith("scripts/har_baselines/") and p.name != "run_all.sh":
                continue
            result.append(
                {
                    "path": rel,
                    "name": p.name,
                    "kind": "shell" if p.suffix == ".sh" else "python",
                    "description": _extract_script_doc(p),
                    "size": p.stat().st_size,
                }
            )
    return result


# ---------------------------------------------------------------------------
# Config 扫描
# ---------------------------------------------------------------------------
def list_configs() -> List[Dict[str, Any]]:
    if not CONFIG_DIR.exists():
        return []
    return [
        {"name": p.name, "size": p.stat().st_size}
        for p in sorted(CONFIG_DIR.glob("*.yml"))
    ]


def read_config(name: str) -> str:
    if "/" in name or "\\" in name:
        raise HTTPException(400, "invalid config name")
    target = _safe_under(CONFIG_DIR, CONFIG_DIR / name)
    if not target.exists():
        raise HTTPException(404, "config not found")
    return target.read_text(encoding="utf-8")


def write_config(name: str, content: str) -> None:
    if "/" in name or "\\" in name or not name.endswith(".yml"):
        raise HTTPException(400, "invalid config name")
    try:
        yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise HTTPException(400, f"invalid yaml: {e}")
    target = _safe_under(CONFIG_DIR, CONFIG_DIR / name)
    target.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# 训练日志浏览：扫描 dashboard/logs/ 下的过程日志
# ---------------------------------------------------------------------------
_LOG_SUFFIXES = {".log", ".txt", ".out"}
_WEIGHT_SUFFIXES = {".pt", ".pth"}
_ROUND_TIMING_RE = re.compile(
    r"^\[round\s+(?P<round>\d+)\]\s+timing\s+"
    r"train=(?P<train>[0-9.]+)s\s+"
    r"distribution=(?P<distribution>[0-9.]+)s\s+"
    r"agg=(?P<agg>[0-9.]+)s\s+"
    r"eval=(?P<eval>[0-9.]+)s\s+"
    r"total=(?P<total>[0-9.]+)s$"
)
_RESUME_CKPT_RE = re.compile(r"checkpoint saved → (?P<path>\S+\.pt)")


def _project_rel_from_path_text(path_text: str) -> Optional[str]:
    raw = (path_text or "").strip()
    if not raw:
        return None
    target = Path(raw)
    if not target.is_absolute():
        target = (PROJECT_ROOT / target).resolve()
    else:
        target = target.resolve()
    try:
        return target.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return None


def _run_project_log_rel(run: Dict[str, Any]) -> Optional[str]:
    rel = run.get("log")
    if not rel:
        return None
    rel = str(rel).replace("\\", "/").lstrip("/")
    if rel.startswith("dashboard/"):
        return rel
    return f"dashboard/{rel}"


def _extract_resume_ckpt_from_text(text: str) -> Optional[str]:
    last_rel = None
    for match in _RESUME_CKPT_RE.finditer(text or ""):
        rel = _project_rel_from_path_text(match.group("path"))
        if rel:
            last_rel = rel
    return last_rel


def _annotate_run_resume(run: Dict[str, Any]) -> Dict[str, Any]:
    annotated = dict(run)
    project_log_rel = _run_project_log_rel(annotated)
    resume_rel = None
    if project_log_rel:
        try:
            resume_rel = _extract_resume_ckpt_from_text(
                tail_result_log(project_log_rel, tail=8000)
            )
        except HTTPException:
            resume_rel = None
    resume_abs = (PROJECT_ROOT / resume_rel) if resume_rel else None
    annotated["resume_ckpt"] = resume_rel
    annotated["resume_available"] = bool(
        resume_abs is not None and resume_abs.exists() and resume_abs.is_file()
    )
    return annotated


def list_result_logs() -> List[Dict[str, Any]]:
    """扫描 ``dashboard/logs/`` 下的训练过程日志，按 mtime 倒排。"""
    roots = [LOGS_DIR]
    runs = {_run_project_log_rel(r): _annotate_run_resume(r) for r in _load_runs()}
    files: List[Dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in _LOG_SUFFIXES:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            try:
                rel = p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError:
                rel = p.as_posix()
            run = runs.get(rel)
            files.append({
                "path": rel,
                "size": int(st.st_size),
                "mtime": float(st.st_mtime),
                "group": "dashboard",
                "run_id": run.get("id") if run else None,
                "script": run.get("script") if run else None,
                "status": run.get("status") if run else None,
                "started_at": run.get("started_at") if run else None,
                "resume_available": run.get("resume_available") if run else False,
            })
    files.sort(key=lambda x: x["mtime"], reverse=True)
    return files


def tail_result_log(rel_path: str, tail: int = 800) -> str:
    """按项目根相对路径读取过程日志 tail。安全校验限制在 ``dashboard/logs/`` 下。"""
    abs_path = _safe_under(PROJECT_ROOT, PROJECT_ROOT / rel_path)
    try:
        abs_path.resolve().relative_to(LOGS_DIR.resolve())
    except ValueError:
        raise HTTPException(400, "only dashboard/logs/ logs are allowed")
    if abs_path.suffix.lower() not in _LOG_SUFFIXES:
        raise HTTPException(400, "not a log/txt file")
    if not abs_path.exists():
        raise HTTPException(404, "log not found")
    with abs_path.open("rb") as f:
        try:
            f.seek(0, 2)
            size = f.tell()
            block = 64 * 1024
            data = b""
            while size > 0 and data.count(b"\n") <= tail:
                read_size = min(block, size)
                size -= read_size
                f.seek(size)
                data = f.read(read_size) + data
        except OSError:
            f.seek(0)
            data = f.read()
    text = _smart_decode(data)
    return "\n".join(text.splitlines()[-tail:])


def parse_round_timings_from_text(text: str) -> List[Dict[str, Any]]:
    timings: List[Dict[str, Any]] = []
    for line in text.splitlines():
        m = _ROUND_TIMING_RE.match(line.strip())
        if not m:
            continue
        timings.append(
            {
                "round": int(m.group("round")),
                "train_sec": float(m.group("train")),
                "distribution_sec": float(m.group("distribution")),
                "agg_sec": float(m.group("agg")),
                "eval_sec": float(m.group("eval")),
                "total_sec": float(m.group("total")),
            }
        )
    return timings


def parse_result_log_timings(rel_path: str, tail: int = 5000) -> List[Dict[str, Any]]:
    return parse_round_timings_from_text(tail_result_log(rel_path, tail=tail))


def parse_run_log_timings(run_id: str, tail: int = 5000) -> List[Dict[str, Any]]:
    return parse_round_timings_from_text(tail_log(run_id, tail=tail))


def list_weights() -> List[Dict[str, Any]]:
    if not CHECKPOINT_DIR.exists():
        return []
    files: List[Dict[str, Any]] = []
    for p in CHECKPOINT_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in _WEIGHT_SUFFIXES:
            continue
        try:
            st = p.stat()
            rel = p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except (OSError, ValueError):
            continue
        kind = "resume" if rel.startswith("checkpoint/resume/") else "model"
        group = "resume" if kind == "resume" else rel.split("/")[1] if "/" in rel else "checkpoint"
        files.append(
            {
                "path": rel,
                "size": int(st.st_size),
                "mtime": float(st.st_mtime),
                "kind": kind,
                "group": group,
            }
        )
    files.sort(key=lambda x: x["mtime"], reverse=True)
    return files


def delete_weight(rel_path: str) -> Dict[str, Any]:
    abs_path = _safe_under(PROJECT_ROOT, PROJECT_ROOT / rel_path)
    try:
        abs_path.resolve().relative_to(CHECKPOINT_DIR.resolve())
    except ValueError:
        raise HTTPException(400, "only checkpoint weights can be deleted")
    if abs_path.suffix.lower() not in _WEIGHT_SUFFIXES:
        raise HTTPException(400, "not a weight file")
    if not abs_path.exists():
        raise HTTPException(404, "weight not found")
    try:
        abs_path.unlink()
    except OSError as e:
        raise HTTPException(500, f"delete failed: {e}")
    return {"ok": True, "path": rel_path}


# ---------------------------------------------------------------------------
# Run 管理
# ---------------------------------------------------------------------------
class LaunchRequest(BaseModel):
    script: str = Field(..., description="相对项目根的脚本路径")
    args: List[str] = Field(default_factory=list, description="附加参数")
    env: Dict[str, str] = Field(default_factory=dict, description="附加环境变量")


def _bash_bin() -> str:
    """返回可用的 bash 路径。

    Windows 上直接调用 "bash" 可能解析到 System32 下的 WSL bash.exe，
    而 WSL 未安装发行版时会报 "execvpe(/bin/bash) failed"。
    优先使用显式配置或 Git Bash。
    """
    env_bash = os.environ.get("DASHBOARD_BASH")
    if env_bash and Path(env_bash).exists():
        return env_bash
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
    ):
        if Path(candidate).exists():
            return candidate
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    raise HTTPException(
        500,
        "未找到可用的 bash：请安装 Git Bash，或通过环境变量 DASHBOARD_BASH 指定 bash 路径",
    )


def launch_script(req: LaunchRequest) -> Dict[str, Any]:
    script_rel = req.script.lstrip("/")
    script_path = _safe_under(PROJECT_ROOT, PROJECT_ROOT / script_rel)
    if not script_path.exists() or not script_path.is_file():
        raise HTTPException(404, f"script not found: {req.script}")

    run_id = uuid.uuid4().hex[:12]
    log_path = LOGS_DIR / f"{run_id}.log"

    if script_path.suffix == ".sh":
        cmd = [_bash_bin(), str(script_path), *req.args]
    elif script_path.suffix == ".py":
        cmd = [sys.executable, str(script_path), *req.args]
    else:
        raise HTTPException(400, "unsupported script type")

    env = os.environ.copy()
    # 脚本内部默认 PY_BIN=python3（Linux 习惯）；Windows 上显式指向当前解释器
    env.setdefault("PY_BIN", sys.executable)
    env.setdefault("SCHED_PY_BIN", sys.executable)
    # 关键：Windows 上子进程 stdout 被重定向时默认按 GBK(cp936) 编码，日志里中文/± 会乱码；
    # 强制 UTF-8 让捕获到的日志可被 UTF-8 正确解码
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    for k, v in req.env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise HTTPException(400, f"invalid env var name: {k}")
        env[k] = str(v)

    log_f = log_path.open("wb")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        start_new_session=True,  # 独立进程组，便于整组 kill
    )

    run = {
        "id": run_id,
        "script": script_rel,
        "args": req.args,
        "env": req.env,
        "cmd": " ".join(shlex.quote(c) for c in cmd),
        "pid": proc.pid,
        # os.getpgid 是 POSIX 专有；Windows 上为 None，停止时走 psutil 进程树终止
        "pgid": os.getpgid(proc.pid) if hasattr(os, "getpgid") else None,
        "log": str(log_path.relative_to(DASHBOARD_DIR)),
        "started_at": time.time(),
        "ended_at": None,
        "status": "running",
    }
    run = _annotate_run_resume(run)
    runs = _load_runs()
    runs.insert(0, run)
    _save_runs(runs[:200])  # 最多保留 200 条历史
    return run


def relaunch_run(run_id: str) -> Dict[str, Any]:
    runs = _load_runs()
    target = next((r for r in runs if r["id"] == run_id), None)
    if target is None:
        raise HTTPException(404, "run not found")
    target = _annotate_run_resume(_refresh_run_status(target))
    resume_ckpt = target.get("resume_ckpt")
    if not resume_ckpt:
        raise HTTPException(400, "no resume checkpoint found in run log")
    resume_abs = _safe_under(PROJECT_ROOT, PROJECT_ROOT / resume_ckpt)
    if not resume_abs.exists():
        raise HTTPException(404, "resume checkpoint not found")

    env = dict(target.get("env") or {})
    env["RESUME_CKPT"] = resume_ckpt
    return launch_script(
        LaunchRequest(
            script=str(target["script"]),
            args=list(target.get("args") or []),
            env=env,
        )
    )


def stop_run(run_id: str) -> Dict[str, Any]:
    runs = _load_runs()
    target = next((r for r in runs if r["id"] == run_id), None)
    if target is None:
        raise HTTPException(404, "run not found")

    pid = target.get("pid")
    pgid = target.get("pgid")
    killed = False
    if pid and _pid_alive(pid):
        try:
            _terminate_tree(pid, pgid=pgid, force=False)
            killed = True
        except ProcessLookupError:
            pass
        except PermissionError as e:
            raise HTTPException(500, f"kill failed: {e}")

        for _ in range(20):
            if not _pid_alive(pid):
                break
            time.sleep(0.25)
        if _pid_alive(pid):
            try:
                _terminate_tree(pid, pgid=pgid, force=True)
            except ProcessLookupError:
                pass

    target["status"] = "killed" if killed else "exited"
    target["ended_at"] = time.time()
    _save_runs(runs)
    return target


def stop_all_runs() -> Dict[str, Any]:
    """Stop all currently running runs at once."""
    runs = _load_runs()
    running = [r for r in runs if r.get("status") == "running"]
    stopped = []
    failed = []
    for r in running:
        try:
            stop_run(r["id"])
            stopped.append(r["id"])
        except Exception:
            failed.append(r["id"])
    return {"stopped": stopped, "failed": failed, "total_running": len(running)}


def _smart_decode(data: bytes) -> str:
    """逐行智能解码：优先 UTF-8；含替换字符（�）的行回退 GBK。

    背景：旧版训练子进程在 Windows 上 stdout 按 GBK(cp936) 编码写入日志，
    中文/± 等字符在 UTF-8 解码时变成 �。逐行判断可兼容「大部分 ASCII + 少量
    GBK 符号」的混合文件（新运行已强制 PYTHONIOENCODING=utf-8，纯 UTF-8）。
    """
    out: List[str] = []
    for raw in data.split(b"\n"):
        text = raw.decode("utf-8", errors="replace")
        if text.count("�") > 0:
            alt = raw.decode("gbk", errors="replace")
            if alt.count("�") < text.count("�"):
                text = alt
        out.append(text)
    return "\n".join(out)


def tail_log(run_id: str, tail: int = 500) -> str:
    runs = _load_runs()
    target = next((r for r in runs if r["id"] == run_id), None)
    if target is None:
        raise HTTPException(404, "run not found")
    log_path = DASHBOARD_DIR / target["log"]
    if not log_path.exists():
        return ""
    with log_path.open("rb") as f:
        try:
            f.seek(0, 2)
            size = f.tell()
            block = 64 * 1024
            data = b""
            while size > 0 and data.count(b"\n") <= tail:
                read_size = min(block, size)
                size -= read_size
                f.seek(size)
                data = f.read(read_size) + data
        except OSError:
            f.seek(0)
            data = f.read()
    text = _smart_decode(data)
    lines = text.splitlines()
    return "\n".join(lines[-tail:])


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------
app = FastAPI(title="FedCSL Dashboard", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "project_root": str(PROJECT_ROOT)}


@app.get("/api/gpus")
def api_gpus() -> Dict[str, Any]:
    return gpu_snapshot()


@app.get("/api/scripts")
def api_scripts() -> List[Dict[str, Any]]:
    return list_scripts()


@app.get("/api/configs")
def api_configs() -> List[Dict[str, Any]]:
    return list_configs()


@app.get("/api/configs/{name}", response_class=PlainTextResponse)
def api_config_get(name: str) -> str:
    return read_config(name)


class ConfigPut(BaseModel):
    content: str


@app.put("/api/configs/{name}")
def api_config_put(name: str, body: ConfigPut) -> Dict[str, Any]:
    write_config(name, body.content)
    return {"ok": True}


@app.get("/api/runs")
def api_runs_list() -> List[Dict[str, Any]]:
    runs = _load_runs()
    for r in runs:
        _annotate_run_resume(_refresh_run_status(r))
    _save_runs(runs)
    return [_annotate_run_resume(r) for r in runs]


@app.post("/api/runs")
def api_runs_launch(req: LaunchRequest) -> Dict[str, Any]:
    return launch_script(req)


@app.post("/api/runs/stop-all")
def api_runs_stop_all() -> Dict[str, Any]:
    return stop_all_runs()


@app.get("/api/runs/{run_id}/log", response_class=PlainTextResponse)
def api_run_log(run_id: str, tail: int = 500) -> str:
    return tail_log(run_id, tail=tail)


@app.get("/api/runs/{run_id}/timings")
def api_run_timings(run_id: str, tail: int = 5000) -> List[Dict[str, Any]]:
    return parse_run_log_timings(run_id, tail=tail)


@app.post("/api/runs/{run_id}/stop")
def api_run_stop(run_id: str) -> Dict[str, Any]:
    return stop_run(run_id)


@app.post("/api/runs/{run_id}/resume")
def api_run_resume(run_id: str) -> Dict[str, Any]:
    return relaunch_run(run_id)


# ---- 日志浏览 ---------------------------------------------------------------
@app.get("/api/logs")
def api_logs_list() -> List[Dict[str, Any]]:
    return list_result_logs()


@app.get("/api/logs/tail", response_class=PlainTextResponse)
def api_logs_tail(path: str, tail: int = 800) -> str:
    return tail_result_log(path, tail=tail)


@app.get("/api/logs/timings")
def api_logs_timings(path: str, tail: int = 5000) -> List[Dict[str, Any]]:
    return parse_result_log_timings(path, tail=tail)


@app.get("/api/weights")
def api_weights_list() -> List[Dict[str, Any]]:
    return list_weights()


@app.delete("/api/weights")
def api_weights_delete(path: str) -> Dict[str, Any]:
    return delete_weight(path)


# ---- 系统效率实验：暴露汇总结果（只读） -----------------------------------
# 实验入口脚本：scripts/system_efficiency/run_har_efficiency.sh（dashboard 自动扫描可见）
# 产物：data/system_efficiency_HAR.{json,csv,md}
_SYS_EFF_DIR = PROJECT_ROOT / "data"
_SYS_EFF_FILES = {
    "json": "system_efficiency_HAR.json",
    "csv": "system_efficiency_HAR.csv",
    "md": "system_efficiency_HAR.md",
}
_SPILTER_MEM_MD = "spilter_memory_HAR.md"


@app.get("/api/system-efficiency/status")
def api_system_efficiency_status() -> Dict[str, Any]:
    """汇总结果文件是否就绪、最近一次生成时间。"""
    info: Dict[str, Any] = {"present": {}, "mtime": {}}
    for kind, name in _SYS_EFF_FILES.items():
        p = _SYS_EFF_DIR / name
        info["present"][kind] = p.is_file()
        info["mtime"][kind] = p.stat().st_mtime if p.is_file() else None
    partials_dir = _SYS_EFF_DIR / "system_efficiency_HAR_partials"
    info["partials"] = sorted(p.name for p in partials_dir.glob("*.json")) if partials_dir.is_dir() else []
    info["partials_count"] = len(info["partials"])
    return info


@app.get("/api/system-efficiency/result")
def api_system_efficiency_result() -> Dict[str, Any]:
    """返回 data/system_efficiency_HAR.json 内容（机读结构）。"""
    p = _SYS_EFF_DIR / _SYS_EFF_FILES["json"]
    if not p.is_file():
        raise HTTPException(404, "system efficiency report not generated yet; "
                                 "run scripts/system_efficiency/run_har_efficiency.sh first")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"invalid json: {e}")


@app.get("/api/system-efficiency/report.md", response_class=PlainTextResponse)
def api_system_efficiency_md() -> str:
    """直接以 markdown 文本返回，便于前端 render 或 curl 查看。"""
    p = _SYS_EFF_DIR / _SYS_EFF_FILES["md"]
    if not p.is_file():
        raise HTTPException(404, "system efficiency markdown report not generated yet")
    return p.read_text(encoding="utf-8")


# ---- Spilter 显存节省专题（与 system_efficiency 共用 partial JSON 数据源）-------
@app.get("/api/spilter-memory/report.md", response_class=PlainTextResponse)
def api_spilter_memory_md() -> str:
    """data/spilter_memory_HAR.md 的 markdown 文本（topm vs 平均峰值显存）。"""
    p = _SYS_EFF_DIR / _SPILTER_MEM_MD
    if not p.is_file():
        raise HTTPException(
            404,
            "spilter memory report not generated yet; "
            "run scripts/system_efficiency/run_har_efficiency.sh first",
        )
    return p.read_text(encoding="utf-8")


@app.get("/api/spilter-memory/result")
def api_spilter_memory_result() -> Dict[str, Any]:
    """精简版机读结构：仅返回 Spilter-m* 与 FedCSL 的平均峰值显存 + 节省比。"""
    p = _SYS_EFF_DIR / _SYS_EFF_FILES["json"]
    if not p.is_file():
        raise HTTPException(404, "system efficiency json not generated yet")
    try:
        agg = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"invalid json: {e}")
    results = agg.get("results", {})
    baseline = results.get("fedcsl", {}).get("peak_mem_mb_mean")
    out: List[Dict[str, Any]] = []
    pool = ["fedcsl", "spilter-m1", "spilter-m2", "spilter-m4"]
    for algo in pool:
        obj = results.get(algo)
        if not obj:
            continue
        mem_mean = obj.get("peak_mem_mb_mean")
        saving = None
        ratio = None
        if isinstance(mem_mean, (int, float)) and isinstance(baseline, (int, float)) and baseline > 0:
            saving = 1.0 - float(mem_mean) / float(baseline)
            ratio = float(baseline) / float(mem_mean)
        out.append({
            "algo": algo,
            "peak_mem_mb_mean": mem_mean,
            "peak_mem_mb_max": obj.get("peak_mem_mb_max"),
            "saving_vs_fedcsl": saving,
            "compression_ratio": ratio,
        })
    return {"baseline_fedcsl_mb": baseline, "results": out}


# ---- 尺度显存标定 + 背包 DP（§7.7 支撑，独立 partial 数据源）---------------
# 实验入口脚本：scripts/system_efficiency/run_scale_memory.sh（dashboard 自动扫描可见）
# 产物随数据集命名：data/scale_memory_<DATASET_TAG>.{json,md}，
#                   data/scale_memory_<DATASET_TAG>_partials/per_scale.json
# 各 API 通过 ?dataset=HAR 查询参数选择数据集，缺省 HAR。


def _scale_mem_tag(dataset: str) -> str:
    """数据集名 -> 安全文件名片段（与 run_scale_memory.sh / py 脚本规则一致）。"""
    raw = (dataset or "HAR").strip()
    # 先拒绝路径分隔符与父目录引用，杜绝目录穿越（合法数据集名不含这些）
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        raise HTTPException(400, f"invalid dataset name: {dataset!r}")
    tag = raw.replace(" ", "_").replace("-", "_")
    # 仅允许字母数字下划线
    if not all(c.isalnum() or c == "_" for c in tag):
        raise HTTPException(400, f"invalid dataset name: {dataset!r}")
    return tag


@app.get("/api/scale-memory/status")
def api_scale_memory_status(dataset: str = "HAR") -> Dict[str, Any]:
    """标定/拟合产物是否就绪、最近生成时间。?dataset= 选择数据集。"""
    tag = _scale_mem_tag(dataset)
    info: Dict[str, Any] = {"dataset": dataset, "present": {}, "mtime": {}}
    for kind, name in (("md", f"scale_memory_{tag}.md"), ("json", f"scale_memory_{tag}.json")):
        p = _SYS_EFF_DIR / name
        info["present"][kind] = p.is_file()
        info["mtime"][kind] = p.stat().st_mtime if p.is_file() else None
    partials = _SYS_EFF_DIR / f"scale_memory_{tag}_partials" / "per_scale.json"
    info["per_scale_present"] = partials.is_file()
    return info


@app.get("/api/scale-memory/datasets")
def api_scale_memory_datasets() -> Dict[str, Any]:
    """列出已有标定产物的数据集（扫描 data/scale_memory_*.json）。"""
    found = []
    for p in sorted(_SYS_EFF_DIR.glob("scale_memory_*.json")):
        tag = p.stem[len("scale_memory_"):]
        if tag:
            found.append({"tag": tag, "mtime": p.stat().st_mtime})
    return {"datasets": found}


@app.get("/api/scale-memory/report.md", response_class=PlainTextResponse)
def api_scale_memory_md(dataset: str = "HAR") -> str:
    """data/scale_memory_<dataset>.md 的 markdown 文本（可加模型 + 背包 DP 选择表）。"""
    tag = _scale_mem_tag(dataset)
    p = _SYS_EFF_DIR / f"scale_memory_{tag}.md"
    if not p.is_file():
        raise HTTPException(
            404,
            f"scale memory report for dataset={dataset!r} not generated yet; "
            f"run: DATASET={dataset} bash scripts/system_efficiency/run_scale_memory.sh",
        )
    return p.read_text(encoding="utf-8")


@app.get("/api/scale-memory/result")
def api_scale_memory_result(dataset: str = "HAR") -> Dict[str, Any]:
    """返回 data/scale_memory_<dataset>.json（可加模型系数、可加性误差、DP 结果）。"""
    tag = _scale_mem_tag(dataset)
    p = _SYS_EFF_DIR / f"scale_memory_{tag}.json"
    if not p.is_file():
        raise HTTPException(404, f"scale memory json for dataset={dataset!r} not generated yet; "
                                 f"run: DATASET={dataset} bash scripts/system_efficiency/run_scale_memory.sh")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"invalid json: {e}")


# ---- 推理演示（inference playground）----------------------------------------
# 全部计算在 CPU 上完成（dashboard/inference.py），不会抢占训练用的 GPU 显存。


def _import_inference():
    try:
        from dashboard import inference
    except ImportError:  # 以 `app:app` 方式启动时 dashboard 不在包路径里
        sys.path.insert(0, str(DASHBOARD_DIR))
        import inference
    return inference


class InferRequest(BaseModel):
    dataset: str = Field(..., description="数据集名，如 HAR / Epilepsy / LSST / FaceDetection")
    checkpoint: str = Field(..., description="checkpoint 相对项目根路径")
    index: int = Field(0, description="训练集样本下标")


@app.get("/api/inference/datasets")
def api_inference_datasets() -> Dict[str, Any]:
    try:
        inference = _import_inference()
    except Exception as e:  # torch 不可用等
        return {"error": f"inference module unavailable: {e}", "datasets": []}
    return {"datasets": inference.list_datasets()}


@app.get("/api/inference/sample")
def api_inference_sample(dataset: str, index: int = 0) -> Dict[str, Any]:
    inference = _import_inference()
    try:
        return inference.load_sample(dataset, index)
    except (KeyError, IndexError, FileNotFoundError) as e:
        raise HTTPException(404, str(e))


@app.post("/api/inference/predict")
def api_inference_predict(body: InferRequest) -> Dict[str, Any]:
    inference = _import_inference()
    try:
        return inference.predict(body.dataset, body.checkpoint, body.index)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # checkpoint 与模型不兼容等
        raise HTTPException(500, f"inference failed: {e}")


@app.get("/api/inference/shapelets")
def api_inference_shapelets(dataset: str, checkpoint: str, scale: int, limit: int = 12) -> Dict[str, Any]:
    inference = _import_inference()
    try:
        return inference.get_shapelets(dataset, checkpoint, scale, limit=limit)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"shapelet load failed: {e}")


@app.get("/api/inference/shapelet-grid")
def api_inference_shapelet_grid(dataset: str, checkpoint: str, points: int = 48) -> Dict[str, Any]:
    """全尺度 × 全槽位 shapelet 波形摘要（Pretrain 页网格弹窗数据源）。"""
    inference = _import_inference()
    try:
        return inference.get_shapelet_grid(dataset, checkpoint, points=points)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"shapelet grid load failed: {e}")


# ---- 训练页（真实分区 + 预训练/微调启动） ------------------------------------
class PartitionRequest(BaseModel):
    dataset: str = "HAR"
    k: int = 10
    alpha: float = 0.1
    m: int = 2


class TrainLaunchRequest(BaseModel):
    dataset: str = "HAR"
    k: int = 10
    alpha: float = 0.1
    algo: str = "spilter"  # spilter | fedcsl
    topm: int = 2
    rounds: int = 20


class FinetuneRequest(BaseModel):
    dataset: str = "HAR"
    k: int = 10
    alpha: float = 0.1
    checkpoint: str = Field(..., description="预训练产物 checkpoint 相对路径")
    ft_ratios: str = "0.05,0.1,0.2,0.5,1.0"  # 前端选取的微调比例，逗号分隔，0<r<=1


def _import_training():
    try:
        from dashboard import training
    except ImportError:  # 以 `app:app` 方式启动时 dashboard 不在包路径里
        sys.path.insert(0, str(DASHBOARD_DIR))
        import training
    return training


# Cancellable Dirichlet partition jobs (long UEA loads can be stopped).
_partition_jobs_lock = threading.Lock()
_partition_jobs: Dict[str, Dict[str, Any]] = {}


def _partition_job_worker(job_id: str, dataset: str, k: int, alpha: float, m: int) -> None:
    def _finish(**fields: Any) -> None:
        with _partition_jobs_lock:
            job = _partition_jobs.get(job_id)
            if job is None:
                return
            job.update(fields)
            job["ended_at"] = time.time()

    try:
        training = _import_training()
    except Exception as e:
        _finish(status="error", error=f"training module unavailable: {e}", message="error")
        return

    with _partition_jobs_lock:
        job = _partition_jobs.get(job_id)
        if job is None:
            return
        cancel = job["cancel"]
        job["message"] = "loading dataset…"

    try:
        result = training.compute_partition(
            dataset, k, alpha, m, cancel_event=cancel
        )
        if cancel.is_set():
            _finish(status="cancelled", message="cancelled")
        else:
            _finish(status="done", result=result, message="done")
    except Exception as e:
        if e.__class__.__name__ == "PartitionCancelled" or cancel.is_set():
            _finish(status="cancelled", message="cancelled")
        else:
            _finish(status="error", error=str(e), message="error")


@app.post("/api/training/partition")
def api_training_partition(body: PartitionRequest) -> Dict[str, Any]:
    """Synchronous partition (legacy). Prefer /partition/start for Stop support."""
    try:
        training = _import_training()
    except Exception as e:
        raise HTTPException(500, f"training module unavailable: {e}")
    try:
        return training.compute_partition(body.dataset, body.k, body.alpha, body.m)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/training/partition/start")
def api_training_partition_start(body: PartitionRequest) -> Dict[str, Any]:
    try:
        _import_training()
    except Exception as e:
        raise HTTPException(500, f"training module unavailable: {e}")
    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "status": "running",
        "message": "starting…",
        "error": None,
        "result": None,
        "cancel": threading.Event(),
        "started_at": time.time(),
        "ended_at": None,
        "dataset": body.dataset,
        "k": body.k,
        "alpha": body.alpha,
        "m": body.m,
    }
    with _partition_jobs_lock:
        # Keep a small history; drop finished jobs older than newest 8.
        finished = [j for j in _partition_jobs.values() if j["status"] != "running"]
        if len(finished) > 8:
            for old in finished[:-8]:
                _partition_jobs.pop(old["job_id"], None)
        _partition_jobs[job_id] = job
    t = threading.Thread(
        target=_partition_job_worker,
        args=(job_id, body.dataset, body.k, body.alpha, body.m),
        daemon=True,
        name=f"partition-{job_id}",
    )
    job["thread"] = t
    t.start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/training/partition/{job_id}")
def api_training_partition_status(job_id: str) -> Dict[str, Any]:
    with _partition_jobs_lock:
        job = _partition_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown partition job: {job_id}")
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": job.get("message"),
            "error": job.get("error"),
            "result": job.get("result"),
            "dataset": job.get("dataset"),
            "k": job.get("k"),
            "alpha": job.get("alpha"),
        }


@app.post("/api/training/partition/{job_id}/stop")
def api_training_partition_stop(job_id: str) -> Dict[str, Any]:
    with _partition_jobs_lock:
        job = _partition_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown partition job: {job_id}")
        job["cancel"].set()
        if job["status"] == "running":
            job["status"] = "cancelled"
            job["message"] = "cancel requested"
            job["ended_at"] = time.time()
        return {"job_id": job_id, "status": job["status"]}


# ---- SAX capacity discovery + private datasets ------------------------------
class SaxDiscoverRequest(BaseModel):
    dataset: str = "HAR"
    k: int = 10
    alpha: float = 0.1
    rho: float = 0.5
    max_capacity: int = 40
    windows_per_scale: int = 200


@app.post("/api/sax/discover")
def api_sax_discover(body: SaxDiscoverRequest) -> Dict[str, Any]:
    """SAX motif discovery + SAX-spread slot budgets for visualization."""
    try:
        from dashboard import sax_capacity
    except ImportError:
        sys.path.insert(0, str(DASHBOARD_DIR))
        import sax_capacity
    try:
        return sax_capacity.discover_sax(
            body.dataset,
            k=body.k,
            alpha=body.alpha,
            rho=body.rho,
            max_capacity=body.max_capacity,
            windows_per_scale=body.windows_per_scale,
        )
    except (KeyError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"SAX discover failed: {e}")


class SaxRebudgetRequest(BaseModel):
    base_key: str
    rho: float = 0.5


@app.post("/api/sax/rebudget")
def api_sax_rebudget(body: SaxRebudgetRequest) -> Dict[str, Any]:
    """Re-apply prune ratio ρ on a cached discovery (no re-mining)."""
    try:
        from dashboard import sax_capacity
    except ImportError:
        sys.path.insert(0, str(DASHBOARD_DIR))
        import sax_capacity
    try:
        return sax_capacity.rebudget_sax(body.base_key, body.rho)
    except KeyError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"SAX rebudget failed: {e}")


@app.get("/api/datasets")
def api_datasets_list() -> Dict[str, Any]:
    """Built-in + uploaded private datasets for experiment dropdowns."""
    builtin = [
        {"id": "HAR", "name": "HAR", "kind": "builtin"},
        {"id": "Epilepsy", "name": "Epilepsy", "kind": "builtin"},
        {"id": "Epilepsy-TSTCC", "name": "Epilepsy-TSTCC", "kind": "builtin"},
        {"id": "LSST", "name": "LSST", "kind": "builtin"},
        {"id": "FaceDetection", "name": "FaceDetection", "kind": "builtin"},
        {"id": "UWaveGestureLibrary", "name": "UWaveGestureLibrary", "kind": "builtin"},
        {"id": "SelfRegulationSCP1", "name": "SelfRegulationSCP1", "kind": "builtin"},
        {"id": "NATOPS", "name": "NATOPS", "kind": "builtin"},
        {"id": "RacketSports", "name": "RacketSports", "kind": "builtin"},
    ]
    try:
        from dashboard import private_data
    except ImportError:
        sys.path.insert(0, str(DASHBOARD_DIR))
        import private_data
    private = [
        {
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "kind": "private",
            "n_train": m.get("n_train"),
            "channels": m.get("channels"),
            "seq_len": m.get("seq_len"),
            "n_classes": m.get("n_classes"),
        }
        for m in private_data.list_private_datasets()
    ]
    return {"datasets": builtin + private}


@app.post("/api/datasets/upload")
async def api_datasets_upload(
    file: UploadFile = File(...),
    name: str = Form(""),
    channels: int = Form(1),
) -> Dict[str, Any]:
    """Upload private MTS for demo (ZIP with npy or CSV/TSV)."""
    try:
        from dashboard import private_data
    except ImportError:
        sys.path.insert(0, str(DASHBOARD_DIR))
        import private_data
    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(413, "file too large (max 80MB)")
    try:
        meta = private_data.ingest_upload(
            file.filename or "upload.bin",
            raw,
            name=name or "",
            channels=channels,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"upload failed: {e}")
    return {"ok": True, "dataset": meta}


@app.get("/api/training/client-sample")
def api_training_client_sample(dataset: str, k: int, alpha: float, cid: int, idx: int) -> Dict[str, Any]:
    training = _import_training()
    try:
        return training.client_sample(dataset, k, alpha, cid, idx)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/training/pretrain")
def api_training_pretrain(body: TrainLaunchRequest) -> Dict[str, Any]:
    """启动真实预训练（FedCSL_All.py 子进程），复用 runs 体系做日志轮询。"""
    import time as _time
    ds = body.dataset
    k = max(2, min(int(body.k), 100))
    alpha = float(body.alpha)
    rounds = max(1, min(int(body.rounds), 200))
    cfg = "config/configSpilter.yml" if body.algo == "spilter" else "config/configACF.yml"
    args = [
        "-dataset", ds, "--config", cfg, "--num-client", str(k),
        "--num-rounds", str(rounds), "--dirichlet-alpha", str(alpha),
        "--seed", "42", "--server-gpu", "0", "--client-workers", "4",
        "--eval-every-n-rounds", "10000",
        "--description", f"demo_pretrain_{body.algo}_{ds}_{int(_time.time()) % 100000}",
    ]
    if body.algo == "spilter":
        args += ["--spilter-top-m", str(max(1, min(int(body.topm), 8)))]
    return launch_script(LaunchRequest(script="FedCSL_All.py", args=args))


@app.post("/api/training/finetune")
def api_training_finetune(body: FinetuneRequest) -> Dict[str, Any]:
    """对预训练 checkpoint 跑协议 A 微调（load-state + num-rounds 0）。

    微调比例由前端选取（ft_ratios 逗号分隔）；结果写入运行日志，
    前端轮询解析后展示各比例的分类准确率。
    """
    import time as _time
    ds = body.dataset
    k = max(2, min(int(body.k), 100))
    alpha = float(body.alpha)
    ckpt = body.checkpoint.strip().replace("\\", "/")
    raw = [v.strip() for v in (body.ft_ratios or "").split(",") if v.strip()]
    try:
        ratios = sorted({float(v) for v in raw})
    except ValueError:
        raise HTTPException(400, "ft_ratios must be comma-separated numbers")
    if not ratios or not all(0.0 < r <= 1.0 for r in ratios):
        raise HTTPException(400, "ft_ratios values must be in (0, 1]")
    ft_ratios = ",".join(f"{r:g}" for r in ratios)
    args = [
        "-dataset", ds, "--config", "config/configACF.yml",
        "--num-client", str(k), "--dirichlet-alpha", str(alpha), "--seed", "42",
        "--server-gpu", "0", "--client-workers", "4",
        "--load-state", ckpt, "--num-rounds", "0",
        "--ft-ratios", ft_ratios, "--ft-seeds", "3",
        "--ft-val-split", "0.2", "--ft-min-samples", "50",
        "--description", f"demo_ft_{ds}_{int(_time.time()) % 100000}",
    ]
    return launch_script(LaunchRequest(script="FedCSL_All.py", args=args))


# ---- CSL 主线演示 ------------------------------------------------------------

_CSL_DEMO: Optional[Any] = None


def _import_csl_demo() -> Any:
    global _CSL_DEMO
    if _CSL_DEMO is not None:
        return _CSL_DEMO
    try:
        from dashboard import csl_demo
    except ImportError:
        sys.path.insert(0, str(DASHBOARD_DIR))
        import csl_demo  # type: ignore
    _CSL_DEMO = csl_demo
    return csl_demo


def _csl_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, f"not found: {exc.args[0] if exc.args else exc}")
    except FileNotFoundError as exc:
        raise HTTPException(404, f"not found: {exc}")
    except (IndexError, ValueError) as exc:
        raise HTTPException(400, str(exc))


class CslInferRequest(BaseModel):
    dataset: str
    checkpoint: str
    index: int = 0
    split: str = "test"


class CslTrainRequest(BaseModel):
    dataset: str = "HAR"
    num_clients: int = 3
    rounds: int = 1
    partition: str = "dirichlet"
    alpha: float = 0.1
    local_epochs: int = 1
    dist_measure: str = "mix"
    value_algorithm: str = "moe_knapsack"
    profile_path: Optional[str] = None
    memory_budget_gb: Optional[float] = None
    memory_budgets_gb: Optional[List[float]] = None
    seed: int = 42
    noisy_gating: bool = False
    scorer_noise_scale: float = 1.0
    eval_method: str = "linear"
    eval_every: int = 1
    device: str = "auto"


@app.get("/api/csl/datasets")
def api_csl_datasets() -> Dict[str, Any]:
    csl = _import_csl_demo()
    return {"datasets": csl.list_datasets()}


@app.get("/api/csl/dataset-meta")
def api_csl_dataset_meta(dataset: str) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(csl.dataset_meta, dataset)


@app.get("/api/csl/algorithms")
def api_csl_algorithms() -> Dict[str, Any]:
    csl = _import_csl_demo()
    return {"algorithms": csl.list_algorithms()}


@app.get("/api/csl/profiles")
def api_csl_profiles() -> Dict[str, Any]:
    csl = _import_csl_demo()
    return {"profiles": csl.list_profiles()}


@app.get("/api/csl/profile")
def api_csl_profile(path: str) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(csl.get_profile, path)


@app.get("/api/csl/mast-estimate")
def api_csl_mast_estimate(
    path: str,
    budget_gb: Optional[float] = None,
    algorithm: str = "large_memory_first",
    active: Optional[str] = None,
) -> Dict[str, Any]:
    csl = _import_csl_demo()
    active_ids: Optional[List[int]] = None
    if active is not None and active.strip():
        try:
            active_ids = [int(part.strip()) for part in active.split(",") if part.strip()]
        except ValueError:
            raise HTTPException(400, "active must be a comma-separated list of module indices")
    return _csl_call(
        csl.mast_estimate,
        path,
        budget_gb=budget_gb,
        algorithm=algorithm,
        active=active_ids,
    )


@app.get("/api/csl/checkpoints")
def api_csl_checkpoints(
    moe_only: bool = True,
    infer_ready: bool = True,
    dataset: Optional[str] = None,
) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return {
        "checkpoints": csl.list_checkpoints(
            moe_only=moe_only,
            infer_ready=infer_ready,
            dataset=dataset,
        )
    }


@app.get("/api/csl/checkpoint-meta")
def api_csl_checkpoint_meta(path: str) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(csl.checkpoint_meta, path)


@app.get("/api/csl/partition")
def api_csl_partition(
    dataset: str,
    k: int = 3,
    partition: str = "dirichlet",
    alpha: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(
        csl.partition_preview,
        dataset,
        k=k,
        partition=partition,
        alpha=alpha,
        seed=seed,
    )


@app.get("/api/csl/sample")
def api_csl_sample(dataset: str, index: int = 0, split: str = "test") -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(csl.sample_waveform, dataset, index=index, split=split)


@app.post("/api/csl/infer")
def api_csl_infer(body: CslInferRequest) -> Dict[str, Any]:
    csl = _import_csl_demo()
    try:
        return _csl_call(
            csl.infer_sample,
            body.dataset,
            body.checkpoint,
            index=body.index,
            split=body.split,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"CSL 推理失败: {exc}")


@app.post("/api/csl/train")
def api_csl_train(body: CslTrainRequest) -> Dict[str, Any]:
    csl = _import_csl_demo()
    if body.partition not in ("dirichlet", "iid"):
        raise HTTPException(400, "partition must be dirichlet or iid")
    if not 2 <= int(body.num_clients) <= 50:
        raise HTTPException(400, "num_clients must be in [2, 50]")
    if not 1 <= int(body.rounds) <= 1000:
        raise HTTPException(400, "rounds must be in [1, 1000]")
    if not 1 <= int(body.local_epochs) <= 20:
        raise HTTPException(400, "local_epochs must be in [1, 20]")
    if body.partition == "dirichlet" and body.alpha <= 0:
        raise HTTPException(400, "dirichlet alpha must be > 0")
    if body.dist_measure not in ("mix", "euclidean", "cosine", "cross-correlation"):
        raise HTTPException(400, "unsupported dist_measure")
    if body.device not in ("auto", "cuda", "cpu"):
        raise HTTPException(400, "device must be auto, cuda or cpu")
    if body.eval_method not in ("linear", "svm", "both", "none"):
        raise HTTPException(400, "unsupported eval_method")
    if body.eval_every < 0 or body.eval_every > 1000:
        raise HTTPException(400, "eval_every must be in [0, 1000]")

    algos = {item["id"]: item for item in csl.list_algorithms()}
    if body.value_algorithm not in algos:
        raise HTTPException(400, f"unsupported value_algorithm: {body.value_algorithm}")
    is_moe = algos[body.value_algorithm].get("kind") == "moe"
    client_budgets: Optional[List[float]] = None
    if body.memory_budgets_gb is not None:
        client_budgets = [float(value) for value in body.memory_budgets_gb]
        if len(client_budgets) != int(body.num_clients):
            raise HTTPException(
                400,
                f"memory_budgets_gb must contain {int(body.num_clients)} values",
            )
        if any(value <= 0 for value in client_budgets):
            raise HTTPException(400, "memory_budgets_gb values must be > 0")
    if is_moe and client_budgets is None and body.memory_budget_gb is None:
        raise HTTPException(400, "MoE 算法必须设置显存预算（GB）")
    if client_budgets is None and body.memory_budget_gb is not None and body.memory_budget_gb <= 0:
        raise HTTPException(400, "memory_budget_gb must be > 0")
    if body.scorer_noise_scale <= 0:
        raise HTTPException(400, "scorer_noise_scale must be > 0")

    dataset_info = _csl_call(csl.resolve_dataset, body.dataset)
    profile_path = (body.profile_path or "").strip().replace("\\", "/") or None
    if profile_path:
        _csl_call(csl.get_profile, profile_path)

    safe_ds = re.sub(r"[^A-Za-z0-9_.-]+", "_", body.dataset)
    safe_algo = re.sub(r"[^A-Za-z0-9_.-]+", "_", body.value_algorithm)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    save_dir = (
        f"CSL/log/dashboard_runs/{safe_ds}_{safe_algo}_{stamp}_{uuid.uuid4().hex[:6]}"
    )
    args = [
        body.dataset,
        "--dataset-path", str(dataset_info["dataset_path"]),
        "--num-clients", str(int(body.num_clients)),
        "--rounds", str(int(body.rounds)),
        "--local-epochs", str(int(body.local_epochs)),
        "--partition", body.partition,
        "--dirichlet-alpha", f"{float(body.alpha):.10g}",
        "--dist-measure", body.dist_measure,
        "--value-algorithm", body.value_algorithm,
        "--lr", "0.01",
        "--batch-size", "8",
        "--seed", str(int(body.seed)),
        "--eval-method", body.eval_method,
        "--eval-every", str(int(body.eval_every)),
        "--device", body.device,
        "--save-dir", save_dir,
    ]
    if client_budgets is not None:
        args += [
            "--memory-budget",
            ",".join(f"{value:.12g}" for value in client_budgets),
        ]
    elif body.memory_budget_gb is not None:
        args += ["--memory-budget", f"{float(body.memory_budget_gb):.12g}"]
    if profile_path:
        args += ["--memory-profile-json", profile_path]
    if body.noisy_gating:
        args += [
            "--scorer-noisy-gating",
            "--scorer-noise-scale", f"{float(body.scorer_noise_scale):.8g}",
        ]

    run = launch_script(LaunchRequest(script="CSL/fedavg_train.py", args=args))
    run["save_dir"] = save_dir
    return run


def _run_process_info(run: Dict[str, Any], gpu: Dict[str, Any]) -> Dict[str, Any]:
    pid = run.get("pid")
    pids = set()
    if pid:
        try:
            pids.add(int(pid))
        except (TypeError, ValueError):
            pass
    if pid and _pid_alive(int(pid)):
        try:
            pids.update(child.pid for child in psutil.Process(int(pid)).children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    rss_mb = 0.0
    cpu_percent = 0.0
    for proc_pid in pids:
        try:
            proc = psutil.Process(proc_pid)
            rss_mb += proc.memory_info().rss / (1024 ** 2)
            cpu_percent += proc.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    matched: List[Dict[str, Any]] = []
    for gpu_info in gpu.get("gpus") or []:
        for proc in gpu_info.get("processes") or []:
            if proc.get("pid") in pids:
                matched.append({**proc, "gpu_index": gpu_info.get("index")})
    return {
        "pids": sorted(pids),
        "rss_mb": round(rss_mb, 2),
        "cpu_percent": round(cpu_percent, 2),
        "gpu_processes": matched,
        "gpu_memory_mb": round(sum(float(p.get("mem_mb") or 0) for p in matched), 2),
    }


def _run_save_dir(run: Dict[str, Any]) -> Path:
    args = list(run.get("args") or [])
    raw = None
    for idx, item in enumerate(args):
        if item == "--save-dir" and idx + 1 < len(args):
            raw = str(args[idx + 1])
            break
        if str(item).startswith("--save-dir="):
            raw = str(item).split("=", 1)[1]
            break
    if not raw:
        raise HTTPException(404, "run has no saved artifacts")
    return _safe_under(PROJECT_ROOT, PROJECT_ROOT / raw)


@app.get("/api/csl/run/{run_id}/memory-viz")
def api_csl_run_memory_viz(run_id: str):
    runs = _load_runs()
    run = next((r for r in runs if r.get("id") == run_id), None)
    if run is None:
        raise HTTPException(404, "run not found")
    path = _safe_under(PROJECT_ROOT, _run_save_dir(run) / "memory_viz.html")
    if not path.is_file():
        raise HTTPException(404, "official memory visualization not ready")
    html = path.read_text(encoding="utf-8")
    html = re.sub(
        r'https://cdn\.jsdelivr\.net/gh/pytorch/pytorch@[^"]+'
        r'/torch/utils/viz/MemoryViz\.js',
        "/static/vendor/memoryviz/MemoryViz.js",
        html,
    )
    d3_tag = '<script src="/static/vendor/memoryviz/d3.min.js"></script>\n'
    if "/static/vendor/memoryviz/d3.min.js" not in html:
        marker = '<script type="module">'
        if marker in html:
            html = html.replace(marker, d3_tag + marker, 1)
        else:
            html = d3_tag + html
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


@app.get("/api/csl/run/{run_id}/memory-snapshot")
def api_csl_run_memory_snapshot(run_id: str):
    runs = _load_runs()
    run = next((r for r in runs if r.get("id") == run_id), None)
    if run is None:
        raise HTTPException(404, "run not found")
    path = _safe_under(PROJECT_ROOT, _run_save_dir(run) / "memory_snapshot.pickle")
    if not path.is_file():
        raise HTTPException(404, "official memory snapshot not ready")
    return FileResponse(
        str(path),
        media_type="application/octet-stream",
        filename="memory_snapshot.pickle",
    )


@app.get("/api/csl/run/{run_id}/memory-profile")
def api_csl_run_memory_profile(run_id: str) -> Dict[str, Any]:
    csl = _import_csl_demo()
    runs = _load_runs()
    run = next((r for r in runs if r.get("id") == run_id), None)
    if run is None:
        raise HTTPException(404, "run not found")
    return _csl_call(csl.load_official_memory_profile, str(_run_save_dir(run)))


@app.get("/api/csl/run/{run_id}/state")
def api_csl_run_state(run_id: str, tail: int = 8000) -> Dict[str, Any]:
    csl = _import_csl_demo()
    runs = _load_runs()
    run = next((r for r in runs if r.get("id") == run_id), None)
    if run is None:
        raise HTTPException(404, "run not found")
    previous_status = run.get("status")
    _refresh_run_status(run)
    if run.get("status") != previous_status:
        _save_runs(runs)
    tail = max(200, min(int(tail), 20000))
    log_text = tail_log(run_id, tail=tail)
    parsed = csl.parse_training_log(run, log_text)
    gpu = gpu_snapshot()
    return {
        "run": run,
        "parsed": parsed,
        "gpu": gpu,
        "run_memory": _run_process_info(run, gpu),
        "log_tail": "\n".join(log_text.splitlines()[-800:]),
    }


@app.get("/api/csl/training-logs")
def api_csl_training_logs(moe_only: bool = True, limit: int = 40) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return {"logs": csl.list_training_logs(moe_only=moe_only, limit=limit)}


@app.get("/api/csl/training-log-state")
def api_csl_training_log_state(path: str, tail: int = 4000) -> Dict[str, Any]:
    csl = _import_csl_demo()
    return _csl_call(csl.training_log_state, path, tail_lines=tail)


# 静态前端
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    idx = STATIC_DIR / "index.csl.html"
    if not idx.exists():
        idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(404, "index.html missing")
    # 前端迭代频繁，禁止浏览器缓存旧版页面（否则下拉框等新逻辑不生效）
    return FileResponse(
        str(idx),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/paperflow")
def paperflow_index() -> FileResponse:
    """保留上一版 paperflow 控制台，便于对照旧演示页。"""
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(404, "index.html missing")
    return FileResponse(
        str(idx),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/legacy")
def legacy_index() -> FileResponse:
    """旧版训练控制台前端（备份于 index.legacy.html，2026-11-24 隔离）。"""
    idx = STATIC_DIR / "index.legacy.html"
    if not idx.exists():
        raise HTTPException(404, "index.legacy.html missing")
    return FileResponse(
        str(idx),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="FedCSL Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(
        "dashboard.app:app" if __package__ else "app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
