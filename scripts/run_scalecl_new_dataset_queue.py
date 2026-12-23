#!/usr/bin/env python3
"""Serial paper-protocol queue for new UEA datasets.

For each dataset the queue runs discovery, Exp1/ScaleCL transfer, SCAP prune
sweep, FedCSL loss tuning on standard synced FedAvg, and multi-seed final
validation.  Only one GPU trainer is started at a time.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY_BIN", sys.executable)
SCRIPTS_DIR = str(ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_scale_loss_transfer as runner  # noqa: E402


DATASETS = (
    "FingerMovements",
    "ArticularyWordRecognition",
    "SelfRegulationSCP2",
)
K = 10
ROUNDS = 20
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
EVAL_LAST_N = 1
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
VALIDATION_SEEDS = (42, 43, 44)
MAX_REFINE_ROUNDS = 4
REFINE_PER_ROUND = 6
EXP1_METHODS = ("fedavg", "fedprox", "fedcsl")
EXP1_ARMS = ("baseline", "scale_only", "joint_scale")
PRUNE_METHOD_IDS = (
    "fedcsl_full",
    "sax_spread_r00",
    "sax_spread_r25",
    "sax_spread_r50",
    "sax_spread_r75",
    "sax_spread_r875",
)
SPREAD_FILES = (
    "spread_r00.csv",
    "spread_r25.csv",
    "spread_r50.csv",
    "spread_r75.csv",
    "spread_r875.csv",
)
WORKERS = {
    "FingerMovements": 2,
    "ArticularyWordRecognition": 2,
    "SelfRegulationSCP2": 1,
}

OUT_ROOT = ROOT / "result" / "scale_transfer_new_datasets"
PROGRESS_JSON = OUT_ROOT / "progress.json"
QUEUE_PID_FILE = ROOT / "task_logs" / "scale_transfer_new_datasets" / "queue.pid"
PLAN_ROOT = ROOT / "result" / "discovery_plans"
SCALE_TRANSFER_STATUS = ROOT / "result" / "scalecl_transfer" / "status.jsonl"
PRUNE_ROOT = ROOT / "result" / "prune_acc_new_datasets"
HAR_PID_FILE = ROOT / "task_logs" / "har_scale_transfer_tuning" / "k10_jointcl_queue.pid"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _profile(kind: str) -> tuple[float, ...] | None:
    if kind == "uniform":
        return None
    if kind == "short5":
        return (1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    values = tuple(round(0.4 + (1.4 * idx) / 7.0, 4) for idx in range(8))
    if kind == "long_focus":
        return values
    if kind == "short_focus":
        return tuple(reversed(values))
    raise ValueError(f"unknown profile: {kind}")


@dataclass(frozen=True)
class Candidate:
    slug: str
    kind: str
    joint_on: bool
    weight: float | None = None
    temperature: float | None = None
    profile: str = "uniform"
    joint_weight: float | None = None
    scale_global_weight: float | None = None

    @property
    def scale_weights(self) -> tuple[float, ...] | None:
        return _profile(self.profile)

    @property
    def method(self) -> str:
        return "fedavg" if self.kind == "generic" else "fedcsl"

    @property
    def variant(self) -> str:
        return "scalecl" if self.kind == "generic" else "baseline"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Candidate":
        allowed = {field.name for field in dataclasses.fields(cls)}
        clean = {key: value for key, value in data.items() if key in allowed}
        return cls(**clean)


def coarse_candidates() -> list[Candidate]:
    generic_specs = (
        ("j_off_w005_t005_unif", False, 0.05, 0.05, "uniform", None),
        ("j_off_w010_t005_unif", False, 0.10, 0.05, "uniform", None),
        ("j_off_w020_t005_unif", False, 0.20, 0.05, "uniform", None),
        ("j_off_w010_t010_unif", False, 0.10, 0.10, "uniform", None),
        ("j_off_w010_t005_short", False, 0.10, 0.05, "short_focus", None),
        ("j_off_w010_t005_long", False, 0.10, 0.05, "long_focus", None),
        ("j_on_w005_t005_unif_jw1", True, 0.05, 0.05, "uniform", 1.0),
        ("j_on_w010_t005_unif_jw1", True, 0.10, 0.05, "uniform", 1.0),
        ("j_on_w020_t005_unif_jw1", True, 0.20, 0.05, "uniform", 1.0),
        ("j_on_w010_t010_unif_jw1", True, 0.10, 0.10, "uniform", 1.0),
        ("j_on_w010_t005_unif_jw02", True, 0.10, 0.05, "uniform", 0.2),
        ("j_on_w010_t005_unif_jw05", True, 0.10, 0.05, "uniform", 0.5),
        ("j_on_w010_t005_unif_jw20", True, 0.10, 0.05, "uniform", 2.0),
        ("j_on_w010_t005_short_jw1", True, 0.10, 0.05, "short_focus", 1.0),
        ("j_on_w010_t005_long_jw1", True, 0.10, 0.05, "long_focus", 1.0),
        ("j_on_w020_t005_short5_jw1", True, 0.20, 0.05, "short5", 1.0),
    )
    candidates = [
        Candidate(
            slug=slug,
            kind="generic",
            joint_on=joint_on,
            weight=weight,
            temperature=temperature,
            profile=profile,
            joint_weight=joint_weight,
        )
        for slug, joint_on, weight, temperature, profile, joint_weight in generic_specs
    ]
    native_specs = (
        ("native_paper_joint_w1_s2", True, 1.0, 2.0),
        ("native_joint_w05_s2", True, 0.5, 2.0),
        ("native_joint_w2_s2", True, 2.0, 2.0),
        ("native_joint_w1_s1", True, 1.0, 1.0),
        ("native_joint_w1_s3", True, 1.0, 3.0),
        ("native_scale_only_s2", False, 0.0, 2.0),
    )
    candidates.extend(
        Candidate(
            slug=slug,
            kind="native",
            joint_on=joint_on,
            joint_weight=joint_weight,
            scale_global_weight=scale_global_weight,
        )
        for slug, joint_on, joint_weight, scale_global_weight in native_specs
    )
    return candidates


def refine_candidates(
    best: Candidate,
    existing_slugs: set[str],
    *,
    limit: int = REFINE_PER_ROUND,
) -> list[Candidate]:
    proposals: list[Candidate] = []
    if best.kind == "generic":
        if best.profile == "uniform":
            proposals.append(replace(best, slug=f"{best.slug}_short", profile="short_focus"))
            proposals.append(replace(best, slug=f"{best.slug}_long", profile="long_focus"))
        elif best.profile == "short_focus":
            proposals.append(replace(best, slug=f"{best.slug}_unif", profile="uniform"))
            proposals.append(replace(best, slug=f"{best.slug}_long", profile="long_focus"))
        elif best.profile == "long_focus":
            proposals.append(replace(best, slug=f"{best.slug}_unif", profile="uniform"))
            proposals.append(replace(best, slug=f"{best.slug}_short", profile="short_focus"))
        elif best.profile == "short5":
            proposals.append(replace(best, slug=f"{best.slug}_unif", profile="uniform"))
            proposals.append(replace(best, slug=f"{best.slug}_short", profile="short_focus"))
            proposals.append(replace(best, slug=f"{best.slug}_long", profile="long_focus"))
        else:
            proposals.append(replace(best, slug=f"{best.slug}_unif", profile="uniform"))
        if best.joint_on and best.joint_weight is not None:
            for factor, label in ((0.5, "jwhalf"), (2.0, "jwdouble")):
                value = round(best.joint_weight * factor, 4)
                if 0.1 <= value <= 4.0 and abs(value - best.joint_weight) > 1e-6:
                    proposals.append(replace(best, slug=f"{best.slug}_{label}", joint_weight=value))
        if best.weight is not None:
            for factor, label in ((0.5, "whalf"), (2.0, "wdouble")):
                value = round(best.weight * factor, 4)
                if 0.02 <= value <= 0.4 and abs(value - best.weight) > 1e-6:
                    proposals.append(replace(best, slug=f"{best.slug}_{label}", weight=value))
        if best.temperature is not None:
            for factor, label in ((0.5, "thalf"), (2.0, "tdouble")):
                value = round(best.temperature * factor, 4)
                if 0.02 <= value <= 0.2 and abs(value - best.temperature) > 1e-6:
                    proposals.append(replace(best, slug=f"{best.slug}_{label}", temperature=value))
    else:
        if best.joint_weight is not None:
            for factor, label in ((0.5, "jwhalf"), (2.0, "jwdouble")):
                value = round(best.joint_weight * factor, 4)
                if 0.1 <= value <= 4.0 and abs(value - best.joint_weight) > 1e-6:
                    proposals.append(replace(best, slug=f"{best.slug}_{label}", joint_weight=value))
        if best.scale_global_weight is not None:
            for factor, label in ((0.5, "sghalf"), (2.0, "sgdouble")):
                value = round(best.scale_global_weight * factor, 4)
                if 0.5 <= value <= 4.0 and abs(value - best.scale_global_weight) > 1e-6:
                    proposals.append(replace(best, slug=f"{best.slug}_{label}", scale_global_weight=value))
    unique: list[Candidate] = []
    seen = set(existing_slugs)
    for candidate in proposals:
        if candidate.slug in seen:
            continue
        seen.add(candidate.slug)
        unique.append(candidate)
        if len(unique) >= limit:
            break
    return unique


def _proc_cmdline(pid: int) -> str:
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
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        state = stat.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state not in {"T", "t", "Z", "X"}


def _external_blockers() -> list[tuple[int, str]]:
    blockers: list[tuple[int, str]] = []
    needles = (
        "run_har_k10_jointcl_tune.sh",
        "run_har_k10_tune.sh",
        "run_pending_experiments_queue.py",
        "run_prune_baseline_ablation.py",
        "FedCSL_All.py",
    )
    self_pid = os.getpid()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid == self_pid:
            continue
        if not _pid_alive(pid):
            continue
        cmd = _proc_cmdline(pid)
        if not cmd:
            continue
        if any(needle in cmd for needle in needles):
            blockers.append((pid, cmd))
    har_pid: int | None = None
    if HAR_PID_FILE.is_file():
        try:
            har_pid = int(HAR_PID_FILE.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            har_pid = None
    if har_pid and _pid_alive(har_pid) and not any(pid == har_pid for pid, _ in blockers):
        blockers.append((har_pid, _proc_cmdline(har_pid) or "HAR queue"))
    return blockers


def _initial_state(datasets: list[str]) -> dict[str, Any]:
    step_keys = (
        "discovery",
        "paper_exp1",
        "paper_prune",
        "tuning_screen",
        "tuning_refine",
        "final_validation",
    )
    return {
        "updated_at": _now(),
        "queue": {
            "pid": os.getpid(),
            "status": "starting",
            "phase": "initializing",
            "current_dataset": None,
            "current_step": None,
            "waiting_for": None,
        },
        "datasets": {
            ds: {
                "order": idx + 1,
                "status": "pending",
                "steps": {key: "pending" for key in step_keys},
                "baseline": None,
                "paper_joint_scale": None,
                "paper_exp1": None,
                "prune": None,
                "best": None,
                "validation": None,
                "notes": [],
            }
            for idx, ds in enumerate(datasets)
        },
    }


def _save_state(state: dict[str, Any]) -> None:
    state["updated_at"] = _now()
    _atomic_write_json(PROGRESS_JSON, state)


def _set_step(state: dict[str, Any], dataset: str, step: str, status: str) -> None:
    state["datasets"][dataset]["steps"][step] = status
    state["queue"]["current_dataset"] = dataset
    state["queue"]["current_step"] = step
    state["queue"]["phase"] = f"{dataset} / {step}"
    _save_state(state)


def _run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("===== RUN", " ".join(cmd), flush=True)
    with log_path.open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(f"\n===== {_now()} RUN {' '.join(cmd)}\n")
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    print(f"===== END rc={proc.returncode} log={log_path}", flush=True)
    return proc.returncode


def _wait_for_exclusive_gpu(state: dict[str, Any], poll_sec: int = 20) -> None:
    last_report = 0.0
    first = True
    while True:
        blockers = _external_blockers()
        if not blockers:
            state["queue"]["waiting_for"] = None
            _save_state(state)
            if first:
                print(f"[{_now()}] GPU is free; starting queue", flush=True)
            else:
                print(f"[{_now()}] previous GPU work finished; starting queue", flush=True)
            return
        summary = ", ".join(f"{pid}:{cmd[:120]}" for pid, cmd in blockers[:4])
        state["queue"]["status"] = "waiting"
        state["queue"]["phase"] = "waiting for prior GPU queue to finish"
        state["queue"]["waiting_for"] = summary
        _save_state(state)
        now = time.monotonic()
        if last_report == 0.0 or now - last_report >= 60.0:
            print(f"[{_now()}] waiting for GPU blocker(s): {summary}", flush=True)
            last_report = now
        first = False
        time.sleep(max(5, int(poll_sec)))


def _plans_complete(dataset: str) -> bool:
    root = PLAN_ROOT / f"{dataset}_K{K}_alpha{ALPHA}" / "sax"
    return all((root / name).is_file() for name in SPREAD_FILES)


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


def _latest_exp1(dataset: str, method: str, arm: str) -> dict[str, Any] | None:
    latest = None
    for row in _read_jsonl(SCALE_TRANSFER_STATUS):
        if row.get("dataset") != dataset:
            continue
        if row.get("method") != method or row.get("arm") != arm:
            continue
        if row.get("phase") != "ft15" or row.get("status") != "ok":
            continue
        if row.get("ft100p_mean") is None:
            continue
        latest = row
    return latest


def _exp1_complete(dataset: str) -> bool:
    return all(
        _latest_exp1(dataset, method, arm) is not None
        for method in EXP1_METHODS
        for arm in EXP1_ARMS
    )


def _exp1_summary(dataset: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in EXP1_METHODS:
        method_rows: dict[str, Any] = {}
        for arm in EXP1_ARMS:
            row = _latest_exp1(dataset, method, arm)
            if row is None:
                method_rows[arm] = None
                continue
            method_rows[arm] = {
                "svm": row.get("svm_last"),
                "ft1": row.get("ft1p_mean"),
                "ft5": row.get("ft5p_mean"),
                "ft100": row.get("ft100p_mean"),
                "log": row.get("log"),
            }
        out[method] = method_rows
    return out


def _prune_status_path(dataset: str) -> Path:
    return PRUNE_ROOT / dataset / "status.jsonl"


def _latest_prune(dataset: str, method_id: str) -> dict[str, Any] | None:
    latest = None
    for row in _read_jsonl(_prune_status_path(dataset)):
        if row.get("dataset") != dataset or row.get("method_id") != method_id:
            continue
        if row.get("status") == "ok" and row.get("ft100p_mean") is not None:
            latest = row
    return latest


def _prune_complete(dataset: str) -> bool:
    return all(_latest_prune(dataset, method_id) is not None for method_id in PRUNE_METHOD_IDS)


def _prune_summary(dataset: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method_id in PRUNE_METHOD_IDS:
        row = _latest_prune(dataset, method_id)
        if row is None:
            out[method_id] = None
            continue
        out[method_id] = {
            "svm": row.get("svm_last"),
            "ft1": row.get("ft1p_mean"),
            "ft5": row.get("ft5p_mean"),
            "ft100": row.get("ft100p_mean"),
            "wall_sec": row.get("wall_sec"),
            "log": row.get("log"),
        }
    return out


def _run_discovery(dataset: str, log_path: Path) -> int:
    if _plans_complete(dataset):
        print(f"[{_now()}] discovery plans already complete for {dataset}", flush=True)
        return 0
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "export_discovery_plans.py"),
        "--dataset",
        dataset,
        "--num-clients",
        str(K),
        "--alphas",
        str(ALPHA),
        "--seed",
        str(SEED),
        "--methods",
        "sax",
        "--outdir",
        str(PLAN_ROOT),
    ]
    return _run_logged(cmd, log_path)


def _run_paper_exp1(dataset: str, log_path: Path) -> int:
    if _exp1_complete(dataset):
        print(f"[{_now()}] Exp1/ScaleCL transfer already complete for {dataset}", flush=True)
        return 0
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "run_scalecl_transfer.py"),
        "--phase",
        "ft15",
        "--datasets",
        dataset,
        "--methods",
        ",".join(EXP1_METHODS),
        "--arms",
        ",".join(EXP1_ARMS),
    ]
    return _run_logged(cmd, log_path)


def _run_paper_prune(dataset: str, log_path: Path) -> int:
    if _prune_complete(dataset):
        print(f"[{_now()}] prune sweep already complete for {dataset}", flush=True)
        return 0
    if not _plans_complete(dataset):
        print(f"[{_now()}] missing SAX plans for {dataset}; skipping prune sweep", flush=True)
        return 2
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "run_prune_acc_best_setting.py"),
        "--datasets",
        dataset,
        "--out-dir",
        str(PRUNE_ROOT / dataset),
    ]
    return _run_logged(cmd, log_path)


def _baseline_root(dataset: str) -> Path:
    return OUT_ROOT / dataset / "tuning" / "baseline"


def _candidate_root(dataset: str, slug: str) -> Path:
    return OUT_ROOT / dataset / "tuning" / "candidates" / slug


def _validation_root(dataset: str, seed: int) -> Path:
    return OUT_ROOT / dataset / "validation" / f"seed{seed}"


def _ok_record(
    root: Path,
    dataset: str,
    method: str,
    variant: str,
    seed: int,
) -> dict[str, Any] | None:
    paths = runner._paths(root)
    records = runner._load_latest_status(paths["status"])
    record = records.get((dataset, method, variant, K, ROUNDS, seed))
    if not record or record.get("status") != "ok":
        return None
    if str(record.get("ft_ratios")) != FT_RATIOS:
        return None
    if any(record.get(key) is None for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")):
        return None
    return record


def _candidate_metadata_matches(root: Path, candidate: Candidate) -> bool:
    stored = _load_json(root / "candidate.json")
    return stored == candidate.to_dict()


def _run_baseline(
    dataset: str,
    *,
    seed: int = SEED,
    root: Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], bool]:
    root = root or _baseline_root(dataset)
    paths = runner._paths(root)
    runner._ensure_dirs(paths)
    if not force:
        existing = _ok_record(root, dataset, "fedavg", "baseline", seed)
        if existing is not None:
            return existing, True
    tag = "baseline" if seed == SEED else f"baseline_seed{seed}"
    record = runner._run_job(
        paths=paths,
        dataset=dataset,
        method="fedavg",
        variant="baseline",
        num_clients=K,
        num_rounds=ROUNDS,
        seed=seed,
        alpha=ALPHA,
        batch_size=BATCH_SIZE,
        eval_last_n=EVAL_LAST_N,
        ft_ratios=FT_RATIOS,
        ft_seeds=FT_SEEDS,
        ft_val_split=FT_VAL_SPLIT,
        client_workers=WORKERS[dataset],
        transfer_weight=0.2,
        transfer_reduction="mean",
        transfer_temperature=0.1,
        tag=tag,
        force=force,
        extra_args=[],
        config_override="config/configAVG_FT20.yml",
    )
    runner._append_status(paths["status"], record)
    return record, False


def _run_candidate(
    dataset: str,
    candidate: Candidate,
    *,
    seed: int = SEED,
    root: Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], bool]:
    root = root or _candidate_root(dataset, candidate.slug)
    paths = runner._paths(root)
    runner._ensure_dirs(paths)
    if not force:
        existing = _ok_record(root, dataset, candidate.method, candidate.variant, seed)
        if existing is not None and _candidate_metadata_matches(root, candidate):
            return existing, True
    (root / "candidate.json").write_text(
        json.dumps(candidate.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tag = candidate.slug if seed == SEED else f"{candidate.slug}_seed{seed}"
    if candidate.kind == "generic":
        extra_args = [
            "--disable-joint-kd",
            "--disable-scale-cl",
            "--disable-scale-kd",
            "--disable-acf",
        ]
        if candidate.joint_on:
            extra_args.extend(
                [
                    "--enable-joint-cl",
                    "--loss-joint-weight",
                    str(candidate.joint_weight),
                ]
            )
            config_override = "config/har_fedavg_jointcl.yml"
        else:
            extra_args.extend(["--disable-joint-cl", "--loss-joint-weight", "0"])
            config_override = "config/configAVG_FT20.yml"
        record = runner._run_job(
            paths=paths,
            dataset=dataset,
            method="fedavg",
            variant="scalecl",
            num_clients=K,
            num_rounds=ROUNDS,
            seed=seed,
            alpha=ALPHA,
            batch_size=BATCH_SIZE,
            eval_last_n=EVAL_LAST_N,
            ft_ratios=FT_RATIOS,
            ft_seeds=FT_SEEDS,
            ft_val_split=FT_VAL_SPLIT,
            client_workers=WORKERS[dataset],
            transfer_weight=float(candidate.weight if candidate.weight is not None else 0.2),
            transfer_reduction="mean",
            transfer_temperature=float(
                candidate.temperature if candidate.temperature is not None else 0.1
            ),
            transfer_normalize_full=True,
            transfer_scale_weights=(
                None if candidate.scale_weights is None else list(candidate.scale_weights)
            ),
            transfer_symmetric=False,
            transfer_replace_existing=not candidate.joint_on,
            tag=tag,
            force=force,
            extra_args=extra_args,
            config_override=config_override,
        )
        runner._append_status(paths["status"], record)
        return record, False

    extra_args = [
        "--disable-joint-kd",
        "--disable-scale-kd",
        "--disable-acf",
        "--loss-scale-local-weight",
        "0",
        "--loss-scale-global-weight",
        str(candidate.scale_global_weight),
        "--enable-scale-cl",
    ]
    if candidate.joint_on:
        extra_args.extend(
            [
                "--enable-joint-cl",
                "--loss-joint-weight",
                str(candidate.joint_weight),
            ]
        )
    else:
        extra_args.extend(["--disable-joint-cl", "--loss-joint-weight", "0"])
    record = runner._run_job(
        paths=paths,
        dataset=dataset,
        method="fedcsl",
        variant="baseline",
        num_clients=K,
        num_rounds=ROUNDS,
        seed=seed,
        alpha=ALPHA,
        batch_size=BATCH_SIZE,
        eval_last_n=EVAL_LAST_N,
        ft_ratios=FT_RATIOS,
        ft_seeds=FT_SEEDS,
        ft_val_split=FT_VAL_SPLIT,
        client_workers=WORKERS[dataset],
        transfer_weight=0.2,
        transfer_reduction="mean",
        transfer_temperature=0.1,
        tag=tag,
        force=force,
        extra_args=extra_args,
        config_override="config/configACF.yml",
    )
    runner._append_status(paths["status"], record)
    return record, False


def _safe_run_baseline(
    dataset: str,
    *,
    seed: int = SEED,
    root: Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], bool]:
    try:
        return _run_baseline(dataset, seed=seed, root=root, force=force)
    except Exception as exc:
        return {"status": "fail", "error": f"{type(exc).__name__}:{exc}"}, False


def _safe_run_candidate(
    dataset: str,
    candidate: Candidate,
    *,
    seed: int = SEED,
    root: Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], bool]:
    try:
        return _run_candidate(dataset, candidate, seed=seed, root=root, force=force)
    except Exception as exc:
        return {"status": "fail", "error": f"{type(exc).__name__}:{exc}"}, False


def _load_existing_candidates(dataset: str) -> dict[str, Candidate]:
    out: dict[str, Candidate] = {}
    root = OUT_ROOT / dataset / "tuning" / "candidates"
    if not root.is_dir():
        return out
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        payload = _load_json(folder / "candidate.json")
        if payload is None:
            continue
        try:
            candidate = Candidate.from_dict(payload)
        except TypeError:
            continue
        if candidate.slug == folder.name:
            out[candidate.slug] = candidate
    return out


def _metric_value(record: dict[str, Any] | None, key: str) -> float | None:
    if not record or record.get("status") != "ok":
        return None
    value = record.get(key)
    return None if value is None else round(float(value), 6)


def _metrics(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not record or record.get("status") != "ok":
        return None
    svm = _metric_value(record, "svm_last")
    if svm is None:
        svm = _metric_value(record, "svm_last10")
    ft1 = _metric_value(record, "ft1p_mean")
    ft5 = _metric_value(record, "ft5p_mean")
    ft100 = _metric_value(record, "ft100p_mean")
    if ft1 is None or ft5 is None or ft100 is None:
        return None
    return {
        "ft1": ft1,
        "ft5": ft5,
        "ft100": ft100,
        "svm": svm,
        "wall_sec": record.get("wall_sec"),
        "log": record.get("pretrain_log") or record.get("log"),
        "status": record.get("status"),
        "error": record.get("error"),
    }


def _with_deltas(metrics: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(metrics)
    for key in ("ft1", "ft5", "ft100", "svm"):
        if baseline is None or out.get(key) is None or baseline.get(key) is None:
            out[f"delta_{key}"] = None
        else:
            out[f"delta_{key}"] = round(float(out[key]) - float(baseline[key]), 6)
    return out


def _rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        1 if item.get("ok") else 0,
        float(item["ft1"]) if item.get("ft1") is not None else -1e9,
        float(item["ft5"]) if item.get("ft5") is not None else -1e9,
        float(item["ft100"]) if item.get("ft100") is not None else -1e9,
        float(item["svm"]) if item.get("svm") is not None else -1e9,
    )


def _candidate_result(
    candidate: Candidate,
    record: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    metrics = _metrics(record)
    if metrics is None:
        return {
            "slug": candidate.slug,
            "kind": candidate.kind,
            "params": candidate.to_dict(),
            "ok": False,
            "status": record.get("status"),
            "error": record.get("error"),
            "ft1": None,
            "ft5": None,
            "ft100": None,
            "svm": None,
        }
    item = {
        "slug": candidate.slug,
        "kind": candidate.kind,
        "params": candidate.to_dict(),
        "ok": True,
        **_with_deltas(metrics, baseline_metrics),
    }
    return item


def _read_candidate_record(dataset: str, candidate: Candidate, seed: int = SEED) -> dict[str, Any]:
    root = _candidate_root(dataset, candidate.slug)
    record = _ok_record(root, dataset, candidate.method, candidate.variant, seed)
    if record is not None:
        return record
    paths = runner._paths(root)
    records = runner._load_latest_status(paths["status"])
    return records.get((dataset, candidate.method, candidate.variant, K, ROUNDS, seed)) or {
        "status": "fail",
        "error": "missing_record",
    }


def _aggregate_validation(
    dataset: str,
    best: Candidate,
    baseline_seed42: dict[str, Any] | None,
    best_seed42: dict[str, Any] | None,
    validation_dir: Path,
) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    for seed in VALIDATION_SEEDS:
        if seed == SEED:
            base_rec = baseline_seed42
            best_rec = best_seed42
        else:
            base_root = validation_dir / f"seed{seed}" / "baseline"
            best_root = validation_dir / f"seed{seed}" / "best"
            base_rec, _ = _safe_run_baseline(dataset, seed=seed, root=base_root)
            best_rec, _ = _safe_run_candidate(
                dataset,
                best,
                seed=seed,
                root=best_root,
            )
        base_metrics = _metrics(base_rec)
        best_metrics = _metrics(best_rec)
        row = {
            "seed": seed,
            "baseline_ok": base_metrics is not None,
            "best_ok": best_metrics is not None,
            "baseline": base_metrics,
            "best": best_metrics,
            "delta": None,
        }
        if base_metrics is not None and best_metrics is not None:
            row["delta"] = {
                key: round(float(best_metrics[key]) - float(base_metrics[key]), 6)
                for key in ("ft1", "ft5", "ft100")
            }
            if base_metrics.get("svm") is not None and best_metrics.get("svm") is not None:
                row["delta"]["svm"] = round(
                    float(best_metrics["svm"]) - float(base_metrics["svm"]), 6
                )
        per_seed.append(row)

    valid = [row for row in per_seed if row.get("delta") is not None]
    means: dict[str, Any] = {}
    for key in ("ft1", "ft5", "ft100", "svm"):
        values = [row["delta"][key] for row in valid if key in row["delta"]]
        means[f"delta_{key}"] = round(statistics.mean(values), 6) if values else None
    win_ft1 = sum(1 for row in valid if (row["delta"].get("ft1") or 0.0) > 1e-9)
    tie_ft1 = sum(1 for row in valid if abs(row["delta"].get("ft1") or 0.0) <= 1e-9)
    if means.get("delta_ft1") is not None and means["delta_ft1"] > 1e-9 and win_ft1 >= 2:
        status = "confirmed"
    elif means.get("delta_ft1") is not None and (
        means["delta_ft1"] > 1e-9 or (tie_ft1 == len(valid) and (means.get("delta_ft5") or 0.0) > 1e-9)
    ):
        status = "weak"
    elif valid:
        status = "not_confirmed"
    else:
        status = "failed"
    return {
        "seeds": per_seed,
        "valid_seed_count": len(valid),
        "mean": means,
        "wins_ft1": win_ft1,
        "ties_ft1": tie_ft1,
        "advantage_status": status,
    }


def _display_params(candidate: Candidate) -> str:
    if candidate.kind == "generic":
        profile = "uniform" if candidate.scale_weights is None else candidate.profile
        text = f"w={candidate.weight:g}, T={candidate.temperature:g}, {profile}"
        if candidate.joint_on:
            text += f", jw={candidate.joint_weight:g}"
        return text
    if candidate.joint_on:
        return f"native w_j={candidate.joint_weight:g}, w_sg={candidate.scale_global_weight:g}"
    return f"native ScaleCL only, w_sg={candidate.scale_global_weight:g}"


def _write_tuning_summary(
    dataset: str,
    baseline_metrics: dict[str, Any] | None,
    paper_joint_metrics: dict[str, Any] | None,
    ranked: list[dict[str, Any]],
    validation: dict[str, Any] | None,
) -> None:
    out_dir = OUT_ROOT / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _now(),
        "dataset": dataset,
        "protocol": {
            "k": K,
            "rounds": ROUNDS,
            "alpha": ALPHA,
            "seed": SEED,
            "eval_last_n": EVAL_LAST_N,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
            "ft_val_split": FT_VAL_SPLIT,
            "validation_seeds": list(VALIDATION_SEEDS),
        },
        "baseline": baseline_metrics,
        "paper_joint_scale": paper_joint_metrics,
        "ranked": ranked,
        "best": ranked[0] if ranked else None,
        "validation": validation,
    }
    _atomic_write_json(out_dir / "tuning_summary.json", payload)
    lines = [
        f"# FedCSL tuning summary — {dataset}",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- Protocol: K={K}, rounds={ROUNDS}, α={ALPHA}, seed={SEED}, "
        f"FT={FT_RATIOS} × {FT_SEEDS} seeds, SVM last round",
        "- Ranking: FT 1% first, then FT 5%, FT 100%, SVM; all candidates use standard synced FedAvg.",
        "",
    ]
    if baseline_metrics:
        lines.append(
            "- FedAvg baseline: "
            f"FT1={baseline_metrics['ft1']:.4f}, FT5={baseline_metrics['ft5']:.4f}, "
            f"FT100={baseline_metrics['ft100']:.4f}, SVM={baseline_metrics.get('svm')}"
        )
    if paper_joint_metrics:
        lines.append(
            "- Paper FedCSL joint_scale: "
            f"FT1={paper_joint_metrics['ft1']:.4f}, FT5={paper_joint_metrics['ft5']:.4f}, "
            f"FT100={paper_joint_metrics['ft100']:.4f}, SVM={paper_joint_metrics.get('svm')}"
        )
    lines.extend(
        [
            "",
            "| Rank | Candidate | Kind | Params | FT 1% | ΔFT 1% | FT 5% | ΔFT 5% | FT 100% | ΔFT 100% | SVM | ΔSVM | Status |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rank, item in enumerate(ranked, start=1):
        params = item.get("params") or {}
        candidate = Candidate.from_dict(params)
        def fmt(value: Any, signed: bool = False) -> str:
            if value is None:
                return "—"
            return f"{float(value):+.4f}" if signed else f"{float(value):.4f}"
        lines.append(
            f"| {rank} | `{item['slug']}` | {item['kind']} | {_display_params(candidate)} | "
            f"{fmt(item.get('ft1'))} | {fmt(item.get('delta_ft1'), True)} | "
            f"{fmt(item.get('ft5'))} | {fmt(item.get('delta_ft5'), True)} | "
            f"{fmt(item.get('ft100'))} | {fmt(item.get('delta_ft100'), True)} | "
            f"{fmt(item.get('svm'))} | {fmt(item.get('delta_svm'), True)} | "
            f"{'ok' if item.get('ok') else (item.get('status') or 'fail')} |"
        )
    if validation:
        lines.extend(
            [
                "",
                "## Multi-seed validation",
                "",
                f"- Advantage status: **{validation.get('advantage_status')}** "
                f"(valid seeds={validation.get('valid_seed_count')}, FT1 wins={validation.get('wins_ft1')})",
                f"- Mean ΔFT1={validation.get('mean', {}).get('delta_ft1')}, "
                f"mean ΔFT5={validation.get('mean', {}).get('delta_ft5')}, "
                f"mean ΔFT100={validation.get('mean', {}).get('delta_ft100')}",
                "",
                "| Seed | Baseline FT1 | Best FT1 | ΔFT1 | Baseline FT5 | Best FT5 | ΔFT5 | Baseline FT100 | Best FT100 | ΔFT100 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in validation.get("seeds", []):
            base = row.get("baseline") or {}
            best = row.get("best") or {}
            delta = row.get("delta") or {}
            def value(block: dict[str, Any], key: str) -> str:
                raw = block.get(key)
                return "—" if raw is None else f"{float(raw):.4f}"
            signed = "—" if delta.get("ft1") is None else f"{float(delta['ft1']):+.4f}"
            signed5 = "—" if delta.get("ft5") is None else f"{float(delta['ft5']):+.4f}"
            signed100 = "—" if delta.get("ft100") is None else f"{float(delta['ft100']):+.4f}"
            lines.append(
                f"| {row['seed']} | {value(base, 'ft1')} | {value(best, 'ft1')} | {signed} | "
                f"{value(base, 'ft5')} | {value(best, 'ft5')} | {signed5} | "
                f"{value(base, 'ft100')} | {value(best, 'ft100')} | {signed100} |"
            )
    lines.append("")
    (out_dir / "tuning_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _paper_joint_metrics(dataset: str) -> dict[str, Any] | None:
    row = _latest_exp1(dataset, "fedcsl", "joint_scale")
    return _metrics(row) if row is not None else None


def _run_tuning(
    dataset: str,
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    _set_step(state, dataset, "tuning_screen", "running")
    base_rec, _ = _safe_run_baseline(dataset)
    if (not isinstance(base_rec, dict) or base_rec.get("status") != "ok"):
        base_rec, _ = _safe_run_baseline(dataset, force=True)
    baseline_metrics = _metrics(base_rec)
    state["datasets"][dataset]["baseline"] = baseline_metrics
    _save_state(state)

    candidates = coarse_candidates()
    existing = _load_existing_candidates(dataset)
    for candidate in candidates:
        if candidate.slug in existing:
            record, _ = _safe_run_candidate(dataset, candidate)
        else:
            record, _ = _safe_run_candidate(dataset, candidate)
        status = record.get("status") if isinstance(record, dict) else "fail"
        print(
            f"[{_now()}] candidate={candidate.slug} status={status} "
            f"ft1={record.get('ft1p_mean') if isinstance(record, dict) else None}",
            flush=True,
        )
    _set_step(state, dataset, "tuning_screen", "done")

    _set_step(state, dataset, "tuning_refine", "running")
    existing = _load_existing_candidates(dataset)
    ranked: list[dict[str, Any]] = []
    for candidate in existing.values():
        record = _read_candidate_record(dataset, candidate)
        ranked.append(_candidate_result(candidate, record, baseline_metrics))
    ranked.sort(key=_rank_key, reverse=True)
    refine_plan_path = OUT_ROOT / dataset / "tuning" / "refine_plan.json"
    for refine_round in range(1, MAX_REFINE_ROUNDS + 1):
        if not ranked or not ranked[0].get("ok"):
            break
        best = Candidate.from_dict(ranked[0]["params"])
        refinements = refine_candidates(
            best,
            set(existing),
            limit=REFINE_PER_ROUND,
        )
        if not refinements:
            print(
                f"[{_now()}] refine round={refine_round} no unseen neighbors for {best.slug}",
                flush=True,
            )
            break
        payload = {
            "created_at": _now(),
            "round": refine_round,
            "source_best": best.to_dict(),
            "candidates": [item.to_dict() for item in refinements],
        }
        round_plan_path = OUT_ROOT / dataset / "tuning" / f"refine_plan_round{refine_round}.json"
        _atomic_write_json(round_plan_path, payload)
        _atomic_write_json(refine_plan_path, payload)
        for candidate in refinements:
            record, _ = _safe_run_candidate(dataset, candidate)
            print(
                f"[{_now()}] refine round={refine_round} candidate={candidate.slug} "
                f"status={record.get('status')} ft1={record.get('ft1p_mean')}",
                flush=True,
            )
            existing[candidate.slug] = candidate
        ranked = []
        for candidate in existing.values():
            record = _read_candidate_record(dataset, candidate)
            ranked.append(_candidate_result(candidate, record, baseline_metrics))
        ranked.sort(key=_rank_key, reverse=True)
    if not ranked:
        for candidate in existing.values():
            record = _read_candidate_record(dataset, candidate)
            ranked.append(_candidate_result(candidate, record, baseline_metrics))
        ranked.sort(key=_rank_key, reverse=True)
    _set_step(state, dataset, "tuning_refine", "done")

    if not ranked or not ranked[0].get("ok"):
        notes = state["datasets"][dataset]["notes"]
        notes.append("No tuning candidate completed successfully.")
        _save_state(state)
        return ranked, baseline_metrics, None

    best_candidate = Candidate.from_dict(ranked[0]["params"])
    state["datasets"][dataset]["best"] = {
        "slug": best_candidate.slug,
        "kind": best_candidate.kind,
        "params": best_candidate.to_dict(),
        "metrics": ranked[0],
    }
    state["datasets"][dataset]["paper_joint_scale"] = _paper_joint_metrics(dataset)
    _save_state(state)
    return ranked, baseline_metrics, best_candidate


def _combine_dataset_summary(
    dataset: str,
    exp1: dict[str, Any],
    prune: dict[str, Any],
    tuning_ranked: list[dict[str, Any]],
    baseline_metrics: dict[str, Any] | None,
    validation: dict[str, Any] | None,
) -> None:
    out_dir = OUT_ROOT / dataset
    payload = {
        "generated_at": _now(),
        "dataset": dataset,
        "exp1": exp1,
        "prune": prune,
        "baseline": baseline_metrics,
        "tuning": tuning_ranked[:10],
        "validation": validation,
    }
    _atomic_write_json(out_dir / "summary.json", payload)
    lines = [
        f"# New dataset experiment summary — {dataset}",
        "",
        f"- Generated: {payload['generated_at']}",
        "- Protocol: K=10, 20 rounds, α=0.1, seed=42, FT 1%/5%/100% × 3 seeds.",
        "",
        "## Exp1 / ScaleCL transfer",
        "",
        "| Method | Arm | FT 1% | FT 5% | FT 100% | SVM |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method in EXP1_METHODS:
        for arm in EXP1_ARMS:
            row = (exp1.get(method) or {}).get(arm) or {}
            lines.append(
                f"| {method} | {arm} | {row.get('ft1', '—') if row.get('ft1') is not None else '—'} | "
                f"{row.get('ft5', '—') if row.get('ft5') is not None else '—'} | "
                f"{row.get('ft100', '—') if row.get('ft100') is not None else '—'} | "
                f"{row.get('svm', '—') if row.get('svm') is not None else '—'} |"
            )
    lines.extend(
        [
            "",
            "## SCAP prune sweep",
            "",
            "| Arm | FT 1% | FT 5% | FT 100% | SVM |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method_id in PRUNE_METHOD_IDS:
        row = prune.get(method_id) or {}
        lines.append(
            f"| {method_id} | {row.get('ft1') if row.get('ft1') is not None else '—'} | "
            f"{row.get('ft5') if row.get('ft5') is not None else '—'} | "
            f"{row.get('ft100') if row.get('ft100') is not None else '—'} | "
            f"{row.get('svm') if row.get('svm') is not None else '—'} |"
        )
    if baseline_metrics:
        lines.extend(
            [
                "",
                "## Best tuned FedCSL vs FedAvg",
                "",
                f"- FedAvg baseline: FT1={baseline_metrics['ft1']:.4f}, "
                f"FT5={baseline_metrics['ft5']:.4f}, FT100={baseline_metrics['ft100']:.4f}",
            ]
        )
    if tuning_ranked:
        best = tuning_ranked[0]
        lines.append(
            f"- Best candidate: `{best['slug']}` ({best['kind']}), "
            f"FT1={best.get('ft1')}, ΔFT1={best.get('delta_ft1')}, "
            f"FT5={best.get('ft5')}, ΔFT5={best.get('delta_ft5')}, "
            f"FT100={best.get('ft100')}, ΔFT100={best.get('delta_ft100')}"
        )
    if validation:
        lines.append(f"- Advantage status: **{validation.get('advantage_status')}**")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _run_dataset(dataset: str, state: dict[str, Any]) -> None:
    logs = OUT_ROOT / "logs"
    ds_state = state["datasets"][dataset]
    ds_state["status"] = "running"
    state["queue"]["current_dataset"] = dataset
    _save_state(state)

    _set_step(state, dataset, "discovery", "running")
    discovery_rc = _run_discovery(dataset, logs / f"discovery_{dataset}.log")
    _set_step(state, dataset, "discovery", "done" if discovery_rc == 0 else "failed")

    _set_step(state, dataset, "paper_exp1", "running")
    exp1_rc = _run_paper_exp1(dataset, logs / f"exp1_{dataset}.log")
    exp1 = _exp1_summary(dataset)
    ds_state["paper_exp1"] = exp1
    _set_step(state, dataset, "paper_exp1", "done" if exp1_rc == 0 and _exp1_complete(dataset) else "failed")

    _set_step(state, dataset, "paper_prune", "running")
    prune_rc = _run_paper_prune(dataset, logs / f"prune_{dataset}.log")
    prune = _prune_summary(dataset)
    ds_state["prune"] = prune
    _set_step(
        state,
        dataset,
        "paper_prune",
        "done" if prune_rc == 0 and _prune_complete(dataset) else "failed",
    )

    tuning_ranked, baseline_metrics, best_candidate = _run_tuning(dataset, state)
    _set_step(state, dataset, "final_validation", "running")
    validation = None
    if best_candidate is not None:
        baseline_s42 = _ok_record(_baseline_root(dataset), dataset, "fedavg", "baseline", SEED)
        best_root42 = _candidate_root(dataset, best_candidate.slug)
        best_s42 = _ok_record(
            best_root42,
            dataset,
            best_candidate.method,
            best_candidate.variant,
            SEED,
        )
        validation = _aggregate_validation(
            dataset,
            best_candidate,
            baseline_s42,
            best_s42,
            _validation_root(dataset, SEED).parent,
        )
        ds_state["validation"] = validation
        _write_tuning_summary(
            dataset,
            baseline_metrics,
            _paper_joint_metrics(dataset),
            tuning_ranked,
            validation,
        )
        _set_step(
            state,
            dataset,
            "final_validation",
            "done" if validation.get("advantage_status") != "failed" else "failed",
        )
        if validation.get("advantage_status") in {"not_confirmed", "weak"}:
            ds_state["notes"].append(
                "Best FedCSL candidate did not show a robust FT1 advantage over FedAvg; "
                "see tuning_summary.md for best settings and gaps."
            )
    else:
        _set_step(state, dataset, "final_validation", "failed")
        ds_state["notes"].append("Tuning produced no usable candidate.")

    ds_ok = all(ds_state["steps"].get(key) == "done" for key in ("paper_exp1", "paper_prune", "tuning_screen", "tuning_refine", "final_validation"))
    advantage = (validation or {}).get("advantage_status")
    if not ds_ok:
        ds_state["status"] = "completed_with_errors"
    elif advantage == "confirmed":
        ds_state["status"] = "completed"
    else:
        ds_state["status"] = "completed_no_advantage"
    ds_state["exp1_rc"] = exp1_rc
    ds_state["prune_rc"] = prune_rc
    _combine_dataset_summary(
        dataset,
        exp1,
        prune,
        tuning_ranked,
        baseline_metrics,
        validation,
    )
    _save_state(state)


def _dry_run(datasets: list[str]) -> int:
    candidates = coarse_candidates()
    print(
        f"datasets={len(datasets)} coarse_candidates={len(candidates)} "
        f"{datasets}",
        flush=True,
    )
    for ds in datasets:
        print(
            f"- {ds}: discovery={'ok' if _plans_complete(ds) else 'TODO'} "
            f"exp1={'ok' if _exp1_complete(ds) else 'TODO'} "
            f"prune={'ok' if _prune_complete(ds) else 'TODO'} "
            f"existing_tuning={len(_load_existing_candidates(ds))}",
            flush=True,
        )
    print("candidate list:", flush=True)
    for candidate in candidates:
        print(f"  {candidate.slug}: {_display_params(candidate)}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-wait", action="store_true")
    parser.add_argument("--poll-sec", type=int, default=20)
    args = parser.parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(f"unsupported dataset {dataset!r}; choices={DATASETS}")
    if args.dry_run:
        return _dry_run(datasets)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    QUEUE_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUEUE_PID_FILE.write_text(f"{os.getpid()}\n", encoding="utf-8")
    state = _initial_state(datasets)
    state["queue"]["status"] = "waiting"
    _save_state(state)
    if not args.skip_wait:
        _wait_for_exclusive_gpu(state, poll_sec=args.poll_sec)
    state["queue"]["status"] = "running"
    state["queue"]["phase"] = "starting datasets"
    _save_state(state)
    try:
        for dataset in datasets:
            _run_dataset(dataset, state)
    except Exception as exc:
        state["queue"]["status"] = "failed"
        state["queue"]["phase"] = f"failed: {type(exc).__name__}: {exc}"
        _save_state(state)
        raise
    state["queue"]["status"] = "done"
    state["queue"]["phase"] = "all datasets finished"
    _save_state(state)
    print(f"[{_now()}] queue complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
