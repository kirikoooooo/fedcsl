#!/usr/bin/env python3
"""Complete the paper.MD first-tier baselines on HAR and SleepEDF.

Runs FedProx, FedBYOL, FedU2, and Orchestra under the same 20-round, 1%-label,
frozen-encoder protocol used by the recent FedAvg/FedCSL screen. SSL methods
use the established pretrain -> strip encoder -> linear-head workflow.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/opt/conda/envs/fedcsl/bin/python"
RECENT_DIR = ROOT / "task_logs/har_sleepedf_recent"
RECENT_ORCHESTRATOR = RECENT_DIR / "orchestrator.log"
REFINE_DONE = ROOT / "task_logs/har_sleepedf_refine/DONE"
OUT_DIR = ROOT / "task_logs/har_sleepedf_baselines"
RUNS_DIR = OUT_DIR / "runs"
CONFIG_DIR = OUT_DIR / "configs"
STRIPPED_DIR = OUT_DIR / "stripped"
SUMMARY_JSON = OUT_DIR / "summary.json"
SUMMARY_MD = OUT_DIR / "summary.md"

ALL_ALPHAS = (0.1, 10.0, 0.05, 0.3, 0.5, 1.0)
METHODS = ("fedprox", "fedbyol", "fedu2", "orchestra")
DISPLAY = {
    "fedavg": "FedAvg",
    "fedcsl": "FedCSL (tuned)",
    "fedprox": "FedProx",
    "fedbyol": "FedBYOL",
    "fedu2": "FedU2",
    "orchestra": "Orchestra",
}
ALGO = {"fedprox": "fedprox", "fedbyol": "byol", "fedu2": "fedu2", "orchestra": "orchestra"}
CONFIG = {
    "fedprox": ROOT / "config/configFedProx.yml",
    "fedbyol": ROOT / "config/configBYOL.yml",
    "fedu2": ROOT / "config/configFedU2.yml",
    "orchestra": ROOT / "config/configOrchestra.yml",
}
DATASETS: Dict[str, Dict[str, Any]] = {
    "HAR": {
        "batch": 32,
        "workers": 1,
        "timeout": 21600,
        "sleepedf_args": [],
        "num_classes": 6,
        "protocol_note": "full HAR training/test data",
    },
    "SleepEDF": {
        "batch": 32,
        "workers": 1,
        "timeout": 28800,
        "sleepedf_args": [
            "--sleepedf-train-fraction", "0.1",
            "--sleepedf-test-fraction", "0.2",
            "--sleepedf-subset-seed", "42",
        ],
        "num_classes": 5,
        "protocol_note": "fixed class-stratified subset: train=10%, test=20%, seed=42",
    },
}
FT_RE = re.compile(
    r"^\s*1\.00%\s*\|\s*(?P<accs>.*?)\|\s*"
    r"(?P<mean>[-+0-9.eE]+)\s*±\s*(?P<std>[-+0-9.eE]+)\s*$",
    re.MULTILINE,
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for path in (OUT_DIR, RUNS_DIR, CONFIG_DIR, STRIPPED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (OUT_DIR / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def fmt_alpha(alpha: float) -> str:
    return str(float(alpha))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def process_matches(fragment: str) -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", "replace"
            )
        except OSError:
            continue
        if fragment in cmdline and str(os.getpid()) != proc.name:
            return True
    return False


def wait_for_recent_queue(poll_sec: int) -> None:
    log("waiting for HAR/SleepEDF recent FedAvg/FedCSL queue to finish")
    absent_since: Optional[float] = None
    last_note = 0.0
    while True:
        text = (
            RECENT_ORCHESTRATOR.read_text(encoding="utf-8", errors="replace")
            if RECENT_ORCHESTRATOR.is_file() else ""
        )
        if "HAR/SleepEDF recent-protocol queue finished" in text:
            log("recent FedAvg/FedCSL queue reported DONE")
            break
        active = (
            process_matches("run_har_sleepedf_recent.py")
            or process_matches("har_sleep_recent_")
        )
        if active:
            absent_since = None
        else:
            if absent_since is None:
                absent_since = time.time()
            if time.time() - absent_since >= 1800:
                log("recent queue absent for 30m without DONE; starting baselines")
                return
        if time.time() - last_note >= 1800:
            results = len(list(RUNS_DIR.glob("**/*.json")))
            log(f"recent queue still active (baseline cache contains {results} cells)")
            last_note = time.time()
        time.sleep(poll_sec)

    log("waiting for second-stage FedCSL refinement")
    absent_since = None
    while not REFINE_DONE.is_file():
        active = process_matches("refine_har_sleepedf_tuning.py")
        if active:
            absent_since = None
        else:
            if absent_since is None:
                absent_since = time.time()
            if time.time() - absent_since >= 1800:
                log("refinement process absent for 30m without DONE; starting baselines")
                return
        time.sleep(poll_sec)
    log("second-stage refinement reported DONE")


def write_config(dataset: str, method: str) -> Path:
    base = yaml.safe_load(CONFIG[method].read_text(encoding="utf-8"))
    base["dataset"] = dataset
    base["algo"] = ALGO[method]
    base.setdefault("model", {}).setdefault("params", {}).update({
        "lr": 0.01,
        "batch_size": int(DATASETS[dataset]["batch"]),
        "wd": 0.0001,
        "gamma": 0.7,
        "beta": 0.4,
    })
    base.setdefault("federated", {}).update({
        "numClient": 10,
        "numRound": 20,
        "numEpoch": 1,
        "dirichlet_alpha": 0.1,
        "use_client_selection": False,
    })
    base.setdefault("ablation", {}).update({
        "UseJointKD": False,
        "UseJointCL": False,
        "UseScaleKD": False,
        "UseScaleCL": False,
        "UseACF": False,
    })
    base.setdefault("evaluation", {}).setdefault("linear_probe", {})["max_epoch"] = 30
    if method == "orchestra":
        base.setdefault("ssl", {})["deg_num_classes"] = int(DATASETS[dataset]["num_classes"])
    base["description"] = f"har_sleep_baseline_{dataset}_{method}"
    path = CONFIG_DIR / safe_name(dataset) / f"{method}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def write_ft_config(dataset: str) -> Path:
    base = yaml.safe_load((ROOT / "config/configACF.yml").read_text(encoding="utf-8"))
    base["dataset"] = dataset
    base["algo"] = "fedcsl"
    base.setdefault("federated", {}).update({
        "numClient": 10,
        "numRound": 0,
        "numEpoch": 1,
        "dirichlet_alpha": 0.1,
        "use_client_selection": False,
    })
    base.setdefault("evaluation", {}).setdefault("linear_probe", {})["max_epoch"] = 30
    base["description"] = f"har_sleep_baseline_{dataset}_ssl_ft"
    path = CONFIG_DIR / safe_name(dataset) / "ssl_ft.yml"
    path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def paths(dataset: str, method: str, alpha: float) -> Dict[str, Path]:
    directory = RUNS_DIR / safe_name(dataset) / method
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"a{fmt_alpha(alpha)}"
    return {
        "directory": directory,
        "result": directory / f"{stem}.json",
        "pretrain_log": directory / f"{stem}.pretrain.log",
        "ft_log": directory / f"{stem}.ft.log",
    }


def parse_ft_result(log_path: Path) -> Optional[Dict[str, Any]]:
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = list(FT_RE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    accs = [float(v) for v in re.findall(r"[-+0-9.eE]+", match.group("accs")) if v.strip()]
    return {
        "mean": float(match.group("mean")),
        "std": float(match.group("std")),
        "per_seed": accs,
    }


def common_args(dataset: str, method: str, alpha: float, config: Path, desc: str) -> List[str]:
    spec = DATASETS[dataset]
    return [
        "-dataset", dataset,
        "--config", str(config),
        "--algo", ALGO[method],
        "--num-client", "10",
        "--dirichlet-alpha", fmt_alpha(alpha),
        "--seed", "42",
        "--batch-size", str(spec["batch"]),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(spec["workers"]),
        "--eval-protocol", "svm",
        "--eval-every-n-rounds", "10000",
        "--eval-last-n-rounds", "1",
        "--eval-skip-round0",
        *spec["sleepedf_args"],
        "--description", desc,
    ]


def run_process(command: List[str], log_path: Path) -> int:
    env = os.environ.copy()
    env.update({
        "LC_ALL": "C",
        "FEDCSL_SVM_WORKERS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                              stderr=subprocess.STDOUT, check=False)
    return int(proc.returncode)


def find_ssl_checkpoint(dataset: str, desc: str, newer_than: float) -> Optional[Path]:
    pattern = str(ROOT / "checkpoint" / dataset / f"*{safe_name(desc)}*_model.pt")
    candidates = [
        Path(path) for path in glob.glob(pattern)
        if Path(path).is_file() and Path(path).stat().st_mtime >= newer_than - 5
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def run_plain(dataset: str, method: str, alpha: float, config_path: Path,
              result_path: Path, log_path: Path) -> Optional[Dict[str, Any]]:
    desc = f"har_sleep_baseline_{dataset}_{method}_a{fmt_alpha(alpha)}"
    command = [
        "timeout", "--signal=TERM", "--kill-after=60", str(DATASETS[dataset]["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        *common_args(dataset, method, alpha, config_path, desc),
        "--num-rounds", "20",
        "--ft-ratios", "0.01",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
    ]
    started = time.time()
    code = run_process(command, log_path)
    parsed = parse_ft_result(log_path) if code == 0 else None
    if parsed is None:
        return None
    return {
        "dataset": dataset,
        "method": method,
        "alpha": float(alpha),
        "status": "ok",
        "returncode": code,
        "elapsed_sec": round(time.time() - started, 3),
        "config_path": str(config_path),
        "log_path": str(log_path),
        **parsed,
    }


def run_ssl(dataset: str, method: str, alpha: float, config_path: Path,
            result_path: Path, pretrain_log: Path, ft_log: Path) -> Optional[Dict[str, Any]]:
    desc = f"har_sleep_baseline_{dataset}_{method}_a{fmt_alpha(alpha)}"
    started = time.time()
    pretrain_command = [
        "timeout", "--signal=TERM", "--kill-after=60", str(DATASETS[dataset]["timeout"]),
        PYTHON, "-u", "FedCSL_All.py",
        *common_args(dataset, method, alpha, config_path, desc),
        "--num-rounds", "20",
    ]
    code = run_process(pretrain_command, pretrain_log)
    if code != 0:
        return None
    checkpoint = find_ssl_checkpoint(dataset, desc, started)
    if checkpoint is None:
        with pretrain_log.open("a", encoding="utf-8") as handle:
            handle.write("\n[baseline] SSL checkpoint not found after pretrain\n")
        return None

    stripped = STRIPPED_DIR / safe_name(dataset) / f"{method}_a{fmt_alpha(alpha)}.pt"
    stripped.parent.mkdir(parents=True, exist_ok=True)
    strip_command = [PYTHON, "scripts/strip_ssl_ckpt.py", str(checkpoint), str(stripped)]
    if run_process(strip_command, ft_log) != 0:
        return None

    ft_config = write_ft_config(dataset)
    ft_desc = f"{desc}_ft"
    ft_command = [
        "timeout", "--signal=TERM", "--kill-after=60", "3600",
        PYTHON, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", str(ft_config),
        "--algo", "fedcsl",
        "--num-client", "10",
        "--num-rounds", "0",
        "--dirichlet-alpha", fmt_alpha(alpha),
        "--seed", "42",
        "--batch-size", str(DATASETS[dataset]["batch"]),
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--client-workers", str(DATASETS[dataset]["workers"]),
        "--load-state", str(stripped),
        *DATASETS[dataset]["sleepedf_args"],
        "--ft-ratios", "0.01",
        "--ft-seeds", "3",
        "--ft-val-split", "0.2",
        "--ft-min-samples", "50",
        "--description", ft_desc,
    ]
    with ft_log.open("a", encoding="utf-8") as handle:
        handle.write("\n===== downstream fine-tuning =====\n")
    code = run_process(ft_command, ft_log)
    parsed = parse_ft_result(ft_log) if code == 0 else None
    if parsed is None:
        return None
    return {
        "dataset": dataset,
        "method": method,
        "alpha": float(alpha),
        "status": "ok",
        "returncode": code,
        "elapsed_sec": round(time.time() - started, 3),
        "config_path": str(config_path),
        "pretrain_log_path": str(pretrain_log),
        "ft_log_path": str(ft_log),
        "checkpoint_path": str(checkpoint),
        "stripped_checkpoint_path": str(stripped),
        **parsed,
    }


def run_cell(dataset: str, method: str, alpha: float) -> Optional[Dict[str, Any]]:
    cell = paths(dataset, method, alpha)
    cached = load_json(cell["result"], None)
    if isinstance(cached, dict) and cached.get("status") == "ok":
        return cached
    config_path = write_config(dataset, method)
    for attempt in range(1, 3):
        log(f"START {dataset} {method} alpha={fmt_alpha(alpha)} attempt={attempt}")
        started = time.time()
        if method == "fedprox":
            record = run_plain(dataset, method, alpha, config_path,
                               cell["result"], cell["pretrain_log"])
        else:
            record = run_ssl(dataset, method, alpha, config_path, cell["result"],
                             cell["pretrain_log"], cell["ft_log"])
        elapsed = time.time() - started
        if record is not None:
            record["completed_at"] = now()
            atomic_write(cell["result"], json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            log(
                f"END {dataset} {method} alpha={fmt_alpha(alpha)} status=ok "
                f"acc={record['mean']:.4f} elapsed={elapsed / 60:.1f}m"
            )
            write_summary()
            return record
        log(f"FAILED {dataset} {method} alpha={fmt_alpha(alpha)} attempt={attempt}")
    return None


def recent_points(dataset: str, method: str) -> Dict[float, Optional[float]]:
    payload = load_json(RECENT_DIR / "summary.json", {})
    rows = payload.get("datasets", []) if isinstance(payload, dict) else []
    row = next((item for item in rows if item.get("dataset") == dataset), None)
    points = {alpha: None for alpha in ALL_ALPHAS}
    if isinstance(row, dict):
        values = row.get(method, {})
        for alpha in ALL_ALPHAS:
            value = values.get(fmt_alpha(alpha)) if isinstance(values, dict) else None
            if value is not None:
                points[alpha] = float(value)
    return points


def baseline_points(dataset: str, method: str) -> Dict[float, Optional[float]]:
    points = {alpha: None for alpha in ALL_ALPHAS}
    for alpha in ALL_ALPHAS:
        record = load_json(paths(dataset, method, alpha)["result"], None)
        if isinstance(record, dict) and record.get("status") == "ok":
            points[alpha] = float(record["mean"])
    return points


def write_summary() -> None:
    def fmt(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "-"

    ordered_alphas = (0.05, 0.1, 0.3, 0.5, 1.0, 10.0)
    lines = [
        "# HAR / SleepEDF first-tier baseline completion",
        "",
        f"Updated: {now()}",
        "",
        "Protocol: 20 federated rounds, K=10, seed=42, final-round frozen encoder, "
        "class-stratified 1% labeled training subset, linear head with 3 sampling seeds. "
        "HAR uses all data. SleepEDF uses the fixed diagnostic subset "
        "(train=10%, test=20%, subset seed=42). SSL baselines use pretrain -> strip "
        "encoder -> frozen linear-head evaluation.",
        "",
    ]
    payload: Dict[str, Any] = {
        "updated_at": now(),
        "methods": list(METHODS),
        "alphas": list(ordered_alphas),
        "datasets": [],
    }
    for dataset, spec in DATASETS.items():
        header = "| Method | " + " | ".join(fmt_alpha(alpha) for alpha in ordered_alphas) + " |"
        divider = "|---|---|" + "|".join("---:" for _ in ordered_alphas) + "|"
        points = {
            "fedavg": recent_points(dataset, "fedavg"),
            "fedcsl": recent_points(dataset, "fedcsl"),
        }
        for method in METHODS:
            points[method] = baseline_points(dataset, method)
        lines += [f"## {dataset}", "", f"Data protocol: {spec['protocol_note']}.", "",
                  header, divider]
        for method in ("fedavg", "fedprox", "fedbyol", "fedu2", "orchestra", "fedcsl"):
            lines.append(
                f"| {DISPLAY[method]} | "
                + " | ".join(fmt(points[method][alpha]) for alpha in ordered_alphas)
                + " |"
            )
        lines.append("")
        payload["datasets"].append({
            "dataset": dataset,
            "protocol_note": spec["protocol_note"],
            "points": {
                method: {fmt_alpha(alpha): points[method][alpha] for alpha in ordered_alphas}
                for method in points
            },
        })

    lines += [
        "## Cell status",
        "",
        "| Dataset | Method | " + " | ".join(fmt_alpha(a) for a in ordered_alphas) + " |",
        "|---|---|" + "|".join("---:" for _ in ordered_alphas) + "|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            states = []
            for alpha in ordered_alphas:
                record = load_json(paths(dataset, method, alpha)["result"], None)
                states.append("ok" if isinstance(record, dict) and record.get("status") == "ok" else "-")
            lines.append(f"| {dataset} | {DISPLAY[method]} | " + " | ".join(states) + " |")
    lines += ["", "Raw logs are under `task_logs/har_sleepedf_baselines/runs/`.", ""]
    atomic_write(SUMMARY_MD, "\n".join(lines))
    atomic_write(SUMMARY_JSON, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--alphas", nargs="*", type=float, default=None)
    parser.add_argument("--poll-sec", type=int, default=120)
    args = parser.parse_args()
    ensure_dirs()
    log("HAR/SleepEDF baseline completion orchestrator starting")
    if args.summary_only:
        write_summary()
        return 0
    if not args.no_wait:
        wait_for_recent_queue(args.poll_sec)
    datasets = args.datasets or list(DATASETS)
    methods = args.methods or list(METHODS)
    alphas = tuple(args.alphas) if args.alphas else ALL_ALPHAS
    unknown_datasets = [name for name in datasets if name not in DATASETS]
    unknown_methods = [name for name in methods if name not in METHODS]
    if unknown_datasets or unknown_methods:
        raise SystemExit(f"unknown datasets={unknown_datasets} methods={unknown_methods}")
    for dataset in datasets:
        log(f"===== baseline dataset {dataset} =====")
        for method in methods:
            log(f"===== baseline {dataset} / {method} =====")
            for alpha in alphas:
                try:
                    run_cell(dataset, method, alpha)
                except Exception as exc:
                    log(f"FAILED {dataset} {method} alpha={fmt_alpha(alpha)}: {exc}")
                write_summary()
    write_summary()
    log("HAR/SleepEDF baseline queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
