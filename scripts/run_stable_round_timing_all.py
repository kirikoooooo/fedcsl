# -*- coding: utf-8 -*-
"""全 UEA30 + HAR：优化后代码的稳定轮训练计时（含 baseline）。

协议：
  K=10, α=0.1, seed=42, batch=32（重集可降）, client-workers=1
  rounds=6；统计 round≥1 的 timing train=
  跳过中途 SVM；FEDCSL_CAPACITY_SLOT_COMPUTE=active

开跑顺序：数据集按 proxy=n·C·T² 升序；每数据集内方法按预计速度：
  fedavg → spilter_m4 → fedprox → fedcsl → fedbyol → fedu2 → orchestra

结果：data/stable_round_timing.md / .json（每完成一格刷新）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT_DIR = ROOT / "task_logs" / "stable_round_timing"
DATA_MD = ROOT / "data" / "stable_round_timing.md"
DATA_JSON = ROOT / "data" / "stable_round_timing.json"
DOC = ROOT / "docs" / "stable_round_timing.md"
HAR_ABLATION_JSON = ROOT / "data" / "loss_timing_ablation_HAR.json"

UEA30 = [
    "ArticularyWordRecognition",
    "AtrialFibrillation",
    "BasicMotions",
    "CharacterTrajectories",
    "Cricket",
    "DuckDuckGeese",
    "EigenWorms",
    "Epilepsy",
    "EthanolConcentration",
    "ERing",
    "FaceDetection",
    "FingerMovements",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "InsectWingbeat",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "MotorImagery",
    "NATOPS",
    "PenDigits",
    "PEMS-SF",
    "PhonemeSpectra",
    "RacketSports",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "StandWalkJump",
    "UWaveGestureLibrary",
]

LOW_MEM = {
    "DuckDuckGeese": 4,
    "PenDigits": 16,
    "FaceDetection": 16,
    "Heartbeat": 8,
    "EigenWorms": 4,
    "InsectWingbeat": 8,
    "PhonemeSpectra": 16,
    "MotorImagery": 8,
    "PEMS-SF": 8,
}

_OFF_ALL = [
    "--disable-joint-cl", "--disable-joint-kd",
    "--disable-scale-cl", "--disable-scale-kd",
    "--disable-acf",
    "--loss-joint-weight", "0",
    "--loss-scale-local-weight", "0",
    "--loss-scale-global-weight", "0",
]

# 预计由快到慢
ARMS = {
    "fedavg": {
        "desc": "FedAvg (local InfoNCE + structure)",
        "extra": ["--algo", "fedavg", *_OFF_ALL],
        "config_har": "config/configAVG.yml",
        "config_uea": "config/configUEA30FedAvg.yml",
    },
    "spilter_m4": {
        "desc": "Spilter top-m=4",
        "extra": ["--algo", "spilter", "--spilter-top-m", "4"],
        "config_har": "config/configSpilter.yml",
        "config_uea": "config/configSpilter.yml",
    },
    "fedprox": {
        "desc": "FedProx",
        "extra": ["--algo", "fedprox", *_OFF_ALL],
        "config_har": "config/configFedProx.yml",
        "config_uea": "config/configFedProx.yml",
    },
    "fedcsl": {
        "desc": "Full FedCSL",
        "extra": ["--algo", "fedcsl"],
        "config_har": "config/configHARScaleBest.yml",
        "config_uea": "config/configUEA30Hetero.yml",
    },
    "fedbyol": {
        "desc": "FedBYOL",
        "extra": ["--algo", "byol"],
        "config_har": "config/configBYOL.yml",
        "config_uea": "config/configBYOL.yml",
    },
    "fedu2": {
        "desc": "FedU2",
        "extra": ["--algo", "fedu2"],
        "config_har": "config/configFedU2.yml",
        "config_uea": "config/configFedU2.yml",
    },
    "orchestra": {
        "desc": "Orchestra",
        "extra": ["--algo", "orchestra"],
        "config_har": "config/configOrchestra.yml",
        "config_uea": "config/configOrchestra.yml",
    },
}
ARM_ORDER = list(ARMS.keys())

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
)
CLIENT_TIME_RE = re.compile(r"\[client-time\]\s+round=(?P<round>\d+)\s+(?P<body>.+)$")
CLIENT_ONE_RE = re.compile(r"c(\d+):([0-9.]+)s")


def _series_len_from_line(line: str) -> int:
    body = line.strip()
    if ":" in body:
        parts = body.split(":")
        if len(parts) >= 2:
            return max(1, parts[0].count(",") + 1) if "," in parts[0] else max(1, parts[1].count(",") + 1)
    return max(1, body.count(",") + 1)


def _parse_ts_meta(path: Path) -> tuple[int, int, int]:
    dims = length = None
    n = 0
    sample_lens: list[int] = []
    in_data = False
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not in_data:
                if s.startswith("@dimensions"):
                    dims = int(s.split()[-1])
                elif s.startswith("@seriesLength"):
                    length = int(s.split()[-1])
                elif s.lower().startswith("@data"):
                    in_data = True
                continue
            if s:
                n += 1
                if length is None and len(sample_lens) < 64:
                    try:
                        sample_lens.append(_series_len_from_line(s))
                    except Exception:
                        pass
    if dims is None or n <= 0:
        raise ValueError(f"bad ts meta: {path}")
    if length is None:
        if not sample_lens:
            raise ValueError(f"no seriesLength and no samples: {path}")
        length = int(statistics.median(sample_lens))
    return n, dims, length


def probe_dataset(name: str) -> dict:
    if name == "HAR":
        import torch

        tr = torch.load(ROOT / "HAR" / "train.pt", map_location="cpu")
        x = tr["samples"] if isinstance(tr, dict) else tr[0]
        x = torch.as_tensor(x)
        if x.ndim != 3:
            raise ValueError("HAR unexpected shape")
        if x.shape[1] <= 64:
            n, c, t = map(int, x.shape)
        else:
            n, t, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        return {"dataset": name, "n": n, "C": c, "T": t, "proxy": n * c * (t ** 2)}

    d = ROOT / "Multivariate_ts" / name
    train = d / f"{name}_TRAIN.ts"
    if not train.exists():
        cands = list(d.glob("*TRAIN.ts"))
        if not cands:
            raise FileNotFoundError(train)
        train = cands[0]
    n, c, t = _parse_ts_meta(train)
    return {"dataset": name, "n": n, "C": c, "T": t, "proxy": n * c * (t ** 2)}


def parse_log(path: Path) -> dict:
    trains, client_max = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TIMING_RE.search(line)
        if m and int(m.group("round")) >= 1:
            trains.append(float(m.group("train")))
        m = CLIENT_TIME_RE.search(line)
        if m and int(m.group("round")) >= 1:
            vals = [float(x) for _, x in CLIENT_ONE_RE.findall(m.group("body"))]
            if vals:
                client_max.append(max(vals))
    return {
        "train_mean": statistics.mean(trains) if trains else None,
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
        "n_stable": len(trains),
        "client_max_mean": statistics.mean(client_max) if client_max else None,
    }


def cell_key(dataset: str, method: str) -> str:
    return f"{dataset}::{method}"


def write_outputs(meta: list[dict], results: list[dict], note: str = "") -> None:
    by = {(r["dataset"], r["method"]): r for r in results}
    total = len(meta) * len(ARM_ORDER)
    ok = sum(1 for r in results if r.get("status") == "ok")
    fail = sum(1 for r in results if r.get("status") == "fail")
    pending = total - ok - fail

    # 宽表：每数据集一行，各方法 train_mean
    lines = [
        "# 全数据集稳定轮训练时间（优化后代码 + baseline）",
        "",
        f"- 更新：{datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}",
        "- 方法：`fedavg` / `spilter_m4` / `fedprox` / `fedcsl` / `fedbyol` / `fedu2` / `orchestra`",
        "- 协议：K=10 / α=0.1 / seed=42 / workers=1 / 6 轮 / 跳过中途 SVM / `FEDCSL_CAPACITY_SLOT_COMPUTE=active`",
        "- 统计：round≥1 的 `timing train=` 均值（秒）；数据集按 proxy 升序，方法按预计速度",
        f"- 进度：ok {ok} / fail {fail} / pending {pending}（共 {total} 格）",
    ]
    if note:
        lines.append(f"- 备注：{note}")
    header = "| # | dataset | proxy | " + " | ".join(ARM_ORDER) + " |"
    sep = "|---:|---|---:|" + "|".join(["---:"] * len(ARM_ORDER)) + "|"
    lines += ["", "## 稳定轮 train_mean（s）", "", header, sep]
    for i, m in enumerate(meta, 1):
        cells = []
        for arm in ARM_ORDER:
            r = by.get((m["dataset"], arm))
            if r is None:
                cells.append("-")
            elif r.get("status") == "ok":
                cells.append(f"{r['train_mean']:.2f}")
            else:
                cells.append("fail")
        lines.append(
            f"| {i} | {m['dataset']} | {m['proxy']} | " + " | ".join(cells) + " |"
        )

    lines += ["", "## 明细（最近完成）", "",
              "| dataset | method | batch | train_mean±std | client_max | wall | status | source |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    # 只列已出结果，按 meta×arm 序
    for m in meta:
        for arm in ARM_ORDER:
            r = by.get((m["dataset"], arm))
            if r is None:
                continue
            if r.get("status") == "ok":
                cm = "-" if r.get("client_max_mean") is None else f"{r['client_max_mean']:.2f}"
                lines.append(
                    f"| {m['dataset']} | {arm} | {r.get('batch', '-')} | "
                    f"{r['train_mean']:.2f}±{r.get('train_std', 0):.2f} | {cm} | "
                    f"{r.get('wall_sec', 0):.1f} | ok | {r.get('source', 'run')} |"
                )
            else:
                lines.append(
                    f"| {m['dataset']} | {arm} | {r.get('batch', '-')} | - | - | "
                    f"{r.get('wall_sec', 0):.1f} | fail:{r.get('error', '')[:36]} | {r.get('source', 'run')} |"
                )
    lines.append("")
    DATA_MD.write_text("\n".join(lines), encoding="utf-8")
    DOC.write_text(
        "\n".join(
            [
                "# 稳定轮训练时间（UEA30+HAR，含 baseline）",
                "",
                "驱动：`scripts/run_stable_round_timing_all.py`",
                "结果：`data/stable_round_timing.md` / `.json`",
                "日志：`task_logs/stable_round_timing/`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "arms": ARM_ORDER,
        "meta": meta,
        "results": results,
        "progress": {"ok": ok, "fail": fail, "pending": pending, "total": total},
    }
    DATA_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[update] ok={ok} fail={fail} pending={pending}/{total}", flush=True)


def run_one(dataset: str, method: str, rounds: int, seed: int, batch: int) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / f"{dataset}_{method}_r{rounds}.log"
    arm = ARMS[method]
    cfg = arm["config_har"] if dataset == "HAR" else arm["config_uea"]
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": "active",
        "FEDCSL_BATCHED_SCALE": os.environ.get("FEDCSL_BATCHED_SCALE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", dataset,
        "--config", cfg,
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", str(seed),
        "--batch-size", str(batch),
        "--client-workers", "1",
        "--server-gpu", "0",
        "--client-gpus", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"stable_timing_{dataset}_{method}",
        *arm["extra"],
    ]
    print(f"===== START {dataset}/{method} batch={batch} =====", flush=True)
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# dataset={dataset} method={method} batch={batch}\n")
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        return {
            "dataset": dataset, "method": method, "status": "fail", "batch": batch,
            "wall_sec": wall, "error": f"rc={proc.returncode}", "log": str(log), "source": "run",
        }
    stats = parse_log(log)
    if stats["train_mean"] is None:
        return {
            "dataset": dataset, "method": method, "status": "fail", "batch": batch,
            "wall_sec": wall, "error": "no_stable_timing", "log": str(log), "source": "run",
        }
    stats.update({
        "dataset": dataset, "method": method, "status": "ok", "batch": batch,
        "wall_sec": wall, "log": str(log), "source": "run",
    })
    print(
        f"===== DONE {dataset}/{method} train_mean={stats['train_mean']:.2f}s wall={wall:.1f}s =====",
        flush=True,
    )
    return stats


def migrate_old_fedcsl(results: list[dict]) -> list[dict]:
    """旧 JSON 无 method 字段时视为 fedcsl。"""
    if not DATA_JSON.exists():
        return results
    prev = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    have = {(r["dataset"], r["method"]) for r in results}
    for r in prev.get("results", []):
        if r.get("status") != "ok":
            continue
        method = r.get("method", "fedcsl")
        # 旧单方法跑的日志文件名无 method
        if "method" not in r:
            method = "fedcsl"
        key = (r["dataset"], method)
        if key in have:
            continue
        nr = dict(r)
        nr["method"] = method
        nr.setdefault("source", "resume_fedcsl")
        results.append(nr)
        have.add(key)
    return results


def import_har_ablation(results: list[dict]) -> list[dict]:
    if not HAR_ABLATION_JSON.exists():
        return results
    payload = json.loads(HAR_ABLATION_JSON.read_text(encoding="utf-8"))
    abl = payload.get("results", {})
    mapping = {
        "fedavg": "fedavg",
        "fedprox": "fedprox",
        "fedbyol": "fedbyol",
        "fedu2": "fedu2",
        "orchestra": "orchestra",
        "spilter_m4": "spilter_m4",
        "full": "fedcsl",
    }
    have = {(r["dataset"], r["method"]) for r in results}
    for src, method in mapping.items():
        if ("HAR", method) in have:
            continue
        row = abl.get(src)
        if not row or "train_mean" not in row:
            continue
        results.append({
            "dataset": "HAR",
            "method": method,
            "status": "ok",
            "batch": 32,
            "train_mean": float(row["train_mean"]),
            "train_std": float(row.get("train_std") or 0.0),
            "n_stable": int(row.get("n") or 0),
            "client_max_mean": row.get("client_max_mean"),
            "wall_sec": 0.0,
            "source": "har_loss_timing_ablation",
            "log": row.get("log"),
        })
        have.add(("HAR", method))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", default="", help="comma list; empty=UEA30+HAR")
    ap.add_argument("--methods", default="", help="comma list; empty=all arms")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--no-import-har", action="store_true")
    args = ap.parse_args()

    names = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else (UEA30 + ["HAR"])
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else list(ARM_ORDER)
    for m in methods:
        if m not in ARMS:
            raise SystemExit(f"unknown method {m}; choose from {ARM_ORDER}")

    meta = []
    for name in names:
        try:
            meta.append(probe_dataset(name))
            print(
                f"probe {name}: n={meta[-1]['n']} C={meta[-1]['C']} T={meta[-1]['T']} proxy={meta[-1]['proxy']}",
                flush=True,
            )
        except Exception as e:
            print(f"probe FAIL {name}: {e}", flush=True)
            meta.append({"dataset": name, "n": 0, "C": 0, "T": 0, "proxy": 10**18, "probe_error": str(e)})
    meta.sort(key=lambda m: (m["proxy"], m["dataset"]))

    results: list[dict] = []
    if args.resume:
        results = migrate_old_fedcsl(results)
        print(f"resume fedcsl/migrated ok cells≈{sum(1 for r in results if r.get('status')=='ok')}", flush=True)
    if not args.no_import_har:
        before = len(results)
        results = import_har_ablation(results)
        print(f"import HAR ablation +{len(results)-before}", flush=True)

    write_outputs(meta, results, note="queued")
    if args.probe_only:
        return

    done = {(r["dataset"], r["method"]) for r in results if r.get("status") == "ok"}
    for m in meta:
        ds = m["dataset"]
        if m.get("probe_error"):
            for method in methods:
                if (ds, method) in done:
                    continue
                results.append({
                    "dataset": ds, "method": method, "status": "fail",
                    "batch": LOW_MEM.get(ds, 32), "wall_sec": 0.0,
                    "error": f"probe:{m['probe_error']}", "source": "probe",
                })
            write_outputs(meta, results)
            continue
        for method in methods:
            if (ds, method) in done:
                print(f"SKIP {ds}/{method}", flush=True)
                continue
            batch = LOW_MEM.get(ds, 32)
            r = run_one(ds, method, args.rounds, args.seed, batch)
            if r["status"] == "fail" and batch > 4:
                log_txt = Path(r["log"]).read_text(encoding="utf-8", errors="replace") if r.get("log") else ""
                low = log_txt.lower()
                if "out of memory" in low or ("cuda" in low and "memory" in low):
                    batch2 = max(4, batch // 2)
                    print(f"RETRY {ds}/{method} batch={batch2}", flush=True)
                    r = run_one(ds, method, args.rounds, args.seed, batch2)
            results.append(r)
            if r.get("status") == "ok":
                done.add((ds, method))
            write_outputs(meta, results)

    write_outputs(meta, results, note="finished")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
