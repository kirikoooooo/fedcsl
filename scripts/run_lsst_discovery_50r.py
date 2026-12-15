# -*- coding: utf-8 -*-
"""LSST 50 轮 discovery 容量方案队列。

协议（与 data/LSST_results.md 对齐，轮次改为 50）:
  K=10, seed=42, batch=32, lr=0.01, local epoch=1, dist_measure=mix,
  SVM C 网格与 configSpilter / configACF 相同, client_workers=3,
  server/client GPU 0, 不做客户端选择。
  Spilter 与 discovery 共用 config/configSpilter.yml（gamma=0.7, local_top_m 由 CLI 覆盖）。
  FedCSL 对照用 config/configACF.yml（gamma=0.5，与主表 FedCSL 一致）。
  下游 SVM 只评最后 10 轮（--eval-last-rounds 10），指标为这 10 轮 testACC 均值。

用法:
  python scripts/run_lsst_discovery_50r.py --jobs scripts/jobs/lsst50_screen.json
  python scripts/run_lsst_discovery_50r.py --summarize
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
STATUS = os.path.join(_REPO_ROOT, "result", "discovery_plans", "lsst50_status.jsonl")
SUMMARY = os.path.join(_REPO_ROOT, "result", "discovery_plans", "lsst50_summary.csv")

COMMON = [
    "--num-client", "10",
    "--num-rounds", "50",
    "--seed", "42",
    "--server-gpu", "0",
    "--client-gpus", "0",
    "--client-workers", "3",
    "--eval-protocol", "svm",
    "--eval-last-rounds", "10",
    "--scale-memory-cache",
]


def _desc_final(job):
    # 日志文件名在 capacity 后缀写回 config 之前就定了，按传入的 --description 匹配。
    return job["desc"]


def _done_log(desc_final):
    pattern = os.path.join(_REPO_ROOT, "result", "LSST", f"*{desc_final}*.txt")
    cands = glob.glob(pattern)
    if not cands:
        return None
    path = max(cands, key=os.path.getmtime)
    text = open(path, encoding="utf-8", errors="replace").read()
    rounds = [int(m) for m in re.findall(r"round:(\d+) server aggregation", text)]
    if not rounds or max(rounds) < 49:
        return None
    pairs = re.findall(r"round:(\d+) server aggregation\s+testACC:([0-9.eE+-]+)", text)
    vals = [(int(r), float(a)) for r, a in pairs]
    last = [a for r, a in vals if r >= 40]
    if len(last) < 10:
        return None
    return path, sum(last) / len(last), last[-1]


def _run(job):
    desc = job["desc"]
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "LSST",
        "--config", job["config"],
        "--dirichlet-alpha", str(job["alpha"]),
        "--description", desc,
        *COMMON,
    ]
    if job.get("top_m") is not None:
        cmd += ["--spilter-top-m", str(job["top_m"])]
    if job.get("capacity_csv"):
        csv_path = job["capacity_csv"]
        if not os.path.isabs(csv_path):
            csv_path = os.path.join(_REPO_ROOT, csv_path)
        cmd += ["--capacity-csv", csv_path, "--capacity-eval", "union"]
    print("\n===== " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=_REPO_ROOT)
    elapsed = time.perf_counter() - t0
    final = _desc_final(job)
    found = _done_log(final)
    rec = dict(
        desc=desc, desc_final=final, alpha=job["alpha"], returncode=proc.returncode,
        seconds=round(elapsed, 1),
        log=None if not found else os.path.relpath(found[0], _REPO_ROOT).replace("\\", "/"),
        svm_last10=None if not found else round(found[1], 6),
        svm_last=None if not found else round(found[2], 6),
    )
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"===== done {desc} rc={proc.returncode} {elapsed/60:.1f} min "
          f"last10={rec['svm_last10']}", flush=True)
    return rec


def summarize():
    rows = []
    if os.path.isfile(STATUS):
        for line in open(STATUS, encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # 同一 desc 取最后一条成功记录
    best = {}
    for rec in rows:
        if rec.get("svm_last10") is None:
            continue
        best[rec["desc"]] = rec
    # 也扫日志，补 status 里没有的
    for path in glob.glob(os.path.join(_REPO_ROOT, "result", "LSST", "*LSST50*.txt")):
        text = open(path, encoding="utf-8", errors="replace").read()
        m = re.search(r"--description\s+(\S+)", text)
        if not m:
            continue
        desc = m.group(1)
        pairs = re.findall(r"round:(\d+) server aggregation\s+testACC:([0-9.eE+-]+)", text)
        vals = [(int(r), float(a)) for r, a in pairs]
        last = [a for r, a in vals if r >= 40]
        if len(last) < 10:
            continue
        am = re.search(r"effective_dirichlet_alpha:\s*([0-9.]+)", text)
        alpha = float(am.group(1)) if am else None
        rec = dict(
            desc=desc, alpha=alpha,
            svm_last10=round(sum(last) / len(last), 6),
            svm_last=round(last[-1], 6),
            log=os.path.relpath(path, _REPO_ROOT).replace("\\", "/"),
        )
        prev = best.get(desc)
        if prev is None or rec["svm_last10"] >= prev.get("svm_last10", -1):
            best[desc] = rec
    out_rows = sorted(best.values(), key=lambda r: (r.get("alpha") is None, r.get("alpha"), -r["svm_last10"]))
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    with open(SUMMARY, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["alpha", "desc", "svm_last10", "svm_last", "log"])
        w.writeheader()
        for rec in out_rows:
            w.writerow({k: rec.get(k) for k in w.fieldnames})
    print(f"{'alpha':>8} {'last10':>8} desc")
    for rec in out_rows:
        print(f"{rec.get('alpha')!s:>8} {rec['svm_last10']:8.4f} {rec['desc']}")
    print(f"[summary] {len(out_rows)} rows -> {SUMMARY}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略已完成的 desc，重跑")
    args = ap.parse_args()
    if args.summarize or not args.jobs:
        summarize()
        if not args.jobs:
            return
    jobs = json.load(open(args.jobs, encoding="utf-8"))
    done = set()
    if os.path.isfile(STATUS) and not args.force:
        for line in open(STATUS, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("svm_last10") is not None and rec.get("returncode") == 0:
                done.add(rec["desc"])
    pending = [j for j in jobs if args.force or j["desc"] not in done]
    print(f"[queue] {len(pending)} pending / {len(jobs)} jobs", flush=True)
    for i, job in enumerate(pending, 1):
        print(f"[queue] {i}/{len(pending)} {job['desc']}", flush=True)
        rec = _run(job)
        if rec["returncode"] != 0 or rec["svm_last10"] is None:
            print(f"[queue] STOP on failure: {job['desc']}", flush=True)
            sys.exit(rec["returncode"] or 1)
    summarize()


if __name__ == "__main__":
    main()
