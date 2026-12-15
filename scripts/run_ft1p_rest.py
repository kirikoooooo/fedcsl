# -*- coding: utf-8 -*-
"""1% linear-head fine-tune on remaining alpha-paired checkpoints.

SpokenArabicDigits (20-round FedAvg/FedCSL) and LSST K=10 FedCSL are already done.
Epilepsy, Handwriting and NATOPS only have alpha=10, so they are not a pair.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY_BIN", sys.executable)
OUT = os.path.join(ROOT, "data", "ft1p_hetero_rest.md")

# dataset, algo, alpha, config, checkpoint relative to checkpoint/<dataset>/
JOBS = [
    ("PenDigits", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-04PenDigits20_fedcsl_a0.05_PenDigits_model.pt", "20-round K=10"),
    ("PenDigits", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-04PenDigits20_fedcsl_a10.0_PenDigits_model.pt", "20-round K=10"),
    ("PenDigits", "fedavg", "0.05", "config/configAVG.yml",
     "2026-12-05-04PenDigits20_fedavg_a0.05_PenDigits_model.pt", "20-round K=10"),
    ("PenDigits", "fedavg", "10.0", "config/configAVG.yml",
     "2026-12-05-04PenDigits20_fedavg_a10.0_PenDigits_model.pt", "20-round K=10"),
    ("ArticularyWordRecognition", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11ArticularyWordRecognition10_fedcsl_a0.05_ArticularyWordRecognition_model.pt", "10-round K=10"),
    ("ArticularyWordRecognition", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11ArticularyWordRecognition10_fedcsl_a10.0_ArticularyWordRecognition_model.pt", "10-round K=10"),
    ("FingerMovements", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11FingerMovements10_fedcsl_a0.05_FingerMovements_model.pt", "10-round K=10"),
    ("FingerMovements", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11FingerMovements10_fedcsl_a10.0_FingerMovements_model.pt", "10-round K=10"),
    ("JapaneseVowels", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11JapaneseVowels10_fedcsl_a0.05_JapaneseVowels_model.pt", "10-round K=10"),
    ("JapaneseVowels", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11JapaneseVowels10_fedcsl_a10.0_JapaneseVowels_model.pt", "10-round K=10"),
    ("Libras", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11Libras10_fedcsl_a0.05_Libras_model.pt", "10-round K=10"),
    ("Libras", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11Libras10_fedcsl_a10.0_Libras_model.pt", "10-round K=10"),
    ("RacketSports", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11RacketSports10_fedcsl_a0.05_RacketSports_model.pt", "10-round K=10"),
    ("RacketSports", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11RacketSports10_fedcsl_a10.0_RacketSports_model.pt", "10-round K=10"),
    ("UWaveGestureLibrary", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-11UWaveGestureLibrary10_fedcsl_a0.05_UWaveGestureLibrary_model.pt", "10-round K=10"),
    ("UWaveGestureLibrary", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-11UWaveGestureLibrary10_fedcsl_a10.0_UWaveGestureLibrary_model.pt", "10-round K=10"),
    ("LSST", "fedcsl", "0.05", "config/configACF.yml",
     "2026-12-05-00LSST10_K50_fedcsl_a0.05_LSST_model.pt", "10-round K=50"),
    ("LSST", "fedcsl", "10.0", "config/configACF.yml",
     "2026-12-05-01LSST10_K50_fedcsl_a10.0_LSST_model.pt", "10-round K=50"),
]


def _write(rows):
    lines = [
        "# 1% 标签线性头（其余成对权重）",
        "",
        "冻结 encoder，全训练集按类别抽 1%，3 个种子，完整测试集。",
        "SpokenArabicDigits 和 LSST K=10 已另报，这里不重复。",
        "Epilepsy、Handwriting、NATOPS 只有 α=10 的权重，没有放入。",
        "",
        "| dataset | protocol | method | α=0.05 | α=10 |",
        "|---|---|---|---:|---:|",
    ]
    groups = {}
    for r in rows:
        key = (r["dataset"], r["protocol"], r["algo"])
        groups.setdefault(key, {})[r["alpha"]] = r
    for key in groups:
        dataset, protocol, algo = key
        a0 = groups[key].get("0.05", {}).get("summary", "")
        a10 = groups[key].get("10.0", {}).get("summary", "")
        lines.append(f"| {dataset} | {protocol} | {algo} | {a0} | {a10} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.chdir(ROOT)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    rows = []
    for dataset, algo, alpha, config, name, protocol in JOBS:
        path = os.path.join(ROOT, "checkpoint", dataset, name)
        desc = f"ft1p_{dataset}_{algo}_a{alpha}"
        cmd = [
            PY, "-u", "FedCSL_All.py",
            "-dataset", dataset,
            "--config", config,
            "--dirichlet-alpha", alpha,
            "--num-client", "10",
            "--num-rounds", "0",
            "--seed", "42",
            "--ft-ratios", "0.01",
            "--load-state", path,
            "--description", desc,
        ]
        print(f"===== START {desc}", flush=True)
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        summary = None
        for line in proc.stdout:
            if (
                line.startswith("1.00%")
                or line.startswith("[fedcsl] loaded")
                or "Traceback" in line
                or line.startswith("IndexError")
                or line.startswith("Error")
            ):
                print(line, end="" if line.endswith("\n") else "\n", flush=True)
            if line.startswith("1.00%"):
                summary = line.strip().split("|", 1)[-1].strip()
        rc = proc.wait()
        rec = {
            "dataset": dataset,
            "algo": algo,
            "alpha": alpha,
            "protocol": protocol,
            "summary": summary if rc == 0 else "error",
            "rc": rc,
        }
        rows.append(rec)
        _write(rows)
        print(f"===== JOBDONE {desc} rc={rc} {summary}", flush=True)
        if rc != 0:
            raise SystemExit(rc)
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
