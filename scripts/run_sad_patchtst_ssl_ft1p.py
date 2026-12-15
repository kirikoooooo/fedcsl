# -*- coding: utf-8 -*-
"""SpokenArabicDigits: FedAvg + official PatchTST SSL, then 1% linear probe.

Same protocol as scripts/run_patchtst_ssl_ft1p.py. Two alphas, 5 rounds,
last-round global model, frozen encoder, stratified 1% of the full
training labels, 3 subset seeds.
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_patchtst_ssl_ft1p as ft
import run_patchtst_ssl_hetero_batch as batch

DATASET = "SpokenArabicDigits"
STATUS = os.path.join(ROOT, "result", "sad_patchtst_ssl_ft1p_status.jsonl")
OUT_MD = os.path.join(ROOT, "data", "SAD_patchtst_ssl_ft1p.md")


def _write_md(rows):
    lines = [
        "# SpokenArabicDigits PatchTST 联邦自监督，1% 线性头",
        "",
        "权重是同一套种子重训 5 轮后的最后一轮全局模型。编码器冻结。",
        "标注是完整训练集上分层抽取的 1%，3 个采样种子。测试集不裁剪。",
        "数字是 3 个种子的均值 ± 标准差。",
        "",
        "| alpha | 1% 线性头 |",
        "|---:|---:|",
    ]
    for alpha in batch.ALPHAS:
        it = next((r for r in rows if r.get("alpha") == alpha and r.get("mean") is not None), None)
        cell = "" if it is None else f"{it['mean']:.4f}±{it['std']:.4f}"
        lines.append(f"| {alpha} | {cell} |")
    lines.append("")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    os.makedirs(ft.CKPT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    rows = []
    if os.path.isfile(STATUS):
        with open(STATUS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    done = {r["alpha"] for r in rows if r.get("mean") is not None}
    x, y, x_test, y_test = batch._load(DATASET)
    patch, stride, num_patch = batch._choose_patch(x.shape[1])
    print(
        f"dataset={DATASET} train={x.shape} test={x_test.shape} "
        f"patch={patch} stride={stride} patches={num_patch}",
        flush=True,
    )
    for alpha in batch.ALPHAS:
        if alpha in done:
            print(f"skip alpha={alpha}", flush=True)
            continue
        t0 = time.perf_counter()
        ckpt = ft._ckpt_path(DATASET, alpha)
        try:
            if os.path.isfile(ckpt):
                payload = torch.load(ckpt, map_location=device)
                model = batch._build(
                    payload["c_in"], payload["seq_len"],
                    payload["patch"], payload["stride"], payload["num_patch"],
                ).to(device)
                model.load_state_dict(payload["state"])
                revin = batch.RevIN(payload["c_in"], affine=False).to(device)
                patch_i, stride_i = payload["patch"], payload["stride"]
            else:
                model, revin, payload = ft._train_final(
                    x, y, alpha, device, patch, stride, num_patch,
                )
                payload["dataset"] = DATASET
                patch_i, stride_i = patch, stride
                torch.save(payload, ckpt)
            train_repr = batch._embed(model, revin, x, device, patch_i, stride_i)
            test_repr = batch._embed(model, revin, x_test, device, patch_i, stride_i)
            accs = ft._ft1p(train_repr, test_repr, y, y_test)
            rec = {
                "dataset": DATASET,
                "alpha": alpha,
                "patch": patch_i,
                "stride": stride_i,
                "seeds": [round(a, 6) for a in accs],
                "mean": round(float(np.mean(accs)), 6),
                "std": round(float(np.std(accs)), 6),
                "minutes": round((time.perf_counter() - t0) / 60, 2),
                "ckpt": ckpt,
            }
        except Exception as exc:
            traceback.print_exc()
            rec = {
                "dataset": DATASET,
                "alpha": alpha,
                "mean": None,
                "error": repr(exc),
                "minutes": round((time.perf_counter() - t0) / 60, 2),
            }
            print(f"===== JOBFAIL alpha={alpha} {exc!r}", flush=True)
        rows.append(rec)
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        _write_md(rows)
        print(
            f"===== JOBDONE alpha={alpha} mean={rec.get('mean')} "
            f"std={rec.get('std')} {rec['minutes']}min",
            flush=True,
        )
        if rec.get("mean") is None:
            raise SystemExit(1)
    print("===== ALLDONE", flush=True)


if __name__ == "__main__":
    main()
