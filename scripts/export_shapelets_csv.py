# -*- coding: utf-8 -*-
"""从训练 checkpoint 导出 shapelet 波形为 CSV，供 R 作图。

产物（写到 论文撰写/灵感画图/data/）：
  shapelet_gallery.csv      : scale, sidx, t, mean_val（跨通道平均，全 8 尺度 × 前 20 个 shapelet）
  shapelet_multichannel.csv : scale, sidx, channel, t, val（每尺度选 1 个能量最大 shapelet，全通道）

用法:
  python scripts/export_shapelets_csv.py <checkpoint相对路径> <数据集名>
"""
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "dashboard"))

import inference  # noqa: E402

OUT_DIR = PROJECT_ROOT / "论文撰写" / "灵感画图" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ckpt_rel = sys.argv[1] if len(sys.argv) > 1 else "checkpoint/HAR/2026-11-03-15ft20r_har_fedcsl_HAR_model.pt"
    dataset = sys.argv[2] if len(sys.argv) > 2 else "HAR"

    enc = inference._build_encoder(dataset)
    inference._load_checkpoint(enc, ckpt_rel)
    blocks = enc.model.shapelets_euclidean.blocks

    gallery = []
    multich = []
    for r, blk in enumerate(blocks):
        W = blk.shapelets.detach().numpy()  # (C, N, L)
        C, N, L = W.shape
        mean_w = W.mean(axis=0)  # (N, L)
        n_show = min(N, 20)
        for s in range(n_show):
            for t in range(L):
                gallery.append((r, s, t, float(mean_w[s, t])))
        # 每尺度选能量最大的一个 shapelet，导出全通道
        s_star = int(np.argmax((W ** 2).sum(axis=(1, 2))))
        for ch in range(C):
            for t in range(L):
                multich.append((r, s_star, ch, t, float(W[ch, s_star, t])))

    with open(OUT_DIR / "shapelet_gallery.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scale", "sidx", "t", "mean_val"])
        w.writerows(gallery)
    with open(OUT_DIR / "shapelet_multichannel.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scale", "sidx", "channel", "t", "val"])
        w.writerows(multich)

    print(f"[export] {len(gallery)} rows -> shapelet_gallery.csv")
    print(f"[export] {len(multich)} rows -> shapelet_multichannel.csv")
    print(f"[export] scales: {len(blocks)}, channels: {C}")


if __name__ == "__main__":
    main()
