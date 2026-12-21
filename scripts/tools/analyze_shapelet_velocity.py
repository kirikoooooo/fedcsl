#!/usr/bin/env python3
"""Shapelet 更新速度分析：从 --save-rounds 每轮 ckpt 算每槽更新轨迹。

指标：
  - per-slot velocity: 每轮全局模型该槽参数相对位移（‖Δθ_r‖/‖θ_20‖ 归一），
    对 r=1..20 取平均；
  - 累积位移: ‖θ_20 - θ_1‖ / ‖θ_20‖ 每槽；
  - 慢更新槽占比（velocity < 阈值的槽比例）。
图：velocity 直方图 + 每尺度平均 velocity + 逐轮累积位移曲线。
输出：result/shapelet_velocity/summary.md + PNG。
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result" / "shapelet_velocity"
CKPT_DIR = OUT / "ckpts"

SUB_BLOCKS = [
    ("eu", re.compile(r"shapelets_euclidean\.blocks\.(\d+)\.shapelets$")),
    ("co", re.compile(r"shapelets_cosine\.blocks\.(\d+)\.shapelets$")),
    ("cc", re.compile(r"shapelets_cross_correlation\.blocks\.(\d+)\.shapelets\.weight$")),
]


def load_state(p: Path) -> dict:
    st = torch.load(str(p), map_location="cpu", weights_only=True)
    while isinstance(st, dict) and len(st) == 1:
        v = next(iter(st.values()))
        if not isinstance(v, dict):
            break
        st = v
    if isinstance(st, dict) and "state_dict" in st:
        st = st["state_dict"]

    def norm_key(k: str) -> str:
        for prefix in ("encoder.model.", "server_model.", "model.", "encoder."):
            if k.startswith(prefix):
                return k[len(prefix):]
        return k
    return {norm_key(k): v for k, v in st.items()}


def slot_params(state: dict) -> list[dict]:
    """每个槽位一条参数记录：{sub, scale, slot, key, tensor}。"""
    slots = []
    for sub, pat in SUB_BLOCKS:
        for k, v in state.items():
            m = pat.match(k)
            if not m:
                continue
            scale = int(m.group(1))
            if sub == "cc":
                t = v.numpy().transpose(1, 0, 2)  # (C, N, L)
            else:
                t = v.numpy()
            C, N, L = t.shape
            for j in range(N):
                slots.append({
                    "sub": sub, "scale": scale, "slot": j,
                    "key": k, "vec": t[:, j].reshape(-1).astype(np.float64),
                })
    return slots


def main() -> None:
    rounds = sorted(
        int(re.search(r"round(\d+)$", p.stem).group(1))
        for p in CKPT_DIR.glob("*round*.pt")
        if re.search(r"round(\d+)$", p.stem)
    )
    if len(rounds) < 3:
        raise SystemExit(f"need >= 3 round ckpts, got {len(rounds)}: {CKPT_DIR}")
    ckpt_path = {
        r: next(p for p in CKPT_DIR.glob(f"*round{r}.pt") if re.search(rf"round{r}$", p.stem))
        for r in rounds
    }
    states = {r: load_state(ckpt_path[r]) for r in rounds}
    slots = slot_params(states[rounds[-1]])
    n = len(slots)
    print(f"rounds={rounds} slots={n}", flush=True)

    # 每槽轨迹：vec 序列
    traj = {s["key"]: [] for s in slots}
    for r in rounds:
        st = states[r]
        by_key = {s["key"]: s for s in slot_params(st)}
        for s in slots:
            w = by_key.get(s["key"])
            traj[s["key"]].append(w["vec"] if w is not None else s["vec"])

    vel, cum = [], []
    for s in slots:
        seq = traj[s["key"]]
        ref = np.linalg.norm(seq[-1])
        ref = ref if ref > 1e-12 else 1.0
        deltas = [np.linalg.norm(seq[i] - seq[i - 1]) / ref for i in range(1, len(seq))]
        vel.append(float(np.mean(deltas)))
        cum.append(float(np.linalg.norm(seq[-1] - seq[0]) / ref))
    vel = np.array(vel)
    cum = np.array(cum)

    md = [
        "# Shapelet 更新速度分析（UWave, FedAvg, 20r, 20 个 1-轮 step 的 final ckpt 轨迹）",
        "",
        "方法：20 次串行 1-轮 FedAvg（--load-state 链式接续，SGD wd=0/mom=0 与连续训练等价），",
        "每步保存 final-round ckpt，离线算逐轮全局位移与每槽速度。",
        "",
    ]
    # 全局逐轮相对位移（主要指标）
    gkeys = [s["key"] for s in slots]
    per_round = []
    for i in range(1, len(rounds)):
        a = {s["key"]: s["vec"] for s in slot_params(states[rounds[i - 1]])}
        b = {s["key"]: s["vec"] for s in slot_params(states[rounds[i]])}
        da = np.concatenate([b[k] - a.get(k, b[k]) for k in gkeys])
        nb = np.linalg.norm(np.concatenate([b[k] for k in gkeys]))
        per_round.append(float(np.linalg.norm(da) / nb))
    first = np.concatenate([states[rounds[0]][k].reshape(-1).numpy().astype(np.float64) for k in gkeys])
    last = np.concatenate([states[rounds[-1]][k].reshape(-1).numpy().astype(np.float64) for k in gkeys])
    cum_global = float(np.linalg.norm(last - first) / np.linalg.norm(last))
    md += [
        f"- **每轮全局相对位移**：mean={np.mean(per_round):.2e}，max={np.max(per_round):.2e}，min={np.min(per_round):.2e}",
        f"- **20 轮累积相对位移**：{cum_global:.2e}（全局模型 20 轮总共只动了这么多）",
        f"- 逐轮序列：{', '.join(f'{v:.1e}' for v in per_round)}",
        "",
        f"- 槽位数: {n}",
        f"- velocity: mean={vel.mean():.4f} median={np.median(vel):.4f} max={vel.max():.4f}",
        f"- 慢更新槽占比: velocity<median/10: {(vel < np.median(vel) / 10).mean() * 100:.1f}%"
        f"（{int((vel < np.median(vel) / 10).sum())}/{n}）",
        f"- 慢更新槽占比: velocity<median/5: {(vel < np.median(vel) / 5).mean() * 100:.1f}%"
        f"（{int((vel < np.median(vel) / 5).sum())}/{n}）",
        f"- 近乎不动槽（cum<0.05）: {(cum < 0.05).mean() * 100:.1f}%（{int((cum < 0.05).sum())}/{n}）",
        f"- 高更新槽（cum>1.0）: {(cum > 1.0).mean() * 100:.1f}%（{int((cum > 1.0).sum())}/{n}）",
        "",
        "## 每尺度平均 velocity",
        "",
        "| scale | eu | co | cc | 平均 |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc in range(8):
        row = []
        for sub in ("eu", "co", "cc"):
            m = [v for v, s in zip(vel, slots) if s["scale"] == sc and s["sub"] == sub]
            row.append(f"{np.mean(m):.4f}" if m else "—")
        md.append(f"| {sc} | " + " | ".join(row) + f" | {np.mean([v for v, s in zip(vel, slots) if s['scale'] == sc]):.4f} |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- 图 ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(vel, bins=50, color="#0969da", alpha=0.8)
    axes[0].axvline(np.median(vel), color="r", ls="--", lw=1, label=f"median={np.median(vel):.4f}")
    axes[0].set_xlabel("velocity（轮间相对位移均值）")
    axes[0].set_ylabel("槽数")
    axes[0].set_title("每槽更新速度直方图（重尾：大量慢更新槽）")
    axes[0].legend()
    axes[1].hist(cum, bins=50, color="#1a7f37", alpha=0.8)
    axes[1].set_xlabel("cumulative ‖θ20-θ1‖/‖θ20‖")
    axes[1].set_ylabel("槽数")
    axes[1].set_title("累积位移直方图")
    axes[2].plot(np.sort(vel)[::-1], np.arange(1, n + 1) / n, ".-")
    axes[2].set_xlabel("velocity")
    axes[2].set_ylabel("槽占比（降序）")
    axes[2].set_title("velocity 降序曲线（头部少数槽主导更新）")
    fig.tight_layout()
    fig.savefig(OUT / "velocity_fig.png", dpi=120)
    plt.close(fig)
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
