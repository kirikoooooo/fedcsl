#!/usr/bin/env python3
"""通用全局模型位移对比：任意 key 集的逐轮/累积相对位移。

用法:
  python scripts/tools/compare_global_displacement.py --dir result/shapelet_velocity/ckpts --name fedavg
  python scripts/tools/compare_global_displacement.py --dir result/shapelet_velocity/ckpts_fedu2 --name fedu2
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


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
    return {norm_key(k): v.detach().cpu().float() for k, v in st.items()}


def vec(state: dict, keys: list[str]) -> np.ndarray:
    return np.concatenate([state[k].numpy().reshape(-1).astype(np.float64) for k in keys])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    paths = {}
    for p in d.glob("*.pt"):
        m = re.search(r"round(\d+)$", p.stem)
        if m:
            paths[int(m.group(1))] = p
    rounds = sorted(paths)
    states = {r: load_state(paths[r]) for r in rounds}
    keys = sorted(states[rounds[-1]].keys())
    # 只比较所有轮都存在且形状一致的 key
    common = [k for k in keys
              if all(k in states[r] and states[r][k].shape == states[rounds[-1]][k].shape
                     for r in rounds)]
    per_round = []
    for i in range(1, len(rounds)):
        a, b = vec(states[rounds[i - 1]], common), vec(states[rounds[i]], common)
        per_round.append(float(np.linalg.norm(b - a) / np.linalg.norm(b)))
    first, last = vec(states[rounds[0]], common), vec(states[rounds[-1]], common)
    cum = float(np.linalg.norm(last - first) / np.linalg.norm(last))
    print(f"[{args.name}] keys={len(common)} rounds={rounds[0]}..{rounds[-1]}")
    print(f"  per-round mean={np.mean(per_round):.2e} max={np.max(per_round):.2e} min={np.min(per_round):.2e}")
    print(f"  cumulative(20r)={cum:.2e}")


if __name__ == "__main__":
    main()
