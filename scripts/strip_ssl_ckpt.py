# -*- coding: utf-8 -*-
"""ssl_runner（BYOL/FedU2/Orchestra）checkpoint 剥离 helper。

ssl_runner 保存的模型是 encoder 包装结构（键带 ``encoder.`` 前缀，另有
projector/target 等辅助参数）。协议 A 微调走主路径加载纯编码器（78 key），
本脚本把 ``encoder.*`` 前缀剥离后另存。

用法:
    python scripts/strip_ssl_ckpt.py <输入glob或路径> <输出路径>

若键中带 ``encoder.`` 前缀的比例不足一半（模型本身就是裸编码器），
则原样保存（幂等）。取 glob 中最新（字典序最后）一份。
"""
import glob
import sys
from pathlib import Path

import torch


def main() -> None:
    pattern, out_path = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"[strip] no files match: {pattern}")
    src = files[-1]
    state = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise SystemExit(f"[strip] unexpected checkpoint type: {type(state)}")
    # 只保留 encoder.* 键并去前缀（BYOL/FedU2/Orchestra 的 ssl_runner 保存格式）。
    # 注意：encoder 键占比只有 ~42%（189 键里 78 个），不能用“过半才剥”的启发式——
    # 那样会原样保留带前缀的键，主路径 strict=False 加载时 0 个键命中，静默回落到随机初始化。
    enc_keys = [k for k in state if k.startswith("encoder.")]
    if not enc_keys:
        raise SystemExit(f"[strip] no encoder.* keys in {src}: {list(state)[:5]}...")
    state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)
    print(f"[strip] {src} ({len(state)} keys, stripped) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
