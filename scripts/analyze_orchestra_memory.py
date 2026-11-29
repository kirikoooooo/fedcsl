# -*- coding: utf-8 -*-
"""Orchestra 显存为何偏高：组件级静态拆解 + 一步训练的动态峰值对比。

对比对象：FedCSL 编码器（LearningShapeletsModelMixDistances）与
OrchestraShapeletModel（同一 shapelets 配置）。HAR: T=128, 8 尺度 × 40 shapelets。

用法: python scripts/analyze_orchestra_memory.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from algo.ssl_model import OrchestraShapeletModel  # noqa: E402
from algo.ssl_runner import make_labeled_view, make_two_views  # noqa: E402
from blocks import LearningShapeletsModelMixDistances  # noqa: E402


def shapelets_cfg(len_ts=128):
    return {
        int(i): 40
        for i in np.linspace(min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int)
    }


def mb(n: int) -> float:
    return n * 4 / (1024 ** 2)


def component_report(model, prefix, trainable_only=False):
    """按组件统计参数个数/参数量(MB)；trainable_only=True 时另算梯度+优化器状态。"""
    rows = []
    for name, p in model.named_parameters():
        if trainable_only and not p.requires_grad:
            continue
        comp = name.split(".")[0]
        rows.append((comp, p.numel()))
    from collections import defaultdict
    agg = defaultdict(int)
    for comp, n in rows:
        agg[comp] += n
    total_params = sum(agg.values())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    grads = trainable
    optim = 2 * trainable  # SGD+momentum 或 Adam 均为每参数 2 份状态
    return agg, {
        "params_mb": mb(total_params),
        "trainable_params_mb": mb(trainable),
        "grads_mb": mb(grads),
        "optim_states_mb": mb(optim),
        "trainable_total_mb": mb(trainable + grads + optim),
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}\n")

    cfg = shapelets_cfg(128)
    fedcsl = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=cfg, in_channels=9, num_classes=6,
        dist_measure="mix", to_cuda=False,
    ).to(dev)
    orch = OrchestraShapeletModel(
        shapelets_size_and_len=cfg, in_channels=9, num_classes=6,
        dist_measure="mix", to_cuda=True,
    ).to(dev)

    # ── 静态拆解 ──
    print("=" * 70)
    print("静态参数拆解（params 4B/个；梯度+优化器状态仅对可训练参数）")
    print("=" * 70)
    f_agg, f_tot = component_report(fedcsl, "fedcsl")
    print(f"[FedCSL 编码器] 参数总量 {f_tot['params_mb']:.2f} MB "
          f"（训练时 +梯度 {f_tot['grads_mb']:.2f} +优化器 {f_tot['optim_states_mb']:.2f} "
          f"= {f_tot['trainable_total_mb']:.2f} MB）")
    o_agg, o_tot = component_report(orch, "orch")
    print(f"[Orchestra 模型] 参数总量 {o_tot['params_mb']:.2f} MB "
          f"（训练时 +梯度 {o_tot['grads_mb']:.2f} +优化器 {o_tot['optim_states_mb']:.2f} "
          f"= {o_tot['trainable_total_mb']:.2f} MB）")
    print("\nOrchestra 组件明细（按前缀）:")
    for comp in ["encoder", "target_encoder", "projector", "target_projector",
                 "deg_layer", "centroids", "local_centroids", "memory_bank"]:
        n = o_agg.get(comp, 0)
        if comp == "memory_bank":
            n = orch.memory_bank.numel()
        tg = comp in ("target_encoder", "target_projector", "local_centroids")
        print(f"  {comp:<18} {mb(n):8.2f} MB  {'（不聚合、无梯度）' if tg else ''}")
    print(f"\n静态对比：Orchestra 参数总量是 FedCSL 的 "
          f"{o_tot['params_mb'] / f_tot['params_mb']:.2f} 倍；"
          f"训练驻留（参数+梯度+优化器）为 "
          f"{o_tot['trainable_total_mb'] / f_tot['trainable_total_mb']:.2f} 倍")

    # ── 动态峰值：一步训练 ──
    print("\n" + "=" * 70)
    print("一步训练动态峰值显存（batch=32）")
    print("=" * 70)
    x = torch.randn(32, 9, 128, device=dev)
    y = torch.randint(0, 6, (32,), device=dev)

    # FedCSL：前向 + 伪损失反向（对标其训练步）
    torch.cuda.reset_peak_memory_stats(dev)
    z = fedcsl(x, optimize=None)
    loss = z.pow(2).mean()
    loss.backward()
    torch.cuda.synchronize(dev)
    fed_peak = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    fedcsl.zero_grad()

    # Orchestra：完整一步（双视图 + 退化视图 + orchestra_loss + 反向）
    torch.cuda.reset_peak_memory_stats(dev)
    x_q, x_k = make_two_views(x, dev)
    x_deg, y_deg = make_labeled_view(x, dev)
    orch.train()
    loss_o = orch.orchestra_loss(x_q, x_k, x_deg, y_deg)
    loss_o.backward()
    torch.cuda.synchronize(dev)
    orch_peak = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

    print(f"FedCSL    一步训练峰值: {fed_peak:8.2f} MB")
    print(f"Orchestra 一步训练峰值: {orch_peak:8.2f} MB")
    print(f"峰值差: {orch_peak - fed_peak:.2f} MB（+{(orch_peak / fed_peak - 1) * 100:.1f}%）")


if __name__ == "__main__":
    main()
