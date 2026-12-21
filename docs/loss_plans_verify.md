# 损失联邦化方案验证 — 最终分析（5 数据集，60 runs）

生成：2026-12-21。协议：K=10，20r×1ep，官方 CSL 本地损失（batch 8 / SGD lr=0.01 wd=0 mom=0 / coarse+fine InfoNCE 1.0 / λ=0.01 λ_S=1 α=0.5 τ=0.1），标准 FedAvg 同步（--sync-global-each-round），seed 42，FT 1%/5%/100% 线性头 + clientwise 评估。
λ_P=1.0（proto 按项平均），λ_R=0.1（relation Frobenius 求和），M=8，τ_p=0.1。

## 各指标最佳 arm 计数（15 格 = 5 数据集 × 3 α）

| 指标 | base | proto | relation | proto_relation |
|---|---|---|---|---|
| FT1% | 3 | **6** | 2 | 4 |
| FT100% | **5** | 2 | **5** | 3 |
| SVM | 1 | 3 | 4 | **7** |
| clientAcc | **5** | 4 | 2 | 4 |

## 相对 base 的平均变化（跨 15 格）

| arm | FT1% | FT100% | SVM | clientAcc |
|---|---|---|---|---|
| proto | +0.0050 (8W/6L) | −0.0005 | +0.0001 | −0.0113 |
| relation | +0.0056 (7W/8L) | +0.0039 | −0.0029 | −0.0001 |
| proto_relation | −0.0024 | −0.0018 | **+0.0019 (7W/3L)** | −0.0016 |

## 结论

1. **无稳定显著收益**：所有平均 Δ 在 ±0.006 内（FT1% 单格噪声 ~±0.02），任何 arm 都不构成论文主创新证据。
2. **唯一相对一致的信号**：proto_relation 的 SVM（7W/3L）；proto 的 FT1%（6 格占优，均值 +0.005）。
3. **"Non-IID 越强收益越大"假设不成立**：α=0.1（最强 Non-IID）FT1% 上 base 仅赢 1/5 格，但均值 Δ 无单调趋势。
4. **"降客户端方差"假设不成立**：clientAcc base 赢 5 格最多，std 无系统收窄。

## 疑似原因（按嫌疑排序）

1. 20r×1ep 欠训练（startup sweep 原始动机）：新损失需要更长训练才能体现 → 挑关键格跑 100r 验证
2. λ_P/λ_R 未调 → LSST+UWave 上做小网格 {0.1, 0.5, 2.0} / {0.01, 0.5}
3. relation 的 A_k 用 batch 均值太噪 → 换 EMA 原型均值版
4. 单预训练种子 → 关键格多种子

## 落盘

- 原始数据：`result/loss_plans_verify/status.jsonl`（60 rows，含损失分解、clientwise per-client acc）
- 汇总表：`result/loss_plans_verify/summary.md`
- HAR 补跑（12 runs）进行中，完成后并入本表。
