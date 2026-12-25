# 多数据集推理加权复测

- 日期：2026-12-25
- 78 个已有 `moe_knapsack` checkpoint，5 种推理方法
- Acc：冻结 encoder + 线性探针
- 明细：`results.json`

上次只在 Epilepsy 上看到原始均值/标准差加权有效。这次补测了 Handwriting，以及 rising 的 7 个数据集。rising 目前只有 seed 42。

## 原始序列是否还保留幅度

| 数据集 | 原始通道均值的样本间标准差 | 原始数据是否已接近标准化 |
| --- | ---: | --- |
| Epilepsy | 0.56 | 否 |
| Handwriting | 1.3e-6 | 是 |
| BasicMotions | 0.94 | 否 |
| ERing | 1.3e-8 | 是 |
| Libras | 0.099 | 否 |
| RacketSports | 1.33 | 否 |
| JapaneseVowels | 0.10 | 否 |
| NATOPS | 0.23 | 否 |
| FingerMovements | 26.1 | 否 |

## 各数据集平均线性 Acc

`raw` 是原始均值/标准差加权。`leak` 是把原始统计直接拼到等权特征后面。

| 数据集 | n | equal | raw | raw delta | leak delta | ridge delta | raw 权重是否随样本变 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Epilepsy | 18 | 0.9469 | 0.9710 | +0.0242 | +0.0145 | +0.0028 | 是 |
| Handwriting | 18 | 0.5361 | 0.5378 | +0.0017 | -0.0059 | -0.0027 | 否 |
| BasicMotions | 6 | 0.9292 | 0.9833 | +0.0542 | +0.0250 | +0.0042 | 是 |
| ERing | 6 | 0.9278 | 0.9284 | +0.0006 | +0.0025 | +0.0062 | 否 |
| Libras | 6 | 0.8741 | 0.8741 | +0.0000 | -0.0130 | +0.0009 | 轻微 |
| RacketSports | 6 | 0.8399 | 0.8070 | -0.0329 | +0.0110 | -0.0044 | 是 |
| JapaneseVowels | 6 | 0.7905 | 0.8158 | +0.0252 | +0.1009 | +0.0032 | 轻微 |
| NATOPS | 6 | 0.8278 | 0.8537 | +0.0259 | +0.0083 | -0.0028 | 是 |
| FingerMovements | 6 | 0.5233 | 0.5000 | -0.0233 | +0.0233 | -0.0200 | 部分臂塌成单模块 |

78 臂合计：`raw_meanstd` 平均 delta `+0.0098`，46 升 21 降 11 平；`leak_raw_stats` 平均 delta `+0.0141`；`ridge_stats_z` 平均 delta `-0.0010`。

## 读法

1. Epilepsy 上的正增益能在 BasicMotions、NATOPS 上重复：原始幅度还在，加权后 Acc 上升。BasicMotions 测试集只有 40 条，单臂 `+0.075` 就是 3 个样本。
2. Handwriting、ERing 的原始数据已经接近标准化，权重几乎不变，Acc 也不动。
3. 原始幅度还在，并不保证加权有效。RacketSports 6 臂全降；FingerMovements 平均下降，且原始数值很大，部分臂 softmax 塌成单模块。
4. JapaneseVowels 上，直接拼接原始统计的提升 `+0.1009` 大于模块加权 `+0.0252`。一部分收益来自把幅度信息送进探针，不一定来自选对模块。
5. `ridge_stats_z` 在多数据集上接近 0，没有稳定效果。

## 结论

原始均值/标准差加权不是 Epilepsy 独有，BasicMotions 和 NATOPS 也升高。它依赖数据集仍保留未标准化幅度，而且在 RacketSports、FingerMovements 上会降 Acc。当前不能把它当成通用推理方案。
