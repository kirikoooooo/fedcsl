# 多数据集：baseline + SAX spread 剪枝 稳定轮时间对照

- 更新：2026-12-14 17:37:11 +0800
- 协议：K=10 / α=0.1 / seed=42 / workers=1 / 6 轮 / 跳过中途 SVM
- baseline 来源：`stable_round_timing`（HAR 来自 `loss_timing_ablation`）
- 剪枝来源：`sax_prune_timing_multi`（`FEDCSL_CAPACITY_SLOT_COMPUTE=active`）
- 指标：round≥1 `timing train=` 均值（秒）
- 合并 JSON：`data/sax_prune_vs_baselines.json`

## train_mean（s）

| dataset | fedavg | spilter_m4 | fedprox | fedbyol | fedu2 | orchestra | fedcsl_full | spread_r00 | spread_r25 | spread_r50 | spread_r75 | spread_r875 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RacketSports | 1.31 | 1.35 | 3.18 | 1.95 | 2.05 | 2.94 | 1.83 | 2.05 | 2.14 | 1.85 | 1.46 | 1.43 |
| NATOPS | 1.44 | 1.51 | 4.07 | 2.49 | 2.67 | 3.55 | 2.37 | 3.12 | 2.82 | 2.36 | 1.94 | 1.78 |
| Epilepsy | 1.34 | 1.33 | 3.43 | 1.77 | 1.93 | 2.69 | 2.18 | 2.64 | 2.35 | 2.13 | 1.74 | 1.60 |
| UWaveGestureLibrary | 1.36 | 1.33 | 3.46 | 1.77 | 1.91 | 2.83 | 2.28 | 2.54 | 2.36 | 2.04 | 1.79 | 1.67 |
| HAR | 19.64 | 20.29 | 22.52 | 30.39 | 31.95 | 34.78 | 38.69 | 39.29 | 33.62 | 28.12 | 23.42 | 15.29 |

## × vs 同数据集 FedAvg

| dataset | fedavg | spilter_m4 | fedprox | fedbyol | fedu2 | orchestra | fedcsl_full | spread_r00 | spread_r25 | spread_r50 | spread_r75 | spread_r875 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RacketSports | 1.00× | 1.03× | 2.42× | 1.49× | 1.57× | 2.24× | 1.40× | 1.56× | 1.63× | 1.42× | 1.11× | 1.09× |
| NATOPS | 1.00× | 1.05× | 2.82× | 1.73× | 1.85× | 2.46× | 1.64× | 2.16× | 1.95× | 1.64× | 1.35× | 1.23× |
| Epilepsy | 1.00× | 0.99× | 2.55× | 1.32× | 1.43× | 2.00× | 1.63× | 1.97× | 1.75× | 1.59× | 1.30× | 1.19× |
| UWaveGestureLibrary | 1.00× | 0.98× | 2.54× | 1.30× | 1.40× | 2.07× | 1.67× | 1.86× | 1.73× | 1.49× | 1.32× | 1.22× |
| HAR | 1.00× | 1.03× | 1.15× | 1.55× | 1.63× | 1.77× | 1.97× | 2.00× | 1.71× | 1.43× | 1.19× | 0.78× |

## 读表要点

- 小集上 FedAvg / Spilter-m4 仍最快；高 ρ spread（r75/r875）可接近或低于 FedBYOL/FedU2。
- HAR 上 spread_r50≈28s（1.43×FedAvg），已快于 FedBYOL/FedU2/Orchestra；r875≈15s（0.78×FedAvg），甚至快于 FedAvg。
- `fedcsl_full` 与 baseline 表里的 `fedcsl` 为不同批次重跑，数值可能略有偏差；剪枝对照以本表 `fedcsl_full`+spread 列为准。
