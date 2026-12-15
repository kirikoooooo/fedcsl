# FedAvg + 官方 PatchTST 有监督异质性

官方 `PatchTST_supervised` 编码器 + 线性分类头 + 交叉熵（标签进入本地训练）。
K=10，seed=42，20 轮，本地 1 epoch。指标：全局分类头测试准确率，last10 = 第 10–19 轮均值。
主批数据集对齐 `data/patchtst_ssl_hetero.md`；另含小数据集快测（如 Epilepsy）。
SpokenArabicDigits 全 α 扫描见 `data/SAD_patchtst_hetero.md`。

| dataset | patch | stride | α=0.05 | α=10 | Δ(10−0.05) |
|---|---:|---:|---:|---:|---:|
| RacketSports | 16 | 8 | 0.4184 | 0.4105 | -0.0079 |
| FingerMovements | 16 | 8 | 0.4900 | 0.4540 | -0.0360 |
| Epilepsy | 16 | 8 | 0.3529 | 0.3493 | -0.0036 |
| StandWalkJump | 16 | 8 | 0.4733 | 0.3733 | -0.1000 |
