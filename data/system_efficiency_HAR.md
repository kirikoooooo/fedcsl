# HAR 数据集系统效率实验：最慢客户端 1-epoch 耗时

## 实验设置

- **数据集**: HAR (Human Activity Recognition)
- **联邦客户端数**: K = 10, Dirichlet $\alpha$ = 0.1
- **本地 epoch 数**: 1（一次客户端调用 = 1 个 epoch）
- **batch size**: 32
- **样本形状**: N=5881, C=9, T=128
- **GPU / 设备**: NVIDIA GeForce RTX 4060 Laptop GPU
- **测量方式**: 对每个算法、每个客户端**串行**独占 GPU 跑 1 epoch，`torch.cuda.synchronize()` 前后用 `time.perf_counter()` 计时；对所有客户端取最大值作为该算法的最慢客户端单 epoch 耗时。
- **公平性**: 同时刻 GPU 上仅 1 个 client/算法在跑；含 1 个 batch warmup 避免首次 cudnn 算子选择影响。

## 结果表格

| Method | Slowest Client Epoch (s) | #Samples@Slowest | Mean (s) | Median (s) | Min (s) | Mean Peak Mem (MB) | Max Peak Mem (MB) | Timed/Skipped |
|--------|:------------------------:|:----------------:|:--------:|:----------:|:-------:|:------------------:|:-----------------:|:-------------:|
| FedAvg | 4.346 | 1292 | 1.992 | 1.792 | 0.121 | 177.7 | 179.8 | 10/0 |
| FedProx | 7.009 | 1292 | 3.208 | 2.828 | 0.178 | 179.9 | 181.9 | 10/0 |
| FedBYOL | 11.617 | 1292 | 5.192 | 4.466 | 0.524 | 183.0 | 183.4 | 10/0 |
| FedU2 | 12.976 | 1292 | 5.949 | 5.223 | 0.622 | 183.0 | 183.4 | 10/0 |
| Orchestra | 13.126 | 1169 | 6.391 | 6.069 | 0.703 | 232.1 | 233.5 | 10/0 |
| PatchTST | **0.666** | 1292 | 0.311 | 0.291 | 0.035 | 124.6 | 124.6 | 10/0 |
| FedCSL | **16.305** | 1112 | 8.441 | 7.986 | 0.645 | 178.8 | 180.8 | 10/0 |
| Spilter-m1 | 10.177 | 1292 | 4.565 | 4.368 | 0.235 | 51.5 | 51.7 | 10/0 |
| Spilter-m2 | 8.483 | 1292 | 4.064 | 3.871 | 0.234 | 78.5 | 79.1 | 10/0 |
| Spilter-m4 | 14.245 | 1169 | 6.280 | 4.909 | 0.388 | 130.1 | 131.5 | 10/0 |

> 最快算法（最慢客户端 epoch 最短）: **PatchTST**；最慢算法（最慢客户端 epoch 最长）: **FedCSL**。

## 字段说明

- **Slowest Client Epoch (s)**: $\max_k T_k^{\text{epoch}}$，该算法所有客户端中跑完 1 epoch 用时最长的那个。对应 round 同步联邦的 min--max 时延分析里的拖尾客户端。
- **#Samples@Slowest**: 最慢客户端的本地样本数。对照样本数与耗时可粗略反映「耗时随样本量线性增长」/「客户端样本异质度」的影响。
- **Mean / Median / Min**: 全部客户端 1-epoch 耗时的统计量。
- **Timed/Skipped**: 实际计时的客户端数 / 因样本数 < batch_size 跳过的客户端数。

## 解读建议

- 同步 FedAvg 类联邦协议的每轮 wall-clock 至少为 `Slowest Client Epoch × local_epoch + 通信/聚合`。因此该指标可作为 round-time 下界的代理。
- Spilter (m=1/2/4) 与 FedCSL 的差距反映尺度切分对客户端本地算力开销的削减。
- BYOL / FedU2 / Orchestra 走 SSL 路径，模型结构与 forward 不同，时间不直接可比；但相对 FedCSL 仍可作为同 backbone 不同自监督方法的代价对比。

_最后更新: 2026-11-29 21:30:55_
