# Shapelet 剪枝显存与计算基准

- 生成时间：`2026-12-20T20:27:36+00:00`
- 设备：`cuda:0`（仅 CUDA 实测，禁止 CPU 估算）
- 骨干：`fedavg`（FedAvg 与 FedU2 共享同一 Shapelet encoder 结构）
- 每阶段测量：warmup=1，repeats=3
- 训练步：encoder forward + 特征 MSE backward + SGD(lr=0.01, momentum=0, wd=0)，与纯 FedAvg 控制配置一致。
- 峰值显存：每个 dataset × variant 使用独立子进程，warmup 后重置 `torch.cuda.max_memory_allocated`。
- 结构计算量代理：`Batch × C × Σ_slots(N_scale × L_scale × (T - L_scale + 1))`，对应每个窗口、每个 shapelet 的核心比对/卷积工作量。

## 数据集选择

本次实测数据集：`Heartbeat`；各数据集尺寸、batch 与是否 checkpoint 见下文。

## Heartbeat

请求 batch=32，实际 batch=32，输入形状=`[32, 61, 405]`，gradient checkpointing=False。

### 结构与显存

| 变体 | 槽位 | Shapelet 参数 | 总参数 | Ckpt (MB) | Forward 峰值 (MB) | Train 峰值 (MB) | Train 峰值/Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full dense | 320 | 3.55M | 3.67M | 14.00 | 641.2 | 6898.8 | 1.000 |
| Knapsack 物理剪枝 | 169 | 1.77M | 1.85M | 7.08 | 356.2 | 5849.7 | 0.848 |
| 标量幅度零填充 | 320 | 3.55M | 3.67M | 14.01 | 641.2 | 6898.8 | 1.000 |
| 标量随机零填充 | 320 | 3.55M | 3.67M | 14.01 | 641.2 | 6898.8 | 1.000 |

### 计算与耗时

| 变体 | Forward (ms) | Train step (ms) | Train 耗时/Full | 核心计算量代理 | 计算量/Full |
|---|---:|---:|---:|---:|---:|
| Full dense | 223.32 | 660.08 | 1.000 | 20.061G | 1.000 |
| Knapsack 物理剪枝 | 195.24 | 533.28 | 0.808 | 10.114G | 0.504 |
| 标量幅度零填充 | 224.99 | 663.76 | 1.006 | 20.061G | 1.000 |
| 标量随机零填充 | 226.89 | 664.07 | 1.006 | 20.061G | 1.000 |

## 结论

- **Heartbeat**：Knapsack 保留 169/320 槽，Shapelet 参数为 Full 的 0.500，核心计算量代理为 Full 的 0.504，训练峰值显存为 Full 的 0.848，训练步耗时为 Full 的 0.808。
  - 标量零填充对照：幅度/随机均保持 320 槽，训练峰值显存比 Full 为 1.000 / 1.000，训练步耗时比 Full 为 1.006 / 1.006。

说明：只有完整槽位物理删除（Knapsack）缩小张量形状、参数量和 dense 计算；标量零填充仅改变数值而保留密集形状，因此不能带来真实的显存或计算加速。
