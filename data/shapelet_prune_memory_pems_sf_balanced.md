# Shapelet 剪枝显存与计算基准

- 生成时间：`2026-12-20T21:22:24+00:00`
- 设备：`cuda:0`（仅 CUDA 实测，禁止 CPU 估算）
- 骨干：`fedavg, fedu2`（FedAvg 与 FedU2 共享同一 Shapelet encoder 结构）
- 每阶段测量：warmup=1，repeats=3
- 训练步：encoder forward + 特征 MSE backward + SGD(lr=0.01, momentum=0, wd=0)，与纯 FedAvg 控制配置一致。
- 峰值显存：每个 dataset × variant 使用独立子进程，warmup 后重置 `torch.cuda.max_memory_allocated`。
- 结构计算量代理：`Batch × C × Σ_slots(N_scale × L_scale × (T - L_scale + 1))`，对应每个窗口、每个 shapelet 的核心比对/卷积工作量。

## 数据集选择

本次实测数据集：`PEMS-SF`；各数据集尺寸、batch 与是否 checkpoint 见下文。

## PEMS-SF/fedavg

请求 batch=16，实际 batch=16，输入形状=`[16, 963, 144]`，gradient checkpointing=True。
- Knapsack 分支分配：`balanced_branch`；删除槽位 `{'eu': 53, 'co': 54, 'cc': 53}`，保留槽位 `{'eu': 51, 'co': 50, 'cc': 59}`

### 结构与显存

| 变体 | 槽位 | Shapelet 参数 | 总参数 | Ckpt (MB) | Forward 峰值 (MB) | Train 峰值 (MB) | Train 峰值/Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full dense | 320 | 19.76M | 19.88M | 75.87 | 716.6 | 5097.7 | 1.000 |
| Knapsack 物理剪枝 | 160 | 9.88M | 9.96M | 38.01 | 677.0 | 3044.6 | 0.597 |

### 计算与耗时

| 变体 | Forward (ms) | Train step (ms) | Train 耗时/Full | 核心计算量代理 | 计算量/Full |
|---|---:|---:|---:|---:|---:|
| Full dense | 581.16 | 1773.11 | 1.000 | 20.172G | 1.000 |
| Knapsack 物理剪枝 | 325.18 | 995.40 | 0.561 | 10.086G | 0.500 |

## PEMS-SF/fedu2

请求 batch=16，实际 batch=16，输入形状=`[16, 963, 144]`，gradient checkpointing=True。
- Knapsack 分支分配：`balanced_branch`；删除槽位 `{'eu': 53, 'co': 54, 'cc': 53}`，保留槽位 `{'eu': 51, 'co': 50, 'cc': 59}`

### 结构与显存

| 变体 | 槽位 | Shapelet 参数 | 总参数 | Ckpt (MB) | Forward 峰值 (MB) | Train 峰值 (MB) | Train 峰值/Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full dense | 320 | 19.76M | 19.88M | 152.89 | 716.6 | 5097.7 | 1.000 |
| Knapsack 物理剪枝 | 160 | 9.88M | 9.96M | 38.01 | 677.0 | 3044.6 | 0.597 |

### 计算与耗时

| 变体 | Forward (ms) | Train step (ms) | Train 耗时/Full | 核心计算量代理 | 计算量/Full |
|---|---:|---:|---:|---:|---:|
| Full dense | 587.38 | 1786.98 | 1.000 | 20.172G | 1.000 |
| Knapsack 物理剪枝 | 327.66 | 1001.86 | 0.561 | 10.086G | 0.500 |

## 结论

- **PEMS-SF/fedavg**：Knapsack 保留 160/320 槽，Shapelet 参数为 Full 的 0.500，核心计算量代理为 Full 的 0.500，训练峰值显存为 Full 的 0.597，训练步耗时为 Full 的 0.561。
- **PEMS-SF/fedu2**：Knapsack 保留 160/320 槽，Shapelet 参数为 Full 的 0.500，核心计算量代理为 Full 的 0.500，训练峰值显存为 Full 的 0.597，训练步耗时为 Full 的 0.561。

说明：只有完整槽位物理删除（Knapsack）缩小张量形状、参数量和 dense 计算；标量零填充仅改变数值而保留密集形状，因此不能带来真实的显存或计算加速。
