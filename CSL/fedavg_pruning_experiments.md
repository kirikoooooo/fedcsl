# Standalone CSL：纯 FedAvg + 服务端动态距离模块剪枝实验记录

> 更新日期：2026-12-22
> 环境：`E:\code_tools\miniconda3\envs\CSL\python.exe`，RTX 4060 Laptop GPU (8 GB)

## 1. 代码与设计

主要文件：

| 文件 | 作用 |
| --- | --- |
| `fedavg_train.py` | 纯 FedAvg 训练入口；`FedAvgClient`、`FedAvgServer`、`fedavg_aggregate`、评估与 CLI |
| `distance_module.py` | 距离模块发现/序号、CUDA 显存 profiling、MAST 峰值估计、模块价值算法接口 |
| `blocks.py` | `ShapeletsDistBlocks` 增加 `active_mask/set_active_mask`，被剪模块跳过计算并补零占位 |
| `train.py` | 修复 CPU 分支 `.cuda()` 与随机增广 seed 越界（`2**32-1 -> 2**31-1`） |
| `utils.py` | `.ts` 文件读取使用 `utf-8, errors='ignore'`，支持非 ASCII 注释的数据集 |

核心约定：

- **服务端决定并下发剪枝子模型**：`FedAvgServer.plan_submodel(client_id, round_idx)` 每轮根据客户端显存 budget 与模块价值算法计算活跃 slot，下发给客户端；客户端不再自行决定剪枝。
- **距离模块唯一序号**：mix 模型按前向顺序（euclidean 8 个尺度 → cosine 8 个尺度 → cross 8 个尺度）编号 `0..23`；聚合时按 slot index 1 对 1 匹配（`fedavg_aggregate`），无活跃客户端时保留服务端原值；共享参数（BN/projection 等）正常加权平均。
- **动态剪枝**：服务端每轮都会重新调用价值算法；`large_scale_first` 只依赖尺度，因此掩码稳定，但代码路径是动态的。
- **价值算法接口**：`register_module_value_algorithm(name)` / `MODULE_VALUE_ALGORITHMS`，函数签名 `(ModuleMemoryProfile, ModuleValueContext) -> {slot_index: value}`，值越大越保留。当前注册 `large_scale_first`（value = `-length`）与 `small_scale_first`（value = `+length`）。CLI：`--value-algorithm`（兼容别名 `--prune-strategy`）。
- **0-1 背包 loss 动态剪枝**（`knapsack_pruning.py`，算法名 `knapsack_loss_dynamic`）：
  - Server 维护全局池：`A` = 上一轮至少一个客户端激活过的 slot；`B` = 历史存在但上一轮无客户端激活的 suspended slot（初始 `A=全部`，`B=∅`）；
  - 客户端本地打分 `v_{k,s} = sqrt(mean_b ||∇_{θ_s} L_k^b||_2^2)`（本地 CSL loss 对模块参数的梯度范数），Server 按样本数加权平均得到 `\bar v_s`；挂起模块保留上次的 `\bar v_s`；初始分数先验为 1.0；
  - 每客户端预算 `C_k` 固定硬上限：先从 `A` 取 `\bar v_s > τ`（`--knapsack-threshold`），按性价比 `\bar v_s / cost_s` 降序做 0-1 背包贪心装包（`cost_s` = MAST 单模块 solo 峰值高出 pre-forward 的显存；每次加入都要求 `estimated_peak_bytes(selected) <= C_k`）；
  - 仅当 `A` 中满足阈值的模块全部被选上且仍有剩余预算时，才从 `B` 中按历史全局分数降序（同分优先小 cost）挑选补齐预算；
  - 客户端训练结束后回传各活跃模块的 loss 梯度范数，Server 更新 `\bar v_s` 与 A/B 池；训练入口通过 `--value-algorithm knapsack_loss_dynamic --knapsack-threshold τ` 启用。
- **MAST 峰值估计**：使用 MAST `get_M_e/get_M_c/get_M_x` retained 公式 + 实测前向/反向峰值 + q/k 双视图前向、逆向反向前向/反向生命周期模拟；`estimated_peak_bytes(active_indices)` 支持任意活跃模块组合。
- **纯 FedAvg 优化器**：SGD `lr=0.01`，`wd=0`，`momentum=0`（符合项目对照硬规则）。
- **评估**：默认冻结 encoder + 线性探针（`--eval-method linear`，200 epochs probe，lr=1e-3, wd=1e-4）。

## 2. 已接入数据集

从外部 FedCSL 的 `Multivariate_ts/` 复制到 `CSL/Multivariate_ts/`（共 5 个）：

| 数据集 | train 形状 | test 形状 | 类别数 |
| --- | ---: | ---: | ---: |
| UWaveGestureLibrary | (120, 3, 315) | (320, 3, 315) | 8 |
| SelfRegulationSCP1 | (268, 6, 896) | (293, 6, 896) | 2 |
| Epilepsy | (137, 3, 206) | (138, 3, 206) | 4 |
| LSST | (2459, 6, 36) | (2466, 6, 36) | 14 |
| HandMovementDirection | (160, 10, 400) | (74, 10, 400) | 4 |

原有 `BasicMotions`、`Cricket` 保留。

## 3. 实验协议与列定义

- 客户端数 `K=3`，Dirichlet `α=0.1`，`local_epochs=1`，`batch_size=8`，`seed=42`，`value_algorithm=large_scale_first`。
- **精度**：最后一轮冻结 encoder + 线性探针 test Acc（`--eval-every 0` 仅 round0 与最终轮评估）。
- **实际显存**：同一参考 batch（8 样本、固定完整长度增广 seed=0）下单步 `update_CL` 的 `torch.cuda.max_memory_allocated()` 峰值。
- **预估显存**：MAST 双视图生命周期公式预测值。
- **实际时间**：每轮所有被选客户端 `local_train` wall time 之和（3 客户端总和，单位 s/轮）。
- **完整时间**：一次 `fedavg_train` 主流程总 wall time（含显存 profiling、模型初始化、round0/最终评估；单位 s）。
  注意：`完整时间 ≈ rounds × 实际时间 + 约 8 s 固定开销`。

## 4. 结果：Cricket（3 轮基本测试）

设置：Cricket (108×6×1197)，3 客户端，3 轮，batch=8，α=0.1，seed=42。

| 预算 (GB) | 保留/24 | 精度 Acc (%) | 实际显存 (MB) | 预估显存 (MB) | 实际时间 (s/轮) | 完整时间 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| full | 24 | 91.67 | 2023.4 | 2023.8 | 9.32 | 40.0 |
| 1.80 | 19 | 94.44 | 1823.5 | 1822.3 | 7.14 | 32.0 |
| 1.50 | 14 | 94.44 | 1490.7 | 1487.8 | 6.26 | 29.2 |
| 1.20 | 11 | 94.44 | 1189.3 | 1186.7 | 5.71 | 27.7 |
| 1.00 | 8 | 94.44 | 837.3 | 835.6 | 5.19 | 26.2 |

观察：3 轮为流程冒烟，精度无横向结论价值；显存预估误差 0.4–2.9 MB（<0.15%）；预算内实际峰值均满足；本地时间 full→1.00GB 约降 44%。

## 5. 结果：UWaveGestureLibrary

### 5.1 3 轮基本测试

预算按 UWave 显存规模设置（full 实测约 90.8 MB）：

| 预算 (GB) | 保留/24 | 精度 Acc (%) | 实际显存 (MB) | 预估显存 (MB) | 实际时间 (s/轮) | 完整时间 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| full | 24 | 90.94 | 90.8 | 92.3 | 7.08 | 28.8 |
| 0.085 | 20 | 90.31 | 86.0 | 86.6 | 6.85 | 28.7 |
| 0.075 | 14 | 89.69 | 71.4 | 71.6 | 5.95 | 25.7 |
| 0.065 | 11 | 90.62 | 60.6 | 60.5 | 5.67 | 24.1 |
| 0.055 | 8 | 90.62 | 48.3 | 47.6 | 5.27 | 24.5 |

注：full 与 0.085 行时间为复测结果（首次 full 6.97/28.3，0.085 异常 9.65/36.3 为单次波动，复测 0.085 6.85/28.7；full 复测 7.18/29.2，取均值 7.08/28.8）。

### 5.2 20 轮测试

| 预算 (GB) | 保留/24 | 精度 Acc (%) | 实际显存 (MB) | 预估显存 (MB) | 实际时间 (s/轮) | 完整时间 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| full | 24 | 89.69 | 90.8 | 92.3 | 8.03 | 168.5 |
| 0.085 | 20 | 89.06 | 86.0 | 86.6 | 7.73 | 162.9 |
| 0.075 | 14 | 91.25 | 71.4 | 71.6 | 6.74 | 143.1 |
| 0.065 | 11 | 90.94 | 60.6 | 60.5 | 6.23 | 132.8 |
| 0.055 | 8 | 90.62 | 48.3 | 47.6 | 5.82 | 124.7 |

20 轮 loss 日志节点（round 1 / 5 / 10 / 15 / 20）：

| 预算 (GB) | r1 | r5 | r10 | r15 | r20 |
|---:|---:|---:|---:|---:|---:|
| full | 3.5595 | 2.6197 | 2.2784 | 1.4458 | 1.4524 |
| 0.085 | 4.5795 | 4.1386 | 3.9295 | 3.2453 | 3.1532 |
| 0.075 | 7.4969 | 7.2881 | 7.4030 | 6.9347 | 6.9808 |
| 0.065 | 9.2820 | 8.9924 | 9.2611 | 8.9000 | 8.9136 |
| 0.055 | 11.1410 | 10.9226 | 11.1774 | 10.8994 | 10.8611 |

### 5.3 小尺度优先 small_scale_first（20 轮）

`small_scale_first`：value = `+length`，即小尺度模块价值低、先被剪掉；协议同 5.2（3 客户端、20 轮、batch=8、α=0.1、seed=42）。full 行复用同一 20 轮基线。

| 预算 (GB) | 保留/24 | 精度 Acc (%) | 实际显存 (MB) | 预估显存 (MB) | 实际时间 (s/轮) | 完整时间 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| full（基线复用） | 24 | 89.69 | 90.8 | 92.3 | 8.03 | 168.5 |
| 0.085 | 20 | 89.69 | 84.0 | 85.4 | 8.46 | 177.5 |
| 0.075 | 14 | 90.00 | 72.9 | 72.0 | 7.56 | 159.9 |
| 0.065 | 11 | 90.62 | 64.4 | 64.4 | 7.06 | 150.2 |
| 0.055 | 7 | 90.94 | 55.0 | 54.2 | 6.30 | 134.7 |

20 轮 loss 日志节点（round 1 / 5 / 10 / 15 / 20）：

| 预算 (GB) | r1 | r5 | r10 | r15 | r20 |
|---:|---:|---:|---:|---:|---:|
| 0.085 | 5.4499 | 4.6583 | 4.0792 | 3.3514 | 3.4172 |
| 0.075 | 9.4151 | 8.4079 | 7.9720 | 7.4558 | 7.3794 |
| 0.065 | 11.1681 | 10.0327 | 9.6699 | 9.3706 | 9.3825 |
| 0.055 | 12.8730 | 12.1047 | 11.9259 | 11.2241 | 11.4640 |

小尺度优先观察：
- 同样预算下保留模块数与 large_scale_first 接近（0.085/0.075/0.065 均为 20/14/11），0.055 保留 7 个（large_scale_first 为 8 个，因保留的是更贵的 euclidean/cosine 大尺度模块，峰值下降更慢）。
- 实际显存与 MAST 预估误差 0.0–1.1 MB；实际时间略慢于 large_scale_first（小尺度优先保留大尺度模块，单步计算更重）：0.085 为 8.46 vs 7.73 s/轮，0.055 为 6.30 vs 5.82 s/轮。
- 精度 89.69%–90.94%，与 large_scale_first 的 89.06%–91.25% 处于同一噪声区间；round0 线性探针仍为 90.62%，因此精度仍不能横比结论。

### 5.4 UWave 观察与结论

- **3 轮 loss 未收敛**：3 轮内 loss 均非单调（如 full 3.56→4.51→2.40）；20 轮后 full 降至约 1.45 并趋平（r15=1.45, r20=1.45），剪枝配置 loss 也进入平台，但绝对值不能跨预算横比：被剪模块仍以零占位参与分尺度 InfoNCE，保留模块越少，退化常数项（约 `log(batch=8)≈2.08` × 尺度项）越高。
- **精度饱和**：UWave round0 初始模型线性探针 test 已是 90.62%，3 轮 89.69–90.94%，20 轮 89.06–91.25%；差异在随机波动内，不能据此得剪枝提升/下降结论。需要多 seed 或改变探针/训练协议再判断精度。
- **显存**：实际/预估误差 UWave 0.1–1.5 MB（0.2%–1.7%），Cricket 0.4–2.9 MB（<0.15%）。误差来源：MAST 公式只建模距离模块 M/S/B，不含 loss/BN 等固定开销；`cdist_euclidean_mem` 单标量复用；孤立测量峰值与实际图生命周期/分配器复用不同。full 时预估略高，重度剪枝后固定开销占比升高导致预估略低（符号翻转）。
- **时间**：20 轮下实际时间 full 8.03 → 0.055GB 5.82 s/轮（降约 27.5%）；完整时间 168.5 → 124.7 s（降约 26%）。`完整时间 - 20×实际时间` 约 8 s 为 profiling/初始化/评估固定开销。UW 本地时间主要受 CPU 端 `tsaug` 增广与 DataLoader 影响。
- **预算约束**：UWave 各预算下实际峰值均低于预算（86.0≤89.1、71.4≤78.6、60.6≤68.2、48.3≤57.7 MB）。

## 6. 日志与复现

- 日志目录：
  - Cricket：`CSL/log/bench_large_scale/`
  - UWave：`CSL/log/bench_large_scale_uw/`（含 `r20_budget_*.log`、`results_20.jsonl`）
- 复现命令示例（UWave 20 轮）：

```bash
cd CSL
python fedavg_train.py UWaveGestureLibrary \
  --num-clients 3 --rounds 20 --local-epochs 1 --batch-size 8 \
  --memory-budget 0.075 --eval-method linear --eval-every 0 \
  --probe-epochs 200 --seed 42 --value-algorithm large_scale_first
```

## 7. moe_knapsack cosine 200r（2026-12-24）

协议：`cosine`，`K=3`，Dirichlet `α=1.0`，200 轮，`lr=0.05`，`momentum=0.9`，`seed=42`。Acc 为线性探针。完整表见 `log/moe_knapsack_cosine_200r/summary.md`。

第 200 轮线性 Acc（moe / random / large_memory_first / small_memory_first）：

- Epilepsy 25/50/75：`0.9348/0.9638/0.9130/0.9275`，`0.9638/0.9638/0.9565/0.9275`，`0.9565/0.9638/0.9493/0.9638`
- Handwriting 25/50/75：`0.5329/0.5341/0.4694/0.4800`，`0.5212/0.5376/0.4835/0.4824`，`0.5412/0.5400/0.5165/0.5082`

六臂均从 round 0 上升，loss 后 20 轮未发散。moe 高于大/小显存优先；与 random 接近（Handwriting 75% 略高，单 seed）。

三 seed（42/43/44）线性 Acc mean±std 见 `log/moe_knapsack_cosine_200r/seeds/summary.md`。moe 平均更高 4/6 格；Handwriting 50% random 已改为 CUDA 重跑。

加噪声 MoE（`--scorer-noisy-gating`，官方 `noise_epsilon=1e-2`）三 seed 见 `log/moe_knapsack_cosine_200r/noisy/summary.md`。加噪声均值高于无噪声 moe 的有 2/6 格（Epilepsy 25/75%）；Handwriting 三档均值都下降。

噪声强度用 `--scorer-noise-scale` 调节。seed 42 筛选见 `log/moe_knapsack_cosine_200r/noisy/scale_sweep/summary.md`；`0.25` 三 seed 见 `log/moe_knapsack_cosine_200r/noisy/scale0p25/summary.md`。`0.25` 在 Epilepsy 25% 与 Handwriting 75% 三 seed 均值最高。

`random_v2`：随机抽到装不下的模块时跳过并继续抽，直到剩余模块都无法满足显存预算。cosine 200r 三 seed 见 `log/moe_knapsack_cosine_200r/random_v2/summary.md`。第 200 轮线性 Acc 上，`random_v2` 单独最高 3/6 格（Epilepsy 75%，Handwriting 50/75%），并与 moe 并列 Epilepsy 50%；平均保留模块数接近 moe，高于首次溢出即停的 v1 `random`。

## 8. random vs moe_knapsack 稳定上升数据集（2026-12-24）

在 full 训练 Acc 上升的数据集上，按更好的 cosine/mix setting 跑 random 与 `moe_knapsack`。完整表见 `log/moe_vs_random_rising/summary.md`。本轮 21 格线性 Acc：random 高 11，moe 高 9，平 1。cosine 上保留模块数接近；mix 上 random 因首次溢出即停而留得更少，但 Acc 仍常不低于 moe。

## 9. 待做

- [ ] 其余 4 个外接数据集剪枝+精度测试：SelfRegulationSCP1、Epilepsy、LSST、HandMovementDirection
- [ ] UWave 精度结论补充多 seed / 更长轮次（50–100r）
- [ ] 后续在 `MODULE_VALUE_ALGORITHMS` 注册其他距离价值算法（如基于梯度/激活/损失的模块价值）
- [ ] `moe_knapsack` cosine 200r 补多 seed，并在 mix 24 模块设定上复测
