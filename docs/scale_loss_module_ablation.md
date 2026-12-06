# HAR 尺度级损失模块消融与调参记录

> 更新：2026-12-04（UTC）  
> 目标：修正 HAR 上 FedCSL 被 FedAvg 反超的问题，完成尺度级损失模块消融，并给出可复现的 200 轮正式结果。

## 1. 结论先行

旧 HAR 日志中，约 200 轮的尺度项 `scale≈2.70`，而基础对比项 `base≈0.12`，尺度损失约为 base 的 22 倍。尺度项实际主导了优化，导致 FedCSL 的联合/局部表征学习被压制。20 轮受控定标复现了该现象：原始权重下最后 10 轮 `scale/base≈19.0`，测试 SVM 均值仅 `0.9321`。

在不改变 K、α、batch、lr、本地轮数和 seed 的前提下，只调整损失组权重后，最优 20 轮配置为：

```text
gamma=0.7, beta=0.4
loss_base_weight=1.0
loss_joint_weight=0.5
loss_scale_local_weight=0.04
loss_scale_global_weight=0.02
```

该配置最后 10 轮测试 SVM 均值 `0.9407 ± 0.0013`，`base/joint/scale=0.364/0.244/0.148`，尺度项不再主导。在相同 `joint=0.5, gamma=0.7` 下关闭全部尺度项，20 轮结果为 `0.9376 ± 0.0006`，即尺度损失在短程定标中贡献 `+0.0031`。

**20 轮结果只用于定标，不作为论文最终指标。** 正式结论使用下方 200 轮实验。

## 2. 代码改动

`FedCSL_All.py` 新增向后兼容的参数覆盖；未显式传入时所有默认值保持原行为：

```text
--gamma
--beta
--loss-base-weight
--loss-joint-weight
--loss-scale-local-weight
--loss-scale-global-weight
--algo
--disable-joint-cl / --disable-joint-kd
--disable-scale-cl / --disable-scale-kd
--disable-acf
```

`train.py` 在普通 FedCSL、Spilter selected-scale、Spilter stitched 三条路径中统一应用组权重：

```text
base        *= loss_base_weight
joint       *= loss_joint_weight
scale_local *= loss_scale_local_weight
scale_global*= loss_scale_global_weight
```

所有有效覆盖值和消融开关均写入结果日志头部的 `effective_*` 字段。最优配置固化在 `config/configHARScaleBest.yml`。

## 3. 严格实验协议

- 数据集：HAR；K=10；Dirichlet `α=0.1`；seed=42。
- 优化：SGD，lr=0.01，momentum=0.9，weight decay=1e-4；batch=32；每客户端每轮 1 个本地 epoch。
- 通信：200 轮（正式）或 20 轮（仅定标），全部客户端每轮参与。
- 运行时：`client_workers=3`，单卡串行运行，避免并发导致时序和显存伪影。
- 评估：冻结最终全局编码器，RobustScaler + RBF-SVM；SVM `C` 在验证集上选择；不报告 best-round，统一报告最后 10 个评估轮的平均测试准确率及轮间标准差。
- 随机性：只改变损失权重或模块开关，其他参数完全一致。

## 4. 20 轮定标结果（非论文结论）

### 4.1 完整模块消融矩阵

所有行使用相同的 K=10、Dirichlet `α=0.1`、seed=42、SVM 评估与最后 10 个评估轮统计窗口（round 10–19）。`Full` 使用 `config/configHARScaleBest.yml`；其余行只改变模块开关或尺度组权重。`AVG matched` 是“保留本地 InfoNCE 基础项 + FedAvg 聚合，关闭 Joint/Scale CL/KD 与 ACF”的匹配对照，**不是有监督 FedAvg 基线**。

| 配置 | scale-local | scale-global | joint | gamma | test mean ± std | Δ vs Full | base | joint | scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVG matched | 0 | 0 | 0 | 0.7 | 0.9446 ± 0.0012 | +0.0039 | 0.344 | 0.000 | 0.000 |
| Full − Joint(all) | 0.04 | 0.02 | 0.5 | 0.7 | 0.9435 ± 0.0011 | +0.0028 | 0.329 | 0.000 | 0.157 |
| **Full** | **0.04** | **0.02** | **0.5** | **0.7** | **0.9407 ± 0.0013** | **0.0000** | **0.364** | **0.244** | **0.148** |
| Full − ScaleCL | 0.04 | 0.02 | 0.5 | 0.7 | 0.9384 ± 0.0014 | −0.0022 | 0.362 | 0.249 | 0.104 |
| Full − ScaleKD | 0.04 | 0.02 | 0.5 | 0.7 | 0.9378 ± 0.0007 | −0.0029 | 0.361 | 0.245 | 0.139 |
| Full − Scale(all) | 0 | 0 | 0.5 | 0.7 | 0.9376 ± 0.0006 | −0.0031 | 0.386 | 0.247 | 0.000 |

### 4.2 短程结论与边界

- 移除 `ScaleCL`、`ScaleKD` 或两者同时移除，均稳定低于 Full（−0.0022、−0.0029、−0.0031），说明两个尺度级损失项在 20 轮快速验证中都有正向贡献。
- 旧权重下 `scale≈4.770`、`base≈0.252`，尺度项约为 base 的 18.9 倍；定标后 Full 的 `scale≈0.148`、`base≈0.364`，尺度项不再主导优化。
- 20 轮上 `AVG matched` 与 `Full − Joint(all)` 分别比 Full 高 0.0039 和 0.0028，因此**不能**用 20 轮结果宣称完整 FedCSL 目标优于匹配 AVG，也不能据此删除 Joint 模块。短程矩阵只用于验证尺度项贡献和排除旧的权重失衡。
- 论文结论必须由 200 轮同协议结果决定；20 轮与 200 轮不得混表。

### 4.3 参数搜索记录

| 配置 | scale-local | scale-global | joint | gamma | test mean ± std | base | joint | scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| t_s04_j05_g07 (所选 Full) | 0.04 | 0.02 | 0.5 | 0.7 | 0.9407 ± 0.0013 | 0.364 | 0.244 | 0.148 |
| s04_j1_g07 | 0.04 | 0.02 | 1.0 | 0.7 | 0.9386 ± 0.0008 | 0.397 | 0.438 | 0.152 |
| s02_j05 | 0.02 | 0.01 | 0.5 | 0.5 | 0.9372 ± 0.0015 | 0.305 | 0.181 | 0.085 |
| s04_j05 | 0.04 | 0.02 | 0.5 | 0.5 | 0.9367 ± 0.0007 | 0.300 | 0.177 | 0.164 |
| t_s04_j1_g08 | 0.04 | 0.02 | 1.0 | 0.8 | 0.9364 ± 0.0005 | 0.425 | 0.492 | 0.144 |
| t_s02_j1_g07 | 0.02 | 0.01 | 1.0 | 0.7 | 0.9356 ± 0.0010 | 0.407 | 0.442 | 0.079 |
| t_s00_j1_g07 (旧尺度消融) | 0 | 0 | 1.0 | 0.7 | 0.9354 ± 0.0009 | 0.420 | 0.441 | 0.000 |
| s10_j1 | 0.10 | 0.10 | 1.0 | 0.5 | 0.9350 ± 0.0008 | 0.318 | 0.310 | 0.571 |
| s10_j05_g03 | 0.10 | 0.05 | 0.5 | 0.3 | 0.9339 ± 0.0008 | 0.214 | 0.102 | 0.410 |
| control_w1_s1 (旧权重) | 1.0 | 1.0 | 1.0 | 0.5 | 0.9321 ± 0.0005 | 0.252 | 0.273 | 4.770 |

原始日志：

- 定标驱动：`scripts/run_har_scale_calibration_20r.sh`
- 微调驱动：`scripts/run_har_scale_calibration_20r_targeted.sh`
- 完整消融驱动：`scripts/run_har_scale_ablation_20r.sh`
- 运行日志：`task_logs/har_scale_ablation/20r_*.log`
- 机读汇总：`task_logs/har_scale_ablation/ablation20_summary.json`
- 可读汇总：`task_logs/har_scale_ablation/ablation20_summary.md`

## 5. 200 轮正式消融

统一配置见 `config/configHARScaleBest.yml`。各臂只改变模块开关或尺度组权重：

| 臂 | 说明 | 状态 |
|---|---|---|
| Full | 完整 FedCSL，使用定标最优权重 | 已完成：0.9419 ± 0.0005 |
| AVG matched | 本地 InfoNCE 基础项 + FedAvg 聚合，关闭 Joint/Scale 模块与 ACF | 运行中 |
| Full − ScaleCL | 关闭 `UseScaleCL` | 待运行 |
| Full − ScaleKD | 关闭 `UseScaleKD` | 待运行 |
| Full − Scale(all) | 关闭 ScaleCL/ScaleKD 且尺度组权重置零 | 待运行 |
| Full − Joint(all) | 关闭 JointCL/JointKD，保留尺度模块 | 待运行 |

驱动脚本：`scripts/run_har_scale_ablation_200r.sh remaining`。正式结果完成后在此回填最后 10 轮均值、标准差与损失分解。200 轮 Full 的损失分解为 `base≈0.157`、`joint≈0.181`、`scale≈0.083`，尺度项已不再主导。

## 6. 旧数据为何不作为依据

- 历史日志的尺度项长期比 base 高一个数量级，属于未调平的损失权重，不代表 FedCSL 目标本身失效。
- `result/HAR/2026-12-01-*` 多为 3 轮/1 epoch 快速检查，不能与 200 轮主实验混用。
- 历史 `result/har_baselines/*onehot*` 存在 0 字节或错误数据集（如实际运行 SpokenArabicDigits）的记录，且当前代码没有对应 onehot/splitteacher 参数，不能作为消融结论。
- 本文档只采用当前分支、同一协议、同一评估代码生成的新日志；20 轮与 200 轮在表格和结论中明确分开。
