# LSST 尺度级损失模块消融（20 轮快速验证）

> 日期：2026-12-04（UTC）  
> 目的：检查尺度级损失在 HAR 之外的第二个数据集上是否能观察到模块贡献。  
> 定位：20 轮诊断结果，不是论文正式指标。

## 协议

- 数据：LSST，14 类，序列长度 36，训练 2,459、测试样本按原始划分。
- 客户端：K=10；Dirichlet `α=0.1`；seed=42。
- 优化：SGD，lr=0.01，momentum=0.9，weight decay=1e-4，batch=32，每客户端 1 个本地 epoch。
- 通信：20 轮，所有客户端每轮参与。
- 损失权重：`base=1.0, joint=1.0, scale_local=1.0, scale_global=1.0`，`gamma=0.7`，`beta=0.4`。
- 评估：冻结最终编码器，RobustScaler + RBF-SVM；`C` 在验证集选择；统计最后 10 个评估轮（round 10–19）的测试准确率均值和轮间标准差。
- 配置：`config/configLSSTScaleAblation.yml`；驱动：`scripts/run_lsst_scale_ablation_20r.sh`。

## 结果

| 配置 | test mean ± std | Δ vs Full | base | joint | scale |
|---|---:|---:|---:|---:|---:|
| Full | 0.5918 ± 0.0014 | 0.0000 | 0.269 | 0.314 | 4.697 |
| Full − ScaleKD | 0.5901 ± 0.0013 | −0.0017 | 0.266 | 0.314 | 4.436 |
| Full − ScaleCL | 0.5808 ± 0.0023 | −0.0110 | 0.256 | 0.524 | 2.575 |
| Full − Scale(all) | 0.5798 ± 0.0017 | −0.0120 | 0.457 | 0.530 | 0.000 |
| Full − Joint(all) | 0.5932 ± 0.0011 | +0.0014 | 0.271 | 0.000 | 4.817 |
| AVG matched | 0.5705 ± 0.0018 | −0.0212 | 0.411 | 0.000 | 0.000 |

`AVG matched` 为“保留本地 InfoNCE 基础项 + FedAvg 聚合，关闭 Joint/Scale CL/KD 与 ACF”的匹配对照，不是有监督 FedAvg 基线。

## 结论与限制

- 与 HAR 的 20 轮结果相比，LSST 上尺度模块信号更明显：移除 ScaleCL 下降 1.10pp，移除全部尺度项下降 1.20pp；移除 ScaleKD 仅下降 0.17pp。
- 从 AVG matched 到 Full 提升 2.12pp，说明联邦对比目标在 LSST 上有明显作用；其中 ScaleCL/ScaleKD 合计贡献约 1.20pp。
- 移除 Joint 项反而高 0.14pp，属于 20 轮窗口内的噪声量级，不能据此删除 Joint 模块。
- **重要限制**：本轮采用单位损失权重。实测 Full 的 `scale/base=4.697/0.269≈17.5`，说明当前 LSST 尺度项仍主导优化；因此该矩阵只能证明“尺度模块在当前设置下有贡献”，不能声称这是 LSST 的最佳损失定标。若用于论文正式结论，应先按 HAR 的方式做 LSST 尺度权重定标，再做 200 轮消融。

原始结果：

- `task_logs/lsst_scale_ablation/ablation20_driver.log`
- `task_logs/lsst_scale_ablation/ablation20_summary.json`
- `task_logs/lsst_scale_ablation/ablation20_summary.md`
- `result/LSST/*lsst_ablation20_*.txt`
