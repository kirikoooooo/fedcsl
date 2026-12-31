# MoE 打分器输入与聚合加权推理

> 状态：当前 MoE 主线统一使用 raw scorer input 与聚合打分器 clean-softmax 加权推理。
> 训练侧（joint / separate）、服务器选模块和全局推理中，打分器都看未 z-normalize 的原始序列；encoder 仍按原 CSL 协议输入 z-normalize 后的序列。
> 当前代码、验证和 20 轮队列均以此为准。

## 1. 当前推理口径

1. 加载 checkpoint 中的 encoder 与服务器 `aggregated_scorer_state`，两者冻结。
2. encoder 打开全部距离模块，输入 z-normalize 后的序列并输出各模块特征切片。
3. 打分器输入 raw series（`meanstd` 取原始通道均值/标准差；`flatten` 展平 `C*T`；`cnn` 直接吃原始序列），输出 `M=24` 个 clean logits。
4. 对 logits 做 `softmax(logits / T)`，每个模块切片乘以 `M * softmax(logits / T)`，再按 encoder 原模块顺序拼接。
5. 在模型所在 GPU 完成 encoder、scorer、加权和 L2 normalize；之后搬到 CPU 做 RobustScaler 与线性探针。

推理公式：

```text
logits = aggregated_scorer(raw_series, apply_noise=False)
weight_m = M * softmax(logits / T)_m
rep = L2_normalize(concat_m(weight_m * module_feature_m))
```

其中 `T` 由 `--scorer-temperature` 指定，当前 20 轮队列固定 `T=1.0`。推理阶段强制 `scorer.eval()` 并使用 clean logits，官方噪声不注入。

## 2. 训练与选模块口径

- **joint MoE**：本地 CSL 前向中用 raw scorer logits 对模块特征加权，再送 projection / linear head；encoder 与 scorer 由同一个 CSL loss 更新。`meanstd + Linear` 与 `flatten + Linear`（ours）共用该逻辑。
- **负载均衡（可选）**：`--scorer-load-balance-weight > 0` 时，joint 训练额外加入 Switch Transformer 标准 `M * sum_i f_i P_i` 辅助损失；仅作用于训练，推理仍使用 clean softmax 加权。
- **separate MoE**：本地 CSL 后仍用模块梯度 RMS 的 z-score utility 在 raw 输入上拟合 scorer；作为历史对照保留，但推理同样使用聚合 scorer 加权。
- **服务器选模块**：客户端用自己当前的 raw 打分器对本地样本求平均 logits，并直接把原始 logits 写入标准精确 0-1 背包（不平移、不压缩，不使用价值密度贪心）；item weight 为 `module_solo_cost_bytes`，capacity 为 `budget_bytes - pre_forward_bytes`。开启 `--scorer-noisy-gating` 时，选择阶段也注入官方噪声。
- **官方噪声门控**：训练 / 选模块时使用 `H = clean + noise_scale · N(0,1) · (Softplus(x W_noise) + ε)`；推理时关闭。

## 3. 联邦聚合与 round 0

- 每轮结束后，服务器对客户端本地 scorer 做样本量加权平均，仅用于日志、checkpoint 和全局评估；聚合 scorer **不下发**，客户端继续使用本地 scorer。
- 训练开始前服务器先聚合初始客户端 scorer，因此当前实现可在 round 0 直接做聚合 scorer 加权评估。
- 不再回退等权拼接；`*_equal` 列仅作辅助诊断。MoE 主指标固定为 `weighted_eval=1`。
- 早期已完成的 meanstd 20 轮结果在初始聚合接入前运行，round 0 曾跳过；比较时需按运行时间区分。

## 4. 当前实现入口

- 训练与在线评估：`CSL/fedavg_train.py`（`moe_weighted_representation`、`_weighted_moe_features`）
- 打分器与门控：`CSL/moe_scorer.py`（`MoELinearModuleScorer`、`attach_joint_scorer`、`JointScorerOptimizer`）
- checkpoint 离线复评：`CSL/eval_moe_checkpoint.py`
- 验证脚本：`CSL/verify_moe_scorer.py`
- 20 轮 HAR / SleepEDF 串行入口：`CSL/log/joint_moe_har/run_round20.py`，支持 `--feature-mode meanstd|flatten|cnn`

## 5. 历史后验探针结果（旧协议）

以下表格是 2026-12-25 的后验探针结果。当时训练侧打分器仍使用 z-normalize 输入，推理侧才临时改为 raw 均值/标准差，且官方全局评估尚未切换为加权推理。保留用于追溯，不代表当前训练/推理口径。

| 数据集 | 旧 equal | 旧 raw 加权 | delta |
| --- | ---: | ---: | ---: |
| Epilepsy | 0.9497 | 0.9726 | +0.0229 |
| BasicMotions | 0.9375 | 0.9812 | +0.0437 |
| NATOPS | 0.8284 | 0.8549 | +0.0265 |
| JapaneseVowels | 0.8027 | 0.8338 | +0.0311 |
| Handwriting | 0.5347 | 0.5360 | +0.0013 |
| ERing | 0.9265 | 0.9275 | +0.0009 |
| Libras | 0.8713 | 0.8708 | -0.0005 |
| RacketSports | 0.8394 | 0.8174 | -0.0219 |
| FingerMovements | 0.5244 | 0.4956 | -0.0289 |

旧探针中 `moe_knapsack` 112 臂对照同组 random：未加权时平均几乎持平；加权后 knapsack 平均高出 random `+0.0092`。这些历史臂使用旧的“平移为正 + 价值密度贪心”选择协议，不代表当前 `moe_joint` 的 raw logits 标准 0-1 背包口径。旧温度扫描见 `CSL/log/raw_scorer_weight_temperature/summary.md`。
