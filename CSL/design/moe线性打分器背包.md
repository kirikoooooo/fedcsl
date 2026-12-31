# 客户端本地 MoE 线性打分器（moe_joint）

> 实现：`CSL/moe_scorer.py`，接入 `CSL/fedavg_train.py`。算法统称 `moe_joint`；
> `moe_knapsack` 仅作为历史 CLI 别名保留，并复用同一实现。
> 当前主线：联合训练 MoE（`--scorer-joint`）+ 官方噪声门控 + **raw scorer input**；打分器结构为
> `meanstd + Linear`，以及正在探索的 `flatten + Linear`（ours）。
> 验证：`CSL/verify_moe_scorer.py`；离线复评：`CSL/eval_moe_checkpoint.py`。

## 1. 当前主线与打分器输入

每个客户端维护一个本地 MoE 打分器。打分器不在 `csl.model` 内，不参与 shapelet encoder 的标准 FedAvg 同步。

**输入口径（硬约束）**：

- MoE 打分器在训练、客户端选模块和全局推理三个阶段一律使用 **raw series**（`z_normalize` 之前的原始序列），禁止对打分器输入做 z-normalize 或回退到标准化序列。
- encoder 仍按原 CSL 协议吃 z-normalize 后的序列；只有打分器走 raw 分支。
- `--scorer-raw-input` 只为旧命令兼容保留；MoE 算法会把该配置强制为 `True`，缺少 `raw_X` 时直接报错。

`--scorer-feature-mode` 支持三种打分器结构：

| 模式 | 从 `x ∈ R^{B×C×T}` 提取的特征 | 备注 |
|---|---|---|
| `meanstd` | `[mean_t(x), std_t(x)] ∈ R^{B×2C}` | 当前主线默认结构 |
| `flatten` | `x.reshape(B, C*T)` | 待探索的 ours：flatten + Linear |
| `cnn` | 小型 1D CNN（16 通道）→ adaptive average pooling | 实验结构 |

特征随后经一层线性层输出 `n_modules` 个 logits；默认 `mix` 为 **24** 个距离模块（8 尺度 × EU/CO/CC），logit `i` 对应 slot `i` 的背包价值。

## 2. 背包选择

每轮本地训练前：

1. 客户端用当前本地打分器对本地 raw 样本求平均 logits。
2. 开启 `--scorer-noisy-gating` 时，选择阶段的打分前向也启用官方噪声门控，与训练阶段保持一致。
3. 服务器直接把**原始 logits**作为标准 0-1 背包的 value，不做平移、压缩或其它单调变换；logits 可以为正也可以为负。
4. 每个模块的背包 weight 为 `module_solo_cost_bytes(slot)`，背包容量为
   `capacity = budget_bytes - pre_forward_bytes`，即先从客户端显存预算中扣除 pre-forward 基线。
5. 目标是在 `Σ weight ≤ capacity` 下最大化所选模块的**原始 logit 之和**。实现用 meet-in-the-middle
   对 24 个模块精确求解 0-1 背包，**不使用 value density 贪心，也不按 top-k 排序**。
   由于空集也合法，非正的原始 logits 不会进入最优解（输入仍保留正负，不做平移）。
6. 求解后再次用 MAST 估计器检查 `estimated_peak_bytes(selected) ≤ budget_bytes`；若超出则报错，不能静默超预算。

`budget_bytes` 来自 `--memory-budget`。`moe_joint`（及历史别名 `moe_knapsack`）必须同时给出预算。

## 3. 本地训练

### 3.1 联合训练（当前主线）

`--scorer-joint` 不再做单独的 utility 回归，而是让打分器与 shapelet encoder 在同一个本地 CSL loss 中更新：

1. 本地 `train.py` 把当前 batch 的原始样本索引写到 `model._joint_batch_indices`，避免数据增强后的 batch 与原始统计错位。
2. `attach_joint_scorer` 改写模型 forward：encoder 正常输出各模块特征切片；打分器从 `raw_X`（`meanstd`/`flatten` 先提取特征，`cnn` 直接吃 raw series）输出 logits。
3. 每个模块特征切片乘以 `n_modules * softmax(logits / T)`，默认 `T=1.0`（`--scorer-temperature`）；未激活模块的零切片仍保持为零。
4. 加权后的特征送入原 projection / linear head 计算 CSL loss，反向传播同时更新 encoder 和打分器。
5. 打分器使用独立 SGD：`lr=--scorer-lr 0.1`、`momentum=0`、`weight_decay=0`；`JointScorerOptimizer` 在每个 batch 与 shapelet 优化器同步 step。

### 3.2 单独训练（separate MoE，兼容分支，暂时都不使用这个）

不启用 `--scorer-joint` 时仍保留旧流程用于历史对照：

1. 本地 CSL 训练只更新当前 active 模块。
2. 用模块梯度 RMS 的 z-score utility 作为回归目标。
3. 本地 CSL 结束后，在 raw 输入上拟合打分器（MSE + entropy），记为 `train_local_scorer`；`--scorer-epochs` 和 `--scorer-entropy-weight` 只作用于该分支。

### 3.3 官方噪声门控

`--scorer-noisy-gating` 接入 Shazeer et al. 2017 / tensor2tensor `noisy_top_k_gating`：

```text
σ(x) = Softplus(x · W_noise) + ε
H(x) = clean_logits(x) + noise_scale · N(0, 1) · σ(x)
```

- `W_noise` 是无 bias 的线性层，零初始化，属于可学习参数，与 scorer 一起更新。
- 默认 `noise_epsilon=0.01`、`noise_scale=1.0`。
- 噪声在**联合训练前向、separate scorer 拟合、服务器选模块打分**时启用；全局推理时 `scorer.eval()` 使用 clean logits，不注入噪声。
- `noise_epsilon` 是 Softplus 下方的地板；要改变噪声强度用 `--scorer-noise-scale`。

### 3.4 标准负载均衡损失（Switch Transformer）

联合训练可选加入标准 MoE 负载均衡辅助损失（`--scorer-load-balance-weight`，默认 `0`，即关闭；标准系数为 `0.01`）：

```text
p_{b,i}   = softmax(logits_b / T)_i
P_i       = mean_b(p_{b,i})
f_i       = mean_b(1[argmax_j p_{b,j} = i])
L_balance = M * sum_i(f_i * P_i)
```

- 公式采用 Switch Transformer 的标准 `M · Σ f_i P_i`：均匀路由时为 `1`，完全塌缩到单个模块时为 `M`。
- 前向仍然使用完整的软权重 `M * p_{b,i}` 加权模块特征；`f_i` 只用 batch 内 argmax 决策统计负载比例，不改变前向。
- 训练时 `p` 来自当前含噪 gate logits（若开启 `--scorer-noisy-gating`），因此负载均衡与训练前向使用同一路由分布；推理仍使用 clean softmax，不计算也不注入任何辅助损失。
- `update_CL` 分别取 q / k 两路前向的 `L_balance`，取平均后与主 CSL loss 相加：
  `loss = loss_CSL + weight * 0.5 * (L_balance_q + L_balance_k)`，梯度同时更新 scorer（以及通过加权特征更新 encoder）。
- 该损失只用于联合训练；未启用 `--scorer-joint` 时设置非零权重会直接报错。

## 4. 联邦协议与全局推理

### 4.1 聚合与下发

- 打分器不在 `csl.model` 内，标准 FedAvg 不会覆盖本地 scorer。
- 训练开始前服务器先聚合一次客户端初始打分器，用于 round 0 的加权全局评估。
- 每轮结束后，服务器对客户端打分器做样本量加权平均，只用于日志 / checkpoint / 全局评估。
- **聚合打分器不下发**；客户端始终继续使用自己的本地打分器。
- 客户端上传的 shapelet 子模型仍按原 slot 1-to-1 FedAvg。

### 4.2 全局评估

全局评估打开全部距离模块，并按服务器聚合打分器的 clean softmax 权重加权拼接：

```text
logits = aggregated_scorer(raw_series)
weight_m = M * softmax(logits / T)_m
rep = L2_normalize(concat_m(weight_m * module_feature_m))
```

- encoder 输入仍是 z-normalize 后的序列；打分器输入始终是 raw 序列。
- 打分器必须在模型所在 GPU 上执行，模块加权与 L2 normalize 也在 GPU 完成，随后才搬到 CPU 做 RobustScaler 和线性探针。
- 推理阶段强制关闭噪声；`weighted_eval=1` 是主指标。
- 不再回退等权拼接；等权结果只作为 `*_equal` 辅助列保留。
- 当前实现会在 round 0 用初始聚合打分器完成评估；早期已完成的 meanstd 结果是在“初始聚合尚未接入、round 0 跳过”的旧代码下产生，需按运行时间区分。
- HAR / SleepEDF 20 轮队列要求每轮做线性探针测试并保存 `fedavg_model_round_XX.pt`。

## 5. 启动示例

联合训练 `meanstd + Linear`（raw + 官方噪声）：

```bash
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_joint --scorer-joint \
  --scorer-feature-mode meanstd --scorer-noisy-gating --eval-method linear
```

联合训练 `flatten + Linear`（ours，raw + 官方噪声）：

```bash
python fedavg_train.py HAR --memory-budget 0.133714151569 \
  --value-algorithm moe_joint --scorer-joint \
  --scorer-feature-mode flatten --scorer-noisy-gating --eval-method linear
```

联合训练 + 标准负载均衡损失（Switch，权重 `0.01`）：

```bash
python fedavg_train.py HAR --memory-budget 0.133714151569 \
  --value-algorithm moe_joint --scorer-joint \
  --scorer-feature-mode meanstd --scorer-noisy-gating \
  --scorer-load-balance-weight 0.01 --scorer-raw-input --eval-method linear
```

不传 `--scorer-joint` 即走 separate 兼容分支；无论哪个分支，MoE 打分器都使用 raw 输入。

## 6. 接入验证

- `CSL/verify_moe_scorer.py` 覆盖标准 0-1 背包（原始 logits、不使用价值密度、精确最优性）、raw scorer 输入、三种 feature mode、官方噪声公式、标准负载均衡损失的数值与梯度、joint update 接入、joint attach/detach、scorer 聚合与 GPU 加权推理。
- `CSL/eval_moe_checkpoint.py` 可加载已保存 checkpoint，在 GPU 上复评 `meanstd` / `flatten` 的聚合打分器加权推理。
- HAR 端到端验证已覆盖 1 轮 `flatten + joint + noisy + raw` 训练及 checkpoint 重评；结果与训练日志一致。

## 7. 历史结果（旧协议，仅供追溯）

以下数字来自 2026-12-24 至 2026-12-26 的旧实验：当时打分器输入仍经过 z-normalize，训练以 separate utility 回归为主，模块选择使用旧的“logits 平移为正 + 价值密度贪心”协议，全局评估尚未统一改为 raw + 聚合打分器加权。保留作历史对照，不代表当前主线的 raw logits + 标准精确 0-1 背包 + raw 加权推理口径。

### 7.1 cosine 200r 统一协议对照

协议：`K=3`、Dirichlet `α=1.0`、200 轮、`lr=0.05`、`momentum=0.9`、`seed=42`。Acc 取线性探针。第 200 轮线性 Acc（`moe / random / large / small`）：

- Epilepsy 25/50/75：`0.9348/0.9638/0.9130/0.9275`，`0.9638/0.9638/0.9565/0.9275`，`0.9565/0.9638/0.9493/0.9638`
- Handwriting 25/50/75：`0.5329/0.5341/0.4694/0.4800`，`0.5212/0.5376/0.4835/0.4824`，`0.5412/0.5400/0.5165/0.5082`

三 seed 对照见 `log/moe_knapsack_cosine_200r/seeds/summary.md`；加噪声三 seed 见 `log/moe_knapsack_cosine_200r/noisy/summary.md`；噪声强度筛选见 `log/moe_knapsack_cosine_200r/noisy/scale_sweep/summary.md` 与 `scale0p25/summary.md`。

### 7.2 稳定上升数据集 random 对照

BasicMotions / ERing / Libras / RacketSports / JapaneseVowels / NATOPS / FingerMovements，各用 cosine 或 mix setting，25/50/75% 预算：`log/moe_vs_random_rising/summary.md`。本轮 21 格线性 Acc：random 高 11，moe 高 9，平 1。
