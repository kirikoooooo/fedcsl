# 客户端本地 MoE 线性打分器（moe_knapsack）

> 实现：`CSL/moe_scorer.py`（算法名 `moe_knapsack`），接入 `CSL/fedavg_train.py`。  
> 验证：`CSL/verify_moe_scorer.py` → `CSL/design/moe_scorer_verify_results.json`。

## 1. 位置与输出

在 **shapelet encoder 之前**，每个客户端维护一个本地 MoE 线性打分器：

1. 输入仍是原始序列 `x ∈ R^{B×C×T}`，**不替换** encoder 输入。
2. 先做通道维时间池化：`[mean_t(x), std_t(x)] ∈ R^{B×2C}`。
3. 一层线性映射输出 `n_modules` 个 logits。默认 `mix` 为 **24** 个距离模块（8 尺度 × EU/CO/CC）。
4. logit `i` 对应 slot `i` 的背包价值。

全局 / 服务器模型 **不启用** 该稀疏打分器：评估时所有距离模块保持激活，前向仍走原来的 shapelet encoder。

## 2. 背包选择

每轮本地训练前：

1. 客户端用当前本地打分器对本地样本求平均 logits。
2. 服务器把 logits 平移成严格正的 knapsack value（保序）。
3. 按 value density = `value / solo_cost` 贪心装入，每次加入都检查  
   `estimated_peak_bytes(selected ∪ {c}) ≤ V_k`。

`V_k` 来自 `--memory-budget`。`moe_knapsack` 必须同时给出预算。

## 3. 自适应学习

背包选择不可导，因此本地 CSL 更新之后，用辅助目标拟合打分器：

- 本轮激活模块：用 loss-gradient 效用  
  `sqrt(mean ||grad_{θ_s} L||_2^2)` 更新该槽记忆效用；
- 未激活模块：保留上次效用（初始为 1）；
- 回归目标为效用的 z-score；另加小权重熵奖励，避免 logits 塌缩到单槽。
- 打分器默认 `--scorer-lr 0.1`、`--scorer-epochs 5`，与 shapelet 的 `--lr 0.01` 分开。
- 可选官方噪声门控 `--scorer-noisy-gating`：Shazeer et al. 2017 / tensor2tensor
  `noisy_top_k_gating`。训练时打分 logits 变为
  `H_i = (x W_g)_i + N(0,1) · (Softplus((x W_noise)_i) + 1e-2)`。
  `W_noise` 零初始化、无 bias；噪声只在训练期打分与拟合时加入。
  开关关闭时保持原先无噪声 `moe_knapsack`，旧实验可复现。
- 噪声强度用 `--scorer-noise-scale` 调节。`noise_epsilon` 只是 Softplus 下的地板，
  改它几乎不改变强度。`noise_scale=1` 保持官方强度；实际打分为
  `H = clean + noise_scale · N(0,1) · (Softplus(x W_noise) + 1e-2)`。

## 4. 联邦协议

- 打分器 **不在** `csl.model` 内，因此标准 FedAvg 同步全局 shapelet 权重时不会覆盖它。
- 每轮结束后，服务器对客户端打分器做样本量加权平均，仅用于记录 / checkpoint。
- **聚合结果不下发**。客户端继续使用各自本地打分器。
- 客户端上传的 shapelet 子模型仍按原 slot 1-to-1 FedAvg。

## 5. 启动示例

```bash
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_knapsack --eval-method linear
```

## 6. 接入验证（2026-12-24）

- 合成检查：`verify_moe_scorer.py` 全部通过，结果见 `design/moe_scorer_verify_results.json`。
- Epilepsy mix 冒烟：`K=3`，2 轮，`--memory-budget 0.038`，`--eval-method none`，输出 `log/moe_scorer_smoke/`。
  - 打分器输出 24 个 logits；第 1 轮各客户端保留 19/24 模块，估计峰值 37.63 MB ≤ 预算 38.91 MB。
  - 第 1 轮后 cross 模块效用明显高于 EU/CO；第 2 轮 logits 已抬高 cross 槽，客户端 2 的子模型改为 17/24。
  - checkpoint 中全局 `state_dict` 不含打分器；3 个客户端本地打分器互不相同，且都偏离服务器聚合副本（聚合未回写）。

## 7. 统一协议对照（cosine 200r，2026-12-24）

协议对齐既有 `log/gini_trace` cosine 轨迹：`K=3`，Dirichlet `α=1.0`，200 轮，`lr=0.05`，`momentum=0.9`，`seed=42`。Acc 取线性探针。结果：`log/moe_knapsack_cosine_200r/summary.md`。

第 200 轮线性 Acc（`moe / random / large / small`）：

- Epilepsy 25/50/75：`0.9348/0.9638/0.9130/0.9275`，`0.9638/0.9638/0.9565/0.9275`，`0.9565/0.9638/0.9493/0.9638`
- Handwriting 25/50/75：`0.5329/0.5341/0.4694/0.4800`，`0.5212/0.5376/0.4835/0.4824`，`0.5412/0.5400/0.5165/0.5082`

六个格子 Acc 均从 round 0 上升，后 20 轮 loss 落在同预算量级。`moe_knapsack` 高于大/小显存优先；与 random 接近，单 seed 下 Handwriting 75% 略高，其余持平或略低。

三 seed（42/43/44）对照见 `log/moe_knapsack_cosine_200r/seeds/summary.md`。moe 三 seed 平均线性 Acc 高于 random 的有 4/6 格；Handwriting 差距小，Epilepsy 50% 差距最大。

加噪声三 seed 见 `log/moe_knapsack_cosine_200r/noisy/summary.md`。官方 `noise_epsilon=1e-2` 后，6 格里加噪声均值高于无噪声 moe 的有 2 格（Epilepsy 25/75%）；Handwriting 三档均值都下降。

噪声强度筛选见 `log/moe_knapsack_cosine_200r/noisy/scale_sweep/summary.md`。seed 42 上 `noise_scale=0.25` 六格均值最高。该强度三 seed 见 `log/moe_knapsack_cosine_200r/noisy/scale0p25/summary.md`：2/6 格均值最高（Epilepsy 25%、Handwriting 75%）。

## 8. 稳定上升数据集 random 对照（2026-12-24）

BasicMotions / ERing / Libras / RacketSports / JapaneseVowels / NATOPS / FingerMovements，各用更好的 cosine 或 mix setting，25/50/75% 预算。结果：`log/moe_vs_random_rising/summary.md`。本轮 21 格线性 Acc：random 高 11，moe 高 9，平 1。
