# MoE 模块动态选择分析（Epilepsy / Handwriting，cosine 200r）

> **OLD / 废弃（2026-12-28）**：本文包含已移除的 `random_v2` 对比结果，仅作历史记录保留，不代表当前可运行算法集合。当前保留算法见 `CSL/README.md`。

- 数据范围：仅 `CSL/log/moe_knapsack_cosine_200r/` 下 Epilepsy / Handwriting 的 200 轮 cosine 实验
- 机器可读结果：`CSL/design/moe_dynamic_selection_metrics.json`（每 run 全部指标 + 每模块选中所见计数）
- 提取脚本：`CSL/analyze_moe_dynamics.py`
- 说明：`[moe_knapsack]` 每轮每 client 都有日志，本报告全部基于该行；`[server]` 的 `kept=` 只在首轮和选择变化时打印，不能直接当每轮均值

## 0. 数据清单与实验设置

目录内包含的 MoE 200 轮日志（共 96 条，其中主目录 seed42 与 `seeds/seed42` 是同一批 6 个结果）：

| 子目录 | 内容 | 条数 |
|---|---|---:|
| 主目录 `{Dataset}/budget*_200r/` | 单 seed42，clean，cosine | 6 |
| `seeds/seed{42,43,44}/` | 3 seeds，α=1.0，clean | 18 |
| `alpha0p1/seed{42,43,44}/` | 3 seeds，Dirichlet α=0.1，clean | 18 |
| `noisy/seed{42,43,44}/` | 3 seeds，官方 noisy gating，noise_scale=1.0 | 18 |
| `noisy/scale0p25/seed{42,43,44}/` | 3 seeds，noise_scale=0.25 | 18 |
| `noisy/scale_sweep/seed42/` | noise_scale=0.25/0.5/2.0 补跑 | 18 |

另有两个性能基线（无动态打分细节需求）：`random`（首次溢出即停）和 `random_v2`（跳过溢出继续填满预算），各 3 seeds × 6 格。

固定设置：

- cosine 8 模块，M0..M7：
  - Epilepsy 长度 `[20, 40, 61, 81, 102, 122, 143, 164]`
  - Handwriting 长度 `[15, 30, 45, 60, 75, 90, 105, 121]`
- K=3，Dirichlet α=1.0（α=0.1 组除外），200 轮，local_epochs=3，bs=8，lr=0.05，wd=0，momentum=0.9
- scorer：lr=0.1，epochs=5，entropy_weight=0.01
- 预算：`pre_forward + frac*(mast_full - pre_forward)`，frac=25/50/75%
- 评估：冻结 encoder 线性探针，每 10 轮；Last-5 = r160/170/180/190/200 的平均
- 预算/数据量固定，MoE 与 random/random_v2 可直接比较；`[server] kept` 对 MoE 有选择偏差，报告中的保持数改为由每轮 `selected` 重算

## 1. 当前性能口径（供对照）

### Last-5 线性 Acc（3 seeds，mean±std）

α=1.0：

| 数据集/预算 | random | random_v2 | moe clean | moe + noise 1.0 | moe + noise 0.25 |
|---|---:|---:|---:|---:|---:|
| Epilepsy 25% | 0.9401±0.0200 | 0.9382±0.0111 | 0.9391±0.0129 | 0.9406±0.0052 | **0.9425±0.0055** |
| Epilepsy 50% | 0.9522±0.0138 | 0.9575±0.0123 | **0.9614±0.0036** | 0.9570±0.0160 | 0.9551±0.0129 |
| Epilepsy 75% | 0.9502±0.0071 | 0.9565±0.0058 | 0.9406±0.0161 | 0.9551±0.0105 | **0.9575±0.0160** |
| Handwriting 25% | **0.5306±0.0098** | 0.5293±0.0081 | 0.5290±0.0165 | 0.5233±0.0166 | 0.5235±0.0174 |
| Handwriting 50% | 0.5277±0.0054 | **0.5437±0.0058** | 0.5373±0.0167 | 0.5278±0.0011 | 0.5381±0.0104 |
| Handwriting 75% | 0.5361±0.0028 | 0.5436±0.0085 | 0.5365±0.0087 | 0.5344±0.0033 | **0.5467±0.0063** |

α=0.1：

| 数据集/预算 | random | random_v2 | moe clean |
|---|---:|---:|---:|
| Epilepsy 25% | 0.9382±0.0131 | 0.9415±0.0059 | **0.9488±0.0145** |
| Epilepsy 50% | 0.9469±0.0092 | **0.9493±0.0052** | 0.9391±0.0066 |
| Epilepsy 75% | 0.9493±0.0088 | 0.9488±0.0059 | **0.9498±0.0149** |
| Handwriting 25% | **0.5350±0.0047** | 0.5309±0.0303 | 0.5287±0.0053 |
| Handwriting 50% | 0.5365±0.0115 | 0.5306±0.0118 | **0.5372±0.0210** |
| Handwriting 75% | **0.5387±0.0126** | 0.5310±0.0106 | 0.5316±0.0097 |

### 每轮实际保留模块数（3 seeds，按每轮 selected 重算）

| 数据集/预算 | random | random_v2 | moe clean | moe α=0.1 |
|---|---:|---:|---:|---:|
| Epilepsy 25% | 1.17 | 1.64 | 1.36 | 1.35 |
| Epilepsy 50% | 3.27 | 3.69 | 3.57 | 3.57 |
| Epilepsy 75% | 5.39 | 5.75 | 5.44 | 5.62 |
| Handwriting 25% | 1.07 | 1.38 | 1.17 | 1.17 |
| Handwriting 50% | 3.22 | 3.64 | 3.75 | 3.66 |
| Handwriting 75% | 5.31 | 5.66 | 5.53 | 5.51 |

- 纠正：`random_v2/summary.md` 与 `alpha0p1/summary.md` 里 MoE 的“平均保留模块数”是用 `[server] kept=` 行算的；MoE 只在换块时打该行，因此偏大（如 Epilepsy 25% 写成 1.60，实际 1.36）。上表是准确口径。
- 噪声：`noise_scale=0.25` 三 seed 在 Epilepsy 25/75、Handwriting 50/75 是六格里较高或最高；`noise_scale=1.0` 只在 Epilepsy 75 等少数格有改善。seed42 六格均值：scale 0 = 0.7417、0.25 = 0.7425、0.5 = 0.7396、1.0 = 0.7392、2.0 = 0.7390。噪声没有在所有格稳定提升。

## 2. 模块选择动态

以下均为 3 seeds 均值±标准差；`adj` = 单 client 相邻轮选择集合变化率，`joint` = 任一 client 变化率。

### α=1.0

| 数据集/预算 | 保留数 | adj | joint | 每client唯一组合 | 联合唯一组合 | 最长冻结(client max) | 后50轮每client唯一 | top1 share | top1 late | 10轮内回选率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy 25% | 1.36±0.06 | 8.7±0.2% | 23.1±0.4% | 7.11±0.57 | 42.00±2.45 | 50.00±12.08 | 3.78±0.42 | 0.22±0.01 | 0.33±0.06 | 0.16±0.03 |
| Epilepsy 50% | 3.57±0.02 | 9.1±0.6% | 24.8±1.3% | 14.89±0.63 | 50.00±2.94 | 47.67±5.56 | 3.44±0.63 | 0.19±0.02 | 0.22±0.03 | 0.31±0.03 |
| Epilepsy 75% | 5.44±0.09 | 6.3±0.6% | 17.3±1.6% | 9.56±0.57 | 35.00±3.56 | 81.33±39.52 | 2.44±1.13 | 0.17±0.00 | 0.18±0.01 | 0.35±0.13 |
| Handwriting 25% | 1.17±0.01 | 12.2±1.0% | 30.8±2.9% | 7.00±0.00 | 57.00±4.90 | 33.67±6.65 | 5.44±0.83 | 0.22±0.00 | 0.23±0.03 | 0.21±0.03 |
| Handwriting 50% | 3.75±0.05 | 15.8±1.1% | 38.7±1.9% | 17.89±2.57 | 75.33±3.77 | 35.33±2.62 | 4.44±0.42 | 0.22±0.02 | 0.24±0.03 | 0.46±0.02 |
| Handwriting 75% | 5.53±0.05 | 10.8±0.2% | 27.3±0.2% | 13.11±1.55 | 53.33±0.47 | 46.67±7.36 | 2.78±0.68 | 0.17±0.01 | 0.18±0.01 | 0.56±0.03 |

### α=0.1

| 数据集/预算 | 保留数 | adj | joint | 每client唯一组合 | 联合唯一组合 | 最长冻结(client max) | 后50轮每client唯一 | top1 share | top1 late | 10轮内回选率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy 25% | 1.35±0.04 | 7.8±0.6% | 22.3±2.1% | 7.22±0.16 | 40.67±3.86 | 50.67±12.97 | 3.11±0.31 | 0.22±0.01 | 0.30±0.07 | 0.17±0.09 |
| Epilepsy 50% | 3.57±0.16 | 8.3±0.9% | 22.9±2.3% | 13.33±1.91 | 45.67±4.92 | 70.33±24.80 | 2.89±0.31 | 0.18±0.01 | 0.26±0.01 | 0.33±0.04 |
| Epilepsy 75% | 5.62±0.10 | 6.0±0.8% | 17.8±2.1% | 9.22±1.23 | 34.33±6.24 | 149.33±40.83 | 2.00±0.47 | 0.16±0.01 | 0.18±0.00 | 0.48±0.08 |
| Handwriting 25% | 1.17±0.01 | 10.6±1.0% | 28.0±1.9% | 7.00±0.00 | 53.33±4.92 | 38.00±2.83 | 5.44±0.31 | 0.19±0.01 | 0.26±0.05 | 0.18±0.02 |
| Handwriting 50% | 3.66±0.02 | 14.9±0.8% | 37.5±1.3% | 17.33±0.94 | 73.33±3.30 | 64.33±23.23 | 3.33±0.72 | 0.23±0.01 | 0.26±0.03 | 0.44±0.02 |
| Handwriting 75% | 5.51±0.11 | 9.8±0.8% | 25.6±2.6% | 11.89±0.42 | 50.67±5.19 | 84.33±29.95 | 2.78±0.57 | 0.17±0.01 | 0.18±0.01 | 0.51±0.02 |

共同规律：

- **换块频率远低于每轮**：单 client 相邻轮换块率约 6%–16%，任一 client 换块率约 17%–39%；不是每轮随机选择。
- **后期明显粘滞**：每 client 全 200 轮只出现 7–18 种组合；后 50 轮只剩 2–5.4 种。最长冻结（最粘 client）平均 34–81 轮，α=0.1 Epilepsy 75% 达到 149±41 轮；单 run 最长可接近 200 轮。
- **换块幅度不小，但不是每轮发生**：发生变化的相邻轮里，平均对称差约 3.0 个模块（换块常是多模块联动），单模块交换占 45% 左右；不换块轮次占多数，所以 loss 曲线看起来平滑。
- **回选存在但依赖预算**：被踢出的模块 10 轮内回选率 16%–56%，预算越高回选率总体越高；模块一旦长期未选，utility 冻结，靠 active 模块 utility 下降后相对重排才回榜。
- **全模块最终都被训练过**：3 seed 所有 run 的 `never_selected_client_modules = 0`，每 client 每个模块至少被选上一次；但训练机会很不均，整体 top1 模块 share 16%–23%，后期 top1 可达 33%；某些早期冷门模块为 0 次（如 Handwriting 25% 的 M4 早期 0 次），后期才被选中。
- **模块偏好会迁移**：例如 α=1 Handwriting 50% 早期 M7 选中 87.7/150、晚期 136.7/150；Epilepsy 50% 早期 M3 65.3/150、晚期降至 36/150，而 M7 从 61.7 升到 118.7；Handwriting 25% 的 M4 从早期 0 次到晚期 20.3 次。排名在训练过程中并非一成不变，早晚平均排名 Spearman 只有约 0.19–0.50（α=0.1 个别格更低）。
- **noisy gating 对离散选择几乎没增加探索**：clean / noise1 / noise0.25 三组总体 adj≈0.105/0.101/0.102、unique joint≈52/51/50，差异很小；如 Epilepsy 25% 四个噪声强度（0.25/0.5/1/2）选中轨迹几乎完全相同（unique joint 均约 40）。噪声让早期 score 抖动略大（连续排名 Spearman 下降），但被样本平均和 logit margin 吸收，未转化成更多换块。
- **α=0.1 对动态影响不大**：换块率略降或相近（除 Handwriting 50/75% 小降），但 Epilepsy 75% 出现更长冻结（149 轮）和更集中的后期结构。

## 3. 打分器分数动态（早期 r1–50 vs 后期 r151–200）

注意：`logits` 回归目标是当轮 utility 的 z-score，跨模块标准差被固定为约 0.97–0.99，**不要用 logit 绝对值衡量置信度**；应看排名、分差、边界 margin 和变化速度。

### α=1.0

| 数据集/预算 | Δlogit 早→晚 | 选中-未选中分差 早→晚 | 边界margin 早→晚 | 连续排名Spearman 早→晚 | 早/晚平均排名Spearman | utility max 早→晚 | Δutility 早→晚 | logit~utility Spearman 早→晚 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy 25% | 0.293→0.239 | 1.824→2.050 | 1.077→1.051 | 0.836→0.947 | 0.368 | 1.511→1.084 | 0.056→0.036 | 0.804→0.942 |
| Epilepsy 50% | 0.356→0.284 | 1.555→1.653 | 0.362→0.484 | 0.844→0.899 | 0.188 | 1.196→0.716 | 0.095→0.067 | 0.829→0.892 |
| Epilepsy 75% | 0.359→0.289 | 1.673→1.871 | 0.530→0.953 | 0.797→0.820 | 0.349 | 1.117→0.691 | 0.137→0.095 | 0.780→0.806 |
| Handwriting 25% | 0.233→0.298 | 2.204→1.838 | 1.703→0.851 | 0.900→0.931 | 0.376 | 1.487→0.870 | 0.038→0.025 | 0.877→0.926 |
| Handwriting 50% | 0.460→0.333 | 1.422→1.673 | 0.103→0.578 | 0.770→0.883 | 0.288 | 1.039→0.564 | 0.067→0.054 | 0.755→0.871 |
| Handwriting 75% | 0.520→0.343 | 1.674→1.812 | 0.571→0.909 | 0.706→0.849 | 0.503 | 0.963→0.548 | 0.097→0.070 | 0.688→0.836 |

（表内为 3 seeds 均值；完整 mean±std 见 JSON）

### α=0.1 关键变化

- Δlogit 早→晚：`E25 0.235→0.190`、`E50 0.295→0.258`、`E75 0.327→0.288`、`H25 0.220→0.305`、`H50 0.412→0.279`、`H75 0.477→0.339`
- 选中-未选中分差 早→晚：`1.948→2.122`、`1.576→1.732`、`1.739→1.914`、`2.208→1.691`、`1.466→1.737`、`1.646→1.779`
- 连续排名 Spearman 早→晚：`.880→.962`、`.878→.906`、`.811→.819`、`.891→.916`、`.808→.914`、`.729→.863`
- 早晚平均排名 Spearman：`0.069`、`-0.048`、`0.336`、`0.175`、`0.402`、`0.563`
- utility max 早→晚：`1.572→1.166`、`1.253→0.795`、`1.180→0.756`、`1.521→0.916`、`1.082→0.597`、`1.013→0.570`

核心结论：

1. **早期打分变化快、排名不稳**：50/75% 预算下早期 `|Δlogit|` 0.36–0.52，连续排名 Spearman 0.71–0.90；Handwriting 50% 的边界 margin 只有 0.10，少量分数扰动就能触发换块；后期 `|Δlogit|` 降到约 0.28–0.34，连续 Spearman 升到 0.82–0.95，边界 margin 扩大（HW50 0.58，Ep75 0.95），换块自然减少。
2. **25% 预算例外**：只能留 1–2 个模块，单个 slot 的排序变化就会换模块；后期 `Δlogit` 反而略升（Handwriting 25% 0.233→0.298），边界 margin 下降（1.70→0.85），选择更抖。25% 的“固化”体现在 top1 集中但不满 200 轮冻结。
3. **utility 数值整体衰减但相对排序保留**：后期 utility max 比早期低约 28%–46%；`inactive_utility_frozen_rate = 1.0`（所有未选中 slot 的 utility 与上一轮逐字节相同），`active_utility_change_rate ≈ 1.0`——机制上只有选中模块被重新打分，未选中模块冻结。logit~utility 排名相关从早期 0.69–0.88 升到后期 0.81–0.94，说明 scorer 越来越贴合冻结的 utility 排名。
4. **早晚排名相关性低**：同一 client 早晚平均 logit 排名 Spearman 仅约 0.19–0.50（α=0.1 有接近 0），说明训练会把模块偏好从早期一档重排到另一档，而不是“早期定终身”；但连续轮之间高度相关，说明变化是缓慢漂移 + 偶发跳变，而非独立随机。
5. **噪声影响**：noisy gating 主要增加早期 logit 抖动（连续排名 Spearman clean 0.81 vs noise 0.74），但后代排名 Spearman 都回到约 0.89；离散选择 churn 基本不变，说明当前“样本平均 logit”的实现把噪声平均掉了。若目标是探索更多模块，需要按样本采样/更强噪声或显式探索。

## 4. 可直接给高级模型的指标清单

建议每个 run 作为一个 trajectory 样本，包含以下 5 组指标；JSON 已输出同名/近似字段，便于程序读取。

### A. 预算与覆盖（coverage / budget）

- `kept_mean`、`kept_rate = kept_mean / M`：平均保留模块数/比例
- `selection_counts_per_module`、`selection_counts_early50/late50_per_module`：每模块被训练轮数（每 client 一个计数矩阵，当前 JSON 是聚合计数；每 client 明细建议从 `selected` 直接解析）
- `never_selected_client_modules`、`module_share_entropy_norm`、`module_share_cv`
- `top1_module_share`、`top3_module_share`、`top1_share_early50/late50`
- `share_by_dist_type`：按 euclidean/cosine/cross 汇总（本组只有 cosine；未来 mix 可用）

### B. 选择动态（churn / stickiness）

- `adj_change_rate_all`：所有 (client, t→t+1) 中 mask 变化比例
- `joint_change_rate`：任一 client 变化的轮比例
- `unique_masks_per_client_mean/min/max`、`unique_joint_masks`
- `unique_masks_early50_per_client`、`unique_masks_late50_per_client`
- `longest_freeze_client_max/mean`、`longest_freeze_joint`、`last_change_round_joint`
- `swap_symdiff_mean_all`、`swap_symdiff_mean_changed`、`single_swap_share_changed`
- `drop_rate` / `persistence_selected_to_selected`、`reentry_rate_within10`
- 建议补充：`mean_return_time`（丢后重回所需轮数）、`boundary_flip_margin`（换块轮次的最小分数差）、每轮 `active_mask` 的 Jaccard

### C. 打分/门控动态（scorer dynamics）

- `delta_logit`（连续轮 `|Δlogit|` 均值）、`boundary_logit_margin`（最低选中 logit − 最高未选中 logit）
- `sel_unsel_gap`（选中 vs 未选中 logit 均值差）
- `rank_spearman_consecutive`、`rank_spearman_early_vs_late`
- `utility_max`、`delta_utility`、`abs_utility`（注意量纲随训练衰减）
- `inactive_utility_frozen_rate`、`active_utility_change_rate`
- `logit_utility_spearman`、`scorer_loss`
- `logit_sd_early/late`：检查是否被 z-score 固定为 ~1（当前 0.97–0.99）

### D. 训练/性能耦合（training coupling）

- `mean_abs_delta_loss`、`last20_loss_mean`、`last20_loss_std`
- **建议新增**：`mean_abs_delta_loss_on_change_round` vs `on_unchanged_round`（当前数据显示换块轮 loss 波动约为不变轮的 2–3 倍）
- `r0_linear_acc`、`final_linear_acc`、`best_linear_acc`、`last5_linear_acc`
- 跨 seed：mean/std、相对 `random_v2` 同保留数的 Δacc（公平对照要用相同保留数，不要只用 random v1）

### E. 建议给高级模型的上下文/约束

1. 说明 logits 是每轮 z-score 后的相对排名目标，跨模块标准差固定约 1；绝对 logit 数值不可解释为置信度。
2. 说明 inactive utility 冻结（当前是硬机制），这解释了粘滞和回选；如果模型提出改进方案，可考虑探索机制、utility 更新策略、z-score 归一化方式。
3. 说明 `random` v1 与 `random_v2` 的差异：v1 首次溢出即停，v2 填满预算；与 MoE 对比必须以 `random_v2` 或相同 kept 数为基线（当前 MoE 在 kept 上介于两者之间且接近 v2）。
4. 说明噪声实验结论：现有 noisy gating 在样本平均 scoring 下几乎不改变选择轨迹；要评估探索效果需看 `adj_change_rate`/`unique_joint_masks`，而不是只看最终 Acc。
5. 说明数据范围：这里只含 Epilepsy/Handwriting cosine 8 模块；SCP1/Cricket/HMD mix 24 模块因第 10 轮 Acc 门控未启动 200 轮对照，不能与这组混合分析；7 个 rising 数据集也不在本报告范围内。

如需我继续把每 client 的模块训练次数矩阵、换块事件序列（round、client、before→after、Δloss）也导出成 JSONL 给高级模型做序列分析，可以再补一个导出脚本。
