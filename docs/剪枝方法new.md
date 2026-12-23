你指出的是 Shapelet 剪枝中一个非常关键的矛盾：

**Shapelet 必须作为完整的时间模式保留或删除，不能为了满足参数预算，把某个 Shapelet 的一部分时间点或通道硬删除。**

因此，你面对的实际上是一个离散结构剪枝问题：

- 一个 Shapelet 要么完整保留，要么完整删除。
- 不同 Shapelet 的参数成本不同（长度不同）。
- 目标剪枝率是连续数值，但可实现的剪枝结果是离散的。

这意味着：**并不是所有目标剪枝率都能被精确实现。**

我建议从三个方向解决。

# **1. 方案一：全局 Knapsack 精确预算剪枝（最推荐）**

不改变任何 Shapelet 的内部结构，只决定删除哪些完整 Shapelet。

假设：

\\[ \mathcal S=\\{S_1,S_2,\ldots,S_N\\} \\]

每个 Shapelet 的参数成本为：

\\[ c_i=D\cdot L_i \\]

其中 \\(D\\) 是通道数，\\(L_i\\) 是 Shapelet 长度。

目标剪枝率为 \\(p\\)，原始参数量为：

\\[ P=\sum\_{i=1}^{N}c_i \\]

目标删除参数量：

\\[ B=pP \\]

定义二元变量：

\\[ x_i= \begin{cases} 1 & \text{删除 Shapelet }i\\\ 0 & \text{保留 Shapelet }i \end{cases} \\]

那么：

\\[ \boxed{ \min\_{\\{x_i\\}} \sum_i I_i x_i } \\]

约束：

\\[ \boxed{ \sum_i c_i x_i=B } \\]

其中 \\(I_i\\) 是 Shapelet 重要性。

这样就能保证：

1. 每个 Shapelet 都是完整删除或保留。
2. 在目标预算可达时，参数剪枝率严格等于目标值。
3. 优先删除不重要的 Shapelet。

但要注意：如果不存在满足预算的完整 Shapelet 组合，就无法精确达到目标值。

例如所有 Shapelet 的成本都是 16 的倍数，你想删除 15 个参数，就不可能实现。

# **2. 方案二：最小误差预算剪枝（我更建议实际使用）**

这是对方案一的改进。

实际研究中，我认为不必强求剪枝率必须精确等于 50.000%，而是应该让它尽可能接近目标值，同时保证完整 Shapelet 结构。

定义目标预算：

\\[ B=pP \\]

实际删除参数量：

\\[ B'=\sum_i c_ix_i \\]

优化目标改成：

\\[ \boxed{ \min\_{\\{x_i\\}} \left[ \lambda_1 \left|B'-B\right| + \lambda_2\sum_i I_ix_i \right] } \\]

这里：

- 第一项：控制实际剪枝率与目标剪枝率的误差。
- 第二项：尽可能删除不重要的 Shapelet。

也可以采用更严格的两阶段优化：

第一阶段：

\\[ \min |B'-B| \\]

第二阶段：

\\[ \min \sum_i I_ix_i \\]

只在第一阶段最优解对应的预算下，选择重要性最低的删除组合。

这样比简单的贪心 Top-K 更合理。

例如：

**目标剪枝率：50%**

# **49.8%**

示意：完整 Shapelet 结构约束下的最优可行结果

目标：50%

误差：0.2 个百分点

不拆分 Shapelet，也不破坏时间模式，只接受最小的预算误差。

我认为论文中完全可以报告实际剪枝率，并说明由于结构化剪枝的离散约束，实际比例与目标比例存在极小偏差。

# **3. 方案三：固定 Shapelet 数量 + 自适应尺度预算**

如果你特别希望严格控制剪枝率，我还建议考虑一种更符合多尺度 Shapelet 特性的方案。

你目前的模型是多尺度结构：

\\[ \mathcal S= \\{ \mathcal S^{(1)}, \mathcal S^{(2)}, \ldots, \mathcal S^{(R)} \\} \\]

每个尺度有 \\(K_r\\) 个 Shapelet。

可以不直接控制全局参数量，而是控制每个尺度的 Shapelet 数量。

例如原始模型：

| 尺度   | 原始数量 | 剪枝后数量 | 剩余比例 |
| ---- | ---- | ----- | ---- |
| 短尺度  | 40   | 20    | 50%  |
| 中尺度  | 40   | 24    | 60%  |
| 长尺度  | 40   | 32    | 80%  |
| 超长尺度 | 40   | 36    | 90%  |

这里长尺度保留得更多，因为它们的时间模式可能更稀缺。

通过自适应分配各尺度的保留数量：

\\[ \sum_r K_r^{remain}D L_r \approx (1-p)P \\]

同时保证：

\\[ K_r^{remain}\geq K_r^{min} \\]

这种方式有两个优势：

- 不会因为某个尺度的 Shapelet 整体重要性较低，就把该尺度完全剪掉。
- 可以根据多尺度的重要性分配预算。

但是，它本质上还是一个离散预算分配问题，不能保证任意剪枝率精确可达。

# **4. 还有一个非常重要的办法：把剪枝率改为预算约束，而不是删除比例约束**

这是我认为更值得你考虑的研究思路。

你现在可能采用：

\\[ \text{Pruning Rate}=50\\% \\]

然后要求模型一定剪掉 50% 的参数。

但对于 Shapelet 来说，真正重要的可能不是剪枝率，而是：

**在保持 Shapelet 语义完整的前提下，如何用最少的 Shapelet 实现尽可能好的表示质量？**

可以把问题写成：

\\[ \boxed{ \min\_{\mathcal S'} \mathcal L\_{\text{CSL}}(\mathcal S') } \\]

约束：

\\[ \operatorname{Cost}(\mathcal S')\leq B\_{\max} \\]

其中：

- \\(\mathcal S'\\) 是保留下来的完整 Shapelet 集合。
- \\(B\_{\max}\\) 是最大参数量、显存或 FLOPs 预算。
- \\(\mathcal L\_{\text{CSL}}\\) 是原始多粒度对比和多尺度对齐损失。

这样你不需要指定一定剪枝 50%，而是给定模型预算，让算法自动决定保留多少 Shapelet。

这也更符合模型压缩的实际目标。

# **5. 我给你的最终建议**

最推荐的实现组合

**完整 Shapelet 结构 + 全局重要性排序 + Knapsack 预算约束 + 多尺度最小保留约束**

具体流程：

1. 计算所有 Shapelet 的重要性。
2. 统计每个 Shapelet 的真实参数成本和计算成本。
3. 根据目标剪枝率计算目标预算。
4. 使用动态规划或整数规划寻找最优删除组合。
5. 如果目标预算不可达，选择误差最小的可行组合。
6. 物理删除完整 Shapelet。
7. 微调恢复表示能力。

最后，我想强调一个细节：

**你不应该为了达到精确剪枝率而牺牲 Shapelet 的完整性。**

在论文中，实际剪枝率 49.8% 和目标剪枝率 50% 并没有本质差异；如果为了凑到 50% 而破坏一个 Shapelet 的时间结构，反而可能使方法失去意义。

## **6. 还有一个问题决定我下一步如何帮你实现**

你目前的 Shapelet 长度是怎样设置的？

- A：不同尺度长度不同，但每个尺度 Shapelet 数量相同（例如 40 个）。
- B：不同尺度长度和数量都不同。
- C：每个 Shapelet 的长度是动态学习的。

如果是 A 或 B，我可以直接给你设计一个**严格保留完整 Shapelet、支持任意目标剪枝率并自动寻找最接近可行解的 DP 剪枝算法**，并适配你的 `LearningShapeletsModel`。

---

# **7. 2026-12-20 实现更新：尺度均衡 + 三分支均衡**

实际 PEMS-SF 实验中，旧版 `global_importance` 直接用三个分支的原始响应 `std` 全局排序。由于 Euclidean 对 963 个通道距离求和、Cosine 归一化后数值范围约 `[0,1]`、Cross-Correlation 为 Conv1d 原始输出，三个分支的重要性不在同一量级，导致 50% 剪枝时 Cosine 被全删、Cross-Correlation 被部分删除、Euclidean 一个槽位都没删。参数虽减半，但最耗显存的 Euclidean `torch.cdist` 仍完整保留，因此显存和耗时几乎不变。

现在新增 `allocation_mode=balanced_branch`（当时设为默认；新版本默认改为 `parameter_constrained`，见第 8 节，`balanced_branch` 保留用于复现）：

1. 全局预算误差仍为第一优化目标，目标剪枝率尽可能精确满足。
2. 在每个尺度长度 `L` 上，令删除槽位数为 `d_L`、原始槽位数为 `n_L`，最小化 `(d_L / n_L - p)^2`，避免预算集中到少数尺度。
3. 固定 `d_L` 后，把删除槽位尽量均匀分给 EU / CO / CC 三个分支；不能整除 3 的余数按尺度轮转分配，避免某个分支系统性少剪。
4. 每个分支内部仍按重要性从低到高删除，保留相对更重要的槽位。
5. 物理删除完整 Shapelet，不截断时间长度或通道；每个尺度仍遵守最小保留槽位数。

PEMS-SF 实测（p=0.5，320 槽，963 通道）：

- 新计划：`320 -> 160` 槽，参数预算误差 0，每个尺度精确删除 20/40 槽。
- 分支删除数：EU 53、CO 54、CC 53；保留数：EU 51、CO 50、CC 59。
- FedAvg：训练峰值显存 `5097.7 -> 3044.6 MB`（`0.597x`），训练步耗时 `1773.1 -> 995.4 ms`（`0.561x`），核心计算量代理 `0.500x`。
- 旧版全局重要性剪枝对照：训练峰值显存 `5097.7 -> 5003.8 MB`（`0.982x`），训练步耗时 `1755.9 -> 1596.0 ms`（`0.909x`）。
- FedU2：训练峰值显存 `5097.7 -> 3044.6 MB`（`0.597x`），训练步耗时 `1787.0 -> 1001.9 ms`（`0.561x`）。

均衡剪枝后的下游 FT 1%/5%/100% 已用冻结 encoder + 线性探针重跑（详见 `data/pems_sf_shapelet_prune_accuracy.md`）：

| Backbone | Full@20 | Balanced Pruned@20 | ΔPruned−Full |
|---|---|---|---|
| FedU2 | 0.3988/0.4855/0.7611 | 0.3642/0.4798/0.7225 | -3.46pp/-0.57pp/-3.86pp |
| FedAvg | 0.4143/0.4759/0.7726 | 0.3796/0.4701/0.7033 | -3.47pp/-0.58pp/-6.93pp |

后续 Shapelet 评分机制对照（SAX 不区分 EU/CO/CC 距离分支；动态活跃度按逐轮参数更新量删除低活跃槽位并实测每轮评分开销）见 `docs/pems_sf_shapelet_scoring.md`，实验隔离在 `result/pems_sf_shapelet_scoring/`。

---

# **8. 2026-12-21 方法更新：参数限制剪枝（`parameter_constrained`）**

为区分“按槽位比例剪枝”和“按实际参数量剪枝”，新增并默认启用 `allocation_mode=parameter_constrained`，方法标签为 **参数限制剪枝**（`method_label=参数限制剪枝`，`method=complete_shapelet_parameter_constrained_knapsack`）。

## 8.1 目标与误差口径

每个完整 Shapelet 的实际参数成本定义为：

\\[
c_i = D \\cdot L_i
\\]

其中 \\(D\\) 为输入通道数，\\(L_i\\) 为该 Shapelet 的时间长度。总参数量与目标删除参数量为：

\\[
P = \\sum_i c_i, \\qquad B = pP
\\]

这里的 \\(P\\) 指可剪枝的完整 Shapelet 参数量（不含不参与剪枝的 projector / predictor 参数）；实际被物理删除的参数量正是 \\(B'\\)。

设实际删除参数量为 \\(B'=\\sum_i c_i x_i\\)（\\(x_i\\in\\{0,1\\}\\)，完整 Shapelet 整条删除或保留），参数限制剪枝的第一目标是最小化：

\\[
|B' - B|
\\]

若由于完整 Shapelet 的离散成本无法精确达到 \\(B\\)，选择误差最小的可行组合，并在计划中报告：

- `total_parameters` / `total_cost`
- `target_deleted_parameters` / `target_budget`
- `actual_deleted_parameters` / `actual_deleted_cost`
- `abs_budget_error` 与 `abs_budget_error_rate`
- `exact_budget_feasible`

因此目标始终是**实际参数量剪枝率**，不再以“删除一半槽位”为目标，也不把每个尺度的槽位剪枝率强行约束为 \\(p\\)。

## 8.2 每个尺度的三分支均衡

对每个尺度长度 \\(L\\)，设 EU / CO / CC 原始槽位数为 \\((w_{eu},w_{co},w_{cc})\\)，总槽位数 \\(n_L\\)，删除槽位数 \\(d_L\\)。选择三分支删除数 \\((x_{eu},x_{co},x_{cc})\\)（满足 \\(0\\le x_b\\le w_b\\)、\\(\\sum_b x_b=d_L\\)）时，同时约束删除数与保留数的均衡：

\\[
\\min \\left[
\\sum_b (3x_b-d_L)^2 + \\sum_b \\left(3(w_b-x_b)-(n_L-d_L)\\right)^2
\\right]
\\]

在此基础上优先删除分支内重要性较低的槽位；均衡并列时按尺度索引轮转余数，避免固定偏向某个分支。结果同时记录：

- `deleted_branch_counts` / `retained_branch_counts`
- `deleted_branch_parameters` / `retained_branch_parameters`
- `deleted_branch_imbalance` / `retained_branch_imbalance`
- `branch_balance_score`

## 8.3 验证样例

- 尺度宽度 `[13, 13, 14]`、`p=0.5`：参数限制剪枝给出删除 `EU/CO/CC = 7/6/7`、保留 `6/7/7`，删除与保留的极差均为 1；旧贪心序列可能给出删除 `7/7/6`、保留 `6/6/8`（保留极差为 2）。
- 无法精确达到目标时（如总参数 15、目标 7.5）：实际删除 7，`abs_budget_error=0.5`，`exact_budget_feasible=false`，不会为凑整而破坏完整 Shapelet。
- Epilepsy/FedAvg 真实布局（320 槽、总参数 87,960）临时验证：`p=0.5` 时实际删除参数 43,980（误差 0，精确可达），对应删除槽位为 `108/320`，而不是槽位一半；每个尺度的 EU/CO/CC 删除数与保留数极差均不超过 1。该验证只生成临时 plan/checkpoint，未做 FT。

## 8.4 Epilepsy / UWave 参数限制剪枝复测

复用 `result/demo5_shapelet_knapsack/checkpoints/` 的 20r full 权重，按同一冻结 encoder 线性探针协议（FT 1%/5%/100%，3 seeds）隔离跑完 Epilepsy / UWaveGestureLibrary × FedAvg / FedU2 四个臂。四个臂均精确达到 50% 实际参数预算（误差 0），但删除槽位为 `108/320`、保留 `212/320`（槽位剪枝率 `0.3375`），明确体现“参数剪枝率 ≠ 槽位剪枝率”；每个尺度三分支的删除数与保留数极差均不超过 1。

| Dataset | Backbone | Full@20 | 参数限制剪枝 Pruned@20 | ΔPruned−Full |
|---|---|---|---|---|
| Epilepsy | FedAvg | 0.5411/0.6184/0.8406 | 0.6208/0.6449/0.8720 | +7.97/+2.65/+3.14pp |
| Epilepsy | FedU2 | 0.5435/0.6353/0.8527 | 0.6208/0.6522/0.8623 | +7.73/+1.69/+0.96pp |
| UWaveGestureLibrary | FedAvg | 0.2375/0.5854/0.8792 | 0.1958/0.5344/0.8740 | -4.17/-5.10/-0.52pp |
| UWaveGestureLibrary | FedU2 | 0.2344/0.5938/0.8719 | 0.1833/0.5292/0.8708 | -5.11/-6.46/-0.11pp |

汇总与逐尺度分支表见 `data/demo5_parameter_constrained_ep_uw.md`、`docs/demo5_parameter_constrained_ep_uw.md`；原始产物在 `result/demo5_parameter_constrained_ep_uw/knapsack/`。

## 8.5 兼容性

- 新默认：`allocation_mode=parameter_constrained`。
- `balanced_branch` 与 `global_importance` 保留用于复现此前结果；此前 PEMS-SF、Epilepsy、UWave 的均衡结果仍为 `balanced_branch`，参数限制剪枝的 Ep/UWave 隔离结果见 `data/demo5_parameter_constrained_ep_uw.md`。
