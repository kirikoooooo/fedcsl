# CSL 网络模块与 Shapelet 剪枝方法实现

本文先梳理 CSL 主干网络模块与特征流，再说明当前仓库中 8 种 Shapelet 剪枝方法的实现与数学含义。剪枝部分重点说明：

- `parameter_constrained`：完整 Shapelet、按实际参数预算剪枝
- `slot_balanced`：完整 Shapelet、按槽位预算剪枝
- 标量 `magnitude` / `random`：按单参数点剪枝
- 标量剪枝的 `zero_fill` / `skipmask` 两种执行方式
- `block_magnitude_skipmask` / `block_random_skipmask`：整块预算剪枝 + 余量标量跳过

对应实现主要位于：

- `algo/shapelet_knapsack.py`
- `algo/shapelet_scalar_mask.py`
- `algo/shapelet_block_prune.py`
- `blocks.py`
- `scripts/run_shapelet_prune_method_compare.py`
- `scripts/tools/prune_shapelet_block_budget.py`

---

## 1. CSL 网络模块与特征流

CSL（Contrastive Shapelet Learning）的编码器位于 `blocks.py`。它不是多层 CNN 或 Transformer 特征堆叠，而是以可学习 Shapelet 作为匹配核，对输入时间序列的每个滑动窗口计算距离或相似度，输出每个 Shapelet 的最佳匹配响应。

当前主路径 `LearningShapeletsCL.model` 默认使用 `LearningShapeletsModelMixDistances`（`dist_measure="mix"`）。

### 1.1 模块层级

```text
LearningShapeletsCL                         (train.py)
└── self.model: LearningShapeletsModelMixDistances   (blocks.py)
    ├── shapelets_euclidean: ShapeletsDistBlocks
    │   └── blocks[i]: MinEuclideanDistBlock          (尺度 L_i)
    ├── shapelets_cosine: ShapeletsDistBlocks
    │   └── blocks[i]: MaxCosineSimilarityBlock       (尺度 L_i)
    ├── shapelets_cross_correlation: ShapeletsDistBlocks
    │   └── blocks[i]: MaxCrossCorrelationBlock       (尺度 L_i)
    ├── ln1: LayerNorm(全部尺度的 EU 槽位)
    ├── ln2: LayerNorm(全部尺度的 CO 槽位)
    ├── ln3: LayerNorm(全部尺度的 CC 槽位)
    ├── linear: Linear(K, num_classes)
    ├── projection: LayerNorm(K)                      (当前 mix forward 未调用)
    └── projection2: Linear(K,256) -> ReLU -> Linear(256,128)  (当前 mix forward 未调用)
```

其中 `shapelets_cosine.blocks[i]` 还定义了 `prodictor`（LayerNorm + 两层 MLP），但当前 `MaxCosineSimilarityBlock.forward()` 没有调用它；它仍存在于 `state_dict` 中，因此物理剪枝代码会处理 `prodictor.*` 的维度变化。

主要类的职责：

| 类 | 文件 | 职责 |
|---|---|---|
| `LearningShapeletsCL` | `train.py` | 训练包装器：持有 `self.model`、优化器、全局教师模型引用和对比损失调用逻辑 |
| `LearningShapeletsModelMixDistances` | `blocks.py` | 三分支多尺度 CSL 编码器，负责分支 LayerNorm、尺度内三分支拼接和分类头 |
| `ShapeletsDistBlocks` | `blocks.py` | 按尺度保存距离块的容器；主路径中作为单分支容器使用，也支持内部 `mix` 模式和全尺度 / 单尺度 / 尺度子集前向 |
| `MinEuclideanDistBlock` | `blocks.py` | 某尺度上的 Euclidean Shapelet 匹配块 |
| `MaxCosineSimilarityBlock` | `blocks.py` | 某尺度上的 Cosine Shapelet 匹配块 |
| `MaxCrossCorrelationBlock` | `blocks.py` | 某尺度上的 Cross-Correlation Shapelet 匹配块（`nn.Conv1d`） |
| `LearningShapeletsModel` | `blocks.py` | 单距离度量回退模型；内部使用一个 `ShapeletsDistBlocks`，并可带 `projection` / `prodictor` 路径 |

### 1.2 输入、尺度与槽位划分

输入张量形状为：

```text
x: [B, D, T]
```

其中 `B` 是 batch，`D` 是通道数，`T` 是时间长度。

尺度与槽位由 `shapelets_size_and_len` 指定：

```text
shapelets_size_and_len = {
    L_1: K_1,
    L_2: K_2,
    ...
}
```

含义是：长度为 `L_i` 的尺度共有 `K_i` 个 Shapelet 槽位（三分支合计）。`FedCSL_All.py` 的默认参数为：

- `--shapelet-scales 8`
- `--shapelets-per-scale 40`
- 尺度长度由 `np.linspace(min(128, max(3, int(0.1*T))), int(0.8*T), 8, dtype=int)` 生成，再取唯一值作为 `shapelets_size_and_len` 的 key

在 `dist_measure="mix"` 下，每个尺度的 `K_i` 默认按如下方式拆到三个分支：

```text
K_EU = K_i // 3
K_CO = K_i // 3
K_CC = K_i - 2 * (K_i // 3)
```

因此每个尺度 40 个槽位时默认拆成 `(13, 13, 14)`。8 个尺度、每尺度 40 槽位时：

```text
每尺度槽位: 40
EU 总槽位: 8 * 13 = 104
CO 总槽位: 8 * 13 = 104
CC 总槽位: 8 * 14 = 112
总槽位 K:    320
```

如果传入 `mix_branch_counts`（例如 Knapsack 剪枝计划中的布局），则按传入的三分支宽度构建，不再使用默认均分。

三个分支的 Shapelet 参数形状分别是：

```text
EU: [D, K_EU, L]
CO: [D, K_CO, L]
CC: Conv1d weight [K_CC, D, L] + bias [K_CC]
```

### 1.3 三个距离分支的匹配计算

对长度为 `L` 的尺度，输入先按 stride 1 展开为滑动窗口：

```text
W_L = T - L + 1
windows: [B, D, W_L, L]
```

三个分支都在窗口维取硬最小/最大值，而不是 soft-min 或 attention。

#### Euclidean：`MinEuclideanDistBlock`

- Shapelet 参数：`shapelets`，形状 `[D, K_EU, L]`
- 对每个窗口、每个 Shapelet 计算逐通道 L2 距离，再对所有通道求和
- 在窗口维取最小值

$$
d^{\mathrm{EU}}_{L,j}(x)
=
\min_{w}
\sum_{c=1}^{D}
\left\| x_{c,w:w+L} - s^{\mathrm{EU}}_{L,j,c} \right\|_2
$$

输出形状 `[B, 1, K_EU]`。没有 ReLU，距离越小表示匹配越好。

#### Cosine：`MaxCosineSimilarityBlock`

- Shapelet 参数：`shapelets`，形状 `[D, K_CO, L]`
- 对每个通道，将窗口和 Shapelet 在时间长度 `L` 上分别 L2 归一化
- 逐通道计算归一化点积，对所有通道求平均/求和后除以通道数 `D`
- 经 ReLU，再在窗口维取最大值

$$
d^{\mathrm{CO}}_{L,j}(x)
=
\max_{w}
\operatorname{ReLU}\!\left(
\frac{1}{D}
\sum_{c=1}^{D}
\left\langle
\hat{x}_{c,w:w+L},
\hat{s}^{\mathrm{CO}}_{L,j,c}
\right\rangle
\right)
$$

其中 $\hat{v} = v / \max(\|v\|_2, 10^{-8})$，归一化发生在每个通道的时间维上。

输出形状 `[B, 1, K_CO]`。当前实现会在矩阵乘后调用一次 `compute_gap_scores()`，但返回值没有接入后续特征路径，因此不参与网络输出。

#### Cross-Correlation：`MaxCrossCorrelationBlock`

- Shapelet 参数由 `nn.Conv1d(D, K_CC, kernel_size=L)` 实现
- 权重形状 `[K_CC, D, L]`，bias 形状 `[K_CC]`
- 窗口平移卷积得到每个位置的相关响应，再在窗口维取最大值

$$
d^{\mathrm{CC}}_{L,j}(x)
=
\max_{w}
\left(
\sum_{c=1}^{D}\sum_{t=0}^{L-1}
x_{c,w+t}\,w^{\mathrm{CC}}_{j,c,t}
 + b^{\mathrm{CC}}_j
\right)
$$

输出形状 `[B, 1, K_CC]`。该分支没有 ReLU，输出是原始互相关响应。

补充：`masking=True` 时只有 Cross-Correlation 分支会对卷积输出乘二项 mask；EU / CO 分支内部不应用该 mask。当前训练入口默认 `masking=False`。

### 1.4 多尺度拼接、跨尺度 LayerNorm 与特征布局

`LearningShapeletsModelMixDistances.forward()` 的特征路径如下。

**第一步：各分支分别拼接所有尺度。**

三个 `ShapeletsDistBlocks` 容器分别输出：

```text
EU_all: [B, N_EU],   N_EU = sum_L K_EU(L)
CO_all: [B, N_CO],   N_CO = sum_L K_CO(L)
CC_all: [B, N_CC],   N_CC = sum_L K_CC(L)
```

每个分支内部按尺度升序拼接。

**第二步：分支级跨尺度 LayerNorm。**

```python
eu = self.ln1(eu_all)   # LayerNorm(N_EU)
co = self.ln2(co_all)   # LayerNorm(N_CO)
cc = self.ln3(cc_all)   # LayerNorm(N_CC)
```

这里 `ln1` / `ln2` / `ln3` 是在“该分支全部尺度拼接后的向量”上做 LayerNorm，因此归一化统计量跨越尺度。剪枝重要性文档中提到的“raw branch response before cross-scale LayerNorm”，指的就是这一步之前的原始分支响应。

**第三步：按尺度切回并重排成尺度优先布局。**

每个分支按尺度宽度切回后，对每个尺度把 EU / CO / CC 三个片段拼起来，再按尺度顺序拼接：

```text
z^(L_i) = [LN(EU_L_i), LN(CO_L_i), LN(CC_L_i)]
z       = [z^(L_1), z^(L_2), ..., z^(L_R)]   # [B, K]
```

因此最终特征不是“所有 EU 在前、所有 CO 居中、所有 CC 在后”，而是**尺度优先、分支次要**：

```text
for each scale L_i:
    [EU(13), CO(13), CC(14)]    # 40 个槽位
```

以默认 8 个尺度、每个尺度 40 个槽位为例，最终编码特征为 `[B, 320]`，尺度顺序为升序。

**第四步：输出分支。**

- `model(x, optimize=None)`：返回拼接后的特征 `z`，形状 `[B, K]`，用于对比学习、蒸馏和下游线性探针。
- `model(x, optimize="acc")`（也是 `forward` 默认值）：再经过 `linear`，返回 `[B, num_classes]` 分类 logits。

当前实现的一个重要细节是：`LearningShapeletsModelMixDistances.forward()` 中 `self.projection` 被注释掉，`projection2` 也没有在 forward 中调用；真正生效的是 `ln1` / `ln2` / `ln3`、按尺度重排以及可选 `linear`。在单度量回退模型 `LearningShapeletsModel.forward()` 中，`projection` 是生效的，这与 mix 模型不同。

### 1.5 单尺度与尺度子集前向

除了全尺度 `forward()`，`LearningShapeletsModelMixDistances` 还提供两个辅助入口，供联邦对比和容量控制使用：

1. `encode_scale(x, scale_idx, masking=False, normalize=False)`
   - 只运行指定尺度，分别得到该尺度的 EU / CO / CC 输出
   - 返回 `[B, K_L]`，按 `[EU, CO, CC]` 拼接
   - 不经过全局 `ln1/ln2/ln3`；若 `normalize=True`，只对当前尺度拼接向量做一次函数式 LayerNorm

2. `encode_mix_forward_selected_scales(x, selected_scales, masking=False, slot_masks=None)`
   - 只计算 `selected_scales`
   - 与完整 `forward()` 同源：分支按所选尺度拼接后做分支级 LayerNorm，再按尺度切回并拼接 EU / CO / CC
   - 当 `slot_masks` 存在时，使用 `_masked_layer_norm()`，只在活跃槽位上统计均值和方差，被掩码维度输出和梯度为 0
   - 返回 `(stitched, per_scale_cat)`，用于 SCALA / SCAP 在“同一活跃槽位子集”上对齐本地和全局特征

`ShapeletsDistBlocks` 的 `forward_subset(..., active_widths=...)` 支持容量模式：每个 block 可以只计算前 `n_active` 个槽位，并把剩余槽位补零到原始宽度，从而保持全宽 `K` 的布局不变。这就是 SCAP 在不改变槽位索引的前提下减少前向计算的基础。

### 1.6 参数构成与 CSL 网络边界

CSL 编码器中，真正参与 Shapelet 匹配的模板参数是：

```text
EU block: D * K_EU * L
CO block: D * K_CO * L
CC block: D * K_CC * L + K_CC   # Conv1d weight + bias
```

其他模块：

- `ln1` / `ln2` / `ln3`：每个分支有一个覆盖全部尺度的 LayerNorm，参数数为 `2 * N_branch`（weight + bias）
- `linear`：内置分类头，参数数为 `K * num_classes + num_classes`
- `projection` / `projection2` / Cosine 分支 `prodictor`：当前 mix 前向路径未调用，但仍在 `state_dict` 中

因此，后续剪枝文档中的参数预算 `P` 只统计 Shapelet 模板参数；LayerNorm、线性分类头和这些未使用 head 不计入 `P`，但物理剪枝时仍会根据保留槽位索引同步裁剪相关张量。

训练包装层 `LearningShapeletsCL` 不改变上述前向结构：

- `self.model` 是上述编码器
- `self.log_vars` 是包装器上的长度 `K` 参数向量，旧版代码只取前 `R` 个位置作为按尺度精度权重；当前 `update_CL` 中会被 ACF 分数或常数覆盖，它不属于 `self.model`，也不是编码器特征层
- `self.Global_Model` 是全局教师编码器副本，供 Joint CL / SCALA 等损失做前向对比；它不是 CSL 编码器的额外网络层
- `algo/contrastive/` 中的 `local_infonce`、`joint_cl`、`scale_cl`、`joint_kd`、`scale_kd` 等是损失模块，输入是 `model(x, optimize=None)` 产出的特征或按尺度切分后的特征，而不是额外的特征提取网络

最后，`algo/ssl_model.py` 中的 `ShapeletSSLModel` 会复用同一个 `LearningShapeletsModelMixDistances` 作为 encoder，再在其后添加 projector / predictor / target encoder 等 FedU2、BYOL 包装头；这些头属于联邦 SSL 基线包装，不属于 CSL 主干本身。

---

## 2. 剪枝方法总览

当前对比实验中的 8 个方法及其含义：

| 方法名 | 剪枝单位 | 预算口径 | 是否物理删除槽位 | 前向是否跳过被剪坐标 |
|---|---|---|---|---|
| `parameter_constrained` | 完整 Shapelet 槽位 | 实际 Shapelet 参数量 | 是 | 是（槽位被物理删除） |
| `slot_balanced` | 完整 Shapelet 槽位 | 槽位数量 | 是 | 是（槽位被物理删除） |
| `magnitude_zero_fill` | 标量参数点 | 等于参考 `parameter_constrained` 的删除参数数 | 否 | 否 |
| `random_zero_fill` | 标量参数点 | 同上 | 否 | 否 |
| `magnitude_skipmask` | 标量参数点 | 同上 | 否 | 是 |
| `random_skipmask` | 标量参数点 | 同上 | 否 | 是 |
| `block_magnitude_skipmask` | 整块 + 余量标量 | 等于参考删除参数数 | 整块是，余量否 | 余量坐标跳过 |
| `block_random_skipmask` | 整块 + 余量标量 | 等于参考删除参数数 | 整块是，余量否 | 余量坐标跳过 |

`zero_fill` 和 `skipmask` 都不是结构化删除：它们保持 Shapelet 槽位数量和 PyTorch 张量形状不变，只屏蔽部分标量坐标。区别在于:

- `zero_fill`：把权重置零，但 forward 仍计算完整张量。
- `skipmask`：forward 只 gather / 计算保留坐标，跳过被剪坐标的计算。

`block_*_skipmask` 是一个混合方法：先用整块 DP 在预算内尽量删除完整槽位，再用标量 `skipmask` 补齐剩余预算。

---

## 3. 公共基础：布局、成本与重要性

### 3.1 Shapelet 布局识别

`infer_shapelet_layout()`（`algo/shapelet_knapsack.py`）从 encoder state 中扫描以下 key：

```text
shapelets_euclidean.blocks.{scale_index}.shapelets
shapelets_cosine.blocks.{scale_index}.shapelets
shapelets_cross_correlation.blocks.{scale_index}.shapelets.weight
```

识别结果包括：

- 尺度长度 `L`，按尺度升序排列
- 每个尺度的 EU / CO / CC 三分支槽位数 `(w_eu, w_co, w_cc)`
- 输入通道数 `D`
- 各分支张量形状：
  - EU / CO：`[D, N_branch, L]`
  - CC：`[N_branch, D, L]`

定义：

- 尺度 `L` 的总槽位数：`n_L = w_{L,eu} + w_{L,co} + w_{L,cc}`
- 全部槽位数：`N = sum_L n_L`
- 一个完整 Shapelet 槽位包含的参数数：

```text
c_i = D * L_i
```

因此总可剪枝模板参数数为：

```text
P = sum_L D * L * n_L
```

这里 `P` 只统计 Shapelet 模板权重，不包含：

- Conv1d 的 bias
- Cosine 分支的 `prodictor`
- `linear` / `projection` / `projection2` 等下游层

物理剪枝时，下游层与 bias 会按保留槽位索引同步裁剪，但不计入这里的预算分母。

### 3.2 重要性评分

`compute_shapelet_importances()` 只在训练集 `X` 上统计，每个尺度、每个分支、每个槽位分别得到一个分数：

- `method="std"`：分支响应的总体标准差
- `method="mean_abs"`：分支响应绝对值的均值

响应的取点是各分支距离/相似度模块的原始输出，位于 cross-scale LayerNorm 之前。当前对比入口默认使用 `std`。

重要性的使用方式不是全局跨分支排序，而是：

1. 对每个尺度、每个分支内部的槽位按 `(importance, slot_index)` 升序排序；
2. 在分支删除数量确定后，优先删除该分支内重要性最低的槽位。

这样做的原因是 EU / CO / CC 三个分支的原始输出数值量级不同，跨分支直接比较绝对分数会偏向某些分支；因此完整槽位方法先做分支均衡，再在同一分支内部使用重要性。

---

## 4. `parameter_constrained`：完整槽位 + 实际参数预算

实现入口：`plan_shapelet_knapsack(..., allocation_mode="parameter_constrained")`。

### 4.1 目标函数

目标剪枝率 `p` 对应的目标删除参数量为：

```text
B_param = p * P
```

实际删除参数量为：

```text
B'_param = sum_L D * L * d_L
```

其中 `d_L` 是尺度 `L` 删除的完整槽位数。

默认 `budget_mode="closest"` 时，优先最小化：

```text
|B'_param - B_param|
```

再比较尺度/分支均衡项和删除重要性。若使用 `budget_mode="at_most"`，则先要求 `B'_param <= B_param`，在此基础上尽量多删除，再比较均衡项和删除重要性。

### 4.2 离散预算：为什么有预算误差

每个槽位成本是 `D * L`，不同尺度的 `L` 不同。删除数量 `d_L` 必须是整数，因此不是任意目标参数量都可以由若干 `D * L` 精确组合出来。

例如所有槽位成本都是 16 的倍数时，就不可能删除 15 个模板参数。`parameter_constrained` 不打破完整 Shapelet 结构，而是接受并报告最小离散误差：

```text
actual_deleted_parameters = D * sum_L d_L * L
abs_parameter_budget_error = |actual_deleted_parameters - B_param|
exact_parameter_budget_feasible = (abs_parameter_budget_error <= 1e-9)
```

### 4.3 每尺度分支候选

对固定尺度和固定总删除槽位数 `d`，`_branch_split_candidates()` 枚举所有满足容量约束的三分支删除分配：

```text
x_eu + x_co + x_cc = d
0 <= x_b <= w_b
```

其中 `w_b` 是分支原始槽位数。对每个候选 `x`，计算删除与保留两侧的三分支不均衡度：

```text
deleted_dev  = sum_b (3 * x_b - d)^2
retained_dev = sum_b (3 * (w_b - x_b) - (n_L - d))^2
balance_score = deleted_dev + retained_dev
max_imbalance = max(
    max_b(x_b) - min_b(x_b),
    max_b(w_b - x_b) - min_b(w_b - x_b)
)
```

`(3x_b - d)^2` 等价于 `9 * (x_b - d/3)^2`，所以三分支完全相等时该项为 0。同时约束删除和保留，是为了避免“某分支全删、其他分支全留”的不均衡结果。

候选排序为：

```text
(max_imbalance, balance_score, deleted_importance, cyclic_penalty, counts)
```

其中 `deleted_importance` 是该分配下即将被删槽位的重要性之和（每个分支按升序取前 `x_b` 个），`cyclic_penalty` 用于在完全并列时轮转余数分配。每个 `d` 最多保留前 32 个候选。

### 4.4 跨尺度 Knapsack DP

由于同一尺度、同一分支内每个槽位的成本完全相同，最优删除策略必然是“删除该分支重要性最低的 `x_b` 个槽位”。因此不需要对所有槽位做逐项 0-1 背包，而是把问题压缩成“选择每个尺度的删除数 `d_L`”。

`parameter_constrained` 的 DP 以 `D * L * d_L / D = L * d_L` 为整数预算单位，DP 容量为：

```text
sum_L L * n_L
```

状态转移时：

- 对每个尺度 `L`，枚举 `d_L = 0, ..., n_L - min_slots_per_scale`
- DP 记录当前预算下最小的均衡惩罚和删除重要性
- 重构出每个尺度的 `d_L`

在 `closest` 模式下，最终在所有可行状态中选择：

```text
key = (
    |D * u - B_param|,
    balance_penalty,
    deleted_importance,
    D * u
)
```

其中 `u = sum_L L * d_L`。在 `at_most` 模式下，先限制 `D * u <= B_param`，再最大化 `D * u`，然后最小化均衡惩罚和删除重要性。

注意：`parameter_constrained` **不强制每个尺度删一半槽位，也不强制槽位剪枝率等于 `p`**。它只控制全局实际参数预算；因为不同尺度的 `L` 不同，最终各尺度的槽位删除比例可以不同。

### 4.5 全局三分支均衡

DP 得到每个尺度的总删除数 `d_L` 后，调用 `_assign_global_branch_counts()` 决定每个尺度内部 EU / CO / CC 的删除数：

1. 对每个尺度，先只保留 `max_imbalance` 最小的局部候选。也就是说，局部三分支均衡是硬优先级，不会为了全局更好看而牺牲某个尺度的局部均衡。
2. 对这些局部均衡候选，再按 `(eu_deleted, co_deleted)` 做跨尺度 DP，比较：
   - 各尺度 `max_imbalance` 的最大值
   - 各尺度 `max_imbalance` 之和
   - 全局 EU / CO / CC 删除数偏差
   - 全局 EU / CO / CC 保留数偏差
   - 各尺度 `balance_score` 之和
   - 删除重要性和

最后在每个分支内部，按重要性升序删除前 `x_b` 个槽位。

### 4.6 物理删除与输出

`prune_encoder_state_dict()` / `prune_ssl_state_dict()` 根据 `retained_indices` 真正裁剪张量：

- EU / CO：沿 slot 维裁剪 `shapelets`
- CC：沿输出通道维裁剪 `shapelets.weight` 和 `bias`
- 同步裁剪 `ln1` / `ln2` / `ln3`
- 同步裁剪 `linear`、`projection`、`projection2` 和 Cosine 分支 `prodictor` 的对应维度
- 更新 `shapelets_size_and_len` 和 `mix_branch_counts`

因此该方法既减少参数张量大小，也减少 forward 计算量。

主要输出字段：

- `target_deleted_parameters`
- `actual_deleted_parameters`
- `actual_deleted_slots`
- `actual_parameter_prune_rate`
- `actual_slot_prune_rate`
- `abs_parameter_budget_error`
- `exact_parameter_budget_feasible`
- `per_scale[*].deleted_branch_counts` / `retained_branch_counts`
- `deleted_branch_imbalance` / `retained_branch_imbalance`
- `global_branch_balance_score`

---

## 5. `slot_balanced`：完整槽位 + 槽位预算

实现入口同样是 `plan_shapelet_knapsack()`，但 `allocation_mode="slot_balanced"`。

### 5.1 与 `parameter_constrained` 的核心差别

`slot_balanced` 的目标不是参数数量，而是槽位数量：

```text
B_slot = p * N
```

DP 的预算单位直接是槽位数 `d_L`，容量为 `N`：

```text
shift = d_L
target_dp_budget = B_slot
```

例如比较实验中 `N = 320`、`p = 0.5` 时，目标就是精确删除 `160` 个槽位。由于 `d_L` 本身是整数，目标槽位数通常可以直接达到；若目标不是整数或受 `min_slots_per_scale` 限制，则取最接近的可行槽位数。

### 5.2 尺度槽位剪枝率均衡

`slot_balanced` 在每个尺度的候选选项中额外加入尺度剪枝率偏差惩罚：

```text
balance_penalty_L = (d_L / n_L - p)^2
```

DP 对固定槽位预算 `u = sum_L d_L` 先最小化：

```text
sum_L (d_L / n_L - p)^2
```

再最小化删除重要性。最终选择顺序为：

```text
key = (
    |u - B_slot|,
    sum_L (d_L / n_L - p)^2,
    deleted_importance,
    u
)
```

因此 `slot_balanced` 会尽量让每个尺度删除相同比例的槽位，而不是像 `parameter_constrained` 那样仅匹配实际参数总和。

### 5.3 分支均衡与实际参数剪枝率

`slot_balanced` 在确定 `d_L` 后，同样调用 `_assign_global_branch_counts()` 做每尺度 + 全局 EU / CO / CC 均衡，然后物理删除低重要性槽位。

关键区别是：即使删除了 50% 的槽位，由于不同尺度的 `L` 不同，实际参数剪枝率也不一定等于 50%。例如长尺度槽位单价更高，按槽位均衡删除时，实际参数量可能偏离目标。反之，`parameter_constrained` 直接按参数成本分配，槽位剪枝率可能偏离 `p`。

主要输出字段：

- `target_deleted_slots`
- `actual_deleted_slots`
- `actual_slot_prune_rate`
- `abs_slot_budget_error`
- `exact_slot_budget_feasible`
- `actual_deleted_parameters` / `actual_parameter_prune_rate`
- `per_scale[*].scale_prune_rate`、`scale_rate_deviation`

---

## 6. 标量幅度与随机剪枝

实现入口：`build_scalar_prune_masks()`（`algo/shapelet_scalar_mask.py`）。

### 6.1 剪枝单位与预算

标量方法不删除完整 Shapelet 槽位，而是删除 Shapelet 模板张量中的单个标量参数：

```text
每个槽位有 D * L 个标量坐标
```

所有 Shapelet 模板参数按确定顺序展平为一个全局标量数组，然后选择恰好 `n_prune` 个坐标。对比脚本中的 `n_prune` 不是直接取 `p * P`，而是取参考 `parameter_constrained` 计划的实际删除参数数：

```text
n_prune = reference_plan["actual_deleted_parameters"]
```

这样标量方法、完整槽位方法和块方法可以在“实际删除参数数量”上进行公平对比。

### 6.2 `magnitude`

全局按绝对值排序：

```python
scores = np.abs(flattened_weights)
selected = np.argsort(scores, kind="stable")[:n_prune]
```

删除全局绝对值最小的 `n_prune` 个标量点。它不区分 EU / CO / CC，也不做尺度均衡；可能在一个 Shapelet 内只删掉部分时间点或通道。

### 6.3 `random`

使用固定种子的均匀无放回随机抽样：

```python
rng = np.random.default_rng(seed)
selected = rng.permutation(total_parameters)[:n_prune]
```

同样是全局标量点，不改变任何槽位数量。固定 `seed` 可复现。

### 6.4 掩码生成与统计

`selected` 对应的位置设为删除，其余位置保留。最终为每个 Shapelet 模板张量生成一个布尔 mask：

```text
True  = 保留
False = 剪枝
```

统计字段中：

- `deleted_parameters = n_prune`
- `deleted_slots = 0`
- `slot_prune_rate = 0.0`
- `actual_prune_rate = n_prune / P`

槽位数和输出特征维度完全不变。

---

## 7. `zero_fill` 与 `skipmask`

标量 mask 支持两种执行模式，定义在 `blocks.py` 的 `_ScalarMaskBlockMixin` 和三个距离块中。

### 7.1 `zero_fill`

`apply_scalar_masks_to_state_dict()` 将 mask 为 `False` 的权重乘零；`apply_scalar_masks_to_model()` 还会：

1. 将模型参数对应位置置零；
2. 注册梯度 hook：`grad = grad * mask`。

在实验协议 `weight_decay=0`、`momentum=0` 下，被置零的位置在恢复训练中保持为 0。若使用带有历史动量或其他会改变零参数的状态，需要额外检查是否仍保持为 0。

`zero_fill` 模式下：

- 张量形状不变；
- 参数数量不变；
- forward 仍走完整矩阵运算；
- 不减少显存和计算量；
- 只是在数值上令被剪权重为 0。

需要特别注意，`zero_fill` 并不是“忽略被剪坐标”：

- **Euclidean**：模板中被剪位置为 0，但距离仍包含 `(x - 0)^2 = x^2`，所以被剪输入坐标仍会贡献距离。
- **Cosine**：模板范数只包含保留坐标，输入范数仍覆盖完整长度 `L`，点积中只保留坐标贡献。
- **Cross-Correlation**：被剪卷积权重为 0，即被剪坐标对卷积和没有贡献。

### 7.2 `skipmask`：按块/槽位记录保留坐标

`set_scalar_mask(..., mode="skipmask")` 会把每个块内每个槽位的 mask 归类为：

- `full`：该槽位全部保留
- `empty`：该槽位全部删除，输出 0
- `partial`：只保留部分 `(channel, time)` 坐标

对 EU / CO，张量形状为 `[C, N, L]`，槽位轴为 `N`，每个槽位内坐标展平为：

```text
coord = channel * L + time
```

对 CC，张量形状为 `[N, C, L]`，槽位轴为 `N`，同样按 `channel * L + time` 展平。

forward 时：

- 若没有 mask 或 mask 全为 True，走原始完整路径；
- 否则走 `_forward_skipmask()`：
  - `full` 槽位用整块向量化运算；
  - `empty` 槽位直接输出 0；
  - `partial` 槽位只 gather 保留坐标并计算。

### 7.3 三种距离块的 `skipmask` 语义

#### Euclidean

只对保留坐标计算每个通道的平方差和，再按通道开方并求和，最后在窗口维取最小值：

```text
d(x, s) = sum_c sqrt(sum_{(c,t) in kept} (x[c,t] - s[c,t])^2)
```

未被保留的坐标完全不参与距离计算。这一点与 `zero_fill` 不同：`zero_fill` 会把被剪模板位置当成 0 参与距离。

#### Cosine

在保留坐标上分别计算输入窗口和 Shapelet 的每通道范数，归一化后计算每通道点积，再对所有通道求和并除以总通道数 `C`，经 ReLU 后在窗口维取最大值：

```text
cos(x, s) = ReLU( (1/C) * sum_c sum_{(c,t) in kept}
                  (x[c,t] / ||x_c^{kept}||) * (s[c,t] / ||s_c^{kept}||) )
```

注意：这里的输入范数和模板范数都只使用保留坐标；`zero_fill` 的输入范数仍使用完整坐标。

#### Cross-Correlation

只取保留的卷积核坐标，与窗口中对应输入坐标做点积，再加 bias，在窗口维取最大值：

```text
cc(x, s) = max_w ( sum_{(c,t) in kept} x[c,w+t] * s[c,t] + bias )
```

对 Cross-Correlation 来说，这与把被剪卷积权重置零在数学上等价，但 `skipmask` 不实际计算被剪坐标的乘加。

### 7.4 分块与内存

`_scalar_mask_slot_chunks()` 会把窗口维拆成若干 chunk，使单个槽位 gather 后的元素数不超过约 `4_000_000`。`_gather_windows_flat()` 只从 folded window 中 gather 保留坐标，避免一次性构造完整的 `[B, W, C * L]` 张量。

因此 `skipmask` 可以降低被剪坐标的前向计算和中间激活内存，但它不改变参数张量形状，也不减少槽位数量。

---

## 8. 按块幅度 / 按块随机剪枝 + 余量 `skipmask`

实现入口：`plan_shapelet_block_budget()`（`algo/shapelet_block_prune.py`）和
`scripts/tools/prune_shapelet_block_budget.py`。

这两个方法的目标是：

1. 主预算尽量按完整 Shapelet 槽位删除，保持结构化；
2. 剩余无法由完整块精确对齐的参数预算，用标量 `skipmask` 补齐；
3. 最终总删除参数数与参考 `parameter_constrained` 计划完全一致。

### 8.1 整块打分

`_extract_block_data()` 把每个槽位展平成 `D * L` 向量：

- EU / CO：`[C, N, L] -> permute(1, 0, 2).reshape(N, C*L)`
- CC：`[N, C, L] -> reshape(N, C*L)`

`_block_scores()` 生成块级分数：

- `block_magnitude`：块内绝对值均值

```text
score(block) = mean(|block_weights|)
```

- `block_random`：每个块独立生成 `[0, 1)` 均匀随机分数

```python
rng = np.random.default_rng(seed)
score(block) = rng.random()
```

遍历顺序固定为：尺度升序、分支 `EU -> CO -> CC`、槽位索引升序。相同 seed 可复现。

### 8.2 第一步：整块 `at_most` 预算

`plan_shapelet_block_budget()` 以参考计划的实际删除参数数 `target` 为目标，调用：

```python
plan_shapelet_knapsack(
    scores,
    ...,
    budget_mode="at_most",
    allocation_mode="parameter_constrained",
)
```

即：

- 复用 `parameter_constrained` 的完整槽位预算分配和三分支均衡；
- 但使用 `at_most`，保证整块删除参数量不超过 `target`；
- 整块成本为 `D * L`，所以通常无法刚好等于 `target`，会在预算内选择尽量大的整块删除组合。

记：

```text
full_block_deleted_parameters = plan["actual_deleted_parameters"]
residual = target - full_block_deleted_parameters
```

由于 `at_most` 约束，`residual >= 0`。

### 8.3 第二步：余量用保留块中的标量坐标补齐

当 `residual > 0` 时，算法从所有物理保留后的槽位中构造候选列表，记录：

- 尺度长度
- 分支
- 物理删除整块后的新槽位索引 `pruned_slot_index`
- 原始槽位索引 `original_slot_index`
- 块大小 `D * L`
- 该块的 `block_score`

候选排序键为：

```text
(
    effective_branch_deleted_rate,
    effective_scale_deleted_rate,
    block_score,
    scale_length,
    branch_rank,
    original_slot_index,
)
```

前两项使余量优先流向“当前删除比例较低”的分支和尺度，从而尽量维持参数层面的分支/尺度均衡；`block_score` 只在比例并列时起作用。

选择逻辑：

1. 若存在块大小 `>= residual` 的候选，选排序最靠前的这类候选，避免把余量拆到太多块上；
2. 否则选择当前排序最靠前的候选，先吃掉它的部分预算；
3. 对选中的块取 `take = min(residual, block_size)` 个坐标：
   - `magnitude`：块内绝对值最小的 `take` 个坐标
   - `random`：使用 `default_rng(seed + 1009)` 均匀无放回选 `take` 个坐标
4. 更新该分支和尺度的有效删除率，继续处理剩余 `residual`，直到为 0。

`seed + 1009` 与整块随机打分使用的 `seed` 分离，避免整块选择和余量坐标选择使用同一随机流。

### 8.4 精确预算与输出

最终预算满足：

```text
full_block_deleted_parameters + partial_deleted_parameters == target
```

因此报告中会出现：

- `abs_budget_error = 0.0`
- `exact_budget_feasible = True`

但这不是“整块本身精确达到预算”，而是“整块删除 + 余量标量 `skipmask`”共同达到预算。规划 JSON 中会分别保留：

- `block_prune.full_block_deleted_parameters`
- `block_prune.partial_deleted_parameters`
- `block_prune.full_block_deleted_slots`
- `block_prune.partial_slot_count`
- `block_prune.partial_specs`
- `block_prune.full_block_abs_budget_error`（即 residual）
- `base_allocation_mode = "parameter_constrained"`
- `mask_mode = "skipmask"`

### 8.5 物理删除、mask 构建与校验

`prune_shapelet_block_budget.py` 的完整流程：

1. 读取参考 `parameter_constrained` plan；
2. 取参考计划的实际删除参数数作为 `target`；
3. 调用 `plan_shapelet_block_budget()` 生成整块计划与 `partial_specs`；
4. 调用 `prune_encoder_state_dict()` / `prune_ssl_state_dict()` 物理删除整块；
5. 在物理剪枝后的新布局上调用 `build_partial_block_masks()` 生成余量 `skipmask`；
6. 将 mask 应用到 encoder/full state，校验 model forward shape；
7. 保存 plan、剪枝后的 encoder/full checkpoint 和 partial mask 文件。

注意：整块部分会缩小槽位数和输出特征维度；余量部分只生成 partial mask，不增加物理删除的槽位数。

---

## 9. 方法对比

### 9.1 预算与结构对比

| 方法 | 目标预算 | 预算是否可能不精确 | 是否保持完整 Shapelet | 是否改变槽位数 | 是否改变张量形状 |
|---|---|---|---|---|---|
| `parameter_constrained` | 删除参数数 | 可能（取决于 `D*L` 组合） | 是 | 是 | 是 |
| `slot_balanced` | 删除槽位数 | 目标可达时精确 | 是 | 是 | 是 |
| `magnitude_zero_fill` | 参考删除参数数 | 精确 | 否（只剪标量点） | 否 | 否 |
| `random_zero_fill` | 参考删除参数数 | 精确 | 否（只剪标量点） | 否 | 否 |
| `magnitude_skipmask` | 参考删除参数数 | 精确 | 否（只剪标量点） | 否 | 否 |
| `random_skipmask` | 参考删除参数数 | 精确 | 否（只剪标量点） | 否 | 否 |
| `block_magnitude_skipmask` | 参考删除参数数 | 整块不精确，余量补齐后精确 | 整块是，余量否 | 仅整块减少 | 仅整块减少 |
| `block_random_skipmask` | 参考删除参数数 | 整块不精确，余量补齐后精确 | 整块是，余量否 | 仅整块减少 | 仅整块减少 |

### 9.2 优化与均衡对比

| 方法 | 重要性/打分依据 | 三分支均衡 | 尺度均衡 | 物理删参 | 前向跳过计算 |
|---|---|---|---|---|---|
| `parameter_constrained` | 训练集原始分支响应 `std` / `mean_abs` | 每尺度 + 全局 | 无显式槽位率惩罚，按参数成本分配 | 是 | 是 |
| `slot_balanced` | 训练集原始分支响应 `std` / `mean_abs` | 每尺度 + 全局 | 显式最小化 `(d_L/n_L - p)^2` | 是 | 是 |
| `magnitude_zero_fill` | 全局 `|w|` | 否 | 否 | 否 | 否 |
| `random_zero_fill` | 全局随机 | 否 | 否 | 否 | 否 |
| `magnitude_skipmask` | 全局 `|w|` | 否 | 否 | 否 | 是（按坐标 gather） |
| `random_skipmask` | 全局随机 | 否 | 否 | 否 | 是（按坐标 gather） |
| `block_magnitude_skipmask` | 块内平均 `|w|` + 余量块内最小 `|w|` | 整块 DP 均衡；余量按有效删除率均衡 | 整块按参数预算；余量按有效尺度删除率 | 整块是 | 余量 partial 槽位跳过 |
| `block_random_skipmask` | 块级均匀随机 + 余量坐标随机 | 整块 DP 均衡；余量按有效删除率均衡 | 整块按参数预算；余量按有效尺度删除率 | 整块是 | 余量 partial 槽位跳过 |

---

## 10. 代码调用链

### 10.1 完整槽位方法

```text
infer_shapelet_layout()
    -> compute_shapelet_importances()
    -> plan_shapelet_knapsack(allocation_mode in {
           "parameter_constrained", "slot_balanced"
       })
        -> _branch_split_candidates()
        -> 跨尺度预算 DP
        -> _assign_global_branch_counts()
    -> prune_encoder_state_dict() / prune_ssl_state_dict()
    -> validate_pruned_state()
```

注：`_select_parameter_constrained_branch_counts()` 是当前仓库中的未引用 helper，主路径实际使用 `_branch_split_candidates()` + `_assign_global_branch_counts()`。

### 10.2 标量方法

```text
ordered_shapelet_tensor_keys()
    -> build_scalar_prune_masks(method="magnitude" | "random",
                                mask_mode="zero_fill" | "skipmask")
    -> apply_scalar_masks_to_state_dict()
    -> FedCSL_All.py / ssl_runner.py:
         load_scalar_mask()
         -> apply_scalar_masks_to_model()
         -> block.set_scalar_mask(..., mode)
         -> forward() -> _forward_skipmask()  (仅 skipmask)
```

### 10.3 整块 + 余量方法

```text
plan_shapelet_block_budget()
    -> _extract_block_data()
    -> _block_scores()
    -> plan_shapelet_knapsack(budget_mode="at_most",
                              allocation_mode="parameter_constrained")
    -> 余量候选排序与 partial_specs 生成
    -> prune_encoder_state_dict() / prune_ssl_state_dict()
    -> build_partial_block_masks()
    -> apply_scalar_masks_to_state_dict()
    -> validate_pruned_state() / masked forward 校验
```

### 10.4 对比脚本中的预算关系

`scripts/run_shapelet_prune_method_compare.py`：

1. 先生成 `parameter_constrained` 参考计划；
2. `parameter_constrained` 直接使用该计划；
3. `slot_balanced` 独立生成槽位预算计划；
4. 所有标量方法取 `ref_plan["actual_deleted_parameters"]` 作为 `n_prune`；
5. 所有块方法以参考计划的 `actual_deleted_parameters` 为目标，整块 `at_most` + 余量补齐；
6. `zero_fill` / `skipmask` 的差异只影响 mask 的执行方式和 `skipmask` 的 partial 前向，不改变被选中的坐标数量。

---

## 11. 关键结论与注意事项

1. **参数剪枝率不等同于槽位剪枝率。** `parameter_constrained` 以 `D * L` 为槽位成本，优先匹配实际参数预算；`slot_balanced` 以槽位数为预算，并显式惩罚尺度间槽位剪枝率偏差。
2. **完整槽位方法先均衡分支，再在同一分支内按重要性选槽。** 这样避免 EU / CO / CC 原始输出尺度不同导致跨分支排序失真。
3. **标量方法不保持 Shapelet 语义完整性。** `magnitude` / `random` 可以直接把某个 Shapelet 的时间点或通道置零，适合作为“标量级剪枝”基线，而不是完整 Shapelet 结构化剪枝。
4. **`zero_fill` 与 `skipmask` 不只是速度差异。** 对 Euclidean 和 Cosine，`skipmask` 在保留坐标上重新定义范数/距离，`zero_fill` 则让被剪模板位置以 0 参与完整张量计算；对 Cross-Correlation 两者在数学上等价，但 `skipmask` 省略了被剪坐标的计算。
5. **按块方法实际是混合剪枝。** 整块 DP 负责主要的结构化删除；余量标量 `skipmask` 负责把预算补齐到参考计划，因此 `abs_budget_error=0` 不代表整块部分精确达到预算，而是两部分之和精确达到预算。
6. **`zero_fill` 的参数张量仍然完整存在。** 它不会减少 PyTorch 参数张量大小，也不降低普通 forward 的计算量；`skipmask` 虽不缩小张量形状，但会在 forward 中跳过被剪坐标，实际减少部分计算和中间激活。
7. **实验可复现性依赖固定顺序与 seed。** 尺度按升序、分支按 `EU -> CO -> CC`、槽位按索引排序；标量 `magnitude` 使用稳定排序，随机方法使用 `numpy.random.default_rng(seed)`，块余量随机使用 `seed + 1009`。
