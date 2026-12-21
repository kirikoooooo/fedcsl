# 联邦 Shapelet 全局剪枝方案（设计稿）

## 1. 目标与边界

当前 `algo/shapelet_knapsack.py` 的剪枝流程是离线集中式的：先由 `prune_shapelet_checkpoint.py` 在服务端加载全量 `X_train`，对完整 encoder 做一次全量前向统计响应 `std`，再运行 Knapsack 规划并物理裁剪 checkpoint。该流程存在三个问题：

1. 与联邦训练没有闭环：服务端持有全量训练数据，客户端不参与打分，剪枝计划也不在训练轮次中广播和执行。
2. 打分成本高：为了判断哪些 Shapelet 可删，先用完整 encoder 扫一遍全量训练集，和“剪枝是为了降低 encoder 成本”的目标相矛盾。
3. 缺少全局负载视角：现有 `parameter_constrained` / `slot_balanced` 主要约束参数量、槽位数和三分支数量，没有显式约束各尺度的实际计算/显存负载。

本方案设计一个联邦在线剪枝协议：

```text
客户端本地挖矿/统计 → 上传紧凑分布 → 服务端聚合与全局决策
→ 广播全局剪枝计划 → 客户端与服务端同步物理裁剪 → 可选微调/回滚
```

设计原则：

- 服务端是唯一全局决策者；客户端只上传本地分布/统计，不上传原始样本或标签。
- 剪枝打分不再依赖全量 encoder 前向；改用 SAX 数据挖掘、参数幅度、轻量本地激活统计或动态更新活动度。
- 增加一个默认关闭的全局控制开关（master switch），关闭时与现有训练行为完全一致。
- 增加全局尺度负载均衡：同时考虑参数量、前向计算量和显存代理，并对 EU / CO / CC 三分支做负载感知均衡。
- 默认只剪共享全局 encoder 结构一次；非 IID 客户端差异通过本地分布和可选的 per-client 活跃槽掩码处理。

---

## 2. 总体架构与状态机

### 2.1 组件

| 组件 | 位置 | 职责 |
|---|---|---|
| `ServerPruneController` | `FedCSL_All.py` / 新模块 `algo/federated_pruning.py` | 全局控制按钮、轮次状态机、计划生成与广播、回滚 |
| `ClientPruneWorker` | 客户端本地（模拟环境或 worker 进程） | 本地 SAX/激活统计、上传紧凑分布、应用服务端计划 |
| `FederatedScoreAggregator` | `algo/shapelet_scoring.py` 或新模块 | 按样本数/直方图聚合本地分布，处理非 IID 权重 |
| `LoadBalancedKnapsack` | `algo/shapelet_knapsack.py` | 扩展后的预算 DP，加入全局尺度/分支负载均衡与上限约束 |
| `PrunePlan` | JSON | 全局结构计划：尺度、分支、保留槽索引、负载/预算报告、checksum |

### 2.2 服务端状态机

```text
OFF ──(enabled=true)──> WARMUP ──(round in collect_rounds)──> COLLECTING
  ^                         │                                      │
  │                         │                                  AGGREGATE
  │                         │                                      │
  │                         └──────────────(apply_round)──────> PLANNING
  │                                                                │
  │                                                           APPLYING
  │                                                                │
  │                         ┌────────────── <rollback> ────────────┤
  │                         ▼                                      ▼
  └────────────────────── DONE <──(optional)── FINETUNING <── MONITOR
```

- `collect_rounds`：只收集本地分布，不改变模型结构；可设 `[20, 50, 100, 200]`，用于观察打分随训练轮次的变化（不触发剪枝）。
- `apply_round`：真正触发全局剪枝的轮次；默认与最后一个 `collect_round` 对齐。
- `apply_mode`：
  - `collect_only`：只上传分布、落盘统计，不剪枝；
  - `apply_once`：在 `apply_round` 生成计划并物理剪枝一次；
  - `staged`：在多个轮次按比例分阶段剪枝（例如 25% → 50%）。
- `after_prune`：
  - `freeze_probe`：冻结 encoder，仅做线性探针评估（与现有 `run_shapelet_prune_method_compare.py` 对齐）；
  - `finetune`：继续联邦训练 `post_prune_rounds` 轮；
  - `rollback_on_drop`：服务端保留剪枝前全局 checkpoint 和快速验证分数，若指标下降超过阈值则广播回滚。

### 2.3 全局控制按钮

提供唯一的全局总开关：

```yaml
federated_pruning:
  enabled: false            # 全局控制按钮；false 时零行为变化
  mode: collect_only        # collect_only | apply_once | staged
  trigger_round: 200
  collect_rounds: [20, 50, 100, 200]
  apply_round: 200
  prune_rate: 0.5
  allocation_mode: parameter_constrained
  min_slots_per_scale: 3
  scoring:
    method: sax_freq        # sax_freq | sax_ig | param_magnitude | activation_hist | dynamic_activity
    fusion: weighted        # 可选：多评分融合
    normalize_per_scale_branch: true
  scale_load_balance:
    enabled: true
    metric: compute         # params | compute | memory | hybrid
    target: demand_weighted # uniform | demand_weighted
    min_share: 0.05
    max_share: 0.25
    branch_load_balance: true
  upload:
    kind: histogram         # histogram | sufficient_stats | quantiles
    bins: 8
    quantize: uint16
  after_prune:
    mode: freeze_probe      # freeze_probe | finetune
    finetune_rounds: 0
    rollback_drop_pp: 5.0
```

CLI 对应一个总开关，例如：

```bash
--federated-prune \
--federated-prune-mode sax_freq \
--federated-prune-round 200 \
--federated-prune-rate 0.5 \
--scale-load-balance compute
```

未传 `--federated-prune` 或配置 `enabled: false` 时，所有新代码路径不执行，保持现有实验可复现。

---

## 3. 打分体系：不使用全量 encoder 前向

现有 `algo/shapelet_scoring.py` 已经提供了两套可复用能力：

- `build_sax_motif_banks()` / `score_shapelets_with_sax()`：SAX 模式先验评分；
- `compute_dynamic_activity_scores()`：逐轮参数更新 RMS 活跃度评分。

本方案在此基础上补齐 `param_magnitude`、`activation_hist` 和联邦聚合部分，并把**默认评分入口从全量响应 `std` 切换到联邦可用的轻量评分**。

### 3.1 SAX 数据挖掘评分（`sax_freq` / `sax_ig`）

**不需要 encoder 前向。** 客户端只在本机原始时间序列上做数据挖掘，然后在参数空间里给全局 Shapelet 模板打分。

本地流程（按尺度 `L`）：

1. 从本机训练集本地采样滑动窗口（每尺度上限 `max_windows`，例如 4096），窗口 z-normalize。
2. PAA 降维 + SAX 离散化（`alphabet=4`，`n_seg` 由窗口长度决定），按 SAX word 分组。
3. 每个高频 word 生成一个本地 motif 原型：该组 z-normalized 窗口的均值。
4. 计算本地 motif 权重：
   - `sax_freq`：按 word 频率 `1 + log1p(count)/log1p(max_count)`，不需要标签；
   - `sax_ig`：按 word 对类别熵的信息增益加权，需要标签统计。
5. 对当前全局模型中的每个 Shapelet 槽位：
   - 用 `pool_shapelet_patterns()` 将 `[D, K, L]` 模板按通道 RMS 加权汇聚成 `[K, L]` 的 z-normalized 时间模式；
   - 与该尺度的本地 SAX motif 原型计算余弦相似度；
   - 槽位分数 = `0.5 * 最高加权相似度 + 0.5 * 平均加权相似度`（沿用现有 `score_shapelets_with_sax()` 语义，分支无关）。
6. 上传每个槽位在本地 motif 上的**相似度分布摘要**（直方图/分位数），而不是原始窗口或完整模型。

**两种联邦落地模式**：

| 模式 | 客户端上传 | 服务端做什么 | 适用 |
|---|---|---|---|
| `local_score`（默认） | 每槽位 8-bin 相似度直方图 + `n_k` + 尺度 profile | 加权合并分布，得到全局槽位分数 | 通信最小，隐私最好 |
| `server_bank` | 每尺度 top-M motif 原型（fp16/量化）+ word 计数 + 类别计数 | 服务端合并全局 motif bank，重算全局 IG/freq 并统一给所有槽位打分 | 需要服务端可复现/多次重规划 |

**`sax_ig` 的联邦计算注意点**：不能简单平均各客户端的本地 IG，因为非 IID 下本地类别先验不同会导致 IG 偏差。客户端应上传 `word → 类别计数` 表（聚合后的计数，不是原始标签），服务端汇总后计算全局 word 信息增益：

```text
count_global(word) = Σ_k count_k(word)
class_count_global(word, c) = Σ_k class_count_k(word, c)
IG_global(word) = H(global class prior) - ...（按全局词频和类别计数计算）
```

`n_k` 作为客户端权重；对于类别极不均衡客户端，可额外做类别均衡采样或类别权重归一化。

### 3.2 参数幅度评分（`param_magnitude`）

**零前向、零上传。** 直接在服务端读取全局 Shapelet 参数：

- EU / CO：`[D, K, L]`，按槽位计算 `RMS = sqrt(mean(w^2))`、`mean(|w|)` 或块内均值；
- CC：`[K, D, L]` 的 `weight`（可选加 `bias`），按输出通道计算同样的幅度。

关键约束：**必须按 `(scale, branch)` 内部标准化后再比较**。EU 的距离量级、CO 的归一化量级、CC 的卷积输出量级不同，直接全局排序会重复 PEMS-SF 旧版问题。分数可以取：

```text
S_mag(L, b, j) = rank_within(L, b)(RMS(w_{L,b,j}))
```

优点是零成本，适合作为最低成本基线或与 SAX 评分做加权先验；缺点是 Shapelet 经过 min/max/ReLU 后，参数幅度与功能重要性不单调。

### 3.3 本地激活统计（`activation_hist`）

如果希望保留“响应激活值”的功能信息，但又不做全量 encoder 前向，采用**小样本本地探针或复用训练前向**：

- `probe` 子模式：在收集轮次，客户端仅取一小批本地样本（如 `B_probe = 16~32`），只跑 Shapelet 距离块（不跑分类头、不跑全部训练集），得到每个槽位的原始响应 `r_j`；成本是完整训练集前向的 `B_probe / N_k`，可忽略。
- `piggyback` 子模式：在某一训练轮次的本地 mini-batch 前向中直接累加槽位响应统计，不额外增加前向；需要训练代码在 `blocks.py` 或 `train.py` 中暴露一次响应采集钩子。
- `dynamic_activity` 子模式：直接比较相邻轮次的全局/本地参数差 `RMS(Δw)`（已有 `compute_dynamic_activity_scores()`，PEMS-SF 实测约 0.06s/轮），不需要数据前向。

客户端上传的每个槽位激活分布摘要建议包含：

```json
{
  "n": 1024,
  "hist_edges": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
  "hist_counts": [12, 40, 88, 120, 160, 210, 180, 110, 64, 40],
  "mean": 0.48,
  "std": 0.22,
  "p10": 0.12,
  "p50": 0.45,
  "p90": 0.78,
  "activation_rate": 0.63
}
```

服务端合并后可按尺度/分支计算：

- 全局响应离散度 `std` / IQR / `p90 - p10`；
- 有效激活率（非零或超过阈值的比例）；
- 对 EU 距离特别处理：`std` 仍是中心化后的波动；也可用低分位（更小距离 = 更好匹配）或双峰性（类间分离度代理）。

若严格要求“零 encoder 前向”，则不启用 `activation_hist` 的 `probe` 模式，直接使用 `sax_*` 或 `param_magnitude`。

### 3.4 评分选择与融合

推荐默认顺序：

1. **首选 `sax_freq` / `sax_ig`**：完全不需要 encoder 前向，通信小，可解释为“Shapelet 模板是否接近本地/全局常见或判别性时间模式”。
2. **次选 `activation_hist`**：只在本地小批量/训练批上统计，贴近功能响应，但不是全量前向。
3. **极低预算 baseline：`param_magnitude`**：零前向零上传，用于检验“只剪小权重槽位”的下界。
4. **动态训练信号：`dynamic_activity`**：用于识别收敛后不再更新的死槽位。

可选融合：

```text
S_final(L,b,j) = zscore_{within (L,b)}(
    λ_sax * S_sax
  + λ_mag * S_mag
  + λ_act * S_act
  + λ_dyn * S_dyn
)
```

- 缺失的评分源自动跳过并重新归一化权重；
- 所有分项在 `(scale, branch)` 内标准化，避免 EU / CO / CC 和不同 `L` 的原始量级混淆；
- SAX 是 branch-agnostic 的，分支选择仍由三分支负载均衡和分支专属的 `mag/act` 信息共同决定。

---

## 4. 本地上传分布与服务端聚合协议

### 4.1 客户端上传内容（每条消息）

```json
{
  "protocol_version": "fed-shapelet-prune-v1",
  "round": 200,
  "client_id": 3,
  "n_samples": 512,
  "class_histogram": [120, 98, 131, 88, 75],
  "scale_profile": {
    "128":  {"n_windows": 4096, "n_motifs": 23, "entropy": 3.1, "local_demand": 0.17},
    "453":  {"n_windows": 4096, "n_motifs": 31, "entropy": 3.4, "local_demand": 0.21}
  },
  "scores": {
    "128": {
      "eu": {"hist_counts": [...], "n": 1024, "sum": 12.4, "sumsq": 1.8, "mean": 0.31, "std": 0.12},
      "co": {...},
      "cc": {...}
    }
  },
  "sax_word_stats": {
    "128": [
      {"word": "aXbC", "count": 412, "class_counts": [80, 60, 91, 90, 91]}
    ]
  }
}
```

- `scores` 中每个槽位上传的是**分布摘要**（固定 bin 的直方图 + 充分统计量），而不是单个分数或原始响应；
- `scale_profile` 用于全局尺度负载均衡和 demand 权重；
- `sax_word_stats` 仅在 `sax_ig` 的服务端全局 IG 模式需要，且已经是聚合计数，不包含原始样本/标签；
- 所有 payload 可按 `uint16` 量化直方图、top-M 截断 word 表；按 `K=320 × 8 bins` 估算，每客户端约数 KB~几十 KB 量级，与数据集 `N·T` 无关。

### 4.2 聚合公式

对每个 `(L, b, slot)`：

```text
N = Σ_k n_k
μ_global = Σ_k n_k μ_k / N
Var_global = Σ_k n_k [σ_k² + (μ_k - μ_global)²] / N
H_global = Σ_k n_k H_k        # 直方图按样本数加权合并
```

对 SAX word 统计：

```text
count_global(w) = Σ_k count_k(w)
class_count_global(w, c) = Σ_k class_count_k(w, c)
```

服务端再基于合并分布计算全局槽位分数：

- `sax_freq`：全局词频权重；
- `sax_ig`：基于全局类别计数算全局信息增益；
- `activation_hist`：全局 `std`/IQR/激活率；
- 同时记录**跨客户端离散度** `Var_clients(μ_k)`：
  - 若槽位在客户端间高度一致且均值高 → 全局保留；
  - 若均值低但局部方差大 → 可能只是客户端特有模式，可进入可选的 per-client 活跃槽掩码，而不是强行全局保留或删除。

### 4.3 隐私与鲁棒性

- 只上传聚合统计/直方图，不上传原始时序、原始标签或完整模型（模型本身已按联邦协议同步）。
- 可选：安全聚合（对直方图做掩码求和）、对直方图加小噪声、仅上传 top-M word、低于阈值的计数截断。
- 客户端异常防护：按 `n_k` 加权；过滤上报为空/损坏的客户端，记录每轮参与的客户端集合；服务端计划带 `plan_id` 与 checksum。

---

## 5. 全局尺度负载均衡

### 5.1 负载定义

现有 Knapsack 只按参数量 `D * L` 计成本。为了反映真实瓶颈，给每个尺度 `L` 和分支 `b` 定义三种负载代理：

```text
参数量:   P_{L,b} = D * L
前向计算: C_{L,b} = κ_b * D * L * (T - L + 1)
显存代理: M_{L,b} = α * B * D * (T - L + 1) * L     # unfold/cdist 峰值主导
```

其中 `κ_b` 是分支算子系数（EU cdist、CO matmul、CC conv），可由本机 microbenchmark 标定；默认初值可取 `κ_EU = 1.0, κ_CO = 0.6, κ_CC = 0.5`。

尺度 `L` 保留 `n_L' = n_L - d_L` 个槽位时，其负载为：

```text
Load_L = Σ_b k_{L,b} * C_{L,b}
Load   = Σ_L Load_L
share_L = Load_L / Load
```

同理可以定义分支负载 `Load_b` 和 `share_b`。

### 5.2 全局负载均衡目标

与旧方案相比，新增以下约束/惩罚：

1. **尺度剪枝率均衡（可选）**：`Σ_L (d_L / n_L - p)^2`，防止删除集中在少数尺度。
2. **尺度负载份额均衡**：
   ```text
   Σ_L (share_L - s_L^*)²
   ```
   其中 `s_L^*` 可以是：
   - `uniform`：`1 / R`；
   - `demand_weighted`：由客户端上传的 `scale_profile` 聚合得到，越被数据使用的尺度分配越高保留份额。
3. **硬性负载上下限**：
   ```text
   s_min <= share_L <= s_max
   n_L - d_L >= min_slots_per_scale
   ```
   例如 `s_max=0.25` 可防止长尺度或 EU 分支继续独占显存/算力。
4. **分支负载均衡**：在 `_branch_split_candidates()` 中把现有基于槽位数的不均衡指标扩展为按 `C_{L,b}` 加权的分支负载不均衡：
   ```text
   deleted_load_b = x_b * C_{L,b}
   retained_load_b = (w_b - x_b) * C_{L,b}
   ```
   既保留计数均衡，也避免“参数删半但 EU 仍占大头”的旧问题。

### 5.3 与现有 Knapsack DP 的集成

为不引入高维 DP，利用负载目标的**可分离性**将尺度负载惩罚直接加到每个尺度的候选代价中。

目标删除总参数预算：

```text
B_param = p * D * Σ_L (L * n_L)
```

对尺度 `L` 的候选删除数 `d_L`，定义：

```text
retained_slots_L = n_L - d_L
retained_load_L  = Σ_b (w_{L,b} - x_{L,b}) * C_{L,b}
target_load_L    = s_L^* * (1 - p) * Load_original
load_penalty_L   = (retained_load_L - target_load_L)² / (Load_original²)
rate_penalty_L   = (d_L / n_L - p)²
```

DP 的候选打分改为：

```text
cost_L(d_L) =
    λ_rate  * rate_penalty_L
  + λ_load  * load_penalty_L
  + λ_imp   * deleted_importance_L
  + λ_bal   * branch_balance_L
```

DP 状态仍为：

```text
state = 已删除参数预算单位 u = Σ_L L * d_L
```

先按 `|D * u - B_param|` 最小化预算误差，再比较上述加权代价。若 DP 结果中有 `share_L > s_max`，则收紧该尺度的最大删除上限（或抬高其保留下限）后重跑，迭代至多 `R` 次；也可先用 water-filling 生成每尺度配额 `q_L`，再让 DP 在 `q_L ± δ` 邻域内精配。这样既保留现有 1D DP 的速度，又实现全局尺度负载均衡。

### 5.4 客户端维度负载均衡（可选）

- 全局架构的宽度由服务端统一决定（所有客户端共享同一套物理裁剪后的 encoder）。
- 如果客户端算力/内存差异大，可在此基础上复用现有 `FedCSL_All.py` 的 `Capacity_Slot_Masks` / `forward_subset()` / `_masked_layer_norm()`，由服务端根据本地 `scale_profile` 再给每个客户端下发**活跃槽掩码**（只能在全局保留槽内进一步取子集）。
- 这样全局编码器保持统一、可聚合；客户端只训练自己负载允许的槽位，服务端聚合时按活跃掩码加权。

---

## 6. 服务端决策与计划格式

### 6.1 决策流程

```text
收到所有客户端 payload
  → 校验协议版本/轮次/客户端完整性
  → 聚合直方图/充分统计量，得到全局 per-slot 分布
  → 计算全局评分（sax_freq / sax_ig / activation_hist / magnitude）
  → 按 (scale, branch) 内 z-score / rank 标准化
  → 构造尺度负载目标 s_L* 与上下限
  → 运行 load-balanced Knapsack DP（含分支负载均衡）
  → 得到每尺度 (x_eu, x_co, x_cc) 与 retained_indices
  → 输出 Plan JSON + checksum
```

### 6.2 `PrunePlan` 示例

```json
{
  "plan_id": "fed-prune-r200-<hash>",
  "round": 200,
  "protocol_version": "fed-shapelet-prune-v1",
  "source_layout": {
    "shapelets_size_and_len": {"128": 40, "453": 40, "...": 40},
    "mix_branch_counts": {"128": [13, 13, 14], "...": [13, 13, 14]}
  },
  "target_layout": {
    "shapelets_size_and_len": {"128": 20, "...": 22},
    "mix_branch_counts": {"128": [7, 7, 6], "...": [7, 8, 7]}
  },
  "target_prune_rate": 0.5,
  "actual_deleted_parameters": 202540,
  "abs_budget_error": 0.0,
  "scale_load": {
    "128": {"retained_slots": 20, "load": 0.11, "target_share": 0.12},
    "...": {}
  },
  "branch_load": {"eu": 0.35, "co": 0.32, "cc": 0.33},
  "per_scale": [
    {"length": 128, "retained_indices": {"eu": [0, 2, ...], "co": [...], "cc": [...]}}
  ],
  "scoring": {"method": "sax_freq", "n_clients": 10, "payload_bytes": 4210},
  "checksum": "<sha256>"
}
```

- 保留索引按原始 `slot_index` 升序输出，与 `prune_encoder_state_dict()` 的现有语义一致；
- `checksum` 覆盖目标布局与 `retained_indices`，客户端应用前必须校验；
- 计划只由服务端生成，客户端不能修改全局宽度。

---

## 7. 广播、物理裁剪与训练衔接

### 7.1 广播与确认

1. 服务端生成 `PrunePlan`，先持久化到 `result/.../prune/plan_r200.json`。
2. 服务端向所有客户端广播 `plan_id + target_layout + retained_indices + checksum`。
3. 客户端校验 checksum，调用现有物理裁剪函数：
   - `prune_encoder_state_dict()` / `prune_ssl_state_dict()`（`algo/shapelet_knapsack.py`），同步裁剪：
     - EU/CO `shapelets`、CC `shapelets.weight/bias`；
     - `ln1/ln2/ln3`、`linear`、`projection`、`projection2`、Cosine `prodictor`；
     - SSL wrapper 的 `encoder` / `target_encoder` / `projector`；
   - 重建本地优化器状态（丢弃旧 momentum，按新参数重新建 `optim.SGD`）。
4. 服务端同步裁剪 `global_model`、teacher 模型及聚合索引（只聚合保留槽）。
5. 晚到/掉线客户端下一轮直接接收剪枝后的全局模型与 plan，不需要旧结构。

### 7.2 剪枝后的训练/评估

- `freeze_probe`：冻结剪枝后 encoder，采用现有线性探针协议（FT 1% / 5% / 100%，3 seeds）评估。
- `finetune`：继续联邦训练 `post_prune_rounds` 轮；所有损失（JointCL/SCALA/KD 等）在裁剪后的 `K' = retained_slots` 维特征上自动运行。
- `rollback_on_drop`：服务端保存剪枝前 checkpoint 和剪枝前验证分数；若剪枝后验证下降超过 `rollback_drop_pp`，广播 `plan_id` 回滚到剪枝前全局模型（客户端可保留本地备份或直接加载服务端备份）。

### 7.3 与现有实现的复用关系

| 现有代码 | 复用方式 |
|---|---|
| `algo/shapelet_scoring.py:build_sax_motif_banks` / `score_shapelets_with_sax` | 本地 SAX 挖矿与参数空间槽位打分 |
| `algo/shapelet_scoring.py:compute_dynamic_activity_scores` | 动态活跃度评分 |
| `algo/shapelet_knapsack.py:plan_shapelet_knapsack` | 扩展负载均衡惩罚与分支负载候选 |
| `algo/shapelet_knapsack.py:prune_encoder_state_dict` / `prune_ssl_state_dict` | 客户端/服务端物理裁剪 |
| `blocks.py:forward_subset` / `_masked_layer_norm` | 可选 per-client 活跃槽掩码 |
| `FedCSL_All.py:Capacity_Slot_Masks` / `_aggregate_scale_updates` | 可选非 IID 客户端容量限制与聚合 |

新增建议：

- `algo/federated_pruning.py`：协议数据结构、客户端本地统计、服务端聚合、状态机；
- `shapelet_knapsack.py` 增加 `scale_load_balance` / `branch_load_balance` 参数；
- `shapelet_scoring.py` 增加 `score_param_magnitude()`、`aggregate_local_score_distributions()`、`score_hash` 等。

---

## 8. 相对旧方案的关键改动与 insight

1. **去掉全量 encoder 前向打分**：SAX 评分只需本地窗口挖矿 + 参数模板匹配；幅度评分只读权重；动态活跃度只读相邻 checkpoint；激活统计只在小 probe batch 或训练前向中顺带完成。
2. **服务端集中决策，客户端上传分布**：客户端只上传每槽位的直方图/充分统计量和尺度 profile，服务端统一聚合、归一化和规划；非 IID 下不会让某个客户端主导全局排序。
3. **解决原始 `std` 的量级混淆**：SAX/幅度/激活分数统一在 `(scale, branch)` 内标准化；尺度长度对 EU/CC 的天然幅值影响不再直接进入跨尺度排序。
4. **全局尺度负载均衡真正对齐硬件成本**：不仅看参数量，还看 `L*(T-L+1)` 计算量和 `B*D*W*L` 显存代理，避免“参数减半但 EU cdist 仍占显存大头”的旧问题。
5. **全局控制按钮可灰度上线**：默认关闭；可先 `collect_only` 观察 20/50/100/200 轮分布，再在收敛轮次 `apply_once`。
6. **SAX-IG 的联邦正确性**：客户端上传按类别聚合的 word 计数，由服务端计算全局 IG，避免直接平均本地 IG 被非 IID 类别分布污染。

---

## 9. 实施路线与验证

### 9.1 分阶段实现

1. **阶段 A：离线评分替换**
   - `shapelet_scoring.py` 增加 `param_magnitude`、`activation_hist`；
   - 在 PEMS-SF / SleepEDF 上比较 `sax_freq`、`sax_ig`、`param_magnitude`、`activation_hist` 与旧全量 `std` 的排序相关性（Spearman/Kendall）和剪枝后线性探针精度；
   - 记录每客户端本地挖矿耗时、上传字节数和峰值显存。
2. **阶段 B：联邦收集协议**
   - 实现 `ClientPruneWorker` 本地统计 + payload 序列化；
   - 服务端聚合器 + `collect_only` 模式；
   - 单元测试：合成 3 个客户端后，聚合后的均值/方差/直方图与集中式统计一致（误差小于数值容差）。
3. **阶段 C：全局尺度负载均衡 Knapsack**
   - 在 `plan_shapelet_knapsack` 中加入 `λ_load`、`s_L*`、`min/max share` 和分支负载均衡；
   - 在 PEMS-SF（D=963，EU 主导）和 SleepEDF（T=3000 长尺度）上验证负载份额约束与预算误差。
4. **阶段 D：联邦在线应用**
   - `FedCSL_All.py` 接入全局控制按钮与状态机；
   - 服务端广播 plan，客户端物理裁剪并重置优化器；
   - 支持 `freeze_probe` / `finetune` / 回滚。

### 9.2 必须验证的测试点

- **零行为变化**：`enabled=false` 时现有训练日志和 checkpoint 完全一致。
- **隐私边界**：客户端 payload 中不含原始时序/标签；只包含计数、直方图和统计量。
- **结构一致性**：所有客户端和服务端使用同一个 `plan_id`，裁剪后 `shapelets_size_and_len`、`mix_branch_counts`、`linear`/`ln*`/`projector` 维度严格一致。
- **预算与负载约束**：`abs_budget_error`、`min_slots_per_scale`、`share_L ∈ [s_min, s_max]` 全部满足；否则重跑受限 DP。
- **非 IID 稳定性**：不同客户端样本量差异下，按 `n_k` 加权聚合结果稳定；更换客户端抽样 seed 排序相关性高。
- **SleepEDF 多轮评估**：在 20/50/100/200 轮分别 `collect_only`，确认分布和排序随收敛稳定后再在 200 轮 `apply_once`。

### 9.3 推荐的首个实验配置

```yaml
federated_pruning:
  enabled: true
  mode: collect_only
  collect_rounds: [20, 50, 100, 200]
  scoring:
    method: sax_freq
  upload:
    kind: histogram
    bins: 8
  scale_load_balance:
    enabled: true
    metric: compute
    target: uniform
    min_share: 0.05
    max_share: 0.25
    branch_load_balance: true
```

先在 20/50/100/200 轮观察 `sax_freq` 全局分布是否稳定；确认后再切换 `mode: apply_once`、`apply_round: 200`，做 `prune_rate=0.5` 的首轮剪枝，并和 `param_magnitude`、`activation_hist`、旧 `std` 做对照。
