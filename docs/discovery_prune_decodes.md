# Discovery 容量剪枝解码方案（中文）

- **日期**：2026-12-07（2026-12-09 补全「边缘分布如何得到」）
- **用途**：记录 (1) discovery 如何从本地时序得到 `p(s)` / `p(m|s)`；(2) 之后如何把分布解成容量表。
- **代码**：
  - 分布与解码：`scripts/tools/discover_capacity.py`（`build_distributions`、`decode_*`）
  - 挖掘方法：`scripts/tools/benchmark_discovery_methods.py`（`method_sax` / `method_matrix_profile` / `method_dbscan` …）
  - 批量导出：`scripts/tools/export_discovery_plans.py`
- **相关**：早期总览见 `docs/shapelet_capacity_discovery.md`；筛选实验见 `docs/discover_prune_rank_20r1p.md`

---

## 0. Discovery → 边缘分布（方法流程 + 实现）

整条链路分两段，**剪枝解码只吃第二段的输出**：

```text
本地时序 D_k
  → [A 挖掘] 每个尺度 s 得到若干 motif 簇及其正分数 psi
  → [B 分布] 由 psi 构造 G_s、p(m|s)、边缘 p(s)、联合 p(s,m)
  → [C 解码] spread / topk / joint / mass75 → 容量向量 m_s（见 §3）
```

当前筛选实验用的是 **SAX 挖掘（A）+ 统一分布公式（B）+ ρ 剪枝解码（C）**。

### 0.1 共同设置（与训练对齐）

| 项 | 取值 / 规则 |
| --- | --- |
| 尺度池 `S` | `R = 8`，与 `FedCSL_All.py` 一致：`linspace(min(128, max(3, 0.1T)), 0.8T, 8)` |
| 每尺度上限 | `M_s = 40`；全槽 `R × M_s = 320` |
| 客户端分区 | Dirichlet α（筛选用 0.1），`np.random.seed(seed+1)` 与训练一致 |
| 窗上限 | 每客户端每尺度最多 `--windows-per-scale`（默认 600）条 z-norm 子序列 |
| 多通道 | 各通道当作独立单通道序列滑窗，再拼成矩阵 `W` |

实现：`discover_capacity.build_scale_pool` / `extract_windows`；导出侧用带标签的 `extract_windows_labels`（无标签 SAX 仍可跑，标签留给 `sax_ig`）。

### 0.2 步骤 A：逐尺度挖掘 motif（得到 psi）

对每个客户端 `k`、每个尺度 `s`：

1. 在本地样本上滑窗截取长度 `s` 的子序列，逐条 z-normalization，得到 `W ∈ R^{N×s}`（N 可子采样）。
2. 调用某一种 discovery 方法，统一接口返回列表  
   `[(proto, score, size), ...]`，**按 score 降序**。  
   导出时把三元组改写成 `(idx, proto, psi, size)` 喂给 `build_distributions`。
3. **分数必须为正**。若某方法可能出现非正分，`export_discovery_plans.py` 会做平移：`psi ← psi - min(psi) + 1e-6`，保证后面累积增益单调。

| method | 怎么挖簇 | 分数 `psi` 含义 | 代码 |
| --- | --- | --- | --- |
| **sax**（当前主用） | SAX 离散化 → 高频词 → 同词窗口为一簇 | 词频 `freq(word)` | `method_sax` |
| matrix_profile | 窗口两两距离取最近非自匹配 → top motif → 1-NN 成簇 | `1 / (MP + eps)` | `method_matrix_profile` |
| dbscan | HDBSCAN/DBSCAN 聚类 | 簇内紧密度正化：`psi = (t_max - t) + eps` | `method_dbscan` + `score_clusters` |
| kmeans | TimeSeriesKMeans | 同上紧密度正化 | `method_kmeans` |
| sax_ig / sax_ig_dist | SAX 候选 + 类别信息增益（需标签） | IG | `method_sax_ig*` |

**SAX 细节（筛选用）**：

1. 分段数 `n_seg = min(16, max(1, s // 2))`，字母表默认 4（`SymbolicAggregateApproximation`）。
2. 每个窗口变成 SAX 词（整数码元组）；统计词频，取 top-k 高频词（`k ≈ min(40, N / min_cluster_size)`）。
3. 同词窗口聚成一簇；原型 = 成员均值；`psi = 该词出现次数`。
4. 成员数 `< 2` 的词丢弃。

含义：某尺度上「可重复的局部模式」越多、越常出现 → 该尺度总显著性越高 → 边缘 `p(s)` 越大。

### 0.3 步骤 B：由 psi 构造分布（统一公式）

实现：`discover_capacity.build_distributions(scale_results, scale_pool, max_cap)`。  
**与用哪种挖掘无关**——只要每个尺度给出降序的正 `psi` 列表。

对固定尺度 `s`，取前至多 `M_s` 个簇的分数 `psi_{s,1} ≥ psi_{s,2} ≥ …`：

1. 累积增益：`G_s(0) = 0`，`G_s(m) = psi_{s,1} + … + psi_{s,m}`；记 `G_s_total = G_s(min(ĥ_s, M_s))`，`ĥ_s` 为挖到的簇数。
2. 条件分布（尺度内槽位重要性）：

```text
p(m | s) = psi_{s,m} / G_s_total    （m = 1..min(ĥ_s, M_s)；其余为 0）
```

3. **尺度边缘分布**（剪枝解码主要用这个）：

```text
p(s) = G_s_total / Σ_{s' ∈ S} G_{s'_total}
```

即：某尺度的边缘质量 = 该尺度全部（截断到 `M_s`）motif 显著性之和，再在 8 个尺度上归一化。
4. 联合：`p(s, m) = p(s) · p(m | s)`（热力图 / `joint_dist.json` 用；spread/topk/mass 主要吃 `p(s)`，joint 还用 cumthr 吃 `G`）。

若所有尺度 `G_total = 0`（挖空），则 `p(s) = 0`；解码侧会兜底避免「全空客户端」。

### 0.4 和剪枝的衔接

- `p(s)` → spread / topk / mass75 的尺度权重或排序键  
- `G_s` + `p(s)` → joint（`w_s = p(s) × cumthr_m(s; τ)`）  
- 具体 ρ / K 解码见下文 §3；**不改变**上面的 `p(s)` 定义

### 0.5 产物落盘

```text
result/discovery_plans/<Dataset>_K10_alpha0.1/
  sax/spread_r50.csv          # 解码后的容量表（训练读这个）
  sax/joint_r50.csv
  ...
  manifest.json               # 方法、decode、sha1、mine 耗时
```

单次交互式 discovery（旧入口）还会写 `joint_dist.json`（含每尺度 `p_s`、`psi`、`gain`）。

---

## 1. 共同前提（解码侧）

- 尺度池 `S`，默认 `R = 8`；每尺度上限 `M_s = 40`；全槽总容量 `R × M_s = 320`。
- Discovery（§0）先得到每客户端的边缘 `p(s)`、条件 `p(m|s)`（以及显著性累积等）。
- 解码输出：每客户端一个长度 `R` 的整数向量 `m_s ∈ {0, …, M_s}`；写入 CSV，训练侧 `--capacity-csv` + `--capacity-eval union`。
- **剪枝率 ρ**（仅用于带 `rXX` 的方案）：ρ = **总容量剪掉比例**。
  - ρ = 0 → 预算 `B = 320`（全槽）
  - ρ = 1 → 预算 `B = 0`（全空）
  - 中间：`B = ceil((1 − ρ) · R · M_s)`
  - 文件名 `*_rXX` 表示 `ρ = XX/100`（例如 `r50` → ρ = 0.5 → 保留约一半总槽）

`topk_kK` **不使用 ρ**，容量由 `K × M_s` 决定（与 ACF-STFT `local_top_m` 对齐）。

## 2. 方案一览

| 文件名 | 类型 | 参数 | 一句话 |
| --- | --- | --- | --- |
| `spread_rXX` | spread | ρ = XX/100 | 总预算按 `p(s)` **比例摊开**到各尺度 |
| `topk_kK` | topk | K | 按 `p(s)` 取 **top-K 尺度**，每尺度满槽 `M_s`，其余为 0 |
| `joint_rXX` | joint | ρ；τ = 0.8 | 权重 = `p(s) × cumthr_m(s; τ)`，再归一化到预算 `B` |
| `mass75_rXX` | mass | ρ；keep_mass = 0.75 | 先按 `p(s)` 累积到 0.75 **筛尺度**，再在保留集上按 `p(s)` 分预算 |

`export_discovery_plans.py` 里当前预置的 ρ / K：

- spread：`r00`, `r25`, `r50`, `r75`, `r875`
- topk：`k1`, `k2`, `k4`
- joint：`r50`, `r75`, `r875`
- mass75：`r50`, `r75`（前缀 `mass75` 固定 keep_mass = 0.75）

本次 UEA 排名筛选实际用的 SAX 臂：`topk_k2`、`topk_k4`、`spread_r50`、`joint_r50`、`mass75_r50`（外加 `mp/topk_k4`）。

## 3. 各方案细节

### 3.1 `spread`（`decode_budget_capacity`）

语义：**只看尺度边缘**，把预算 `B` 按 `p(s)` 最大余数法分到各尺度，单尺度不超过 `M_s`。

1. `B = ceil((1 − ρ) · R · M_s)`
2. 配额 `q_s = B · p(s) / Σp`
3. `m_s = min(floor(q_s), M_s)`，余数大者优先补 1，直至凑满 `B`（被上限截断的尺度跳过）
4. `m_s = 0` 的尺度视为被剪掉

特点：分布平 → 各尺度都有一点槽；分布尖 → 槽集中在少数尺度。ρ 越大，总槽越少。

### 3.2 `topk`（`decode_topk`）

语义：**硬选尺度**，与 Spilter `local_top_m` 同容量结构。

1. 按 `p(s)`（并列时看 `ĥ`、总增益）降序取前 `K` 个尺度
2. 选中尺度 `m_s = M_s`，其余 `m_s = 0`
3. 总槽 = `K × M_s`（如 k2 → 80，k4 → 160），**与 ρ 无关**

特点：最激进的尺度选择；实现上常比 spread / joint / mass 更稳（Rank1 RacketSports 上 topk2 最优）。

### 3.3 `joint`（`decode_joint_budget`）

语义：**尺度间 + 尺度内** 一起决定权重。

1. 先对每个尺度做 cumthr：`cumthr_m(s) = min{ m : G_s(m) ≥ τ · G_s(m̂_s) }`（默认 τ = 0.8），表示「解释 τ 显著性需要几个槽」
2. 权重 `w_s = p(s) · cumthr_m(s)`
3. 用与 spread 相同的预算 `B`（由 ρ）和最大余数法把 `B` 分到各尺度

特点：既偏好高 `p(s)` 的尺度，也给「需要更多 motif 才能解释」的尺度更多槽。ρ 语义与 spread 相同。

### 3.4 `mass75`（`decode_mass_prune`）

语义：**先按质量筛尺度，再分预算**。

1. 预算 `B` 仍由 ρ 决定
2. 按 `p(s)` 从高到低累加，直到累积质量 ≥ `keep_mass`（固定 0.75）；未进保留集的尺度权重置 0
3. 仅在保留集上按 `p(s)` 最大余数分配 `B`

特点：分布越尖 → 保留尺度越少（向 topk 收缩）；越平 → 保留越多。ρ 仍控制总槽数，`75` 控制「进门」的质量阈值。

## 4. 导出路径与接入

批量导出（多种 discovery × 多种 decode）：

```bash
python scripts/tools/export_discovery_plans.py --dataset RacketSports --num-clients 10 --alphas 0.1
```

产物目录：

```text
result/discovery_plans/<Dataset>_K10_alpha0.1/<discovery>/<decode>.csv
# 例：.../sax/spread_r50.csv、.../sax/topk_k2.csv、.../matrix_profile/topk_k4.csv
```

CSV 行 = 客户端，列 = `s0 .. s{R-1}` 槽位数。训练：

```bash
python FedCSL_All.py -dataset <D> --config <tuned_or_spilter.yml> \
  --capacity-csv result/discovery_plans/.../sax/topk_k2.csv \
  --capacity-eval union --num-client 10 --num-rounds 20 --seed 42 ...
```

要求：`algo=spilter`（或等价）、`dist_measure=mix`；分区种子与导出一致（加载前 `np.random.seed(seed+1)`）。

## 5. 命名约定（实验 method_id）

筛选实验里方法名是 `{discovery}_{prune}`：

| method_id | discovery | decode 文件 |
| --- | --- | --- |
| `sax_topk2` | sax | `topk_k2.csv` |
| `sax_topk4` | sax | `topk_k4.csv` |
| `sax_spread_r50` | sax | `spread_r50.csv` |
| `sax_joint_r50` | sax | `joint_r50.csv` |
| `sax_mass75_r50` | sax | `mass75_r50.csv` |
| `mp_topk4` | matrix_profile | `topk_k4.csv` |

对照（非 capacity CSV）：`fedcsl_full`、`acfstft_topm4`、`lengthig_topm4`。

## 6. 实现入口速查

| 内容 | 位置 |
| --- | --- |
| 滑窗 / 尺度池 | `discover_capacity.py`：`build_scale_pool`、`extract_windows` |
| SAX / MP / DBSCAN 挖掘 → psi | `benchmark_discovery_methods.py`：`method_sax` 等；`METHODS` |
| psi → `p(s)` / `p(m\|s)` / 联合 | `discover_capacity.py`：`build_distributions`（见 §0.3） |
| ρ / topk / joint / mass 解码 | `discover_capacity.py`：`decode_budget_capacity` / `decode_topk` / `decode_joint_budget` / `decode_mass_prune` |
| 批量导出 CSV | `export_discovery_plans.py`：`export_one`、`DECODES` |
| 排名筛选用哪些臂 | `scripts/run_discover_prune_rank_20r1p.py`：`PHASE_A_METHODS` |
| 早期总览（含 HAR 实验数字） | `docs/shapelet_capacity_discovery.md` |
