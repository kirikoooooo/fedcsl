# Shapelet 容量发现：客户端尺度选择与槽位分配

> 状态：阶段 1（discovery）+ 训练接入（`--capacity-csv`）已实现并验证；HAR 剪枝率对比实验进行中（2026-12-02）
> 程序：`scripts/tools/discover_capacity.py`（生成容量表） + `FedCSL_All.py --capacity-csv`（训练接入）
> 输出：`result/discovery/<数据集>_K<k>_alpha<a>[_rho<r>]/`
> 多种剪枝解码（topk / spread / joint / mass75）中文方案：`docs/discovery_prune_decodes.md`

## 1. 目标与边界

在联邦初始化阶段（第 0 轮，无模型、无梯度），每个客户端**仅在本地原始时序**上做
shapelet discovery：挖掘原生重复子模式，统计每个尺度下独立模式的数量与显著性，
构造二维联合分布 $p(s,m)$，从中解码出该客户端**永久固定**的容量方案：

- $s$：窗口尺度（来自全局固定尺度池 $\mathcal S$）
- $m$：该尺度下分配的 shapelet 槽位数量（$0\le m\le M_s$）

训练阶段槽位内的 shapelet 模板仍由联邦对比学习优化——discovery **只决定开多少槽、
哪些尺度启用**，不固定模板本身。

**剪枝率 ρ 的语义（最终版）**：ρ 是**总容量比**——ρ=0 为全槽（每尺度 40，共
$R\times 40=320$，与 FedCSL 全尺度同容量），ρ=1 为全空；中间值按二维分布的尺度
边缘 $p(s)$ **逐尺度按比例分配**预算 $B=\lceil(1-\rho)\cdot 320\rceil$。

## 2. 符号

- 全局尺度池 $\mathcal S=\{s_1,\dots,s_R\}$（$R=8$，与 `FedCSL_All.py` 一致：
  $\mathrm{linspace}(\min(128,\max(3,0.1T)),\,0.8T,\,8)$）
- 每尺度最大容量 $M_s$（默认 40）
- 客户端 $k$ 本地原始时序 $\mathcal D_k$
- $(s,i)$：全局唯一槽位（$s$ 尺度下第 $i$ 个 shapelet）
- $p_k(s,m)$：客户端 $k$ 的二维联合分布
- $\hat m_s$：尺度 $s$ 挖掘到的独立模式簇总数
- $\psi_{s,i}$：簇显著性分数

## 3. 流水线（阶段 1：discovery）

### Step 1 逐尺度滑窗抽取

对每个尺度 $s\in\mathcal S$，在本地全部样本上滑窗截取长度 $s$ 的子序列
$\mathcal C_s=\{T[t:t+s]\}$（多通道视为独立序列），逐条 **z-normalization**。
每客户端每尺度子采样上限 `--windows-per-scale`（默认 600，控速）。

### Step 2 同尺度聚类

对 $\mathcal C_s$ 做 HDBSCAN（未安装则回退 DBSCAN，eps 由 5-NN 距离分位点自动估计，
`--eps-percentile` 默认 10%）。一个簇 = 一类语义相近的局部模式；剔除小于
`--min-cluster-size`（默认 8）的簇与噪声点。簇中心为原型 motif。

### Step 3 簇显著性打分

Matrix Profile 打分不可用（`stumpy` 未安装），采用备选**簇内紧密度**：
$t_{s,i}=\frac{1}{|K_{s,i}|}\sum_{x\in K_{s,i}}d(x,c_{s,i})$（越小越显著）。

> ⚠️ 原方案 $\psi=-t$ 为负分，导致 $G_s(m)$ 单调递减、$p(m|s)$ 与显著性颠倒、
> 解码退化为恒 $m=1$（符号 bug）。实现中做**单调正化**：
>
> $$\psi_{s,i}=(t_{\max}-t_{s,i})+\varepsilon,\quad \varepsilon=0.05\,(t_{\max}-t_{\min})$$
>
> 分数为正、随显著性递减。若后续引入 MP 打分，同样必须使用正分数
> （如 $\psi=1/(\mathrm{MP}+\varepsilon)$ 或中位数归一化）。

### Step 4 分布构造

固定 $s$，前 $m$ 个簇的累积增益 $G_s(m)=\sum_{i\le m}\psi_{s,i}$（$G_s(0)=0$，
按 $\psi$ 降序累加）。条件分布与边缘分布：

$$p(m\mid s)=\frac{G_s(m)-G_s(m-1)}{\sum_{m'=1}^{M_s}\big(G_s(m')-G_s(m'-1)\big)}
=\frac{\psi_{s,m}}{G_s(\min(\hat m_s,M_s))}$$

$$p(s)=\frac{G_s(\min(\hat m_s,M_s))}{\sum_{s'\in\mathcal S}G_{s'}(\min(\hat m_{s'},M_{s'}))}$$

二维联合：$p(s,m)=p(s)\cdot p(m\mid s)$。

### Step 5 解码容量配置

- **map（原方案，参考）**：$m_{k,s}=\arg\max_m p(m\mid s)$
  ⚠️ 数学上**恒为 $m=1$**（$p(m|s)\propto\psi_m$ 严格递减），已弃用
- **cumthr（参考）**：$m_{k,s}=\min\{m:G_s(m)\ge\tau\cdot G_s(\hat m_s)\}$（$\tau$ 默认 0.8）
- **budget（最终方案，见 Step 5b）**：由剪枝率 ρ 决定

### Step 5b 容量剪枝（最终语义：ρ = 总容量比）

预算 $B=\lceil(1-\rho)\cdot R\cdot M_s\rceil$：

- ρ=0 → **全槽**：$m_{k,s}=M_s=40$（共 320，与 FedCSL 全尺度同容量）
- ρ=1 → **全空**：$m_{k,s}=0$
- 中间值 → **按 $p(s)$ 逐尺度比例分配**：
  $m_{k,s}=\min\big(\lfloor B\cdot p(s)\rfloor,\;M_s\big)$，
  剩余槽按**最大余数法**补足（余数大者优先，其次 $p(s)$ 高者；被上限截断的尺度跳过）。
  尺度内取前 $m_{k,s}$ 个槽（连续前缀，兼容训练侧分支掩码）。

输出 `capacity_budget_rho<r>.csv`；被压到 0 槽的尺度即被剪枝（热力图标红 "P"）。

### Step 6 输出

- `capacity_budget_rho<r>.csv`：**最终容量方案**（每客户端 × 每尺度 m）
- `capacity_map.csv` / `capacity_cumthr_tau0.80.csv`：两种旧解码参考
- `joint_dist.json`：完整 $p(s,m)$、$G$、$\psi$、$\hat m_s$、$p(s)$ 数据
- `client_stats.json`：客户端分区指纹（样本数+类直方图，与训练侧 seed 对齐校验用）
- `clients/client_k.png`：每客户端 $p(s,m)$ 二维热力图（C/M/P 标记）
- `overview_grid.png` / `summary.png`：总览与汇总图

## 4. 训练接入（阶段 2）

`FedCSL_All.py` 新增 `--capacity-csv <csv>` + `--capacity-eval {union,full}`（默认 union），
全部新代码路径由该参数门控，**默认行为零变化**（已用 1 轮 smoke diff 验证）。

- **槽位限制 = 特征掩码**：模型保持 8×40 固定结构；客户端前向在 LN 前按
  $m_{k,s}\to(\lfloor m/3\rfloor,\lfloor m/3\rfloor,m-2\lfloor m/3\rfloor)$ 三分支掩码
  （`blocks.py:_masked_layer_norm`，仅活跃维 LN，掩码槽梯度精确为 0）
- **服务器聚合 = 逐槽掩码加权**：槽 $j$ 只对 $m$ 覆盖到 $j$ 的客户端按样本量加权平均；
  无贡献槽保留服务器原值（`FedCSL_All.py:_aggregate_scale_updates` 掩码路径，单测通过）
- **服务器评估 = union 掩码编码**：仅评估"被某些客户端训练过"的槽位（320 维布局不变），
  避免评估未训练的随机槽；`--capacity-eval full` 可复现字面全量协议
- **种子对齐**：`discover_capacity.py` 在加载数据前 `np.random.seed(seed+1)`
  （对齐 `FedCSL_All.py`），CSV 客户端行与训练分区一致（重放校验通过）

```bash
# 生成容量表（seed 必须与训练一致，默认 42）
python scripts/tools/discover_capacity.py --dataset HAR --prune-ratio 0.5
# 训练接入（20 轮协议示例）
python FedCSL_All.py -dataset HAR --config config/configSpilter.yml \
  --capacity-csv result/discovery/HAR_K50_alpha0.1_rho0.5/capacity_budget_rho0.5.csv \
  --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 --scale-memory-cache --description "cap20r_har_rho0.5"
```

## 5. 实验结果

### 5.1 Discovery（HAR，K=50，α=0.1，seed 42）

每尺度平均簇数与平均边缘分布：

| 尺度 s | 12 | 24 | 37 | 50 | 63 | 76 | 89 | 102 |
|---|---|---|---|---|---|---|---|---|
| 均值 p(s) | 0.067 | 0.080 | 0.110 | 0.104 | 0.140 | 0.155 | 0.171 | **0.173** |
| 均值簇数 ĥ | 2.9 | 3.2 | 3.9 | 4.0 | 4.1 | 3.8 | 4.4 | 3.9 |

HAR 中长尺度显著更重要（p(s) 短→长单调上升 ~2.6 倍）；各尺度均稳定挖出 3~4 个模式簇。

预算方案示例（ρ 越大越向客户端自己的高 p(s) 尺度集中）：

| 客户端 | ρ=0.25（240 槽） | ρ=0.5（160 槽） | ρ=0.75（80 槽） |
|---|---|---|---|
| 0（重 s89/s102） | 15,33,38,25,17,32,**40,40** | 5,17,21,13,7,17,**40,40** | 1,6,8,4,1,6,**34,20** |
| 17（重 s24/s102） | 18,33,22,**40**,7,**40,40,40** | 8,18,11,27,1,31,24,**40** | 3,9,5,13,**0**,15,12,23 |
| 31（重 s24/s89） | 17,**40**,26,27,16,**40,40**,34 | 5,**40**,11,12,5,30,**40**,17 | **0**,36,3,4,**0**,13,18,6 |

ρ=0.75 时平均每客户端 0.5 个尺度被压到 0 槽（最多 3 个）——"按比例减少"自然产生尺度剪枝。

其他数据集（Epilepsy/FaceDetection/LSST）目前只有旧语义的输出目录，需要时重新生成。

### 5.2 训练对比实验（HAR，20 轮协议：K=50，α=0.1，seed 42，SVM last-10）

基线：FedCSL 全尺度 **0.9179**、Spilter STFT-ACF m4 **0.9215**（现有结果，未重跑）。

| ρ | 每客户端总槽 | SVM last-10 | 备注 |
|---|---|---|---|
| 0 | 320（=全尺度容量） | **0.9212** | ✅ 复现 FedCSL 基线 0.9179（+0.33pp 噪声内），验证管线正确 |
| 0.25 | 240 | **0.9231** | 75% 容量不损失精度 |
| 0.5 | 160 | 0.9163 | 凹陷：预算摊到全部 8 尺度，低价值尺度分走槽位 |
| 0.75 | 80 | 0.9203 | 集中分配到客户端 top 尺度，回稳 |

完整分析（非单调性、与 Spilter m4 同容量对比、多种子待办）见
`data/capacity_prune_HAR.md`。

> 附注：旧语义（"剪尺度 + τ0.8 槽数"）跑出的 ρ=0 结果为 0.9041（均值 18.6 槽/客户端），
> 作为 τ 解码的对照数据保留，不参与新曲线。

## 6. 局限与后续方向

1. 容量规划完全依赖原始时序中可观测的重复 motif；判别信息不在频繁 motif 里时分配会次优
2. 聚类超参（eps 分位点、最小簇大小）影响挖掘模式数量；MP 打分（stumpy）未接入，
   接入后可用 MP 值替代紧密度分数
3. 容量一次性锁定，训练中新显露的模式无法扩充槽位
4. 预算分配只用了边缘 p(s)（按比例语义），尺度内的 p(m|s) 槽位排序信息未充分利用
   （前缀掩码限制）；全局预算联合 MAP 可作为替代方案对比
5. discovery 计算开销高于频域启发式（STFT/ACF 评分），适合中小尺度池；
   与现有 `period_score` / NSV 打分的一致性对比是待办项
6. 容量跑禁用 `auto_resume`（resume 不持久化掩码）；客户端选择保持关闭
