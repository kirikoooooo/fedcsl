# 方案选型说明
选用经典、熟知的 **Fast Shapelets（Rakthanmanon & Keogh, SDM 2013）** 作为 discovery 子模块：
- 成熟、被大量shapelet工作对比；基于S\(\mathcal A\)X符号化+随机投影筛选候选，速度快；
- 评价指标是**信息增益 IG**，天然适合衡量子序列 $\((pos,l)\)$ 的判别能力；
- 非常适配你需求：**在一小撮采样样本上跑、可控疏密度、输出【推荐长度+推荐起始位置】**，用来初始化多尺度 Learning Shapelets（LS，Grabocka KDD2014原版多尺度LS框架）。

> 核心范式一句话：
> **小样本上用 Fast Shapelets 做预discovery，由一个稀疏控制超参 $\boldsymbol{\rho}$ 控制候选池疏密度；输出一组优选的（长度$l$，起始位置$pos$）锚点；再以这些锚点为中心，定义、初始化多尺度可学习shapelet，送入梯度优化。**
> （discovery 只做**位置/长度空间的先验选址**，不替代LS的梯度学习；LS负责微调波形）

---

# 整体Pipeline（4阶段）
1. **采样子集（小撮样本）**：从本地训练集随机分层采样 $D_{small}$（按类别分层，保证类别分布对齐，远小于全集）
2. **Fast Shapelets Discovery + 疏密度控制 $\boldsymbol{\rho}$**：在 $D_{small}$ 上跑FS，输出候选子序列，用 $\rho$ 过滤，得到**优选锚点集合 $\mathcal \(\mathcal A\) = \{(l_1,pos_1), (l_2,pos_2),...\}$**
3. **基于锚点定义多尺度Learning Shapelets**：每个锚点对应一个可学习shapelet，在锚点附近初始化；不同$l$自然形成多尺度分支
4. **主训练：多尺度LS梯度优化**，后续可接上你之前联邦筛选逻辑

## 1）阶段1：小样本分层采样
输入全集 $D$，分层采样（保证每一类都有代表）得到 $D_{small}$，$|D_{small}| \ll |D|$。
> 假设总训练样本N，取采样比例 $\alpha$，$D_{small} \sim \alpha N$；$\alpha$ 是独立于疏密度 $\rho$ 的参数，控制discovery本身的计算量。

## 2）阶段2：Fast Shapelets 在 $D_{small}$ 上挖掘 + 疏密度参数 $\boldsymbol{\rho}$（重点）
### Fast Shapelets 原生流程回顾（适配小样本）
- 遍历候选长度集合 $L_{cand} = \{l_{min},...,l_{max}\}$；
- 对每个长度$l$：把时序子序列转S\(\mathcal A\)X符号串；随机投影哈希，快速估计每个候选子序列的**信息增益IG**；
- 按IG降序，得到该长度下所有候选 $\((pos,l)\)$ 的打分 $\text{IG}\((pos,l)\)$。

### 疏密度控制参数 $\boldsymbol{\rho} \in [0,1]$（你要的单一控制参数）
定义：**保留IG分位数大于 $\rho$ 的候选**，同时做非极大抑制（NMS）去空间重叠：
$$
\mathcal C_l = \big\{ \((pos,l)\) \mid \text{IG}\((pos,l)\) \ge \text{Quantile}(\text{IG}_l, \rho) \big\}
$$
- $\boldsymbol{\rho \to 1}$：极稀疏，只保留每个长度下top高IG少数位置；得到很少的锚点，LS参数少、通信开销低；
- $\boldsymbol{\rho \to 0}$：稠密，保留大量候选位置，LS候选多、表达能力强，但开销上升；
- 额外NMS：同一长度下，两个候选起始位置距离小于窗口一半，则只保留IG更高那一个，避免锚点扎堆。

> 输出：锚点集合 $\mathcal \(\mathcal A\)$，每个元素是 $(l, pos, \text{IGscore})$，代表：**在这个长度$l$、这个位置pos，原始时序天然存在判别模式，适合在这里放一个可学习shapelet**。

> ✅ 这一步的discovery不是为了拿固定子序列当特征；**discovery是选址器，告诉多尺度LS：哪些尺度+位置值得分配可学习参数**。

## 3）阶段3：基于锚点定义多尺度 Learning Shapelets（融合点）
原版多尺度LS是预先人工指定一组长度 $L$，每个长度下随机初始化K个shapelet；
**我们改成由锚点驱动的定义方式：**

对每一个锚点 $a=(l_a, pos_a, \text{IG}_a)\in \mathcal \(\mathcal A\)$：
1. 开辟一个**尺度分支 $r$，对应长度 $l_a$**；
2. 初始化可学习shapelet $\boldsymbol s_{a}\in \mathbb R^{l_a}$：**不是纯随机初始化**，取原始时序在 $pos_a$ 处的子序列作为初始值，再加微小高斯噪声；
3. （可选）IG作为初始权重：$\boldsymbol w_a \propto \text{IG}_a$，前向距离特征时加权，或者作为梯度权重。

最终模型参数集合：
$$
\mathcal S_{\text{learnable}} = \big\{\boldsymbol s_a \mid a\in \mathcal \(\mathcal A\)\big\}
$$
- 天然多尺度：锚点自带不同 $l_a$，短锚点抓尖峰突变，长锚点抓趋势、周期；
- 没有无效尺度分支：FS+$\rho$已经筛掉了在当前数据上IG很低的长度；
- 可解释：每个可学习shapelet都有一个“溯源位置”，来自discovery挖到的判别子序列。

> 对比原版多尺度LS：原版是固定长度+随机初始化；你这个是**数据驱动选址+热启动初始化**。

## 4）阶段4：多尺度LS前向与损失（标准LS距离损失）
对输入时序 $x\in \mathbb R^T$：
对每个可学习shapelet $\boldsymbol s_a$（长度 $l_a$），计算滑动最小距离：
$$
d(x,\boldsymbol s_a) = \min_{t} \| x_{t:t+l_a} - \boldsymbol s_a \|_2
$$
把所有尺度的距离 $\{d_a\}$ 拼接成shapelet变换特征，送入分类头（MLP/线性层）；
损失：分类交叉熵 $\mathcal L_{cls}$，可以加shapelet平滑正则：
$$
\mathcal L = \mathcal L_{cls} + \lambda \sum_{a} \|\nabla \boldsymbol s_a\|_2^2
$$
反向传播**只更新 $\boldsymbol s_a$ 的波形**，不改动锚点 $(l_a,pos_a)$ 的选址（选址是discovery阶段一次性得到的先验）。

---

# 两种变体（看你希望discovery是一次性还是动态）
### 变体\(\mathcal A\)（推荐，适合联邦）：Discovery只做一次，固定锚点，全程LS训练
- 客户端一开始，采样一小撮数据跑FS+$\rho$，得到锚点；
- 后续所有联邦轮次：只优化这些锚点对应的可学习shapelet波形；
- 优点：稳定、开销低；$\rho$ 全局控制模型疏密度；
- 缺点：锚点是静态先验，不能跟踪分布漂移。

### 变体B（动态）：每几轮联邦，重新采样 $D_{small}$，重跑FS更新锚点
- 周期性重新discovery，淘汰低IG锚点、新增新的高IG位置；
- 优点：适配Non-IID、时序分布漂移；
- 缺点：每轮引入额外FS计算，适合异构性强的联邦时序。

---

# 创新点（写related work/contribution）
1. **范式融合：Fast Shapelets（discovery）作为选址先验，引导多尺度Learning Shapelets**；传统两条路线割裂：discovery拿固定子序列，LS随机初始化+固定人工尺度；我们用discovery解决LS最头疼的超参：**长度集合、shapelet放置位置**。
2. **单一疏密度控制参数 $\boldsymbol{\rho}$**：统一控制多尺度shapelet池的稀疏程度，不用单独调每个长度下shapelet数量；$\rho$ 直接平衡模型容量、通信量、推理开销（联邦场景非常友好）。
3. **小样本discovery**：不需要在全量数据上枚举子序列，仅用少量分层采样样本，大幅降低discovery开销，适配客户端算力有限的联邦场景。
4. **热启动初始化**：学到的shapelet从天然判别子序列附近起步，相比纯随机初始化，收敛更快、更容易学到有意义的波形，而不是噪声。

> Related Work一句话：
> Different from vanilla multi-scale learning shapelets with manually predefined lengths and random initialization, we leverage Fast Shapelets on a small stratified sample to discover discriminative (length, position) anchors, and introduce a single sparsity control parameter $\rho$ to regulate the density of anchors. The anchors are then used to define and initialize learnable shapelets across multiple scales, where gradient descent only optimizes the waveform of shapelets.

---

# 消融实验设计（很关键）
你可以设计4组ablation，验证每个模块价值：
1. Vanilla MS-LS：人工指定长度、随机初始化（基线）
2. FS-init：FS选长度+位置，但是**随机初始化**shapelet（验证选址的价值）
3. FS-anchor + warm-init（你的完整方法）：FS选址+原始子序列热启动
4. 不同 $\rho$ 扫描：$\rho=\{0.2,0.5,0.8\}$，看精度、参数量、通信量的tradeoff

# 边界区分（避免审稿人质疑）
- Fast Shapelets 在这里 ≠ 最终特征：FS输出的只是**锚点坐标**，原始子序列只用来初始化，不固定；
- 真正参与分类、可微更新的是 **Learning Shapelets**；
- $\rho$ 控制的是**候选锚点的疏密度**，不是LS本身的梯度dropout/门控；属于**结构层面的先验稀疏**，不是可微软稀疏。

---

# 和你前面SyDE-Net、FedLS-Discover的衔接
- 这个模块输出的 $\mathcal S_{\text{learnable}}$，就是你之前方案里的多长度可学习shapelet池；
- 后续可以再接Rank-JIG协同打分，从这批学到shapelet里筛选协同组合上传；
- 整条故事链：
  Fast Shapelets（小样本选址+$\rho$控稀疏）→ 多尺度LS学习波形 → Rank-JIG协同discovery筛选上传子集 → 联邦聚合。

如果你想要，我可以：
1. 写这个方案的伪代码；
2. 或者画Mermaid架构图；
3. 或者设计这个方案的BibTeX baseline对比表。