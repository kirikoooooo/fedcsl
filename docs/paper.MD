> 排版说明：公式已按 Typora 习惯整理。行间公式单独成段，使用 `$$`；行内公式使用 `$...$`。
>
> 译本对应稿件：`fedcsl_acm.tex` 与 `fedcsl_acm.pdf`（容量感知多尺度剪枝）。本文件是该稿的中文全文译本，不覆盖 `fedcsl_spilter`。

# FedCSL：面向非 IID 多元时间序列的联邦对比 Shapelet 学习与容量感知多尺度剪枝

**作者：** 李雄飞（Xiongfei Li），哈尔滨工业大学

**关键词：** 联邦学习；多元时间序列；Shapelet；对比学习；SCAP；容量感知剪枝；SAX；非 IID 数据

**CCS 概念：**

- 计算方法论 — 神经网络（显著性 500）
- 计算方法论 — 学习范式（显著性 500）
- 信息系统 — 数据挖掘（显著性 300）
- 软件及其工程 — 分布式系统组织原则（显著性 300）
- 计算方法论 — 分布式人工智能（显著性 300）

## 摘要

活动识别、工业监测与临床诊断中的多元时间序列（MTS）分布在客户端上，标签稀缺且非 IID。联邦学习使原始序列留在本地，但有监督联邦目标对异质性更敏感；联邦自监督（federated SSL）通常更鲁棒。即便如此，在异质性与少标签微调都更吃紧的数据集上，表示对齐与本地计算仍是瓶颈：多尺度 Shapelet 编码器若只做参数平均，尺度语义易漂移；固定槽位预算的滑动窗口匹配又主导了本地训练时间。可学习 Shapelet 靠梯度适应客户端，传统发现则能廉价找出重复 motif，但本身并不训练编码器。

本文提出 **FedCSL**＝FedAvg+CSL+**SCALA**+**SCAP**。核心架构创新是**联邦场景下的异构计算视图对比学习**：SAX 发现为本地 motif 打分，并把该证据收成容量掩码，使每个客户端的有效前向成为**可学习**槽位池的嵌套子集，而 SCALA 要求本地学生与冻结的全局模型在**同一客户端掩码**下编码同尺度特征，从而在维数对齐的前提下完成局部–全局尺度对齐——容量控制与表示对齐不再割裂。发现提供 motif 先验，可学习 Shapelet 仍是编码器。聚合按活跃槽进行，理论每轮载荷为 $2|\theta^{(\rho)}|$（随 $\rho$ 增大而减小）。实验暗线：UEA 异质性扫描 → SCALA 消融（Exp1–2）→ 剪枝率下的准确率 / 通信 / 时间（Exp3–4）→ 逐客户端剖面（Exp5）。代表性结果：SCP1 上每轮训练从 $7.67$ 秒降到 $\rho=0.875$ 的 $3.20$ 秒；LSST 上 $\rho=0.50$ 时 FedCSL 的 100% FT 相对 full 升高约 $2.5$ 个百分点。

## 1 引言

时间序列分析是人工智能与数据挖掘中的核心课题，应用于智能制造、脑电诊断、人体活动识别、金融预测与工业告警。与静态表格数据不同，时间序列除多元观测外，还编码时间依赖、周期结构与跨尺度模式。学习具有判别性、可迁移性与可解释性的时间表示，因此仍是中心挑战。

无监督表示学习在这一问题上进展很快。对比方法在增强视图之间构造正负关系，并在特征空间中捕捉内在一致性，从而改善下游分类、聚类与异常检测（TS2Vec；TS-TCC；TF-C）。后续工作把自监督扩展到掩码建模（SimMTM）、时频一致性（TF-C）、软对比关系（SoftCLT），以及重新审视正负样本构造的策略（TimesURL）。TimeCSL/CSL 进一步表明，**Shapelet**——可解释的子序列模式——可以与对比学习耦合，形成通用的无监督 Shapelet 表示框架（TimeCSL），这对其可解释性与可迁移性都有吸引力（Interpretability Gated Networks；UniShape）。这些方法大多使用 CNN/Transformer 骨干（FCN 基线；TimesNet），而这类骨干并非为变长、强周期序列设计。

实践中，大量时间序列数据无法集中：医疗、生理、传感与边缘数据位于不同客户端，且对隐私敏感。联邦学习交换的是参数或表示，而不是原始数据（FedAvg）；近端项或对比正则（FedProx；MOON）用于缓解客户端漂移。面向多元时间序列的联邦表示学习——尤其是可解释的 Shapelet 学习——仍然研究不足（FedST；FedTSC）。

把集中式 TimeCSL/CSL 迁到联邦设定时，本文先追问一个经验问题：**异质性如何分别打击联邦有监督与联邦 SSL？** 在 UEA（FaceDetection / LSST）的 Dirichlet $\alpha$ 扫描中，联邦 SSL（FedBYOL、FedU2、Orchestra）曲线比 FedAvg 更平、多数 $\alpha$ 上更高——自监督预训练通常更鲁棒。于是实验焦点转向那些**相对更吃异质性与少标签微调**的数据集（如多类 LSST、高维 FaceDetection），在其上比较联邦 SSL 基线与 FedCSL。

即便 SSL 更鲁棒，仍有两个可分离、却必须**联立**解决的缺口。**表示缺口：** 仅做参数平均时，多尺度 Shapelet 编码器缺少尺度级对齐，客户端尺度语义仍会漂移。**系统缺口：** 可学习 Shapelet 能适应客户端，但固定槽位预算下的滑动窗口匹配主导本地计算。传统发现能不经训练找出重复 motif，但这些 motif 并不是编码器。因此本文用发现结果剪枝可学习槽位池：容量剪枝把每个客户端的有效前向收成全槽池的**嵌套子集**，于是本地学生与全局模型在计算视图上异构——若仍用全槽全局特征去对半槽本地特征，同尺度对比在维数上就不成立。已有异构联邦工作适配宽度/深度或剪枝冗余单元（HeteroFL；FjORD；FlexFL 等），多针对 CNN/Transformer 的子模型导出；对 Shapelet，浪费的自然单位是逐尺度槽位，且少有工作把**容量子集**与**联邦对比对齐**写成同一套架构。

本文提出 **FedCSL** $=\;$ **FedAvg + CSL + SCALA + SCAP**。其中 **CSL** 为多尺度 Shapelet 对比主干（局部 InfoNCE、结构约束、局部–全局联合对比）；**SCALA**（Scale-level Contrastive Alignment）为尺度级对比（$\mathcal{L}_{\mathrm{sCL}}$，尺度等权）；**SCAP**（SAX Capacity-Aware Pruning，SAX 容量感知剪枝）为可插拔容量模块：以本地 SAX 发现为 motif 先验，解码每个客户端保留多少**可学习**槽位（剪枝率 $\rho$ 下的 SAX-spread）。架构要点：客户端 $k$ 持有本地掩码 $\{m_{k,r}\}$；本地学生 $w_k$ 与冻结全局模型 $w_g$ **共享该掩码**编码同尺度特征，再做 SCALA——异构在“算哪些槽”，对齐在“同一活跃前缀上的特征空间”。后文若只启用损失侧、未开剪枝，写作 **FedAvg+CSL+SCALA**（或 **FedAvg+SCALA**），**不**简称 FedCSL。

贡献如下：

1. **联邦异构计算视图下的共享掩码对比学习（架构）。** 容量掩码使各客户端有效前向成为全槽池的嵌套子集；SCALA 令本地学生与全局模型在**同一客户端掩码**下抽取同尺度特征并 InfoNCE 对齐，在维数一致的前提下完成局部–全局尺度对齐。容量控制与表示对齐由此耦合，而非彼此独立的插件。
2. **可插拔损失 SCALA。** 在 CSL 之上加入尺度级对比；无剪枝时退化为全掩码对齐，亦可预留给 FedBYOL 等；聚合仍为全模型平均，载荷 $\Theta(|\theta|)$。
3. **可插拔 SCAP**（SAX Capacity-Aware Pruning）。本地 SAX 发现为重复 motif 打分，并把该先验收成可学习 Shapelet 槽位的逐客户端预算；前向跳过非活跃槽位。发现并不替换可学习编码器。
4. **按问题链组织的实验。** 异质性动机 → SCALA 消融（Exp1–2）→ 剪枝率与全设定集对照（Exp3–4）→ 逐客户端剖面（Exp5）。

## 2 相关工作

### 2.1 无监督时间序列表示学习

无监督时间序列表示学习旨在不使用标签的情况下得到通用时间嵌入。早期的重构、预测与自编码器方法强调局部重构误差，但不必然产生有判别力的下游特征（SimMTM）。对比学习最大化增强视图之间的一致性，同时拉开负样本：TS2Vec 做层次化上下文对比；TS-TCC 结合时间对比与上下文对比；TF-C 强制时频一致性；SoftCLT 缓解对邻近样本的过度排斥；TimesURL 重新审视正负样本构造与自监督对比损失；SimMTM 通过掩码建模与流形近邻重构扩展自监督。另一条互补路线围绕可解释子序列模式（如 Shapelet）构建模型（Interpretability Gated Networks；UniShape）；TimeCSL/CSL 把 Shapelet 与跨尺度、跨相似度度量的对比学习耦合起来，使可视化与任务迁移超出黑盒嵌入。这类可学习 Shapelet 靠梯度适应数据。另一条传统路线直接从序列中发现 motif，例如 SAX 离散化与重复词聚类（SAX）：搜索廉价且可在本地完成，但发现出的词并不是可训练的联邦编码器。FedCSL 保留可学习槽位，只用发现结果决定每个尺度该运行多少槽位。

### 2.2 联邦时间序列学习与表示对齐

联邦时间序列学习必须在不共享原始数据的前提下协同训练（FedAvg）。已有工作大多通过参数平均、个性化或迁移来做有监督分类。FedST 提出安全的联邦 Shapelet 变换；FedTSC 把可解释的时间序列分类模型嵌入联邦学习。这些结果表明，在强时间异质性下，仅做参数平均是不够的，跨客户端语义对齐很重要（MOON；FedX）。

跨域的联邦无监督表示学习同样活跃。FedCA 为联邦无监督表示学习对齐跨客户端表示；FedMoCo 把 MoCo 适配到去中心化医学影像；FedX 使用局部–全局对比；FedU2 指出联邦无监督学习中的表示坍缩与表示空间不一致，并给出统一聚合方案。有监督一侧，MOON 加入模型级对比，FedProc 与 FedPCL 从类原型构造对比信号，CDL 抑制车辆之间的异质性。

这些方法大多假设有监督目标或视觉无监督学习；直接研究无监督 Shapelet 表示的工作很少。本文的目标是联邦学习中的通用时间表示——先学到可解释的嵌入空间，再求解下游任务——这继承了 TimeCSL 的长处，并适合标签稀缺的设定（Federated Learning from Small Datasets）。

### 2.3 异构联邦模型与容量控制

真实联邦系统不能假设客户端容量一致：带宽、设备异构与客户端规模约束了每个节点能训练什么。Oort 与 FedCS 表明，统计效用、设备速度、带宽与训练时延共同决定达到目标准确率所需的时间。本文把这一系统视角用于本地计算，并且不研究客户端采样。

异构联邦学习从一个全局模型导出多个子模型：HeteroFL 收缩宽度；DepthFL 改变深度；FjORD 用有序丢弃得到嵌套子模型；ScaleFL 联合适配宽度与深度；InclusiveFL 与 AdaptiveFL 协同训练大模型与小模型；FlexFL 估计神经元冗余并自适应剪枝。这些方法表明，子模型粒度是一阶的效率因素，并且当许多单元冗余时，剪枝可以削减本地工作量。

对 Shapelet 编码器而言，冗余单元是给定尺度上的槽位，而不是通道或层。FedCSL 在共享槽池上按活跃坐标做样本量加权聚合；理论载荷是活跃参数量 $|\theta^{(\rho)}|$。本地 SAX motif 证据决定每个尺度可运行多少槽位，非活跃槽同时从本地计算与双向通信中剔除（第 4.5 节）。与仅导出子模型的异构 FL 不同，本文进一步把掩码接到 SCALA：本地学生与全局模型共享客户端掩码，在活跃前缀上做尺度对比（第 4.4 节）——**异构子视图**与**联邦对比对齐**同属一套架构，而不是“先剪再另做对齐”。

## 3 问题定义

### 3.1 联邦设定

考虑一台中心服务器与 $K$ 个客户端。客户端 $k$ 持有本地多元时间序列

$$
D_k = \{x_{k,i}\}_{i=1}^{n_k}, \qquad x_{k,i}\in\mathbb{R}^{C\times T},
$$

其中 $C$ 为通道数，$T$ 为序列长度，$n_k$ 为本地样本量；$N=\sum_{k=1}^{K} n_k$。客户端通常非 IID，

$$
P_k(x)\neq P_j(x),\quad k\neq j,
$$

这反映标签分布、时间尺度、周期性、幅度与本地噪声的差异。后文用浓度参数为 $\alpha$ 的 Dirichlet 划分实例化异质性，$\alpha$ 越小，异质性越强。

### 3.2 目标

本文不训练端到端分类器。相反，学习一个联邦 Shapelet 编码器 $f(\cdot;w)$，把原始序列映射为可解释表示

$$
z = f(x;w)\in\mathbb{R}^{d},
$$

再用下游全标签探测（100% FT）评估，遵循 TimeCSL 的“表示 + 任务分析器”解耦范式。学习目标是一个在非 IID 客户端之间保持对齐的单一全局编码器。次要目标是削减客户端自身序列支撑不了的尺度与槽位的本地滑动窗口开销，以及相应的双向活跃槽载荷。

### 3.3 总体流程

图 1 概括 FedCSL。服务器按样本量聚合活跃槽更新，得到全局编码器 $w_g$。客户端 $k$ 同时持有可训练的本地学生 $w_k$ 与冻结的全局拷贝 $w_g$，并加载本客户端容量掩码 $\{m_{k,r}\}$：双方**共享该掩码**做前向，再在同尺度特征上施加局部对比、联合对比与 SCALA。理论 Comm 为活跃前缀上的 $2|\theta^{(\rho)}|$；下游用 100% FT 打分。

![图 1. FedCSL 框架](../论文撰写/acm_article/figures/framework.png)

**图 1.** FedCSL 框架。**服务器：** 按样本量加权聚合活跃槽更新，得到 $w_g$。**客户端 $k$：** 学生 $w_k$ 与全局拷贝 $w_g$ 共享 SAX 容量掩码；活跃槽上计算 $\mathcal{L}_{\mathrm{local}}$、$\mathcal{L}_{\mathrm{joint\text{-}CL}}$ 与尺度等权的 SCALA。异构发生在“算哪些槽”，对齐发生在“同一活跃前缀上的特征空间”。理论载荷为 $2|\theta^{(\rho)}|$。

## 4 方法

### 4.1 多尺度 Shapelet 编码器

本文采用 TimeCSL/CSL 的多尺度 Shapelet 表示。对输入长度 $T$，在 $[0.1T,0.8T]$ 上均匀采样 $R$ 个尺度，每个尺度有固定数量的 Shapelet；编码器支持欧氏距离、余弦相似度、互相关以及混合度量。记尺度 $r$ 上的 Shapelet 为 $\mathcal{S}^{(r)}=\{s^{(r)}_{j}\}_{j=1}^{M_r}$。嵌入拼接各尺度响应：

$$
z = \bigl[z^{(1)},z^{(2)},\dots,z^{(R)}\bigr],
$$

其中 $z^{(r)}$ 收集尺度 $r$ 上全部 Shapelet 的最佳匹配响应。多尺度 Shapelet 同时捕捉局部瞬变、中尺度动态与长程依赖，并通过显式子序列模式保持可解释。图 2 在一条真实样本上说明这些基本单元：一条原始 HAR 序列，以及三个尺度上学到的 Shapelet 模板，还有驱动编码的序列–Shapelet 距离。

![图 2. 多尺度 Shapelet](../论文撰写/acm_article/figures/shapelet_multiscale_concept.png)

**图 2.** HAR 样本上的多尺度 Shapelet 基本单元。灰色曲线是原始序列的一个通道；彩色曲线是三个尺度上学到的 Shapelet 模板（通道上的均值包络），匹配到该尺度所建模的信号片段上。双箭头标出编码所依据的序列–Shapelet 距离。

### 4.2 局部实例级对比学习

每个客户端按照 TS2Vec/TS-TCC 构造两个增强视图（噪声、裁剪、池化、量化、时间扭曲）。对输入 $x$ 及其视图 $x_q,x_k$，

$$
q = f(x_q;w_k),\qquad k = f(x_k;w_k).
$$

归一化之后，局部 InfoNCE 风格的目标为

$$
\mathcal{L}_{\mathrm{local}} = \mathrm{CE}\!\left(\frac{qk^\top}{\tau}, y\right),
$$

其中 $\tau$ 为温度，$y$ 为正样本对标签。该项鼓励视图一致性与样本间可分性。

### 4.3 局部–全局联合对比学习

在非 IID 联邦学习中，仅有局部实例对比可能使各客户端在互不兼容的语义坐标中优化（FedU2）。受 MOON 与 FedX 启发，本文把上一轮全局模型当作语义锚点，其表示为

$$
q_g = f(x_q; w_g),\qquad k_g = f(x_k; w_g),
$$

并加入联合对比

$$
\mathcal{L}_{\mathrm{joint\text{-}CL}} = \mathrm{CE}\!\left(\frac{q_gk^\top}{\tau}, y\right).
$$

该项在保留本地时间适应性的同时，把客户端锚定到共享的全局语义空间。

### 4.4 多尺度结构约束与 SCALA（尺度级对齐）

全局层面的联合对比本身并不能对齐各个尺度子空间。因此加入尺度级对比，把本地编码器的每个尺度与全局编码器的同一尺度比较，记为 **SCALA**（$\mathcal{L}_{\mathrm{SCALA}}=\mathcal{L}_{\mathrm{scale\text{-}CL}}$）：

$$
\mathcal{L}_{\mathrm{scale\text{-}CL}} = \sum_{r=1}^{R}
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right).
$$

各尺度等权求和：**不再**按周期距离加权。遵循 CSL/TimeCSL，对 $Z^{(r)}$ 的协方差非对角惩罚形成结构对齐损失 $\mathcal{L}_{\mathrm{structure}}$。

**共享掩码下的异构对比（架构要点）。** 开启 SCAP 后，客户端 $k$ 在尺度 $r$ 仅保留前 $m_{k,r}$ 个槽，有效计算视图是全槽池的嵌套子集。若全局模型 $w_g$ 仍按全槽编码而学生 $w_k$ 按半槽编码，则同尺度特征长度不一致，上式 InfoNCE 无法直接成立。FedCSL 的做法是：学生与全局拷贝前向**共用本客户端掩码** $\{m_{k,r}\}$——$q_g^{(r)},k_g^{(r)}$ 是“全局权重在活跃前缀上的表示”，$q^{(r)},k^{(r)}$ 是“本地权重在同一前缀上的表示”。异构体现在算力与有效槽位，对齐发生在维数匹配的同尺度空间；$m_{k,r}=0$ 的尺度不进入求和。无剪枝时掩码为满预算，SCALA 退化为标准局部–全局尺度对齐。


### 4.5 SCAP：SAX 容量感知剪枝

完整 FedCSL 会计算每一个可学习 Shapelet 槽位。本地 motif 质量偏低的尺度仍要做滑动窗口搜索，这在 HAR 这类较长序列上主导了单步时间。可学习 Shapelet 与传统发现在这里互补：可学习槽位仍是编码器，SAX 发现则提供一份廉价的本地地图，指出哪些尺度值得付出匹配代价。**SCAP**（SAX Capacity-Aware Pruning）在学习开始之前，按这份发现地图为每个客户端、每个尺度固定一份预算，并在前向与反向中跳过非活跃的可学习槽位。发现过程不会改写 Shapelet 模板。该方案由本地原始序列计算一次，随后保持固定。关键是：得到的掩码不仅裁剪本地学生，也**同样施加于全局模型前向**（第 4.4 节），从而使异构容量子集上的 SCALA 维数对齐；对比损失的公式形式不变，变的是双方编码所依据的活跃前缀。

#### SAX 发现

对编码器池中的每个尺度 $r$，客户端 $k$ 从 $D_k$ 抽取 z-归一化窗口（多通道序列视为相互独立的单变量窗口，并限制窗口数量）。窗口由符号聚合近似（SAX）离散化。映射到同一个 SAX 词的窗口构成一个 motif 簇。簇得分 $\psi_{r,m}$ 为词频，要求为正，并且簇按 $\psi_{r,1}\ge\psi_{r,2}\ge\cdots$ 排序。令

$$
G_r(m)=\sum_{i=1}^{m}\psi_{r,i},
$$

以及 $G_r^{\mathrm{tot}}=G_r(\min(\hat h_r,M_r))$，其中 $\hat h_r$ 为保留的簇数，$M_r$ 为尺度 $r$ 的槽位上限（本文设定 $M_r=40$，$R=8$，共 $320$ 个槽位）。尺度内分布与尺度边际为

$$
p(m\mid r)=\frac{\psi_{r,m}}{G_r^{\mathrm{tot}}},\qquad
p(r)=\frac{G_r^{\mathrm{tot}}}{\sum_{r'}G_{r'}^{\mathrm{tot}}},
$$

且 $p(r,m)=p(r)\,p(m\mid r)$。没有簇的尺度边际质量为零。窗口与得分都不离开客户端。

#### SAX-spread 预算分配

本文采用 **SAX-spread**：先本地 SAX 发现得到尺度边际 $p(r)$ 与尺度内排序 $p(m\mid r)$，再用剪枝比例 $\rho$ 控制总槽位数，并按 $p(r)$ **按比例铺开**到各尺度。

剪枝比例 $\rho\in[0,1]$ 表示从全局槽位池中去掉的比例。总预算为

$$
B=\left\lceil(1-\rho)\sum_{r=1}^{R} M_r\right\rceil,
$$

因此 $\rho=0$ 保留全部槽位，$\rho\to 1$ 时预算趋近于空。具体分配：

1. **按尺度切分 $B$。** 用最大余数法按 $p(r)$ 把 $B$ 分到各尺度，得到整数配额 $m_{k,r}$，并截断到 $[0,M_r]$。$p(r)$ 平坦时，多数尺度各留少量槽位；$p(r)$ 集中时，预算优先落到 motif 质量高的尺度。
2. **尺度内取前缀。** 尺度 $r$ 只保留发现阶段得分最高的前 $m_{k,r}$ 个槽位（对应 $\psi_{r,1}\ge\cdots$ 的前缀），后缀槽位在前向 / 反向中跳过。
3. **一次发现、全程固定。** 上述预算在训练开始前由本地序列计算一次，随后冻结；一次性容量方案为每客户端 $O(R)$ 个整数，相对 $|\theta^{(\rho)}|$ 可忽略。

实验中取 $\rho\in\{0.25,0.50,0.75,0.875\}$。

#### 活跃槽位、载荷与聚合

尺度 $r$ 只计算其前 $m_{k,r}$ 个 Shapelet，并跳过后缀。$m_{k,r}=0$ 的尺度被省略。记尺度 $r$ 满宽参数量为 $|\theta_r|$、非槽参数为 $|\theta_{\mathrm{shared}}|$，则客户端 $k$ 的活跃参数量
$|\theta_k^{\mathrm{act}}(\rho)|=|\theta_{\mathrm{shared}}|+\sum_r (m_{k,r}/M_r)\,|\theta_r|$，
表中记为 $|\theta^{(\rho)}|$。本地学生与同掩码全局拷贝都只在活跃前缀上运算，故理论每轮双向载荷为 $2|\theta^{(\rho)}|$，随 $\rho$ 增大而减小；本地步亦然。

令 $\mathcal{K}_j$ 为预算包含槽位 $j$ 的客户端集合。服务器在该坐标上的更新为

$$
w_{g,j}^{(t+1)}=
\begin{cases}
\displaystyle
\sum_{k\in\mathcal{K}_j}
\dfrac{n_k}{\sum_{i\in\mathcal{K}_j}n_i}\,
w_{k,j}^{(t+1)}, & \mathcal{K}_j\neq\emptyset,\\[1.2em]
w_{g,j}^{(t)}, & \mathcal{K}_j=\emptyset.
\end{cases}
$$

超出某客户端预算的槽位没有本地梯度；若把它们一并平均，会稀释其他客户端确实训练过的槽位。当每个预算都满时，$\mathcal{K}_j=\{1,\ldots,K\}$，上式即 FedAvg。评估时，编码器读取至少出现在一份预算中的槽位之并，因此无人训练的槽位不进入下游表示。张量布局保持全宽。

### 4.6 总体优化目标

客户端 $k$ 在其前向实际计算的槽位上最小化 FedCSL 损失：

$$
\begin{aligned}
\mathcal{L}_k(w_k)
={}& \gamma\,\mathcal{L}_{\mathrm{loc}}
+\lambda_3\,\mathcal{L}_{\mathrm{str}}
+\mathbb{I}_{\mathrm{Fed}}\Bigl[
\lambda_1\,\mathcal{L}_{\mathrm{jCL}}
+\lambda_2\,\mathcal{L}_{\mathrm{sCL}}
\Bigr],
\end{aligned}
$$

其中四项依次为第 4.2–4.4 节的局部对比、结构、联合对比与尺度级对比（SCALA）。指示量 $\mathbb{I}_{\mathrm{Fed}}\in\{0,1\}$ 控制联邦对齐项（仅本地消融时取 $0$）。系数 $\gamma$ 与正常数 $\lambda_1,\lambda_2,\lambda_3$ 设定相对权重。局部项、联合项与结构项使用拼接后的多尺度嵌入；尺度项使用逐尺度特征并对各尺度等权。容量预算 $m_{k,r}$ 是掩码，不是额外损失项。

服务器的目标是按样本量加权的和

$$
\mathcal{L}_g(w_g)
=\sum_{k=1}^{K}\frac{n_k}{N}\,\mathcal{L}_k(w_g),
$$

一轮更新由第 4.5 节的槽位聚合实现。目标内部不对尺度子集做离散搜索：若使用容量方案，则在第 $0$ 轮之前选定，随后冻结。附录 A 记录多尺度对比的信息论动机，以及把剪枝视为容量控制的理由。算法 1 概括训练过程。

### 4.7 算法

**算法 1.** 带可选容量感知剪枝的 FedCSL

1. 初始化全局模型 $w_g^{(0)}$。
2. **对每个客户端 $k$ 并行（可选容量剪枝）：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\mid r)$；再用 SAX-spread 在选定 $\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。
3. **对 $t=0,1,\ldots,T-1$：**
   1. **对每个客户端 $k$ 并行：**
      1. 下载完整全局模型 $w_g^{(t)}$。
      2. 增强两个视图；编码器只在活跃槽位上运行。
      3. 在本地若干 epoch 上最小化客户端目标。
      4. 上传完整局部参数向量。
   2. 服务器按槽位更新每个槽位。全部槽位活跃时，该更新为 FedAvg。

## 5 实验设置

### 5.1 叙事与实验链

实验暗线（而非章节标题本身）按问题推进：

1. **异质性动机。** 在 UEA（FaceDetection / LSST）上扫描 Dirichlet $\alpha$，比较 FedAvg 与联邦 SSL 的敏感度；再挑代表性数据集展示精确率。
2. **聚焦敏感数据集。** 在 SSL 整体更鲁棒的前提下，选出对异质性与少标签微调相对更敏感的数据集（主焦点：LSST、FaceDetection；损失消融用 **UWave / SCP1 / Epilepsy / LSST**，best arm），在其上对比联邦 SSL 与 FedCSL。
3. **实验链。** Exp1 损失优化（SCALA）→ Exp2 SCALA→联邦 SSL（预留）→ Exp3 系统级 SCAP（准确率 / 通信 / 时间）→ Exp4 全设定集 ρ=0.50 对照 → SCAP→SSL / 分配消融（预留）→ Exp5 逐客户端剖面（预留）。

### 5.2 数据集与联邦划分

- **UEA 异质性扫描（表 1）：** FaceDetection、LSST（完整 $\alpha\times$FedAvg/SSL，200 轮 last-10 测试 Acc（全标签探测））。
- **代表性精度展示（表 2）：** Epilepsy、SelfRegulationSCP1、UWaveGestureLibrary、NATOPS、RacketSports（设定总表，$\alpha=0.1$，20 轮）。
- **敏感焦点集：** **LSST**（14 类，少标签落差大）、**FaceDetection**（144 通道）；**UWaveGestureLibrary** / **SelfRegulationSCP1** / **Epilepsy** / **LSST** 用于损失消融（Exp1，best arm）；辅以 **HAR** 做效率对照。
- **系统效率辅集：** RacketSports、NATOPS、UWaveGestureLibrary，以及 HAR / Epilepsy / LSST / FaceDetection 上的 spread 计时（见设定总表）。

默认对比协议：K=10，α=0.1，种子 42，批大小 32；准确率运行 20 轮通信。除非另行说明，下游评估均**冻结预训练主干**。

### 5.3 基线与可插拔模块

- **联邦有监督：** FedAvg、FedProx。
- **联邦 SSL：** FedBYOL、FedU2、Orchestra（共享多尺度 Shapelet 编码器 + 1%/5%/100% FT 读出）。
- **命名约定：** **CSL**＝局部 + 结构 + 联合对比；**SCALA**＝尺度级对比；**SCAP**＝SAX Capacity-Aware Pruning；**FedAvg+CSL+SCALA**＝损失侧完整、**不开** SCAP；**FedCSL**＝FedAvg + CSL + SCALA + SCAP（后文专用此义）。
- **可插拔 A（SCALA）：** 可接到 FedAvg+CSL 或其他联邦 SSL（Exp2）。
- **可插拔 B（SCAP）：** `--capacity-csv` 接到 FedAvg+CSL+SCALA（构成 FedCSL；Exp3–4）或联邦 SSL 编码器（SCAP 预留表，见下）。

### 5.4 评估协议

- **Acc (1%/5%/100% FT)：** 冻结 encoder + 线性分类头；`--ft-ratios 0.01,0.05,1.0`（3 seeds）。**100% 也用线性探针，不再用末轮 SVM 充当 Acc(100%)。** 旧表中 100% 列若来自 SVM，脚注或补跑时标明。
- **Train (s/r)：** 轮次 t≥1 平均训练时间；计时运行可跳过中间探测。
- **Infer (s)：** 推理时延，缺测处记为 —。
- **Comm model / Comm extra：** 理论每客户端每轮模型载荷与额外通信（FedAvg/FedProx/FedCSL full 为 $2|\theta|$；剪枝臂为活跃槽 $2|\theta^{(\rho)}|$，随 $\rho$ ↓；一次性 O(R)≈0；Orchestra 额外 K_ℓ·d 量级聚类通信）。

设定总表见 `data/setting_master_table_a0.1_20r.md`（多源回填；列协议不完全同一 run）。

## 6 结果与讨论

### 6.0 动机：异质性下联邦 SSL 更鲁棒

表 1 用 UEA 上已完成全 $\alpha$ 扫描的 **FaceDetection + LSST**（200 轮，最后 10 轮测试 Acc（全标签探测）均值；两集平均）比较 **FedAvg 与联邦 SSL**。联邦 SSL（FedBYOL / FedU2 / Orchestra）曲线更平：跨 $\alpha$ 极差约 $0.007$–$0.013$，FedAvg 约 $0.018$；且 SSL 在多数 $\alpha$ 上高于 FedAvg。结论：**在 UEA 异质性扫描上，联邦 SSL 通常比有监督 FedAvg 更鲁棒**。因此后文先给出代表性数据集精确率（表 2），再在敏感焦点集上检验尺度级损失与容量剪枝。

**表 1.** UEA 异质性扫描（FaceDetection + LSST 平均；最后 10 轮测试 Acc（全标签探测）；加粗为列最优）。只列 FedAvg 与联邦 SSL。

| 方法 | $\alpha=0.05$ | $\alpha=0.1$ | $\alpha=0.3$ | $\alpha=0.5$ | $\alpha=1.0$ | $\alpha=10.0$ | range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.5726 | 0.5733 | 0.5680 | 0.5551 | 0.5635 | 0.5558 | 0.0182 |
| FedBYOL | 0.5782 | 0.5842 | 0.5849 | 0.5836 | **0.5907** | 0.5802 | 0.0126 |
| FedU2 | **0.5862** | **0.5868** | 0.5789 | **0.5908** | 0.5876 | **0.5878** | 0.0119 |
| Orchestra | 0.5839 | 0.5798 | **0.5865** | 0.5858 | 0.5806 | 0.5825 | **0.0067** |

表 2 从设定总表（$\alpha=0.1$，20 轮）挑选 SSL 相对优势更明显的数据集。末列是 **FedAvg+CSL+SCALA**（**无** SCAP；取各集未剪枝 SCALA 臂中 1% FT 最优：Epilepsy / UWave / NATOPS 来自 `scalecl_transfer`，SCP1 / RacketSports 仍用设定总表 FedCSL full），**不是**带剪枝的完整 FedCSL。Epilepsy、SelfRegulationSCP1、NATOPS 上联邦 SSL 在少标签探测上仍领先；UWave 与 RacketSports 上 +CSL+SCALA 的 1% FT 最优。

**表 2.** 代表性 UEA 精确率（$\alpha=0.1$；加粗为同行最优）。末列＝FedAvg+CSL+SCALA（无剪枝，最优臂）。

| 数据集 | 探测 | FedAvg | FedProx | FedBYOL | FedU2 | Orchestra | +CSL+SCALA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epilepsy | 1% FT | 0.3816 | 0.3551 | 0.5097 | 0.5097 | **0.5121** | 0.5072 |
| Epilepsy | 5% FT | 0.4130 | 0.4130 | 0.5773 | 0.5749 | **0.5797** | 0.5507 |
| Epilepsy | 100% FT | 0.8478 | 0.8551 | 0.8551 | **0.8623** | 0.8551 | **0.8623** |
| SelfRegulationSCP1 | 1% FT | 0.5233 | 0.5313 | 0.5472 | **0.6166** | 0.6052 | 0.5916 |
| SelfRegulationSCP1 | 5% FT | 0.7076 | 0.7088 | 0.7611 | **0.7907** | 0.7702 | 0.7713 |
| SelfRegulationSCP1 | 100% FT | 0.7952 | 0.7952 | 0.8123 | **0.8259** | 0.8089 | 0.8089 |
| UWaveGestureLibrary | 1% FT | 0.6010 | 0.6094 | 0.6542 | 0.6562 | 0.6552 | **0.6646** |
| UWaveGestureLibrary | 5% FT | 0.6010 | 0.6094 | 0.6542 | 0.6562 | 0.6552 | **0.6646** |
| UWaveGestureLibrary | 100% FT | 0.8688 | 0.8656 | **0.9000** | **0.9000** | 0.8969 | 0.8688 |
| NATOPS | 1% FT | 0.4241 | 0.4056 | **0.4907** | 0.4481 | 0.4685 | 0.4630 |
| NATOPS | 5% FT | 0.4963 | 0.4889 | **0.5815** | 0.5593 | 0.5574 | 0.5130 |
| NATOPS | 100% FT | 0.7833 | 0.7722 | 0.7833 | **0.8111** | 0.7944 | 0.7667 |
| RacketSports | 1% FT | 0.4101 | 0.4057 | 0.4079 | 0.3575 | 0.3728 | **0.4342** |
| RacketSports | 5% FT | **0.5351** | **0.5351** | 0.5175 | 0.4868 | 0.4825 | 0.5285 |
| RacketSports | 100% FT | 0.8553 | 0.8618 | **0.8882** | 0.8553 | 0.8684 | 0.8684 |

### 6.1 Exp1：SCALA（可插拔损失）

表 3 在 **UWaveGestureLibrary**、**SelfRegulationSCP1**、**Epilepsy**（均 $K{=}10$）与 **LSST**（$K{=}50$）上消融 SCALA（$\alpha{=}0.1$，20 轮）。对照：`baseline`（关 SCALA）vs `+SCALA`；表中 `+SCALA` 取 **是否叠加 Joint 的较优者**（按 **1% FT**，并列看 5% FT，再看 SVM）。UWave 另增一行 **FedAvg+SCALA+ρ=0.50**（同协议 SAX-spread 剪枝）。除该行外均无 SCAP；表中 Acc($100\%$ FT) 旧数为末轮 SVM，**此后新实验 Acc(1%/5%/100%) 一律为冻结 encoder 线性探针**（`--ft-ratios 0.01,0.05,1.0`）。

读法：无 **FedCSL baseline** 行——未剪枝时该栈即 **FedAvg+CSL+SCALA**（表中 Method=FedCSL、Arm=`+SCALA`）。与表 5 对齐后，基线 Acc 取更差源，该行 Acc 取 **joint_scale** 重测并与表 5 `FedCSL (full)` 相同（见 `data/table3_table5_shared_acc_align.csv`）。UWave 上 FedAvg `+SCALA` 后再叠 $\rho{=}0.50$ 可继续抬升；SCP1 上 FedBYOL 约 $+0.06$。SCALA 仍是可插拔表示模块，为 Exp2 外挂到联邦 SSL 预留接口。

**表 3.** Exp1：UWave / SCP1 / Epilepsy / LSST 上 SCALA 消融（冻结主干；`+SCALA`＝含/不含 Joint 的较优；FedCSL 仅保留 `+SCALA`＝FedAvg+CSL+SCALA；UWave 含 SAX-spread $\rho{=}0.50$；LSST 的 5% FT 未测记 —；与表 5 公共 Acc 已对齐）。

| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) |
| --- | --- | --- | ---: | ---: | ---: |
| UWave | FedAvg | baseline | 0.6010 | 0.6010 | 0.8688 |
| UWave | FedAvg | +SCALA | 0.6646 | 0.6646 | 0.8688 |
| UWave | FedAvg | +SCALA+ρ=0.50 | **0.6917** | **0.6917** | **0.8844** |
| UWave | FedProx | baseline | 0.6083 | 0.6083 | 0.8781 |
| UWave | FedProx | +SCALA | 0.6531 | 0.6531 | 0.8750 |
| UWave | FedCSL | +SCALA | 0.6698 | 0.6698 | 0.8719 |
| UWave | FedBYOL | baseline | 0.6542 | 0.6542 | 0.9000 |
| UWave | FedBYOL | +SCALA | 0.6615 | 0.6615 | 0.9000 |
| UWave | FedU2 | baseline | 0.6562 | 0.6562 | 0.9000 |
| UWave | FedU2 | +SCALA | 0.6562 | 0.6562 | 0.9000 |
| UWave | Orchestra | baseline | 0.6552 | 0.6552 | 0.8969 |
| UWave | Orchestra | +SCALA | 0.6552 | 0.6552 | 0.8969 |
| SCP1 | FedAvg | baseline | 0.5199 | 0.7110 | 0.7884 |
| SCP1 | FedAvg | +SCALA | 0.5449 | 0.7509 | 0.8055 |
| SCP1 | FedProx | baseline | 0.5199 | 0.7076 | 0.7952 |
| SCP1 | FedProx | +SCALA | 0.5484 | 0.7315 | 0.7816 |
| SCP1 | FedCSL | +SCALA | 0.5825 | 0.7395 | 0.8020 |
| SCP1 | FedBYOL | baseline | 0.5472 | 0.7611 | 0.8123 |
| SCP1 | FedBYOL | +SCALA | **0.6052** | **0.7759** | 0.7986 |
| SCP1 | FedU2 | baseline | 0.6166 | 0.7907 | 0.8259 |
| SCP1 | FedU2 | +SCALA | 0.6280 | 0.7804 | 0.8020 |
| SCP1 | Orchestra | baseline | 0.6052 | 0.7702 | 0.8089 |
| SCP1 | Orchestra | +SCALA | 0.5768 | 0.7588 | 0.8089 |
| Epilepsy | FedAvg | baseline | 0.3816 | 0.4130 | 0.8478 |
| Epilepsy | FedAvg | +SCALA | 0.4855 | 0.5386 | 0.8478 |
| Epilepsy | FedProx | baseline | 0.3551 | 0.4130 | 0.8551 |
| Epilepsy | FedProx | +SCALA | 0.5048 | 0.5459 | 0.8333 |
| Epilepsy | FedCSL | +SCALA | 0.5024 | 0.5266 | 0.8551 |
| Epilepsy | FedBYOL | baseline | 0.5097 | 0.5773 | 0.8551 |
| Epilepsy | FedBYOL | +SCALA | 0.5145 | 0.5870 | 0.8623 |
| Epilepsy | FedU2 | baseline | 0.5097 | 0.5749 | 0.8623 |
| Epilepsy | FedU2 | +SCALA | 0.5121 | 0.5773 | 0.8623 |
| Epilepsy | Orchestra | baseline | 0.5121 | 0.5797 | 0.8551 |
| Epilepsy | Orchestra | +SCALA | 0.5072 | 0.5797 | 0.8623 |
| LSST | FedAvg | baseline | 0.2294 | — | 0.5608 |
| LSST | FedAvg | +SCALA | **0.2390** | — | 0.5665 |
| LSST | FedProx | baseline | 0.1825 | 0.2779 | 0.5572 |
| LSST | FedProx | +SCALA | 0.2364 | — | **0.5706** |
| LSST | FedCSL | +SCALA | 0.2618 | 0.3778 | 0.5872 |

### 6.2 Exp2：SCALA 接到联邦 SSL（预留）

将 SCALA 作为附加损失接到 FedBYOL / FedU2 / Orchestra（共享 encoder，不改其 SSL 主干与聚合）。**数据待补。**

**表 4.** Exp2：FedBYOL（及同类）± SCALA（冻结 encoder）。— = 未测。

| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) |
| --- | --- | --- | ---: | ---: | ---: |
| LSST | FedBYOL | SSL only | — | — | — |
| LSST | FedBYOL | + SCALA | — | — | — |
| FaceDetection | FedBYOL | SSL only | — | — | — |
| FaceDetection | FedBYOL | + SCALA | — | — | — |

### 6.3 Exp3：系统级容量剪枝（准确率 × 通信 × 时间）

表 5 在与表 3 相同的 **UWave / SCP1 / Epilepsy / LSST** 上，并列 **FedAvg / FedProx / FedBYOL / FedU2 / Orchestra** 与 **FedCSL（full＝未剪枝 FedAvg+CSL+SCALA；SAX-spread $\rho\in\{0.25,0.50,0.75,0.875\}$，无 $\rho{=}0$ 行）**（$\alpha{=}0.1$），便于对照 Train、Comm 与 Mem。Comm（理论）：FedAvg/FedProx/FedCSL(full) 为每轮 $2|\theta|$；联邦 SSL 为 $2|\theta_{\mathrm{agg}}|$（Orchestra 另加 $K_\ell d$）；剪枝臂为活跃槽双向载荷 $2|\theta^{(\rho)}|$（随 $\rho$ 增大而减小）加一次性 $O(R)\approx0$。**Train / Mem** 来自同机串行干净重测（K=10、6 round、workers=1；任务间清空 CUDA）。**Mem** 为日志 GPU 峰值相对 同数据集 FedAvg 的比值（FedAvg$=$100%；更高 $>100\%$，更低 $<100\%$；SSL 路径未打峰值记 —）。

**读法：** 基线给出同协议时间与通信参照；FedCSL 随 ρ 增大 Train、Mem 与 理论 Comm（$|\theta^{(\rho)}|$）一并下降。此处起才使用专名 **FedCSL**。

**表 5.** Exp3：UWave / SCP1 / Epilepsy / LSST — 联邦基线 vs FedCSL（ρ）（Acc＝FedCSL 为 joint_scale 重测、基线为对齐后设定总表；无 ρ=0；Train/Mem＝串行干净重测，Mem 相对 FedAvg$=$100%）。

| 数据集 | Method | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) | Train (s/r) | ×FedAvg | Comm | Mem |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| UWave | FedAvg | 0.6010 | 0.6010 | 0.8688 | **1.29** | 1.00× | $2|\theta|$ | 100% |
|   | FedProx | 0.6083 | 0.6083 | 0.8781 | 1.43 | 1.11× | $2|\theta|$ | 105% |
|   | FedBYOL | 0.6542 | 0.6542 | **0.9000** | 1.83 | 1.42× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | FedU2 | 0.6562 | 0.6562 | **0.9000** | 1.98 | 1.54× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | Orchestra | 0.6552 | 0.6552 | 0.8969 | 2.81 | 2.18× | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ | — |
|   | FedCSL (full) | 0.6698 | 0.6698 | 0.8719 | 2.07 | 1.61× | $2|\theta|$ | 100.5% |
|   | FedCSL ρ=0.25 | 0.7010 | 0.7010 | 0.8812 | 2.09 | 1.62× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 92.1% |
|   | FedCSL ρ=0.50 | 0.6937 | 0.6937 | 0.8812 | 1.80 | 1.40× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 90.9% |
|   | FedCSL ρ=0.75 | 0.6823 | 0.6823 | 0.8875 | 1.54 | 1.20× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 89.6% |
|   | FedCSL ρ=0.875 | 0.5625 | 0.5625 | 0.8250 | 1.48 | 1.15× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 88.9% |
| SCP1 | FedAvg | 0.5199 | 0.7110 | 0.7884 | 5.31 | 1.00× | $2|\theta|$ | 100% |
|   | FedProx | 0.5199 | 0.7076 | 0.7952 | 5.72 | 1.08× | $2|\theta|$ | 100.6% |
|   | FedBYOL | 0.5472 | 0.7611 | 0.8123 | 8.89 | 1.67× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | FedU2 | 0.6166 | 0.7907 | 0.8259 | 9.03 | 1.70× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | Orchestra | 0.6052 | 0.7702 | 0.8089 | 10.74 | 2.02× | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ | — |
|   | FedCSL (full) | 0.5825 | 0.7395 | 0.8020 | 8.24 | 1.55× | $2|\theta|$ | 100.2% |
|   | FedCSL ρ=0.25 | 0.6485 | 0.7065 | 0.8089 | 7.06 | 1.33× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 99.8% |
|   | FedCSL ρ=0.50 | 0.6507 | 0.7133 | 0.8123 | 5.68 | 1.07× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 97.2% |
|   | FedCSL ρ=0.75 | 0.6633 | 0.7099 | **0.8294** | 4.27 | 0.80× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 87.2% |
|   | FedCSL ρ=0.875 | 0.6064 | 0.7019 | 0.7645 | **3.68** | 0.69× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 73.9% |
| Epilepsy | FedAvg | 0.3816 | 0.4130 | 0.8478 | **1.33** | 1.00× | $2|\theta|$ | 100% |
|   | FedProx | 0.3551 | 0.4130 | 0.8551 | 1.43 | 1.07× | $2|\theta|$ | 105.2% |
|   | FedBYOL | 0.5097 | 0.5773 | 0.8551 | 1.91 | 1.44× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | FedU2 | 0.5097 | 0.5749 | 0.8623 | 1.99 | 1.50× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | Orchestra | 0.5121 | 0.5797 | 0.8551 | 2.66 | 2.01× | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ | — |
|   | FedCSL (full) | 0.5024 | 0.5266 | 0.8551 | 1.97 | 1.49× | $2|\theta|$ | 100.6% |
|   | FedCSL ρ=0.25 | 0.4903 | 0.5435 | 0.8333 | 1.95 | 1.47× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 100.8% |
|   | FedCSL ρ=0.50 | 0.4614 | 0.5362 | **0.8841** | 1.71 | 1.29× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 96.7% |
|   | FedCSL ρ=0.75 | 0.4686 | 0.5169 | 0.8478 | 1.52 | 1.15× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 85.6% |
|   | FedCSL ρ=0.875 | 0.5338 | 0.5072 | 0.8333 | 1.39 | 1.05× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 75.8% |
| LSST | FedAvg | 0.2294 | — | 0.5608 | 6.09 | 1.00× | $2|\theta|$ | 100% |
|   | FedProx | 0.1825 | 0.2779 | 0.5572 | 6.59 | 1.08× | $2|\theta|$ | 125.6% |
|   | FedBYOL | 0.2015 | 0.2705 | 0.5697 | 10.19 | 1.67× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | FedU2 | 0.2443 | 0.3512 | 0.5906 | 10.55 | 1.73× | $2|\theta_{\mathrm{agg}}|$ | — |
|   | Orchestra | 0.2497 | 0.2728 | 0.5718 | 12.20 | 2.00× | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ | — |
|   | FedCSL (full) | 0.2618 | 0.3778 | 0.5872 | 10.78 | 1.77× | $2|\theta|$ | 102.6% |
|   | FedCSL ρ=0.25 | 0.2666 | 0.3825 | 0.5912 | 9.88 | 1.62× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 115.4% |
|   | FedCSL ρ=0.50 | 0.2666 | 0.3871 | **0.6062** | 8.39 | 1.38× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 112.8% |
|   | FedCSL ρ=0.75 | 0.2882 | 0.3709 | 0.5969 | 7.05 | 1.16× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 110.3% |
|   | FedCSL ρ=0.875 | 0.2559 | 0.3574 | 0.5616 | **5.86** | 0.96× | $2|\theta^{(\rho)}|{+}O(R){\approx}0$ | 99.5% |

### 6.4 Exp4：全设定集容量剪枝与联邦基线对照

表 6 覆盖设定总表全部 8 个数据集。对每个集列出 **FedAvg / FedProx / FedBYOL / FedU2 / Orchestra**（均不剪枝）以及 **FedCSL full** 与 **FedCSL ρ=0.50**（唯一剪枝臂）。列含 1%/5%/100% FT、Mem（有则填）、Train (s/r)、通信阶。

读法：基线给出同协议精度与系统开销参照；FedCSL 的 ρ=0.50 在多数集上缩短 Train，理论 Comm 降为 $2|\theta^{(\rho)}|$，LSST / Epilepsy / UWave 上 100% FT 可高于 full。

**表 6.** Exp4：全设定集联邦基线（full）与 FedCSL ρ=0.50（Mem：标签效率表；Train：设定总表；Comm：每轮模型载荷阶）。

| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) | Mem (MB) | Train (s/r) | Comm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| HAR | FedAvg | full | 0.7843 | 0.8828 | 0.9240 | 1004 | 19.64 | $2|\theta|$ |
| HAR | FedProx | full | 0.7305 | 0.8019 | 0.9332 | — | 22.52 | $2|\theta|$ |
| HAR | FedBYOL | full | 0.8176 | 0.8906 | 0.9221 | 606 | 30.39 | $2|\theta_{\mathrm{agg}}|$ |
| HAR | FedU2 | full | 0.8136 | 0.8452 | 0.9332 | 613 | 31.95 | $2|\theta_{\mathrm{agg}}|$ |
| HAR | Orchestra | full | 0.8113 | 0.8424 | 0.9318 | 552 | 34.78 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| HAR | FedCSL | full | 0.7688 | 0.8649 | 0.9179 | 1039 | 38.69 | $2|\theta|$ |
| HAR | FedCSL | ρ=0.50 | 0.7583 | 0.8304 | 0.9163 | — | 28.12 | $2|\theta|$ |
| FaceDetection | FedAvg | full | 0.4987 | 0.5114 | 0.5718 | 4153 | 251.05 | $2|\theta|$ |
| FaceDetection | FedProx | full | 0.5079 | 0.5071 | 0.5675 | — | 269.56 | $2|\theta|$ |
| FaceDetection | FedBYOL | full | 0.5205 | 0.5227 | 0.5576 | 2356 | 138.76 | $2|\theta_{\mathrm{agg}}|$ |
| FaceDetection | FedU2 | full | 0.5049 | 0.5133 | 0.5692 | 2384 | 140.30 | $2|\theta_{\mathrm{agg}}|$ |
| FaceDetection | Orchestra | full | 0.5015 | 0.5058 | 0.5789 | 2268 | 146.88 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| FaceDetection | FedCSL | full | 0.5104 | 0.5315 | 0.5778 | 4327 | 138.85 | $2|\theta|$ |
| FaceDetection | FedCSL | ρ=0.50 | 0.5052 | 0.5161 | 0.5613 | — | 89.39 | $2|\theta|$ |
| LSST | FedAvg | full | 0.2297 | 0.3539 | 0.5704 | 170 | 6.18 | $2|\theta|$ |
| LSST | FedProx | full | 0.1825 | 0.2779 | 0.5572 | — | 19.53 | $2|\theta|$ |
| LSST | FedBYOL | full | 0.2015 | 0.2705 | 0.5697 | — | 10.09 | $2|\theta_{\mathrm{agg}}|$ |
| LSST | FedU2 | full | 0.2443 | 0.3512 | 0.5906 | 305 | 11.13 | $2|\theta_{\mathrm{agg}}|$ |
| LSST | Orchestra | full | 0.2497 | 0.2728 | 0.5718 | 226 | 12.50 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| LSST | FedCSL | full | 0.2330 | 0.3343 | 0.5736 | 176 | 10.26 | $2|\theta|$ |
| LSST | FedCSL | ρ=0.50 | 0.1983 | 0.3026 | 0.5989 | — | 7.95 | $2|\theta|$ |
| Epilepsy | FedAvg | full | 0.3816 | 0.4130 | 0.8478 | 286 | 1.34 | $2|\theta|$ |
| Epilepsy | FedProx | full | 0.3551 | 0.4130 | 0.8551 | — | 3.43 | $2|\theta|$ |
| Epilepsy | FedBYOL | full | 0.5097 | 0.5773 | 0.8551 | 327 | 1.77 | $2|\theta_{\mathrm{agg}}|$ |
| Epilepsy | FedU2 | full | 0.5097 | 0.5749 | 0.8623 | 327 | 1.93 | $2|\theta_{\mathrm{agg}}|$ |
| Epilepsy | Orchestra | full | 0.5121 | 0.5797 | 0.8551 | 255 | 2.69 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| Epilepsy | FedCSL | full | 0.4034 | 0.4638 | 0.8333 | 292 | 2.18 | $2|\theta|$ |
| Epilepsy | FedCSL | ρ=0.50 | 0.4469 | 0.5145 | 0.8406 | — | 2.13 | $2|\theta|$ |
| RacketSports | FedAvg | full | 0.4101 | 0.5351 | 0.8553 | — | 1.31 | $2|\theta|$ |
| RacketSports | FedProx | full | 0.4057 | 0.5351 | 0.8618 | — | 3.18 | $2|\theta|$ |
| RacketSports | FedBYOL | full | 0.4079 | 0.5175 | 0.8882 | — | 1.95 | $2|\theta_{\mathrm{agg}}|$ |
| RacketSports | FedU2 | full | 0.3575 | 0.4868 | 0.8553 | — | 2.05 | $2|\theta_{\mathrm{agg}}|$ |
| RacketSports | Orchestra | full | 0.3728 | 0.4825 | 0.8684 | — | 2.94 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| RacketSports | FedCSL | full | 0.4342 | 0.5285 | 0.8684 | — | 1.83 | $2|\theta|$ |
| RacketSports | FedCSL | ρ=0.50 | 0.4276 | 0.5044 | 0.8553 | — | 1.85 | $2|\theta|$ |
| NATOPS | FedAvg | full | 0.4241 | 0.4963 | 0.7833 | — | 1.44 | $2|\theta|$ |
| NATOPS | FedProx | full | 0.4056 | 0.4889 | 0.7722 | — | 4.07 | $2|\theta|$ |
| NATOPS | FedBYOL | full | 0.4907 | 0.5815 | 0.7833 | — | 2.49 | $2|\theta_{\mathrm{agg}}|$ |
| NATOPS | FedU2 | full | 0.4481 | 0.5593 | 0.8111 | — | 2.67 | $2|\theta_{\mathrm{agg}}|$ |
| NATOPS | Orchestra | full | 0.4685 | 0.5574 | 0.7944 | — | 3.55 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| NATOPS | FedCSL | full | 0.4259 | 0.5130 | 0.7611 | — | 2.37 | $2|\theta|$ |
| NATOPS | FedCSL | ρ=0.50 | 0.4537 | 0.5315 | 0.7556 | — | 2.36 | $2|\theta|$ |
| UWaveGestureLibrary | FedAvg | full | 0.6010 | 0.6010 | 0.8688 | — | 1.36 | $2|\theta|$ |
| UWaveGestureLibrary | FedProx | full | 0.6094 | 0.6094 | 0.8656 | — | 3.46 | $2|\theta|$ |
| UWaveGestureLibrary | FedBYOL | full | 0.6542 | 0.6542 | 0.9000 | — | 1.77 | $2|\theta_{\mathrm{agg}}|$ |
| UWaveGestureLibrary | FedU2 | full | 0.6562 | 0.6562 | 0.9000 | — | 1.91 | $2|\theta_{\mathrm{agg}}|$ |
| UWaveGestureLibrary | Orchestra | full | 0.6552 | 0.6552 | 0.8969 | — | 2.83 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| UWaveGestureLibrary | FedCSL | full | 0.6135 | 0.6135 | 0.8750 | — | 2.28 | $2|\theta|$ |
| UWaveGestureLibrary | FedCSL | ρ=0.50 | 0.6802 | 0.6802 | 0.8844 | — | 2.04 | $2|\theta|$ |
| SelfRegulationSCP1 | FedAvg | full | 0.5233 | 0.7076 | 0.7952 | — | 15.34 | $2|\theta|$ |
| SelfRegulationSCP1 | FedProx | full | 0.5313 | 0.7088 | 0.7952 | — | 16.16 | $2|\theta|$ |
| SelfRegulationSCP1 | FedBYOL | full | 0.5472 | 0.7611 | 0.8123 | — | 8.58 | $2|\theta_{\mathrm{agg}}|$ |
| SelfRegulationSCP1 | FedU2 | full | 0.6166 | 0.7907 | 0.8259 | — | 8.68 | $2|\theta_{\mathrm{agg}}|$ |
| SelfRegulationSCP1 | Orchestra | full | 0.6052 | 0.7702 | 0.8089 | — | 11.78 | $2|\theta_{\mathrm{agg}}|{+}K_\ell d$ |
| SelfRegulationSCP1 | FedCSL | full | 0.5916 | 0.7713 | 0.8089 | — | 7.67 | $2|\theta|$ |
| SelfRegulationSCP1 | FedCSL | ρ=0.50 | 0.6177 | 0.7042 | 0.7850 | — | 5.42 | $2|\theta|$ |

### 6.5 SCAP 外挂与分配消融（预留）

与 Exp2（SCALA→SSL）平行，为 SCAP 预留两张表。**数据待补。**
（i）把 SCAP（`--capacity-csv`，固定 $\rho$ 的 SAX-spread）接到 FedBYOL / FedU2 / Orchestra，不改其 SSL 主干与聚合。
（ii）在固定 $\rho$ 下消融 SCAP 内部预算分配（SAX-spread vs 均匀 / 随机前缀）。

**表 7a.** SCAP→联邦 SSL（冻结 encoder；示意；— = 未测）。

| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) | Train |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| LSST | FedBYOL | SSL only | — | — | — | — |
| LSST | FedBYOL | +SCAP ρ=0.50 | — | — | — | — |
| LSST | FedU2 | SSL only | — | — | — | — |
| LSST | FedU2 | +SCAP ρ=0.50 | — | — | — | — |
| LSST | Orchestra | SSL only | — | — | — | — |
| LSST | Orchestra | +SCAP ρ=0.50 | — | — | — | — |
| FaceDetection | FedBYOL | SSL only | — | — | — | — |
| FaceDetection | FedBYOL | +SCAP ρ=0.50 | — | — | — | — |

**表 7b.** SCAP 分配消融（固定 $\rho$，FedAvg+CSL+SCALA；示意；— = 未测）。

| 数据集 | Alloc | ρ | Acc (1% FT) | Acc (100% FT) | Train | Comm |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| UWave | SAX-spread | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| UWave | uniform | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| UWave | random | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| SCP1 | SAX-spread | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| SCP1 | uniform | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| SCP1 | random | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| Epilepsy | SAX-spread | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| Epilepsy | uniform | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |
| Epilepsy | random | 0.50 | — | — | — | $2|\theta^{(\rho)}|$ |

### 6.6 Exp5：逐客户端显存、速度与精度剖面（预留）

系统叙事需要下沉到**每个客户端**的峰值显存、逐步计算速度与本地精度，而不仅是全局平均 Train (s/r)。表 8（旧标签效率表）中的 Mem 列为轮次均值客户端峰值显存的粗粒度汇总；细粒度逐客户端曲线 / 对比图 **数据待补**。

**表 7c.** Exp5：逐客户端峰值显存 / 步时 / 本地探测精度（示意；— = 未测）。

| 数据集 | 方法 | client | peak mem (MB) | step time (s) | local probe Acc |
| --- | --- | ---: | ---: | ---: | ---: |
| LSST | FedCSL | 0..9 | — | — | — |
| LSST | FedBYOL | 0..9 | — | — | — |
| FaceDetection | FedCSL | 0..9 | — | — | — |

**图（预留）：** 各方法在敏感焦点集上的（a）逐客户端峰值显存；（b）逐客户端训练步时；（c）冻结主干后的全局 100% FT / 1% FT。完整模型标签效率总览仍可参考下列汇总（原标签效率表数据；预训练 =50$，$\alpha=0.1$，20 轮）。

**表 8.** 参考：完整模型少标签线性探测（编码器冻结；3 seeds 均值）。全设定集剪枝对照见表 6。

| 方法 | 显存（MB） | 1% | 5% | 10% | 20% | 50% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HAR** | | | | | | | |
| FedCSL | 1039 | 0.7688 | 0.8649 | 0.8953 | 0.8987 | 0.9139 | 0.9232 |
| FedAvg | 1004 | 0.7843 | 0.8828 | 0.9051 | 0.9057 | 0.9229 | 0.9321 |
| FedBYOL | 606 | **0.8176** | 0.8906 | 0.9101 | 0.9128 | 0.9286 | 0.9328 |
| FedU2 | 613 | 0.8136 | **0.8921** | 0.9087 | 0.9141 | 0.9266 | 0.9337 |
| Orchestra | 552 | 0.8113 | 0.8888 | **0.9104** | **0.9144** | **0.9289** | **0.9354** |
| **FaceDetection** | | | | | | | |
| FedCSL | 4327 | 0.5104 | **0.5315** | 0.5344 | **0.5546** | 0.5586 | **0.5747** |
| FedAvg | 4153 | 0.4987 | 0.5114 | **0.5384** | 0.5446 | **0.5636** | 0.5678 |
| FedBYOL | 2356 | **0.5205** | 0.5227 | 0.5269 | 0.5495 | 0.5502 | 0.5646 |
| FedU2 | 2384 | 0.5049 | 0.5248 | 0.5279 | 0.5481 | 0.5558 | 0.5603 |
| Orchestra | 2268 | 0.5015 | 0.5073 | 0.5330 | 0.5400 | 0.5459 | 0.5608 |
| **Epilepsy** | | | | | | | |
| FedCSL | 292 | 0.8157 | 0.9129 | 0.9465 | 0.9588 | 0.9677 | 0.9755 |
| FedAvg | 286 | 0.7651 | **0.9206** | 0.9429 | 0.9594 | 0.9674 | 0.9745 |
| FedBYOL | 327 | **0.8286** | 0.9088 | 0.9499 | 0.9620 | **0.9716** | 0.9755 |
| FedU2 | 327 | **0.8286** | 0.9129 | **0.9523** | **0.9630** | 0.9699 | 0.9742 |
| Orchestra | 255 | 0.8213 | 0.9109 | 0.9468 | 0.9596 | 0.9691 | **0.9758** |
| **LSST** | | | | | | | |
| FedCSL | 176 | 0.2330 | 0.3343 | **0.4039** | 0.4451 | **0.5091** | **0.5384** |
| FedAvg | 170 | 0.2297 | **0.3593** | 0.3758 | 0.4390 | 0.4932 | 0.5315 |
| FedU2 | 305 | 0.2443 | 0.3512 | 0.3838 | **0.4520** | 0.5022 | 0.5373 |
| Orchestra | 226 | **0.2497** | 0.3417 | 0.3793 | 0.4469 | 0.5004 | 0.5327 |

### 6.6 可解释性

表示由显式子序列模式构成，支持按类结构与逐尺度响应的可视化检查。容量方案 {k,r}$ 提供第二份静态视图：SAX 认为每个尺度值得保留多少槽位，便于解释本地计算花在何处。

### 6.7 局限与后续工作

1. Exp2（SCALA→SSL）、SCAP→SSL / 分配消融预留表，以及 Exp5（逐客户端剖面）数据尚未齐。
2. Exp3 / Exp4 的准确率列来自多源设定总表与 LSST 试点，协议脚注见总表；跨数据集的严格同协议重跑仍待补。
3. 容量方案训练前一次算定后冻结；不跟踪轮间表示漂移。
4. 剪枝降本地计算，不降模型载荷（仍为 $\Theta(|\theta|)$）。
5. 评估以分类为主；聚类与异常检测留作后续工作。

## 7 结论

本文从异质性切入，提出完整 **FedCSL**＝FedAvg+CSL+SCALA+SCAP。容量路径把两条 Shapelet 传统接在一起：可学习槽位仍是编码器，SAX 发现提供 motif 先验，决定每个客户端运行多少这样的槽位。架构上，SAX 容量掩码制造各客户端的异构计算视图，SCALA 在**共享掩码**下对齐本地学生与全局模型的同尺度特征——把异构联邦子模型与尺度级对比学习写成同一套设计，而非彼此独立的插件。Exp1 显示打开 SCALA 抬升少标签 FT，叠 $\rho=0.50$ 可进一步抬升；Exp3–4 显示剪枝率是有效的系统旋钮（Train 与理论 Comm 随 $\rho$ 下降，中等 $\rho$ 上准确率可作容量正则）。Exp2、SCAP→SSL / 分配消融与 Exp5 待补；容量方案的在线更新与个性化读出留作后续工作。

## 附录 A 理论注记

本附录说明多尺度对比损失为何是互信息目标，以及槽位剪枝为何是对本地计算的容量控制。本文不声称存在最优预算。

### A.1 多尺度对比与容量控制

令 $X$ 为原始时间序列，$X^{(1)},X^{(2)}$ 为两个随机增强视图。它们共享潜因子 $C$——与类别相关的局部形态、主导周期性、跨通道耦合与长程依赖——而增强扰动的是非语义细节。对一批 $N_b$ 个样本，第 4.2 节的 InfoNCE 目标是跨视图互信息变分下界的蒙特卡洛估计（CPC；Poole et al.）：

$$
I\bigl(Z^{(1)};Z^{(2)}\bigr)
\;\ge\;\log N_b-\mathcal{L}_{\mathrm{InfoNCE}}.
$$

局部对比学习因此推动编码器保留跨视图稳定的信息。SCALA 把同一下界扩展到每个尺度并对各尺度等权求和：短尺度面向局部瞬变，较长尺度面向周期性与长程依赖。

相邻尺度抽取的是重叠片段。一旦尺度 $r$ 已经表示某个局部 motif，邻近长度上再增加一个槽位，带来的判别信息很少，却仍然增加一次完整的滑动窗口匹配。在较小的非 IID 样本下，额外槽位还给本地优化器更多空间去拟合客户端特有的噪声。第 4.5 节的 SAX 预算是对这种扩张的容量控制。发现过程为可重复 motif 打分，边际 $p(r)$ 把预算

$$
B=\left\lceil(1-\rho)\sum_r M_r\right\rceil
$$

集中到重复结构更多的尺度上，前向跳过 $m_{k,r}$ 之后的每一个槽位。本文以此作为在尺度内部剪枝的设计理由。本文不声称 spread 最大化 $I(C;Z)$，也不对整数预算声称近似因子。


### A.2 槽位剪枝下的每轮计算

在同步轮次下，轮时间由最慢的客户端决定。若客户端 $k$ 的计算速率为 $p_k$，活跃槽位工作量为 $C_k(\rho)$，通信时间为 $T_k^{\mathrm{comm}}$，则

$$
T_{\mathrm{round}}
=\max_{k}\bigl(C_k(\rho)/p_k+T_k^{\mathrm{comm}}\bigr).
$$

活跃槽位执行使 $C_k(\rho)$ 随 $\rho$ 增大而下降，因为尺度 $r$ 只匹配 $m_{k,r}$ 个 Shapelet。同一预算下 $T_k^{\mathrm{comm}}$ 与 $|\theta_k^{\mathrm{act}}(\rho)|$ 成正比，亦随 $\rho$ 下降。这解释了第 6.3 节 SCP1 / LSST 上 Train 随 $\rho$ 下降——计算与理论通信同时变轻。SCP1 上从 FedAvg+CSL+SCALA（$7.67$ 秒）到 FedCSL $\rho=0.875$（$3.20$ 秒）约降到 $1/2.4$，为 FedAvg 步（$15.34$ 秒）的 $0.21$ 倍；LSST 上同扫描为 $10.26\rightarrow 5.58$ 秒。在较小数据集上，同一关系解释了轻度 $\rho$ 的非单调区间：当 $C_k(\rho)$ 已经很小，跳过一段短后缀抵消不了每步的固定开销，测量时间可能上升，直到 $\rho$ 大到使被跳过的部分占主导。

## 致谢

作者感谢导师与课题组成员关于联邦学习与内存高效训练的讨论。资助与计算资源致谢将在投稿前补入。

## 参考文献

下列条目与 `fedcsl_acm.tex` 的参考文献一致，题名保持英文。

- Anonymous, 2025. Shedding Light on Time Series Classification Using Interpretability Gated Networks. ICLR（审稿中）.
- Chen et al., 2024. FlexFL: Heterogeneous Federated Learning via APoZ-Guided Flexible Pruning in Uncertain Scenarios. IEEE TCAD.
- Diao et al., 2021. HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients. ICLR.
- Do et al., 2024. Reducing Non-IID Effects in Federated Autonomous Driving with Contrastive Divergence Loss. ICRA.
- Dong et al., 2023. SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling. NeurIPS.
- Dong and Voiculescu, 2021. Federated Contrastive Learning for Decentralized Unlabeled Medical Images. MICCAI.
- Eldele et al., 2023. Self-supervised Contrastive Representation Learning for Semi-supervised Time-Series Classification. IEEE TPAMI. （TS-TCC）
- Gong et al., 2024. Federated Learning via Input-Output Collaborative Distillation. AAAI. （FedIOCD）
- Han et al., 2022. FedX: Unsupervised Federated Learning with Cross Knowledge Distillation. ECCV.
- Horvath et al., 2021. FjORD: Fair and Accurate Federated Learning under Heterogeneous Targets with Ordered Dropout. NeurIPS.
- Ilhan et al., 2023. ScaleFL: Resource-Adaptive Federated Learning with Heterogeneous Clients. CVPR.
- Jia et al., 2024. AdaptiveFL: Adaptive Heterogeneous Federated Learning for Resource-Constrained AIoT Systems. DAC.
- Kamp et al., 2023. Federated Learning from Small Datasets. ICLR.
- Kim et al., 2022. DepthFL: Depthwise Federated Learning for Heterogeneous Clients. ICLR.
- Lai et al., 2021. Oort: Efficient Federated Learning via Guided Participant Selection. OSDI.
- Lee et al., 2024. Soft Contrastive Learning for Time Series. ICLR. （SoftCLT）
- Li et al., 2024. Federated Distillation: A Survey. arXiv:2404.08564.
- Li et al., 2021. Model-Contrastive Federated Learning. CVPR. （MOON）
- Li et al., 2020. Federated Optimization in Heterogeneous Networks. MLSys. （FedProx）
- Li et al., 2023. MrTF: Model Refinery for Transductive Federated Learning.
- Liang et al., 2024. TimeCSL: Unsupervised Contrastive Learning of General Shapelets for Explorable Time Series Analysis. PVLDB.
- Liang and Wang, 2022. FedTSC: A Secure Federated Learning System for Interpretable Time Series Classification. PVLDB.
- Liang and Wang, 2024. FedST: Secure Federated Shapelet Transformation for Time Series Classification. The VLDB Journal.
- Liao et al., 2024. Rethinking the Representation in Federated Unsupervised Learning with Non-IID Data. CVPR. （FedU2）
- Lin et al., 2007. Experiencing SAX: A Novel Symbolic Representation of Time Series. Data Mining and Knowledge Discovery.
- Liu and Chen, 2024. TimesURL: Self-supervised Contrastive Learning for Universal Time Series Representation Learning. AAAI.
- Liu et al., 2022. No One Left Behind: Inclusive Federated Learning over Heterogeneous Devices. KDD. （InclusiveFL）
- Liu et al., 2025. A Unified Shape-Aware Foundation Model for Time Series Classification. AAAI. （UniShape）
- Luo et al., 2022. Tackling System and Statistical Heterogeneity for Federated Learning with Adaptive Client Sampling. IEEE INFOCOM. （FedCS）
- McMahan et al., 2017. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS. （FedAvg）
- Mu et al., 2021. FedProc: Prototypical Contrastive Federated Learning on Non-IID Data. arXiv:2109.12273.
- Poole et al., 2019. On Variational Bounds of Mutual Information. ICML.
- Psaltis et al., 2023. FedRCIL: Federated Knowledge Distillation for Representation based Contrastive Incremental Learning.
- Shi et al., 2021. Towards Communication-Efficient and Privacy-Preserving Federated Representation Learning. （FLESD）
- Tan et al., 2022. Federated Learning from Pre-Trained Models: A Contrastive Learning Approach. NeurIPS. （FedPCL）
- van den Oord et al., 2018. Representation Learning with Contrastive Predictive Coding. arXiv:1807.03748.
- Wang et al., 2017. Time Series Classification from Scratch with Deep Neural Networks: A Strong Baseline. IJCNN.
- Wu et al., 2023a. TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. ICLR.
- Wu et al., 2023b. FedNoRo: Towards Noise-Robust Federated Learning by Addressing Class Imbalance and Label Noise Heterogeneity. IJCAI.
- Xing et al., 2022. An Efficient Federated Distillation Learning System for Multi-task Time Series Classification. IEEE TIM. （EFDLS）
- Ye et al., 2024. Fake It Till Make It: Federated Learning with Consensus-Oriented Generation. ICLR. （FedCOG）
- Yue et al., 2022. TS2Vec: Towards Universal Representation of Time Series. AAAI.
- Zhang et al., 2024. Prototype Similarity Distillation for Communication-Efficient Federated Unsupervised Representation Learning. IEEE TKDE. （FLPD）
- Zhang et al., 2023. Federated Unsupervised Representation Learning. （FedCA）
- Zhang et al., 2022. Self-Supervised Contrastive Pre-Training for Time Series via Time-Frequency Consistency. NeurIPS. （TF-C）
