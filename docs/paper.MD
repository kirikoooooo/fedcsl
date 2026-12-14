> 排版说明：公式已按 Typora 习惯整理。行间公式单独成段，使用 `$$`；行内公式使用 `$...$`。
>
> 译本对应稿件：`fedcsl_acm.tex` 与 `fedcsl_acm.pdf`（容量感知多尺度剪枝）。本文件是该稿的中文全文译本，不覆盖 `fedcsl_spilter`。

# FedCSL：面向非 IID 多元时间序列的联邦对比 Shapelet 学习与容量感知多尺度剪枝

**作者：** 李雄飞（Xiongfei Li），哈尔滨工业大学

**关键词：** 联邦学习；多元时间序列；Shapelet；对比学习；知识蒸馏；容量感知剪枝；SAX；非 IID 数据

**CCS 概念：**

- 计算方法论 — 神经网络（显著性 500）
- 计算方法论 — 学习范式（显著性 500）
- 信息系统 — 数据挖掘（显著性 300）
- 软件及其工程 — 分布式系统组织原则（显著性 300）
- 计算方法论 — 分布式人工智能（显著性 300）

## 摘要

活动识别、工业监测与临床诊断中的多元时间序列（multivariate time series, MTS）分布在各个客户端上，标签稀缺，且非独立同分布（非 IID）。联邦学习使原始序列留在本地，但仅做参数平均会让客户端表示发生漂移；多尺度 Shapelet 编码器的训练开销也很大，即便上传模型并不比标准网络更大。

本文提出 **FedCSL**，把表示学习与计算控制分开。表示一侧，每个客户端用多尺度 Shapelet 编码器训练，损失包括局部 InfoNCE、局部–全局联合对比学习与知识蒸馏、尺度级对比学习与蒸馏，以及可选的短时傅里叶变换（STFT）/自相关函数（ACF）周期权重。服务器对完整参数向量做平均，因此模型载荷保持为 $\Theta(|\theta|)$。系统一侧，一次本地 SAX 过程估计每个尺度能支撑多少 Shapelet 槽位，并解码出逐客户端的槽位预算（spread、top-$K$、joint 或 mass）。前向时跳过非活跃槽位。更大的 spread 剪枝比例 $\rho$ 因此缩短本地训练；容量掩码并不缩小上传状态。在 HAR 上，完整 FedCSL 的下游 SVM 准确率与联邦基线（FedAvg、FedProx、FedBYOL、FedU2、Orchestra）相当。在固定计时协议下，其平均每轮训练时间为 $38.69$ 秒，FedAvg 为 $19.64$ 秒；spread 剪枝在 $\rho=0.50$ 时把该时间降到 $28.12$ 秒，在 $\rho=0.875$ 时降到 $15.29$ 秒。剪枝变体的准确率留待匹配设定下的后续实验。

## 1 引言

时间序列分析是人工智能与数据挖掘中的核心课题，应用于智能制造、脑电诊断、人体活动识别、金融预测与工业告警。与静态表格数据不同，时间序列除多元观测外，还编码时间依赖、周期结构与跨尺度模式。学习具有判别性、可迁移性与可解释性的时间表示，因此仍是中心挑战。

无监督表示学习在这一问题上进展很快。对比方法在增强视图之间构造正负关系，并在特征空间中捕捉内在一致性，从而改善下游分类、聚类与异常检测（TS2Vec；TS-TCC；TF-C）。后续工作把自监督扩展到掩码建模（SimMTM）、时频一致性（TF-C）、软对比关系（SoftCLT），以及重新审视正负样本构造的策略（TimesURL）。TimeCSL/CSL 进一步表明，**Shapelet**——可解释的子序列模式——可以与对比学习耦合，形成通用的无监督 Shapelet 表示框架（TimeCSL），这对其可解释性与可迁移性都有吸引力（Interpretability Gated Networks；UniShape）。这些方法大多使用 CNN/Transformer 骨干（FCN 基线；TimesNet），而这类骨干并非为变长、强周期序列设计。

实践中，大量时间序列数据无法集中：医疗、生理、传感与边缘数据位于不同客户端，且对隐私敏感。联邦学习交换的是参数或表示，而不是原始数据（FedAvg）；近端项或对比正则（FedProx；MOON）用于缓解客户端漂移。面向多元时间序列的联邦表示学习——尤其是可解释的 Shapelet 学习——仍然研究不足（FedST；FedTSC）。

把集中式 TimeCSL/CSL 迁到这一设定，会引出两个耦合问题。第一，客户端数据在用户、设备与环境之间非 IID。局部 InfoNCE 加上参数平均会过拟合局部模式，并使客户端处于互不兼容的语义坐标中。第二，多尺度 Shapelet 编码器给每个尺度分配固定槽位预算。对未被使用的槽位做滑动窗口匹配，主导了本地计算，尽管完整模型的通信载荷与 FedAvg 同阶。表示问题与计算问题应当由不同机制解决：用损失对齐客户端，用掩码跳过本地序列支撑不了的槽位。

已有异构联邦学习会适配宽度或深度（HeteroFL、FjORD、DepthFL、ScaleFL），协同训练大模型与小模型（InclusiveFL、AdaptiveFL），或用自蒸馏剪枝神经元（FlexFL）。这些设计针对通用 CNN/Transformer 骨干。对 Shapelet 而言，浪费的自然单位是逐尺度的槽位。

本文提出 **FedCSL**。贡献如下：

1. **表示。** 面向非 IID 多元时间序列的联邦对比 Shapelet 目标：多尺度 Shapelet 编码器、局部 InfoNCE、局部–全局联合对比学习与知识蒸馏、尺度级对比学习与蒸馏，以及可选的 STFT/ACF 周期权重。聚合是全模型、按样本量加权的平均。模型载荷保持为 $\Theta(|\theta|)$。
2. **容量感知剪枝。** 本地 SAX 发现构造尺度边际 $p(r)$ 与尺度内槽位分布，再解码出逐客户端、逐尺度的槽位预算。前向时跳过非活跃槽位，因此更高的 spread 比例 $\rho$ 降低训练时间。该掩码并不缩小上传参数。
3. **实验。** 完整 FedCSL 相对 FedAvg、FedProx、FedBYOL、FedU2 与 Orchestra 的下游 SVM 准确率与标签效率，以及完整 FedCSL 与 spread 剪枝在 HAR 和四个较小多元时间序列数据集上的每轮训练时间。本文不声称剪枝后的准确率。

## 2 相关工作

### 2.1 无监督时间序列表示学习

无监督时间序列表示学习旨在不使用标签的情况下得到通用时间嵌入。早期的重构、预测与自编码器方法强调局部重构误差，但不必然产生有判别力的下游特征（SimMTM）。对比学习最大化增强视图之间的一致性，同时拉开负样本：TS2Vec 做层次化上下文对比；TS-TCC 结合时间对比与上下文对比；TF-C 强制时频一致性；SoftCLT 缓解对邻近样本的过度排斥；TimesURL 重新审视正负样本构造与自监督对比损失；SimMTM 通过掩码建模与流形近邻重构扩展自监督。另一条互补路线围绕可解释子序列模式（如 Shapelet）构建模型（Interpretability Gated Networks；UniShape）；TimeCSL/CSL 把 Shapelet 与跨尺度、跨相似度度量的对比学习耦合起来，使可视化与任务迁移超出黑盒嵌入。

### 2.2 联邦时间序列学习与知识蒸馏

联邦时间序列学习必须在不共享原始数据的前提下协同训练（FedAvg）。已有工作大多通过参数平均、个性化、蒸馏或迁移来做有监督分类（联邦蒸馏综述）。FedST 提出安全的联邦 Shapelet 变换；FedTSC 把可解释的时间序列分类模型嵌入联邦学习；EFDLS 将联邦蒸馏用于多任务时间序列分类，并在特征层做教师–学生对齐。这些结果表明，在强时间异质性下，仅做参数平均是不够的，特征层蒸馏与语义对齐很重要（MOON；FedX）。

跨域的联邦无监督表示学习同样活跃。FedCA 为联邦无监督表示学习对齐跨客户端表示；FedMoCo 把 MoCo 适配到去中心化医学影像；FedX 使用双向知识蒸馏与局部–全局对比；FedU2 指出联邦无监督学习中的表示坍缩与表示空间不一致，并给出统一聚合方案。有监督一侧，MOON 加入模型级对比，FedProc 与 FedPCL 从类原型构造对比信号，CDL 抑制车辆之间的异质性。FLESD 在服务器侧做相似度蒸馏；FLPD 与 FedRCIL 给出通信高效的蒸馏变体；FedCOG、MrTF、FedIOCD 与 FedNoRo 则拓宽了联邦蒸馏的边界。

这些方法大多假设有监督目标或视觉无监督学习；直接研究无监督 Shapelet 表示的工作很少。本文的目标是联邦学习中的通用时间表示——先学到可解释的嵌入空间，再求解下游任务——这继承了 TimeCSL 的长处，并适合标签稀缺的设定（Federated Learning from Small Datasets）。

### 2.3 异构联邦模型与容量控制

真实联邦系统不能假设客户端容量一致：带宽、设备异构与客户端规模约束了每个节点能训练什么。Oort 与 FedCS 表明，统计效用、设备速度、带宽与训练时延共同决定达到目标准确率所需的时间。本文把这一系统视角用于本地计算，并且不研究客户端采样。

异构联邦学习从一个全局模型导出多个子模型：HeteroFL 收缩宽度；DepthFL 改变深度；FjORD 用有序丢弃得到嵌套子模型；ScaleFL 联合适配宽度与深度；InclusiveFL 与 AdaptiveFL 用蒸馏协同训练大模型与小模型；FlexFL 估计神经元冗余，并用自蒸馏自适应剪枝。这些方法表明，子模型粒度是一阶的效率因素，并且当许多单元冗余时，剪枝可以削减本地工作量。

对 Shapelet 编码器而言，冗余单元是给定尺度上的槽位，而不是通道或层。FedCSL 保持单一的完整参数向量，使聚合仍是按样本量加权的平均，载荷保持为 $\Theta(|\theta|)$。计算量由容量掩码降低：本地数据上的 SAX motif 证据决定每个尺度可以运行多少槽位，前向跳过其余槽位（第 4.6 节）。掩码在训练前固定。它是计算控制，与对齐非 IID 客户端的对比损失相互独立。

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

再用下游分类器（SVM）评估，遵循 TimeCSL 的“表示 + 任务分析器”解耦范式。学习目标是一个在非 IID 客户端之间保持对齐的单一全局编码器。次要目标是削减客户端自身序列支撑不了的尺度与槽位的本地滑动窗口开销，同时不改变模型载荷的阶。

### 3.3 总体流程

图 1 概括 FedCSL。服务器持有一个全局 Shapelet 编码器，并按样本量聚合完整的客户端模型。每个客户端在两个增强视图上训练，使用局部对比学习、局部–全局联合对比学习与蒸馏，以及尺度级对齐。可选的 STFT/ACF 统计量对尺度损失重新加权。与损失相互独立地，客户端可以加载一份容量方案：对本地窗口做 SAX 发现以产生槽位预算，前向只计算活跃槽位。客户端仍然上传完整参数向量。训练结束后读出表示，并由下游 SVM 打分。

![图 1. FedCSL 框架](../论文撰写/acm_article/figures/framework.png)

**图 1.** FedCSL 框架。**服务器：** 按样本量加权聚合完整客户端模型，得到全局 Shapelet 编码器 $w_g$；下游评估在抽出的表示上训练 SVM。**客户端 $k$：** 两个增强视图 $x_q,x_k$ 经过多尺度 Shapelet 编码器。容量方案（SAX 发现 $\rightarrow$ 槽位预算）在每个尺度的前向中跳过非活跃槽位。对齐节点在得到的嵌入上施加 $\mathcal{L}_{\mathrm{local}}$、$\mathcal{L}_{\mathrm{joint\text{-}CL}}$ 与 $\mathcal{L}_{\mathrm{joint\text{-}KD}}$，并在每个尺度内部做尺度级对比学习与知识蒸馏。周期模块（短–中尺度用 STFT，中–长尺度用 ACF）为多尺度损失提供权重 $\boldsymbol{\pi}$。上传载荷仍是完整参数向量。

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

### 4.3 局部–全局联合对比学习与蒸馏

在非 IID 联邦学习中，仅有局部实例对比可能使各客户端在互不兼容的语义坐标中优化（FedU2）。受 MOON、FedX 与 FLESD 启发，本文把上一轮全局模型当作语义教师，其表示为

$$
q_g = f(x_q; w_g),\qquad k_g = f(x_k; w_g),
$$

并加入

$$
\mathcal{L}_{\mathrm{joint\text{-}CL}} = \mathrm{CE}\!\left(\frac{q_gk^\top}{\tau}, y\right),
$$

$$
\mathcal{L}_{\mathrm{joint\text{-}KD}} = D_{\mathrm{KL}}(q \,\|\, q_g) + D_{\mathrm{KL}}(k \,\|\, k_g),
$$

其中 $D_{\mathrm{KL}}$ 在相似度矩阵上计算。这些项在保留本地时间适应性的同时，把客户端锚定到共享的全局语义空间。

### 4.4 多尺度结构约束与尺度级蒸馏

全局层面的蒸馏本身并不能对齐各个尺度子空间。因此加入尺度局部 / 尺度全局项，把本地编码器的每个尺度与全局编码器的同一尺度比较：

$$
\mathcal{L}_{\mathrm{scale\text{-}CL}} = \sum_{r=1}^{R}\alpha_r \,
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
$$

$$
\mathcal{L}_{\mathrm{scale\text{-}KD}} = \sum_{r=1}^{R}\alpha_r \left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
$$

启用周期加权时，权重 $\alpha_r$ 随周期变化（第 4.5 节）；否则 $\alpha_r$ 均匀。遵循 CSL/TimeCSL，对 $Z^{(r)}$ 的协方差非对角惩罚降低每个尺度内部的通道冗余，形成结构对齐损失 $\mathcal{L}_{\mathrm{structure}}$，以对抗坍缩与尺度冗余。加载容量掩码后，没有任何活跃槽位的尺度不进入这些求和，因为它不产生特征（第 4.6 节）。

### 4.5 周期感知的多尺度加权

主导周期与频率随数据集和通道变化，而编码器在 $R$ 个离散长度上抽取模式。等权会把梯度浪费在与本地频谱不匹配的尺度上。每个训练步在当前批次上调用周期打分，产生与 $R$ 个参考尺度对齐的非负权重，用作尺度级对比损失与尺度级蒸馏中的 $\alpha_r$。该模块可选；关闭时 $\alpha_r$ 均匀。

#### 参考尺度与离散锚点

归一化锚点为

$$
\rho_r=\rho_{\min}+\frac{r-1}{R-1}(\rho_{\max}-\rho_{\min}),
$$

其中 $\rho_{\min}=0.1$，$\rho_{\max}=0.8$，对应目标长度 $\tau_r=\lfloor \rho_r L \rfloor$，与多尺度 Shapelet 配置一致。这些长度锚点与第 4.6 节引入的容量剪枝比例无关。

#### STFT 分支（短–中尺度）

每个样本至多对 $k=\min(9,K)$ 个通道计算 STFT，取 $f_s=1$，窗长 $W=\max(4,\lfloor L/2\rfloor)$，$N_{\mathrm{fft}}=8W$，跳跃 $h=\lfloor W/4\rfloor$。功率为 $P_c(f,t)=|Z_{xx}(f,t)|^2$，95 分位数掩码选出高能量频点，并得到掩码平均频率

$$
\bar{f}_c=\frac{\sum_{f,t} f\,P_c(f,t)\,\mathbb{I}[\cdot]}
{\sum_{f,t} P_c(f,t)\,\mathbb{I}[\cdot]+\varepsilon}.
$$

周期代理 $s_c^{\mathrm{ST}}=1/(\bar{f}_c+\varepsilon)$ 用 $\sigma=0.1L$ 的高斯核软对齐到前 $\lfloor R/2\rfloor$ 个锚点，累加到 $\mathbf{S}^{\mathrm{ST}}$ 上，支撑集为 $\mathcal{I}_{\mathrm{ST}}=\{1,\dots,\lfloor R/2\rfloor\}$。

#### ACF 分支（中–长尺度）

样本自相关 $R_c(\ell)$ 用 FFT 计算到滞后 $L-1$。后半段的峰，即 $\ell\ge\lfloor L/2\rfloor$ 且 $R_c(\ell)>\theta_{\mathrm{acf}}=0.2$ 的位置，按到各锚点距离的倒数投票：

$$
v_{c,r}(\ell)=\frac{1}{|\tau_r-\ell|+\varepsilon},\qquad
\mathbf{v}_c=\sum_{\ell\in\mathcal{P}_c}\bigl(v_{c,1}(\ell),\ldots,v_{c,R}(\ell)\bigr),
$$

得到 $\mathbf{S}^{\mathrm{ACF}}$，支撑集为 $\mathcal{I}_{\mathrm{ACF}}=\{\lfloor R/2\rfloor+1,\dots,R\}$。

#### 双分支融合

归一化后的 STFT 向量与 ACF 子向量以系数 $\beta$ 融合：

$$
\boldsymbol{\pi}=\mathrm{Norm}\!\left(
\beta\,\mathrm{Embed}_{\mathcal{I}_{\mathrm{ST}}}\!\bigl(\hat{\mathbf{S}}^{\mathrm{ST}}\bigr)
+(1-\beta)\,\mathrm{Embed}_{\mathcal{I}_{\mathrm{ACF}}}\!\bigl(\hat{\mathbf{S}}^{\mathrm{ACF}}_{\mathcal{I}_{\mathrm{ACF}}}\bigr)
\right),
$$

其中 $\mathrm{Embed}_{\mathcal{I}}$ 把子向量补回 $R$ 维，$\mathrm{Norm}$ 得到非负单纯形向量（若两个分支都消失，则回退为均匀权重）。因此每个批次的频谱与 ACF 统计决定多尺度损失的侧重，不需要额外标签。

### 4.6 容量感知多尺度剪枝

完整 FedCSL 会计算每一个 Shapelet 槽位。与本地 motif 不匹配的槽位仍然要做滑动窗口搜索，这在 HAR 这类较长序列上主导了单步时间。容量感知剪枝在学习开始之前，为每个客户端、每个尺度固定一份预算，并在前向与反向中跳过非活跃槽位。第 4.2–4.5 节的对比损失保持不变。该方案由本地原始序列计算一次，随后保持固定。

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

#### 解码槽位预算

剪枝比例 $\rho\in[0,1]$ 是槽位池中被移除的比例。总预算为

$$
B=\left\lceil(1-\rho)\sum_{r=1}^{R} M_r\right\rceil,
$$

因此 $\rho=0$ 保留全部槽位，$\rho=1$ 一个都不保留。四种解码器把分布映射为整数 $m_{k,r}\in\{0,\ldots,M_r\}$：

- **Spread。** 用最大余数法按 $p(r)$ 的比例切分 $B$，每个尺度不超过 $M_r$。质量在各尺度上较平坦时，每个尺度留下少量槽位；质量集中时，先填满少数尺度。
- **Top-$K$。** 把完整宽度 $M_r$ 分给 $p(r)$ 最大的 $K$ 个尺度，其余预算置零。得到的槽位数量与 $\rho$ 无关。该解码器只改变本地运行哪些槽位。
- **Joint。** 令 $m_r^{(\tau)}=\min\{m:G_r(m)\ge\tau G_r^{\mathrm{tot}}\}$，$\tau=0.8$，即覆盖该尺度 motif 质量比例 $\tau$ 的前导簇个数。用权重 $p(r)\cdot m_r^{(\tau)}$，按与 spread 相同的方式分配 $B$。
- **Mass。** 按 $p(r)$ 从大到小遍历尺度，直到累积边际达到保留质量阈值 $0.75$，该前缀之外的尺度预算置零，再在前缀上按 spread 分配 $B$。

计时实验使用 spread 解码器，取 $\rho\in\{0.25,0.50,0.75,0.875\}$。其余解码器共用同一发现前端。

#### 活跃槽位、载荷与聚合

尺度 $r$ 只计算其前 $m_{k,r}$ 个 Shapelet，并跳过后缀。$m_{k,r}=0$ 的尺度被省略。被跳过的工作位于匹配核内部，因此一旦活跃前缀短于固定开销，更高的 $\rho$ 就会缩短本地步。客户端每轮仍然下载并上传完整参数向量，所以模型载荷保持为 $\Theta(|\theta|)$，与 FedAvg 和完整 FedCSL 同阶。容量方案本身是每个客户端 $R$ 个整数，相对 $|\theta|$ 可忽略。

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

### 4.7 总体优化目标

客户端 $k$ 在其前向实际计算的槽位上最小化 FedCSL 损失：

$$
\begin{aligned}
\mathcal{L}_k(w_k)
={}& \gamma\,\mathcal{L}_{\mathrm{loc}}
+\lambda_5\,\mathcal{L}_{\mathrm{str}}
+\mathbb{I}_{\mathrm{Fed}}\Bigl[
\lambda_1\,\mathcal{L}_{\mathrm{jCL}}
+\lambda_2\,\mathcal{L}_{\mathrm{jKD}} \\
&+\lambda_3\,\mathcal{L}_{\mathrm{sCL}}
+\lambda_4\,\mathcal{L}_{\mathrm{sKD}}
\Bigr],
\end{aligned}
$$

其中六项依次为第 4.2–4.4 节的局部对比、结构、联合对比、联合蒸馏、尺度级对比与尺度级蒸馏。指示量 $\mathbb{I}_{\mathrm{Fed}}\in\{0,1\}$ 控制联邦对齐项（仅本地消融时取 $0$）。系数 $\gamma$ 与正常数 $\lambda_1,\ldots,\lambda_5$ 设定相对权重。局部项、联合项与结构项使用拼接后的多尺度嵌入；尺度项使用逐尺度特征，并在启用时使用周期权重 $\alpha_r$。容量预算 $m_{k,r}$ 是掩码，不是额外损失项。

服务器的目标是按样本量加权的和

$$
\mathcal{L}_g(w_g)
=\sum_{k=1}^{K}\frac{n_k}{N}\,\mathcal{L}_k(w_g),
$$

一轮更新由第 4.6 节的槽位聚合实现。目标内部不对尺度子集做离散搜索：若使用容量方案，则在第 $0$ 轮之前选定，随后冻结。附录 A 记录多尺度对比的信息论动机、把剪枝视为容量控制的理由，以及 STFT/ACF 周期检测器。算法 1 概括训练过程。

### 4.8 算法

**算法 1.** 带可选容量感知剪枝的 FedCSL

1. 初始化全局模型 $w_g^{(0)}$。
2. **对每个客户端 $k$ 并行：**
   1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\mid r)$。
   2. 解码预算 $m_{k,r}$（在选定 $\rho$ 下用 spread，或用 top-$K$、joint、mass），并建立槽位掩码。
3. **对 $t=0,1,\ldots,T-1$：**
   1. **对每个客户端 $k$ 并行：**
      1. 下载完整全局模型 $w_g^{(t)}$。
      2. 增强两个视图；编码器只在活跃槽位上运行。
      3. 在本地若干 epoch 上最小化客户端目标（若启用则使用周期权重 $\boldsymbol{\pi}$）。
      4. 上传完整局部参数向量。
   2. 服务器按槽位更新每个槽位。全部槽位活跃时，该更新为 FedAvg。

## 5 实验设置

### 5.1 数据集与联邦划分

准确率与消融实验使用五个多元时间序列分类基准：

- **HAR**（UCI Human Activity Recognition）：6 类智能手机惯性传感，长度 128，9 通道。
- **FaceDetection**（UEA）：长度 62，144 通道，2 类。
- **LSST**（UEA）：天文光变曲线，长度 36，6 通道，14 类。
- **Epilepsy**（UEA，TS-TCC 划分）：长度 178，1 通道，2 类。
- **SleepEDF**：多通道 EEG/EOG 睡眠分期，5 个阶段。

HAR 扫描 Dirichlet 浓度 $\alpha\in\{0.05,0.1,0.3,0.5,1.0,10.0\}$。FaceDetection、Epilepsy 与 SleepEDF 的消融使用默认非 IID 划分。

系统计时在 HAR 与四个较小数据集上使用单独协议（RacketSports、NATOPS、Epilepsy，以及 UWaveGestureLibrary，表 4 中写作 UWave），均为 $K=10$、$\alpha=0.1$、种子 $42$。FaceDetection、LSST 与 SleepEDF 不在该计时套件中。

### 5.2 基线

所有表示方法共用多尺度 Shapelet 编码器与 SVM 读出。它们的差别在于本地目标，以及是否施加容量掩码。

- **联邦优化：** FedAvg 与 FedProx。
- **联邦自监督：** FedBYOL、FedU2 与 Orchestra。
- **FedCSL（完整）：** 在每个槽位上使用联合与尺度级对比学习 / 知识蒸馏以及 STFT/ACF 加权，并做全模型聚合。
- **FedCSL + 容量剪枝：** 同一损失，加上 $\rho\in\{0.25,0.50,0.75,0.875\}$ 的 SAX spread 掩码，并只执行活跃槽位。本文报告该变体的训练时间。匹配设定下的准确率扫描尚不可用，因此剪枝模型不出现在准确率表中。

模块消融把与 FedAvg 对齐的运行同完整 FedCSL 比较。该消融不包含剪枝列。

### 5.3 训练配置

每次准确率运行遵循标准联邦循环：客户端下载全局模型，本地训练，并上传完整参数向量；服务器按样本量聚合。容量剪枝的计时运行加载在同一划分上算出的 spread 预算，前向跳过非活跃槽位，并且仍然上传完整向量（第 4.6 节的槽位聚合）。优化器为 SGD，距离度量为混合度量，每种算法一份 YAML 配置。计时运行使用单个数据加载工作进程、六轮通信，并且不做中间 SVM。

### 5.4 评估协议

遵循 TimeCSL 以及 TS2Vec/TS-TCC 的线性评估，用全局 Shapelet 编码器抽出训练 / 测试表示，再训练 SVM 分类器，从而把表示质量与端到端分类解耦。本文报告最后 10 轮的平均测试 SVM 准确率。标签效率方面，冻结编码器，用在分层标签子集上训练的单个线性头探测（比例 $1\%$–$100\%$，每个比例 3 个种子；子集样本数不少于 $50$ 时，在该子集上做 8:2 验证划分；检查点为最后一轮），结果见第 6.4 节。训练时间是轮次 $t\ge 1$ 上记录的每轮训练时间的均值，单位为秒。这些运行跳过 SVM，因此不是准确率比较。

## 6 结果与讨论

### 6.1 HAR 上的非 IID 对比

表 1 在六种 Dirichlet 浓度下，把完整 FedCSL 与 FedAvg、FedProx 以及三种联邦自监督方法比较。没有任何方法在每一列都领先。FedProx 在 $\alpha\in\{0.05,0.1,0.3\}$ 上最好（$0.9472$、$0.9399$、$0.9346$），FedAvg 在 $\alpha=0.5$ 上最好（$0.9462$）。完整 FedCSL 在 $\alpha=1.0$ 与 $\alpha=10.0$ 上最好（$0.9475$ 与 $0.9514$）；在异质性更强的四列上，它与该列最优值的绝对准确率差距不超过 $0.016$（最大差距为 $\alpha=0.05$ 时的 $0.9472-0.9315$）。FedBYOL、FedU2 与 Orchestra 在整个扫描中保持在 $0.93$ 附近。容量剪枝的 FedCSL 未列入：这些掩码尚无最后 10 轮 SVM 扫描。第 6.3 节报告它们的训练时间，并给出当时已有的准确率数字。

**表 1.** HAR 在不同 Dirichlet 非 IID 强度下的准确率（最后 10 轮的平均测试 SVM 准确率；加粗为该列最优）。未包含容量剪枝的 FedCSL；其准确率尚未在该协议下测量。

| 方法 | $\alpha=0.05$ | $\alpha=0.1$ | $\alpha=0.3$ | $\alpha=0.5$ | $\alpha=1.0$ | $\alpha=10.0$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.9332 | 0.9370 | 0.9338 | **0.9462** | 0.9445 | 0.9484 |
| FedProx | **0.9472** | **0.9399** | **0.9346** | 0.9384 | 0.9398 | 0.9458 |
| FedBYOL | 0.9268 | 0.9285 | 0.9336 | 0.9284 | 0.9331 | 0.9267 |
| FedU2 | 0.9252 | 0.9240 | 0.9307 | 0.9286 | 0.9317 | 0.9327 |
| Orchestra | 0.9344 | 0.9336 | 0.9293 | 0.9315 | 0.9325 | 0.9333 |
| FedCSL | 0.9315 | 0.9339 | 0.9306 | 0.9382 | **0.9475** | **0.9514** |

### 6.2 消融实验

表 2 在同一 Shapelet 编码器上，把 FedCSL 损失相对一次与 FedAvg 对齐的运行隔离开来。加入局部–全局与尺度级对齐后，三个数据集上的准确率都上升。最大增益在 SleepEDF（$0.7797\rightarrow 0.8052$），那里客户端之间的睡眠阶段不平衡最强；Epilepsy 与 HAR 分别上升 $0.0035$ 与 $0.0061$。表中没有容量剪枝列，因为该消融协议下的剪枝 SVM 准确率尚未测量。

**表 2.** Epilepsy、HAR 与 SleepEDF 上的模块消融（平均测试 SVM 准确率）。FedAvg 对齐使用同一编码器并做联邦平均；FedCSL 加入联合与尺度对齐损失。

| 数据集 | FedAvg 对齐 | FedCSL |
| --- | ---: | ---: |
| Epilepsy | 0.9804 | 0.9839 |
| HAR | 0.9281 | 0.9342 |
| SleepEDF | 0.7797 | 0.8052 |

### 6.3 系统效率

剪枝被评估为计算控制。表 3 与表 4 报告活跃槽位执行下、轮次 $t\ge 1$ 的平均每轮训练时间（$K=10$，$\alpha=0.1$，种子 $42$，单个工作进程，六轮，跳过中间 SVM）。时间单位为秒。spread 行是带 SAX 容量掩码的 FedCSL；其余各行是对应的完整模型。

在 HAR 上，完整 FedCSL 的单步开销为 $38.69$ 秒，约为 FedAvg（$19.64$ 秒）的 $1.97$ 倍。这是预期结果：联合与尺度对齐增加了经由全局教师的前向。spread 剪枝使该开销随 $\rho$ 单调下降。$\rho=0.50$ 时单步为 $28.12$ 秒（FedAvg 的 $1.43$ 倍），已经低于 FedBYOL（$30.39$ 秒）、FedU2（$31.95$ 秒）与 Orchestra（$34.78$ 秒）。$\rho=0.875$ 时为 $15.29$ 秒（FedAvg 的 $0.78$ 倍）；$38.69$ 秒的完整 FedCSL 约为 $38.69/15.29\approx 2.53$ 倍长。FedProx 位于 FedAvg 与完整 FedCSL 之间，为 $22.52$ 秒。

在四个较小数据集上，情形更温和。FedAvg 在每种情况下都是最快的一行（$1.31$–$1.44$ 秒）。完整 FedCSL 约为该基线的 $1.40$–$1.67$ 倍。轻度掩码可能帮不上忙：$\rho=0.25$ 时四个数据集都慢于完整 FedCSL（例如 RacketSports 为 $2.14$ 秒，完整 FedCSL 为 $1.83$ 秒），这与固定开销一致——被跳过的短后缀还不足以抵消它。从 $\rho=0.75$ 起，剪枝后的单步在每个小数据集上都快于完整 FedCSL；$\rho=0.875$ 时接近 FedAvg（RacketSports $1.43$ 秒，Epilepsy $1.60$ 秒，UWave $1.67$ 秒，NATOPS $1.78$ 秒）。FedProx 在这些数据集上最慢（$3.18$–$4.07$ 秒）。

表 3 把 HAR 计时与准确率放在一起，以便在一处读出计算–准确率权衡。未剪枝的准确率是表 1 的 $\alpha=0.1$ 列。spread 行的准确率来自 20 轮容量研究的最后 10 轮 SVM（$K=50$，$\alpha=0.1$）；$\rho=0.875$ 的准确率未在该协议下测量。在该研究中，$\rho\in\{0.25,0.75\}$ 与匹配的全槽位运行（$0.9212$）相差约 $0.5$ 个百分点以内，而 $\rho=0.50$ 略低（$0.9163$）。计时仍支持一条更窄的系统结论：在活跃槽位执行下，spread 剪枝是 HAR 上单调的计算旋钮；在小模型上，节省要到 $\rho$ 较大时才出现。

**表 3.** HAR 平均每轮训练时间（秒，轮次 $t\ge 1$）与测试 SVM 准确率。计时：$K=10$，$\alpha=0.1$，种子 $42$，单个工作进程，六轮，活跃槽位执行，跳过中间 SVM。未剪枝方法的准确率取表 1 的 $\alpha=0.1$；spread 行的准确率取 20 轮容量研究的最后 10 轮 SVM（$K=50$；“—”表示未测量）。加粗为最快的计时行。相对 FedAvg 的倍数使用同一套四舍五入后的时间。

| 方法 | 训练时间（秒）$\downarrow$ | $\times$ FedAvg | 准确率 |
| --- | ---: | ---: | ---: |
| FedAvg | 19.64 | $1.00\times$ | 0.9370 |
| FedProx | 22.52 | $1.15\times$ | 0.9399 |
| FedBYOL | 30.39 | $1.55\times$ | 0.9285 |
| FedU2 | 31.95 | $1.63\times$ | 0.9240 |
| Orchestra | 34.78 | $1.77\times$ | 0.9336 |
| FedCSL（完整） | 38.69 | $1.97\times$ | 0.9339 |
| FedCSL，spread $\rho=0.25$ | 33.62 | $1.71\times$ | 0.9231 |
| FedCSL，spread $\rho=0.50$ | 28.12 | $1.43\times$ | 0.9163 |
| FedCSL，spread $\rho=0.75$ | 23.42 | $1.19\times$ | 0.9203 |
| FedCSL，spread $\rho=0.875$ | **15.29** | $0.78\times$ | — |

**表 4.** 四个较小多元时间序列数据集上的平均每轮训练时间（秒，轮次 $t\ge 1$）。协议与表 3 相同。加粗为该行最快项（均为 FedAvg）。spread 列是带 SAX 容量掩码的 FedCSL。

| 数据集 | FedAvg | FedProx | FedBYOL | FedU2 | Orch. | FedCSL | $\rho=0.25$ | $\rho=0.50$ | $\rho=0.75$ | $\rho=0.875$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RacketSports | **1.31** | 3.18 | 1.95 | 2.05 | 2.94 | 1.83 | 2.14 | 1.85 | 1.46 | 1.43 |
| NATOPS | **1.44** | 4.07 | 2.49 | 2.67 | 3.55 | 2.37 | 2.82 | 2.36 | 1.94 | 1.78 |
| Epilepsy | **1.34** | 3.43 | 1.77 | 1.93 | 2.69 | 2.18 | 2.35 | 2.13 | 1.74 | 1.60 |
| UWave | **1.36** | 3.46 | 1.77 | 1.91 | 2.83 | 2.28 | 2.36 | 2.04 | 1.79 | 1.67 |

### 6.4 下游微调与标签效率

在 SVM 协议之外，本文评估**完整**模型的标签效率。预训练编码器冻结后，在训练标签的分层子集上训练线性头，比例为 $r\in\{1,5,10,20,50,100\}\%$（Epilepsy 与 LSST 的主体范围为 $5\%$–$100\%$；已测量的 $1\%$ 另行给出）。每个比例使用 3 个采样种子；当带标签子集至少有 50 个样本时，在该子集的 8:2 验证划分上早停；检查点为最后一轮全局模型。预训练使用 20 轮通信（$K=50$，$\alpha=0.1$，种子 42，1 个本地 epoch，批大小 32，学习率 $0.01$）。表 5 报告种子上的平均测试准确率。容量剪枝的编码器不在该表中。

排序取决于数据集。在 HAR 上，Orchestra、FedBYOL 与 FedU2 在每个比例上都领先于 FedCSL；FedU2 在 $5\%$ 标签时最好（$0.8921$），Orchestra 在 $100\%$ 时最好（$0.9354$）。在 FaceDetection 上，FedCSL 在 $5\%$、$20\%$ 与 $100\%$ 领先（全标签时为 $0.5747$），FedAvg 在 $10\%$ 与 $50\%$ 领先。在 Epilepsy 上，一旦有 $5\%$ 的标签，每种方法都超过 $0.90$；从 $5\%$ 往上，FedCSL 与最优项的绝对准确率差距在 $0.01$ 以内（$100\%$ 时为 $0.9755$，Orchestra 为 $0.9758$）。在类别最多的 LSST 上，FedCSL 在 $10\%$、$50\%$ 与 $100\%$ 领先（$0.5384$）。相对各方法自身的 $100\%$ 分数，$5\%$ 标签在 Epilepsy 与 HAR 上保留了大部分准确率，在 LSST 上保留得少得多，这与每个带标签样本所对应的类别数一致。

**表 5.** 下游线性探测准确率（编码器冻结；3 个分层采样种子的均值；加粗为该数据集、该比例的最优）。预训练：$K=50$，$\alpha=0.1$，20 轮。显存为客户端每轮峰值 GPU 显存的轮次均值（MB，RTX 4060 Laptop）。未包含容量剪枝的 FedCSL。原稿表中 LSST 未列出 FedBYOL。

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

### 6.5 可解释性

表示由显式子序列模式构成，因此支持 CNN 或 Transformer 嵌入所没有的可视化检查：$z$ 的按类结构、逐尺度响应强度，以及训练过程中周期权重 $\boldsymbol{\pi}$ 的轨迹。容量方案增加第二份静态视图。整数 $m_{k,r}$ 记录 SAX 根据本地 motif 质量为每个尺度分配了多少槽位。查看 $m_{k,r}$ 可以看出客户端序列实际重复了哪些时间宽度，这有助于调试联邦划分，也有助于解释编码器的哪一部分消耗了本地计算。

### 6.6 局限与后续工作

仍有若干缺口。

1. 容量方案在训练前计算一次，随后冻结。它们不跟踪各轮之间的表示漂移。
2. 未报告容量剪枝模型的下游准确率。计时协议跳过 SVM 评估，准确率表只覆盖完整 FedCSL 与联邦基线。
3. 剪枝降低本地计算。它不降低模型载荷：非活跃槽位仍留在上传状态中，载荷保持为 $\Theta(|\theta|)$。
4. 计时覆盖 HAR 与四个较小数据集上的单一划分（$K=10$，$\alpha=0.1$）。FaceDetection、LSST 与 SleepEDF 在该套件之外，并且只对 spread 解码器计时。
5. 评估集中在分类；聚类与异常检测留作后续工作（TS2Vec；TimeCSL）。

## 7 结论

FedCSL 为非 IID 多元时间序列学习可解释的多尺度 Shapelet 表示：保持一个完整模型，并在损失中对齐客户端，包括局部 InfoNCE、局部–全局联合对比学习与蒸馏、尺度级对比学习与蒸馏，以及可选的 STFT/ACF 周期权重。服务器平均完整参数向量，因此通信量保持在 $|\theta|$ 的阶上。独立的容量层在每个客户端上做 SAX motif 发现，解码逐尺度槽位预算，并在前向中跳过非活跃槽位。在 HAR 上，完整 FedCSL 的 SVM 准确率与 FedAvg、FedProx、FedBYOL、FedU2、Orchestra 相当，并且在 $\alpha=1.0$ 与 $\alpha=10.0$ 上是这些方法中最强的。spread 剪枝把 HAR 的每轮训练从完整模型的 $38.69$ 秒降到 $\rho=0.875$ 时的 $15.29$ 秒，低于 FedAvg 的 $19.64$ 秒；在较小数据集上，同样的掩码要到 $\rho$ 较高时才有帮助，FedAvg 仍然最快。剪枝模型的匹配准确率、容量方案的在线更新，以及个性化读出，留作后续工作。

## 附录 A 理论注记

本附录说明多尺度对比损失为何是互信息目标，STFT/ACF 权重为何跟踪主导周期，以及槽位剪枝为何是对本地计算的容量控制。本文不声称存在最优预算。

### A.1 多尺度对比与容量控制

令 $X$ 为原始时间序列，$X^{(1)},X^{(2)}$ 为两个随机增强视图。它们共享潜因子 $C$——与类别相关的局部形态、主导周期性、跨通道耦合与长程依赖——而增强扰动的是非语义细节。对一批 $N_b$ 个样本，第 4.2 节的 InfoNCE 目标是跨视图互信息变分下界的蒙特卡洛估计（CPC；Poole et al.）：

$$
I\bigl(Z^{(1)};Z^{(2)}\bigr)
\;\ge\;\log N_b-\mathcal{L}_{\mathrm{InfoNCE}}.
$$

局部对比学习因此推动编码器保留跨视图稳定的信息。周期加权的尺度损失把同一下界扩展到每个尺度：短尺度面向局部瞬变，较长尺度面向周期性与长程依赖，第 4.5 节的融合式把梯度质量移向锚点与该批次频谱匹配的尺度。

相邻尺度抽取的是重叠片段。一旦尺度 $r$ 已经表示某个局部 motif，邻近长度上再增加一个槽位，带来的判别信息很少，却仍然增加一次完整的滑动窗口匹配。在较小的非 IID 样本下，额外槽位还给本地优化器更多空间去拟合客户端特有的噪声。第 4.6 节的 SAX 预算是对这种扩张的容量控制。发现过程为可重复 motif 打分，边际 $p(r)$ 把预算

$$
B=\left\lceil(1-\rho)\sum_r M_r\right\rceil
$$

集中到重复结构更多的尺度上，前向跳过 $m_{k,r}$ 之后的每一个槽位。本文以此作为在尺度内部剪枝的设计理由。本文不声称 spread 最大化 $I(C;Z)$，也不对整数预算声称近似因子。

### A.2 基于 STFT 与 ACF 的周期检测

第 4.5 节的双分支得分是标准的周期检测器。由 Wiener–Khinchin 定理，自相关是功率谱密度的傅里叶逆变换，因此由周期 $\tau^{\star}$ 主导的通道把谱能量集中在 $f^{\star}=1/\tau^{\star}$，并在滞后 $\ell=\tau^{\star}$（及其整数倍）处出现 ACF 峰。在滞后范围的后半段取 ACF 峰，并按锚点距离的倒数投票，就是把该主导周期匹配到参考长度 $\tau_r$。对称地，STFT 掩码平均频率 $\bar f_c$ 是高能量时频点的能量质心，因此 $1/\bar f_c$ 估计主导短周期，并被软分配到短–中锚点。第 4.5 节融合得到的向量 $\boldsymbol{\pi}$ 就是由此产生的尺度侧重。两个分支都消失时的均匀回退，使每个尺度保持正权重。

### A.3 槽位剪枝下的每轮计算

在同步轮次下，轮时间由最慢的客户端决定。若客户端 $k$ 的计算速率为 $p_k$，活跃槽位工作量为 $C_k(\rho)$，通信时间为 $T_k^{\mathrm{comm}}$，则

$$
T_{\mathrm{round}}
=\max_{k}\bigl(C_k(\rho)/p_k+T_k^{\mathrm{comm}}\bigr).
$$

活跃槽位执行使 $C_k(\rho)$ 随 $\rho$ 增大而下降，因为尺度 $r$ 只匹配 $m_{k,r}$ 个 Shapelet。通信项不随 $\rho$ 下降：每个客户端仍然交换完整参数向量，因此 $T_k^{\mathrm{comm}}$ 保持在 $|\theta|$ 的阶上。这解释了第 6.3 节的 HAR 测量为何可以低于 FedAvg 的单步，尽管载荷并没有变小。从完整 FedCSL（$38.69$ 秒）到 spread $\rho=0.875$（$15.29$ 秒），平均训练步大约下降到 $1/2.53$，该剪枝步是 FedAvg 步（$19.64$ 秒）的 $0.78$ 倍。在较小数据集上，同一关系解释了轻度 $\rho$ 的非单调区间：当 $C_k(\rho)$ 已经很小，跳过一段短后缀抵消不了每步的固定开销，测量时间可能上升，直到 $\rho$ 大到使被跳过的部分占主导。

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
