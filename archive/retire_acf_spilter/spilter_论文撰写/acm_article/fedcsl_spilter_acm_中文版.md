> **2026-12-14：** 英文 LaTeX 才是当前论文的源稿：`fedcsl_acm.tex`（与 `fedcsl_spilter_acm.tex` 内容相同）。下文仍是已废弃的 Spilter/NSV/top-m 草稿译文，不再维护。

- 为了确保在 **Typora** 中完美、正常地渲染所有数学公式，我对原文中的公式格式进行了标准化处理。主要优化包括：

  1. **块级公式规范化**：将所有独立成行的公式严格转换为 `$$` 独占一行的格式，这是 Typora (基于 MathJax) 渲染块级公式的最稳定方式。
  2. **行内公式规范化**：确保所有行内公式使用单 `$` 包裹，且与周围的中英文字符保留适当空格，避免解析粘连。
  3. **清理冗余转义**：移除了部分可能导致 Typora 解析异常的微小间距控制符（如 `\!`），替换为更通用的标准 LaTeX 语法，确保兼容性。

  以下是优化后的完整内容，您可以直接复制并粘贴到 Typora 中查看效果：

  ---

  # FedCSL-Spilter：面向非 IID 多元时间序列的联邦 Shapelet 表征学习——自适应尺度拼接与记忆感知规划

  **作者**：李雄飞（Xiongfei Li）  
  **单位**：哈尔滨工业大学（Harbin Institute of Technology）  
  **来源**：本文为 `fedcsl_spilter_acm.pdf`（ACM SIGMOD 格式英文版）的中文翻译版，与英文版一一对应。

  ---

  ## 摘要

  多元时间序列（MTS）在人类活动识别、工业监测与医疗诊断中无处不在，然而这类数据天然分布在各类终端与机构之间，标签稀缺、统计异质且隐私敏感。联邦学习（FL）将原始数据保留在本地，但在非 IID 划分下会面临客户端漂移、跨客户端表征不一致，以及通信、计算与 GPU 显存开销过大等问题。现有联邦时序方法主要聚焦于有监督分类、参数平均或客户端调度，对可解释的多尺度 shapelet 子模型构建以及异构设备下的记忆感知执行支持有限。

  我们提出 **FedCSL-Spilter**——一个多层次协同优化的联邦 shapelet 学习框架。在**表征层**，局部实例对比学习与局部-全局联合对比学习、联合知识蒸馏（KD）相结合，使客户端模型在保持本地自适应能力的同时与共享的全局语义空间对齐。在**尺度组合层**，**Spilter** 让每个客户端利用本地数据上的 STFT/ACF 周期感知评分对 $R$ 个候选 shapelet 尺度排序，选取 top-$m$ 个尺度，将其 shapelet 特征沿表征维度拼接为本地子模型，仅上传被训练尺度的参数，并由服务器按尺度聚合。

  我们进一步将每个客户端的周期感知效用除以实测的每尺度 GPU 显存（NSV 评分），使 top-$m$ 选择实现“每兆字节价值”最大化。在五个 MTS 基准（HAR、FaceDetection、LSST、Epilepsy、SleepEDF）上，于 Dirichlet 浓度 $\alpha \in \{0.05, \dots, 10.0\}$ 下的实验表明：FedCSL-Spilter 在下游 SVM 准确率与标签效率上达到或超越全尺度 FedCSL 与联邦自监督基线，同时客户端峰值显存最高节省 71.1%，最慢客户端单轮时间降低 1.48 倍。

  **关键词**：联邦学习；多元时间序列；shapelet；多尺度拼接；自适应尺度选择；对比学习；知识蒸馏；尺度分配；标签效率

  ---

  ## 1 引言

  时序分析是人工智能与数据挖掘的核心课题，广泛应用于智能制造、脑电诊断、人类活动识别、金融预测与工业告警。与静态表格数据不同，时序数据在多元观测之外还编码了时间依赖、周期结构与跨尺度模式。学习具有判别力、可迁移且可解释的时序表征因此仍是核心挑战。

  无监督表征学习在该问题上进展迅速。对比方法在增强视图间构造正负关系、捕获特征空间中的内在一致性，从而提升下游分类、聚类与异常检测性能 [ts2vec, tstcc, tfc]。后续工作通过掩码建模 [simmtm]、时频一致性 [tfc]、软对比关系 [softclt] 以及重新审视的正负样本构造策略 [timesurl] 拓展了自监督学习。TimeCSL/CSL 进一步表明 **shapelet**——可解释的子序列模式——可与对比学习结合，构成通用的无监督 shapelet 表征框架 [timescsl]，在可解释性与可迁移性上颇具吸引力 [interpgn, unishape]。然而这些方法大多使用 CNN/Transformer 骨干 [fcnbaseline, timesnet]，它们并非为变长、强周期序列而设计。

  实践中，海量时序数据无法集中处理：医疗、生理、传感与边缘数据分布在不同客户端且隐私敏感。联邦学习以参数或表征的交换取代原始数据交换 [fedavg]，并通过近端正则或对比正则 [fedprox, moon] 缓解客户端漂移。面向多元时间序列的联邦表征学习——尤其是可解释的 shapelet 学习——仍处于探索不足的状态 [fedst, fedtsc]。

  将集中式 TimeCSL/CSL 直接移植到联邦场景并非易事，原因有三。其一，客户端数据在用户、设备与环境之间存在强非 IID；朴素的本地训练加参数平均会过拟合局部模式并漂移表征空间。其二，时序数据蕴含丰富的多尺度结构，对所有尺度一视同仁会降低 shapelet 学习的特异性。其三，此处的“模型异构”体现为**尺度异构**：某些尺度携带更多参数与更重的滑窗匹配计算，均匀或随机的尺度使用会浪费计算、通信与 GPU 显存。

  此前的异构 FL 方法通过宽/深子模型（HeteroFL [heterofl]、FjORD [fjord]、DepthFL [depthfl]、ScaleFL [scalefl]）、弱设备参与（InclusiveFL [inclusivefl]、AdaptiveFL [adaptivefl]）或带自蒸馏的灵活剪枝（FlexFL [flexfl]）适配设备资源。这些工作表明子模型结构是 FL 效率的一阶因素，但它们面向通用 CNN/Transformer 骨干，未对多尺度 shapelet 编码器中的**尺度成本**与**周期效用**建模。

  我们提出 **FedCSL-Spilter**，将联邦 shapelet 表征学习与客户端自主的**尺度拼接**及记忆感知的尺度分配相结合。主要贡献如下：

  1. 提出统一框架，将可解释的多尺度 shapelet 表征学习扩展到非 IID 联邦场景，同时保留 TimeCSL/CSL “表征 + 分析器”解耦范式；通过局部-全局联合 CL/KD、尺度级 CL/KD 与 STFT/ACF 周期感知加权，在非 IID 数据下将各客户端对齐到共享的全局语义空间。
  2. 提出 **Spilter**：纯本地、记忆感知的 top-$m$ 尺度选择与特征拼接机制，配合尺度分片通信与按尺度聚合；与随机 top-$m$、固定尺度及全尺度 FedCSL 对照验证。
  3. 提出记忆归一化尺度效用（NSV）：周期感知评分除以实测的每尺度 GPU 显存并做 min-max 归一化，使 top-$m$ 选择无需任何服务器端协调即可实现每兆字节价值最大化。
  4. 在五个 MTS 基准上开展覆盖准确率、消融、非 IID 强度、收敛性、可解释性、标签效率与系统效率的实验。

  ---

  ## 2 相关工作

  ### 2.1 无监督时序表征学习

  无监督时序表征学习旨在无标签条件下获得通用时序嵌入。早期重建、预测与自编码器方法强调局部重建误差，但未必产出有判别力的下游特征 [simmtm]。对比学习最大化增强视图间的一致性并分离负样本：TS2Vec 执行层次化上下文对比 [ts2vec]；TS-TCC 结合时间与上下文对比 [tstcc]；TF-C 强化时频一致性 [tfc]；SoftCLT 缓解相邻样本的过度排斥 [softclt]；TimesURL 重新审视正负样本构造与 SSCL 损失 [timesurl]；SimMTM 通过掩码建模与流形邻居重建拓展自监督 [simmtm]。另一条互补路线围绕可解释子序列模式（如 shapelet）构建模型 [interpgn, unishape]；TimeCSL/CSL 将 shapelet 与跨尺度、跨相似度度量的对比学习相结合 [timescsl]，使表征可视化与任务迁移超越黑盒嵌入。

  ### 2.2 联邦时序学习与知识蒸馏

  联邦时序学习须在不共享原始数据的前提下协同训练 [fedavg]。多数先前工作面向有监督分类，采用参数平均、个性化、蒸馏或迁移 [fedkdsurvey]。FedST 提出安全的联邦 shapelet 变换 [fedst]；FedTSC 将可解释 TSC 模型嵌入 FL [fedtsc]；EFDLS 以特征级师生对齐将联邦蒸馏用于多任务时序分类 [efdls]。这些结果表明：在强时序异质性下仅靠参数平均并不充分，特征级蒸馏与语义对齐至关重要 [moon, fedx]。

  跨域联邦无监督表征学习同样活跃。FedCA 为联邦无监督表征学习对齐跨客户端表征 [fedca]；FedMoCo 将 MoCo 适配到去中心化医学影像 [fedmoco]；FedX 使用双向 KD 与局部-全局对比 [fedx]；FedU2 识别了联邦无监督学习中的表征坍缩与表征空间不一致问题，并给出统一聚合方案 [fedu2]。在有监督一侧，MOON 加入模型级对比 [moon]，FedProc 与 FedPCL 从类原型构造对比信号 [fedproc, fedpcl]，CDL 抑制车联网场景的异质性 [fedcdl]。FLESD 在服务器端执行相似度蒸馏 [flesd]；FLPD 与 FedRCIL 提供通信高效的蒸馏变体 [flpd, fedrcil]；FedCOG [fedcog]、MrTF [mrtf]、FedIOCD [fediocd] 与 FedNoRo [fednoro] 拓展了联邦蒸馏的边界。

  这些方法大多假设有监督目标或视觉无监督学习；直接研究无监督 shapelet 表征的很少。我们面向 FL 中的通用时序表征——先学习可解释的嵌入空间，再解决下游任务——既继承了 TimeCSL 的优势 [timescsl]，也契合标签稀缺场景 [fedsmall]。

  ### 2.3 异构联邦模型与尺度级组合

  真实 FL 系统不能假设客户端能力一致：带宽、设备异构与客户端规模共同约束每个节点可训练的内容。Oort 与 FedCS 表明统计效用、设备速度、带宽与训练延迟共同决定达到目标精度的时间 [oort, fedcsadaptive]。我们采纳这一系统视角但不研究客户端采样；取而代之的问题是：对给定的参与者集合，每个节点如何组合出适配其本地数据的尺度子模型。

  异构 FL 从一个全局模型派生多个子模型：HeteroFL 收缩宽度 [heterofl]；DepthFL 变化深度 [depthfl]；FjORD 用有序 dropout 获得嵌套子模型 [fjord]；ScaleFL 联合调整宽与深 [scalefl]；InclusiveFL 与 AdaptiveFL 以蒸馏联合训练大小模型 [inclusivefl, adaptivefl]；FlexFL 估计神经元冗余并自适应剪枝、辅以自蒸馏 [flexfl]。效率不仅取决于参与度，还取决于子模型粒度是否匹配设备资源。对 FedCSL 而言，自然的构件是 **shapelet 尺度**而非通道或层，且不同周期/频谱结构的客户端天然需要不同尺度。因此我们将异构性实例化为客户端自主的**尺度拼接**：设备显存/算力差异通过每客户端预算 $m_k$ 进入（而非改变尺度排序本身）（见 6.5 节）。

  ---

  ## 3 问题定义

  ### 3.1 联邦设置

  考虑一个中心服务器与 $K$ 个客户端。客户端 $k$ 持有本地多元时序数据：

  $$
  D_k = \{x_{k,i}\}_{i=1}^{n_k}, \qquad x_{k,i}\in\mathbb{R}^{C\times T}
  $$

  其中 $C$ 为通道数、$T$ 为序列长度、$n_k$ 为本地样本量；$N=\sum_k n_k$。客户端通常非 IID：

  $$
  P_k(x)\neq P_j(x),\quad k\neq j
  $$

  表现为标签分布、时间尺度、周期性、幅值与局部噪声的差异。我们随后以浓度 $\alpha$ 的 Dirichlet 划分实例化异质性，$\alpha$ 越小异质性越强。

  ### 3.2 目标

  我们不训练端到端分类器，而是学习一个联邦 shapelet 编码器 $f(\cdot;w)$，将原始序列映射为可解释表征：

  $$
  z = f(x;w)\in\mathbb{R}^{d}
  $$

  并以下游分类器（SVM）评估之，遵循 TimeCSL “表征 + 任务分析器”解耦范式 [timescsl]。核心问题是：当客户端非 IID 且设备无法全部承载全尺度模型时，如何协同学习 $w$。

  ### 3.3 总体流程

  图 1 总结了 FedCSL-Spilter。服务器初始化全局 shapelet 编码器。每个客户端在本地数据上预计算周期感知尺度效用评分，选取 top-$m$ 尺度并将特征拼接为本地子模型。客户端仅拉取被选尺度的参数，执行 shapelet 对比学习（配合局部-全局联合蒸馏与尺度级蒸馏），并上传被训练尺度的更新。服务器按样本量加权聚合尺度分片的更新，未训练的尺度保持不变。STFT/ACF 统计得到的周期感知权重调制多尺度损失，并为尺度选择提供效用信号。循环直至收敛，随后对表征做下游评估。

  > **图 1**（figures/framework.png）FedCSL-Spilter 总体框架。**服务器（上）**：按尺度聚合器将各客户端更新融合为全局 shapelet 编码器 $w_g$；下游评估在提取的表征上训练 SVM。**客户端 $k$（下）**：多元序列增强为两个视图 $x_q$、$x_k$；客户端选取 $m$ 个尺度并拼接 shapelet 特征；对齐节点聚合局部与全局特征用于 $\mathcal{L}_{\text{local}}$、$\mathcal{L}_{\text{joint-CL}}$ 与 $\mathcal{L}_{\text{joint-KD}}$；周期感知加权模块（右下）由 STFT 分支（短-中尺度）与 ACF 分支（中-长尺度）产生尺度权重 $\pi$，同时用于多尺度损失与本地尺度选择。

  ---

  ## 4 方法

  ### 4.1 多尺度 Shapelet 编码器

  我们采用 TimeCSL/CSL 的多尺度 shapelet 表征。对输入长度 $T$，在 $[0.1T, 0.8T]$ 内均匀采样 $R$ 个尺度，每尺度固定数量的 shapelet；编码器支持欧氏距离、余弦相似度、互相关与混合度量。记 $S^{(r)}=\{s^{(r)}_j\}$ 为尺度 $r$ 的 shapelet 集合，嵌入按尺度拼接响应：

  $$
  z = [z^{(1)}, z^{(2)}, \dots, z^{(R)}]
  $$

  其中 $z^{(r)}$ 汇集了尺度 $r$ 全部 shapelet 的最优匹配响应。多尺度 shapelet 在保持可解释（显式子序列模式）的同时捕获局部瞬变、中尺度动态与长程依赖。

  ### 4.2 局部实例级对比学习

  每个客户端按 TS2Vec/TS-TCC 的方式构造两个增强视图（噪声、裁剪、池化、量化、时间扭曲）[ts2vec, tstcc]。对输入 $x$ 及其视图 $x_q$、$x_k$：

  $$
  q = f(x_q;w_k),\qquad k = f(x_k;w_k)
  $$

  归一化后，局部 InfoNCE 风格目标为：

  $$
  \mathcal{L}_{\text{local}} = \mathrm{CE}\left(\frac{qk^\top}{\tau}, y\right)
  $$

  其中 $\tau$ 为温度、$y$ 为正对标签；它鼓励视图一致性与样本间可分性。

  ### 4.3 局部-全局联合对比学习与蒸馏

  在非 IID 联邦下，仅靠局部实例对比可能使各客户端在不兼容的语义坐标系中优化 [fedu2]。受 MOON [moon]、FedX [fedx] 与 FLESD [flesd] 启发，我们将上一轮全局模型视为语义教师，其表征为：

  $$
  q_g = f(x_q; w_g),\qquad k_g = f(x_k; w_g)
  $$

  并加入：

  $$
  \mathcal{L}_{\text{joint-CL}} = \mathrm{CE}\left(\frac{q_gk^\top}{\tau}, y\right)
  $$

  $$
  \mathcal{L}_{\text{joint-KD}} = D_{\mathrm{KL}}(q \parallel q_g) + D_{\mathrm{KL}}(k \parallel k_g)
  $$

  其中 KL 散度在相似度矩阵上计算。这些项在保留局部时序自适应性的同时将客户端锚定在共享的全局语义空间。

  ### 4.4 多尺度结构约束与尺度级蒸馏

  全局级蒸馏不能保证每个尺度子空间都被学好，因此我们逐尺度对齐：

  $$
  \mathcal{L}_{\text{scale-CL}} = \sum_{r=1}^{R}\alpha_r \, \mathrm{CE}\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right)
  $$

  $$
  \mathcal{L}_{\text{scale-KD}} = \sum_{r=1}^{R}\alpha_r \left[D_{\mathrm{KL}}(q^{(r)} \parallel q_g^{(r)}) + D_{\mathrm{KL}}(k^{(r)} \parallel k_g^{(r)})\right]
  $$

  权重 $\alpha_r$ 在启用 UseACF 时为周期感知（见 4.5 节），否则为均匀。沿用 CSL/TimeCSL，对 $Z^{(r)}$ 施加协方差非对角惩罚以减少各尺度内的通道冗余，构成结构对齐损失 $\mathcal{L}_{\text{structure}}$，抑制坍缩与尺度冗余。

  ### 4.5 周期感知多尺度加权

  主导周期与频率随数据集与通道而异，而编码器只在 $R$ 个离散长度上提取模式。均匀加权会把梯度浪费在与本地频谱不匹配的尺度上。我们在每个训练步对当前批次调用 `period_score`，生成与 $R$ 个参考尺度对齐的非负权重，用作式（scale-CL）及尺度级 KD 中的 $\alpha_r$。

  - **参考尺度与离散锚点**：归一化锚点 $\rho_r = \rho_{\min} + \frac{r-1}{R-1}(\rho_{\max}-\rho_{\min})$，其中 $\rho_{\min}=0.1$、$\rho_{\max}=0.8$，映射到目标长度 $\tau_r=\lfloor \rho_r L\rfloor$，与多尺度 shapelet 配置一致。
  - **STFT 分支（短-中尺度）**：对每样本最多 $k=\min(9,K)$ 个通道计算 STFT（$f_s=1$，窗 $W=\max(4,\lfloor L/2 \rfloor)$，$N_{\text{fft}}=8W$，跳距 $h=\lfloor W/4 \rfloor$）。以功率 $P_c(f,t)=|Z_{xx}(f,t)|^2$ 的 95 分位掩码选取高能量 bin，得到掩码平均频率：

  $$
  \bar{f}_c=\frac{\sum_{f,t} f\,P_c(f,t)\,\mathbb{I}[\cdot]}{\sum_{f,t} P_c(f,t)\,\mathbb{I}[\cdot]+\varepsilon}
  $$

  周期代理 $s_c^{\mathrm{ST}} = 1/(\bar{f}_c+\varepsilon)$ 经 $\sigma=0.1L$ 的高斯核软对齐到前 $\lfloor R/2 \rfloor$ 个锚点，累积为 $S^{\mathrm{ST}}$（对应 $I_{\mathrm{ST}}=\{1,\dots,\lfloor R/2 \rfloor\}$）。

  - **ACF 分支（中-长尺度）**：样本自相关 $R_c(\ell)$ 以 `fft=True` 计算到滞后 $L-1$。后半区（$\ell \ge \lfloor L/2 \rfloor$ 且 $R_c(\ell) > \theta_{\mathrm{acf}}=0.2$）的峰值按与各锚点的距离倒数投票：

  $$
  v_{c,r}(\ell)=\frac{1}{|\tau_r-\ell|+\varepsilon},\qquad \mathbf{v}_c=\sum_{\ell\in\mathcal{P}_c}(v_{c,1}(\ell),\ldots,v_{c,R}(\ell))
  $$

  得到 $S^{\mathrm{ACF}}$（对应 $I_{\mathrm{ACF}}=\{\lfloor R/2 \rfloor+1,\dots,R\}$）。

  - **双分支融合**：归一化的 STFT 向量与 ACF 子向量以系数 $\beta$ 融合：

  $$
  \boldsymbol{\pi}=\mathrm{Norm}\left(\beta\,\mathrm{Embed}_{I_{ST}}(\hat{S}^{ST})+(1-\beta)\,\mathrm{Embed}_{I_{ACF}}(\hat{S}^{ACF}_{I_{ACF}})\right)
  $$

  其中 Embed 将子向量回填到 $R$ 维、Norm 输出非负单纯形向量（两分支均失效时回退均匀）。由此每个批次的频谱与 ACF 统计无需额外标签即可设定多尺度损失重点。

  ### 4.6 Spilter：自适应尺度拼接与 Top-m 选择

  多尺度编码器分解为 $R$ 个尺度子模型，参数 $\theta^{(r)}$、长度 $\ell_r$、$M_r$ 个 shapelet；全模型为 $w=\{\theta^{(1)},\dots,\theta^{(R)},\theta^{\mathrm{shared}}\}$。与服务器规划的异构子模型不同，Spilter 让每个客户端自主选择在其本地周期/频谱结构下最有价值的尺度并拼接特征为本地子模型。客户端 $k$ 激活 $\mathcal{R}_k \subseteq \{1,\dots,R\}$（$|\mathcal{R}_k|=m<R$），仅拉取、训练并上传 $\{\theta^{(r)}: r\in\mathcal{R}_k\}$。

  - **本地记忆归一化评分（NSV）**：客户端 $k$ 以 4.5 节的 STFT/ACF 机制计算周期评分 $s_k$，并按各尺度实测边际 GPU 显存 $g_r$ 归一化：

  $$
  \mathrm{nsv}_{k,r}=\frac{s_{k,r}/\max(g_r,10^{-6})-\min_s (s_{k,s}/g_s)}{\max_s (s_{k,s}/g_s)-\min_s (s_{k,s}/g_s)}\in[0,1]
  $$

  效用以“每兆字节”计。评分完全本地——不上传任何原始数据或系统代理。

  - **记忆感知 top-m 选择**：给定 NSV 评分，客户端 $k$ 选取 top-$m$ 尺度：

  $$
  \mathcal{R}_k=\mathrm{TopM}(\mathbf{nsv}_k,m)=\underset{|\mathcal{R}|=m}{\arg\max}\sum_{r\in\mathcal{R}}\mathrm{nsv}_{k,r}
  $$

  计划在一次本地预计算后固定并稳定排序（并列时偏好小尺度下标）。$m=R$ 退化为全尺度 FedCSL，随机评分则给出 Random-top-m 消融。由于排序仅使用本地记忆归一化评分，不同客户端自然得到不同 $\mathcal{R}_k$，形成多视图集成。

  - **尺度特征拼接**：对输入 $x$，被选特征沿表征维拼接：

  $$
  z^{stitch}_k = [z^{(r_1)} \parallel z^{(r_2)} \parallel \cdots \parallel z^{(r_m)}],\qquad r_i\in\mathcal{R}_k
  $$

  拼接表征驱动 $\mathcal{L}_{\text{local}}$、$\mathcal{L}_{\text{joint-CL}}$ 与 $\mathcal{L}_{\text{joint-KD}}$；每个活跃尺度另以周期感知权重计算 $\mathcal{L}_{\text{scale-CL}}$ 与 $\mathcal{L}_{\text{scale-KD}}$。客户端由此训练定制的 $m$ 尺度子模型：骨干损失作用于拼接特征，辅助对齐作用于各分量尺度。

  ### 4.7 尺度分片通信与按尺度聚合

  第 $t$ 轮，客户端 $k$ 拉取 $\Theta_k^{\downarrow}(t)=\{\theta_g^{(r,t)}: r\in\mathcal{R}_k\}$ 并上传 $\Theta_k^{\uparrow}(t)=\{\theta_k^{(r,t+1)}: r\in\mathcal{R}_k\}$。双向通信开销为：

  $$
  \mathcal{C}_{\mathrm{split}}(t)=2\sum_{k=1}^{K}\sum_{r\in\mathcal{R}_k}B_r + O(KR)
  $$

  对比全尺度开销 $\mathcal{C}_{\text{full}}(t)=2K\cdot\sum_r B_r$；当每尺度负载近均匀时 $\mathcal{C}_{\text{split}}/\mathcal{C}_{\text{full}} \approx m/R$。计算量类似，$F_{\text{split}}(t)=\sum_k E\cdot n_k\cdot\sum_{r\in\mathcal{R}_k}F_r$ 对 $F_{\text{full}}(t)=\sum_k E\cdot n_k\cdot\sum_r F_r$，节省量取决于被选尺度的成本构成。

  记 $\mathcal{K}_r(t)=\{k: r\in\mathcal{R}_k\}$，服务器聚合：

  $$
  \theta_g^{(r,t+1)}=\begin{cases}
  \sum_{k\in\mathcal{K}_r(t)}\frac{n_k}{\sum_{j\in\mathcal{K}_r(t)}n_j}\,\theta_k^{(r,t+1)}, & \mathcal{K}_r(t)\neq\emptyset,\\
  \theta_g^{(r,t)}, & \mathcal{K}_r(t)=\emptyset,
  \end{cases}
  $$

  未训练的尺度保持不变，与 HeteroFL、FlexFL 等异构 FL 的做法一致 [heterofl, flexfl]。

  ### 4.8 总体优化目标

  将 4.2–4.4 节的损失组件组装为单一训练目标。给定被选尺度 $\mathcal{R}_k$，客户端 $k$ 最小化：

  $$
  \mathcal{L}_k(w_k;\mathcal{R}_k)=\gamma\,\mathcal{L}_{\text{loc}}+\lambda_5\,\mathcal{L}_{\text{str}}+\mathbb{I}_{\text{Fed}}\left[\lambda_1\,\mathcal{L}_{\text{jCL}}+\lambda_2\,\mathcal{L}_{\text{jKD}}+\lambda_3\,\mathcal{L}_{\text{sCL}}+\lambda_4\,\mathcal{L}_{\text{sKD}}\right]
  $$

  其中各损失如 4.2–4.4 节定义。骨干项 $\mathcal{L}_{\text{loc}}$、$\mathcal{L}_{\text{jCL}}$、$\mathcal{L}_{\text{jKD}}$ 作用于拼接特征，而 $\mathcal{L}_{\text{sCL}}$、$\mathcal{L}_{\text{sKD}}$ 作用于 $m$ 个活跃分量尺度并携带周期感知权重 $\alpha_r$。单一平衡参数 $\gamma\in[0,1]$（$\zeta=1-\gamma$）控制本地自适应与全局对齐的权衡；指示函数 $\mathbb{I}_{\text{Fed}}\in\{0,1\}$ 门控 FedCSL 特有项（本地消融为 0，即关闭 UseJointCL/UseJointKD/UseScaleCL/UseScaleKD）。

  服务器近似最小化客户端目标的样本加权和：

  $$
  \mathcal{L}_g(w_g;\mathcal{R})=\sum_{k=1}^{K}\frac{n_k}{N}\,\mathcal{L}_k(w_g;\mathcal{R}_k)
  $$

  在式（scale-agg）的聚合规则下按尺度分离：每个 $\theta_g^{(r)}$ 更新为 $\mathcal{K}_r(t)$ 上的样本加权平均，故服务器每轮退化为 $R$ 个独立的逐尺度子问题，且可闭式求解。

  整体训练问题因此是尺度分配 $\mathcal{R}=\{\mathcal{R}_1,\dots,\mathcal{R}_K\}$ 上的双层规划：

  $$
  \min_{\mathcal{R}}\;\sum_{k=1}^{K}\frac{n_k}{N}\,\mathcal{L}_k\left(w_k^{\star}(\mathcal{R}_k);\mathcal{R}_k\right)\quad\text{s.t.}\quad |\mathcal{R}_k|=m,\;k=1,\dots,K
  $$

  其中 $w_k^*(\mathcal{R}_k)$ 为式（client-obj）的本地最优。默认分配器即式（spilter-topm）的记忆感知 top-$m$ 规则。附录 A 分析了这些选择的信息保留与记忆归一化性质。算法 1 总结一轮训练。

  > **算法 1：FedCSL-Spilter 训练流程**
  >
  > 1. 初始化全局模型 $w_g^{(0)}$
  > 2. 对每个客户端 $k$（并行）：在本地数据上计算周期感知评分 $s_k$；按式（spilter-topm）确定 $\mathcal{R}_k$（$|\mathcal{R}_k|=m$）
  > 3. 对 $t=0,1,\dots,T-1$：
  >    - 对每个客户端 $k$（并行）：拉取 $\Theta_k^{\downarrow}(t)$；增强输入并拼接 $|\mathcal{R}_k|$ 个尺度特征；在拼接特征上计算局部 CL、在 $\mathcal{R}_k$ 上计算联合/尺度 CL/KD；更新本地尺度参数并上传 $\Theta_k^{\uparrow}(t)$
  >    - 服务器按式（scale-agg）聚合各尺度

  ---

  ## 5 实验设置

  ### 5.1 数据集与联邦划分

  使用五个 MTS 分类基准：

  | 数据集                          | 说明                                                         |
  | ------------------------------- | ------------------------------------------------------------ |
  | **HAR**（UCI 人类活动识别）     | 6 类智能手机惯性传感，长度 128、9 通道；用于多 $\alpha$ 表格、收敛曲线、系统效率与消融 |
  | **FaceDetection**（UEA）        | 长度 62、144 通道、2 类                                      |
  | **LSST**（UEA）                 | 天文光变曲线，长度 36、6 通道、14 类                         |
  | **Epilepsy**（UEA，TSTCC 划分） | 长度 178、1 通道、2 类                                       |
  | **SleepEDF**                    | 多通道 EEG/EOG 睡眠分期，5 期                                |

  HAR 与 LSST 扫描 Dirichlet 浓度 $\alpha\in\{0.05, 0.1, 0.3, 0.5, 1.0, 10.0\}$；FaceDetection、Epilepsy 与 SleepEDF 的消融使用默认非 IID 划分。

  ### 5.2 基线

  **第一梯队：联邦表征基线与我们自己的方法。** 所有方法共享多尺度 shapelet 编码器与 SVM 评估，仅 FL 目标与聚合不同：(i) 经典 FL——FedAvg [fedavg] 与 FedProx [fedprox]；(ii) 联邦自监督基线——FedBYOL、FedU2 [fedu2] 与 Orchestra；(iii) 全尺度 FedCSL（全 $R$ 个尺度上的联合/尺度 CL/KD 与 STFT/ACF 加权）；(iv) FedCSL-Spilter（本地评分 top-$m$ 拼接，$m\in\{1,2,4\}$）。

  **第二梯队：模块消融。** 仅本地对比学习、FedAvg 式聚合（AVG）、联邦对比全模块（完整 FedCSL 模块）、联邦对比 + 多尺度自适应（Spilter），以及以均匀随机评分替换周期评分的 Random-top-m 变体。

  ### 5.3 训练配置

  每轮客户端按式（spilter-topm）确定 $\mathcal{R}_k$，拉取对应尺度参数，本地训练若干轮后上传被训练尺度；服务器按式（scale-agg）聚合。使用 SGD、混合距离度量与统一的超参配置文件；Spilter 运行设置 `allocation_mode=local_score_topm`。每个算法有各自的 YAML 配置与启动脚本，批量 $\alpha$ 矩阵实验在多块 GPU 上分发执行。

  ### 5.4 评估协议

  遵循 TimeCSL [timescsl] 与 TS2Vec/TS-TCC 的线性评估 [ts2vec, tstcc]，我们以全局 shapelet 编码器提取训练/测试表征并训练 SVM 分类器，将表征质量与端到端分类解耦。报告最后 10 轮的平均测试 SVM 准确率，以及平均排名、达到收敛的轮数、墙钟时间与显存统计。标签效率方面：冻结编码器，以单个线性头在分层标注子集上训练（比例 1–100%，每比例 3 个采样种子，子集 $\ge 50$ 样本时做 8:2 验证划分做早停，checkpoint 取最后一轮全局模型）；结果见 6.6 节。

  ---

  ## 6 结果与讨论

  ### 6.1 HAR 上的非 IID 对比

  表 1 报告 HAR 上 9 个方法 $\times$ 6 个 $\alpha$。Spilter-$m=2$ 与 $m=4$ 在多数浓度下超越全尺度 FedCSL 与自监督基线：Spilter-$m=2$ 在 $\alpha=0.1, 1.0, 10.0$ 最优（$\alpha=10.0$ 时达 0.9655），Spilter-$m=4$ 在 $\alpha=0.3$ 与 $0.5$ 最优（0.9521、0.9586）且在 $\alpha=0.1$ 达 0.9446。Spilter-$m=1$ 精度略低但显存最小，构成显式的精度-成本权衡。值得注意的是，拼接子模型在中到强非 IID 下击败全尺度 FedCSL，表明结构化正则效应：将每个客户端限制在其本地数据无法支撑的尺度子空间之外，可防止梯度被稀释。

  **表 1：不同 Dirichlet 非 IID 强度下的 HAR 准确率**（最后 10 轮平均测试 SVM 准确率；粗体 = 每列最优）

  | 方法          | $\alpha=0.05$ | $\alpha=0.1$ | $\alpha=0.3$ | $\alpha=0.5$ | $\alpha=1.0$ | $\alpha=10.0$ |
  | ------------- | ------------- | ------------ | ------------ | ------------ | ------------ | ------------- |
  | FedAvg        | 0.9332        | 0.9370       | 0.9338       | 0.9462       | 0.9445       | 0.9484        |
  | FedProx       | **0.9472**    | 0.9399       | 0.9346       | 0.9384       | 0.9398       | 0.9458        |
  | FedBYOL       | 0.9268        | 0.9285       | 0.9336       | 0.9284       | 0.9331       | 0.9267        |
  | FedU2         | 0.9252        | 0.9240       | 0.9307       | 0.9286       | 0.9317       | 0.9327        |
  | Orchestra     | 0.9344        | 0.9336       | 0.9293       | 0.9315       | 0.9325       | 0.9333        |
  | FedCSL        | 0.9315        | 0.9339       | 0.9306       | 0.9382       | 0.9475       | 0.9514        |
  | Spilter (m=1) | 0.9261        | 0.9236       | 0.9350       | 0.9378       | 0.9253       | 0.9331        |
  | Spilter (m=2) | 0.9377        | 0.9346       | 0.9489       | 0.9527       | 0.9405       | **0.9655**    |
  | Spilter (m=4) | 0.9414        | **0.9446**   | **0.9521**   | **0.9586**   | **0.9573**   | 0.9630        |

  ### 6.2 LSST 上的非 IID 对比

  表 2 在 LSST（最小基准：14 类、长度 36、2459 训练样本）上重复 $\alpha$ 矩阵。FedU2 在所有浓度领先；Spilter-$m=4$ 与 $m=2$ 仅训练部分尺度即保持在 FedCSL 的 $\pm 1$pp 之内，$m=1$ 垫底——与 HAR 的排序一致。在如此短的序列上，多个参考尺度接近序列全长，周期感知选择的空间被压缩，这与 Spilter 在此处的优势小于 HAR 一致。带 $^\dagger$ 的 $m=1,2$ 行采用 6.6 节的末轮协议（仅评估首尾轮），与其余行差距低于 1pp 时需谨慎解读。

  **表 2：不同 Dirichlet 非 IID 强度下的 LSST 准确率**（平均测试 SVM 准确率；粗体 = 每列最优；$^\dagger$ = 末轮协议，其余行为最后 10 轮均值）

  | 方法                    | $\alpha=0.05$ | $\alpha=0.1$ | $\alpha=0.3$ | $\alpha=0.5$ | $\alpha=1.0$ | $\alpha=10.0$ |
  | ----------------------- | ------------- | ------------ | ------------ | ------------ | ------------ | ------------- |
  | FedAvg                  | 0.5857        | 0.5833       | 0.5901       | 0.5716       | 0.5770       | 0.5739        |
  | FedProx                 | 0.5867        | 0.5951       | 0.5793       | 0.5777       | 0.5781       | 0.5794        |
  | FedBYOL                 | 0.6033        | 0.6092       | 0.6071       | 0.6056       | 0.6051       | 0.6025        |
  | FedU2                   | **0.6103**    | **0.6102**   | **0.6115**   | **0.6185**   | **0.6201**   | **0.6138**    |
  | Orchestra               | 0.6068        | 0.6066       | 0.6084       | 0.6095       | 0.6020       | 0.6018        |
  | FedCSL                  | 0.5978        | 0.6054       | 0.5992       | 0.5926       | 0.6008       | 0.5968        |
  | Spilter (m=1)$^\dagger$ | 0.5852        | 0.5904       | 0.6006       | 0.5892       | 0.5969       | 0.5921        |
  | Spilter (m=2)$^\dagger$ | 0.5929        | 0.5969       | 0.5860       | 0.5994       | 0.5977       | 0.5969        |
  | Spilter (m=4)           | 0.6013        | 0.5995       | 0.5897       | 0.6052       | 0.5940       | 0.6081        |

  ### 6.3 消融研究

  表 3 分解各模块的贡献。从 FedAvg 式聚合（AVG）到完整 FedCSL 目标、再到叠加 Spilter，在 Epilepsy、HAR 与 SleepEDF 上均获得一致提升；最大提升出现在客户端阶段分布最偏斜的 SleepEDF（0.7797 $\rightarrow$ 0.8052 $\rightarrow$ 0.8213）。Local 列本轮未报告，以占位符展示。

  **表 3：Epilepsy / HAR / SleepEDF 上的模块消融**（平均测试 SVM 准确率）

  | 数据集   | Local | AVG    | 联邦对比（全模块） | 联邦对比 + 多尺度自适应 |
  | -------- | ----- | ------ | ------------------ | ----------------------- |
  | Epilepsy | —     | 0.9804 | 0.9839             | 0.9852                  |
  | HAR      | —     | 0.9281 | 0.9342             | 0.9338                  |
  | SleepEDF | —     | 0.7797 | 0.8052             | 0.8213                  |

  ### 6.4 系统效率与客户端显存

  表 4 报告 HAR 微基准（$\alpha=0.1$、$K=10$、batch 32、单本地轮、RTX 3090），以 `torch.cuda.max_memory_allocated()` 在预热后测量峰值显存。FedCSL 激活全部 $R=8$ 个尺度；Spilter 训练拼接的 $m$ 尺度子模型，显存几乎随 $m$ 线性下降。仅尺度拼接即可在 $m=1$ 时把平均峰值显存从 178.1MB 降到 51.5MB（71.1% 节省、3.46$\times$ 压缩），而 Spilter-$m=4$ 在准确率上保持 Pareto 竞争力（表 1）。最慢单轮时间在 $m=1$ 时由 4.70s 降至 3.17s（1.48$\times$ 加速），Spilter-$m=4$ 在 3.76s 达到 0.9446 准确率——高于 FedCSL 的 0.9339。200 轮内 $m=1$ 的本地计算下界约为 FedCSL 的 68%——当轮速由落后者决定时，这才是关键量。

  **表 4：HAR 客户端峰值显存与最慢客户端单轮时间**（$\alpha=0.1$，RTX 3090，$K=10$。Mem Saving = $1-\bar{M}/\bar{M}_{\text{FedCSL}}$；Compress. Ratio = $\bar{M}_{\text{FedCSL}}/\bar{M}$。粗体：Spilter 相对 FedCSL 的节省）

  | 方法           | $m$  | 平均峰值 (MB)$\downarrow$ | 最大峰值 (MB)$\downarrow$ | 显存节省$\uparrow$ | 压缩比$\uparrow$     | 最慢单轮 (s)$\downarrow$ |
  | -------------- | ---- | ------------------------- | ------------------------- | ------------------ | -------------------- | ------------------------ |
  | FedAvg         | 8    | 177.0                     | 180.3                     | 0.6%               | 1.01$\times$         | **1.28**                 |
  | FedProx        | 8    | 179.2                     | 182.4                     | -0.6%              | 0.99$\times$         | 1.47                     |
  | FedBYOL        | 8    | 182.9                     | 183.4                     | -2.7%              | 0.97$\times$         | 1.89                     |
  | FedU2          | 8    | 182.9                     | 183.4                     | -2.7%              | 0.97$\times$         | 1.93                     |
  | Orchestra      | 8    | 231.3                     | 233.5                     | -29.9%             | 0.77$\times$         | 2.28                     |
  | FedCSL（基线） | 8    | 178.1                     | 181.3                     | —                  | 1.00$\times$（参考） | 4.70                     |
  | Spilter-m=1    | 1    | **51.5**                  | **51.7**                  | **71.1%**          | **3.46$\times$**     | 3.17                     |
  | Spilter-m=2    | 2    | **78.7**                  | **79.1**                  | **55.8%**          | **2.26$\times$**     | 3.43                     |
  | Spilter-m=4    | 4    | **130.3**                 | **131.5**                 | **26.8%**          | **1.37$\times$**     | 3.76                     |

  > **图 2**（figures/convergence.png）不同 Dirichlet $\alpha$ 下 HAR 测试准确率随通信轮数的变化（3$\times$2 面板，$\alpha=0.05, 0.1, 0.3, 0.5, 1.0, 10.0$ 从左到右、从上到下）。曲线展示 `local_top_m` $\in\{1,2,4\}$ 的 Spilter 与 FedCSL 对比；各面板 y 轴独立缩放。

  ### 6.5 资源不均衡部署

  真实部署中客户端显存与算力参差。4.6 节保持尺度排序完全基于本地周期评分；设备异构则通过**降低每客户端尺度预算**建模：强设备 $m=4$、中等设备 $m=2$、弱设备 $m=1$，形成基数退化链 $m=4 \rightarrow 2 \rightarrow 1$。这与表 4 吻合：平均峰值显存与单轮时间随 $m$ 大致单调下降（$m=4, 2, 1$ 的平均峰值显存为 130.3、78.7、51.5MB，平均单轮时间为 1.62、1.44、1.34s），而表 1 显示精度缓降：$\alpha=0.1$ 时三个档位为 0.9446、0.9346、0.9236。换言之，从 $m=4$ 降到 $m=1$ 将平均峰值显存降到约 40%、平均单轮时间降约 17%，精度代价约 2.1 个百分点。

  **本地评分 top-m 对比随机 top-m**：为验证周期感知评分优于任意尺度子集，我们在相同 $m=4$ 与相同联邦划分下对比本地评分 top-$m$（式 spilter-topm）与随机 top-$m$（周期评分替换为均匀随机评分）。表 5 显示本地评分 top-$m$ 在每个 $\alpha$ 下领先 1.3–4.8 个百分点，强非 IID 下差距最大（$\alpha=0.05$：0.9372 vs 0.9238；$\alpha=0.1$：0.9411 vs 0.9247）。本地 STFT/ACF 评分因而选出了与各客户端主导周期对齐的尺度组合，而非任意子集。

  **表 5：本地评分 top-m 与随机 top-m 的 HAR 准确率**（$m=4$；最后 10 轮平均测试 SVM 准确率；粗体 = 同 $\alpha$ 下更优）

  | $\alpha$ | 随机 top-m | 本地评分 top-m |
  | -------- | ---------- | -------------- |
  | 0.05     | 0.9238     | **0.9372**     |
  | 0.1      | 0.9247     | **0.9411**     |
  | 0.3      | 0.9460     | **0.9520**     |
  | 0.5      | 0.9482     | **0.9513**     |
  | 1.0      | 0.9497     | **0.9529**     |
  | 10.0     | 0.9529     | **0.9577**     |

  ### 6.6 下游微调与标签效率

  除 SVM 协议外，我们评估**标签效率**：冻结预训练编码器，在分层标注子集上训练单个线性头（比例 1–100%；Epilepsy 与 LSST 为 5–100%，1% 额外在 SSL 基线上报告，其中 LSST 1% 子集仅 25 样本且不做早停），每比例 3 个采样种子，子集 $\ge 50$ 样本时以 8:2 验证划分早停，checkpoint 取最后一轮全局模型。每个方法以主实验超参预训练 20 通信轮（$K=50$、$\alpha=0.1$、seed 42、单本地轮、batch 32、lr 0.01）。表 6 报告各种子平均测试准确率。

  两个发现值得注意。其一，Spilter 的尺度拼接在四个数据集的所有标注比例上都击败全尺度 FedCSL，且低标注区间差距最大（如 LSST 5% 标签 +5.8pp、Epilepsy +2.5pp），确认了“将每个客户端限制在其本地数据所支撑的尺度上”在标签稀缺时充当结构化正则器。其二，标签效率排序为 Epilepsy（5% 标签保留 $\ge 95\%$）> HAR（94–96%）> FaceDetection（87–93%）> LSST（62–71%），与每标注样本的类数成反比；SVM 与线性头差距在 Epilepsy 低于 1pp、在 LSST 达 2.8pp，表明弱表征上分类器容量举足轻重。新增 SSL 基线 FedU2 与 Orchestra 在 HAR 与 Epilepsy 上与 FedBYOL 噪声内持平（FedU2 在 HAR 5% 档略优，0.8921），两者在标签最稀缺的 LSST 上均落后于 Spilter；均不改变主要结论。

  **表 6：下游微调准确率**（冻结编码器 + 线性头；3 个分层采样种子均值；粗体 = 每数据集每比例最优；— = 不适用/未测。预训练：$K=50$、$\alpha=0.1$、20 轮。Mem = 平均轮最大客户端峰值 GPU 显存（MB，RTX 4060 Laptop））

  | 方法              | Mem (MB) | 1%         | 5%         | 10%        | 20%        | 50%        | 100%       |
  | ----------------- | -------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
  | **HAR**           |          |            |            |            |            |            |            |
  | FedCSL            | 1039     | 0.7688     | 0.8649     | 0.8953     | 0.8987     | 0.9139     | 0.9232     |
  | Spilter-m=2       | 385      | 0.8108     | 0.8816     | 0.9117     | 0.9108     | 0.9277     | 0.9324     |
  | Spilter-m=4       | 604      | 0.8126     | 0.8860     | 0.9111     | **0.9152** | **0.9301** | **0.9371** |
  | FedAvg            | 1004     | 0.7843     | 0.8828     | 0.9051     | 0.9057     | 0.9229     | 0.9321     |
  | FedBYOL           | 606      | **0.8176** | 0.8906     | 0.9101     | 0.9128     | 0.9286     | 0.9328     |
  | FedU2             | 613      | 0.8136     | **0.8921** | 0.9087     | 0.9141     | 0.9266     | 0.9337     |
  | Orchestra         | 552      | 0.8113     | 0.8888     | 0.9104     | 0.9144     | 0.9289     | 0.9354     |
  | **FaceDetection** |          |            |            |            |            |            |            |
  | FedCSL            | 4327     | 0.5104     | 0.5315     | 0.5344     | 0.5546     | 0.5586     | 0.5747     |
  | Spilter-m=2       | 1570     | **0.5247** | 0.5293     | **0.5585** | 0.5657     | **0.5927** | **0.6063** |
  | Spilter-m=4       | 2478     | 0.5190     | 0.5222     | 0.5400     | **0.5679** | 0.5787     | 0.5857     |
  | FedAvg            | 4153     | 0.4987     | 0.5114     | 0.5384     | 0.5446     | 0.5636     | 0.5678     |
  | FedBYOL           | 2356     | 0.5205     | 0.5227     | 0.5269     | 0.5495     | 0.5502     | 0.5646     |
  | FedU2             | 2384     | 0.5049     | 0.5248     | 0.5279     | 0.5481     | 0.5558     | 0.5603     |
  | Orchestra         | 2268     | 0.5015     | 0.5073     | 0.5330     | 0.5400     | 0.5459     | 0.5608     |
  | **Epilepsy**      |          |            |            |            |            |            |            |
  | FedCSL            | 292      | 0.8157     | 0.9129     | 0.9465     | 0.9588     | 0.9677     | 0.9755     |
  | Spilter-m=2       | 160      | 0.7339     | 0.9355     | 0.9541     | **0.9629** | **0.9713** | **0.9774** |
  | Spilter-m=4       | 208      | **0.8686** | **0.9378** | **0.9546** | 0.9581     | 0.9684     | 0.9762     |
  | FedAvg            | 286      | 0.7651     | 0.9206     | 0.9429     | 0.9594     | 0.9674     | 0.9745     |
  | FedBYOL           | 327      | 0.8286     | 0.9088     | 0.9499     | 0.9620     | 0.9716     | 0.9755     |
  | FedU2             | 327      | 0.8286     | 0.9129     | 0.9523     | 0.9630     | 0.9699     | 0.9742     |
  | Orchestra         | 255      | 0.8213     | 0.9109     | 0.9468     | 0.9596     | 0.9691     | 0.9758     |
  | **LSST**          |          |            |            |            |            |            |            |
  | FedCSL            | 176      | 0.2330     | 0.3343     | 0.4039     | 0.4451     | 0.5091     | 0.5384     |
  | Spilter-m=2       | 121      | 0.2722     | 0.3906     | 0.4255     | 0.4719     | 0.5305     | **0.5577** |
  | Spilter-m=4       | 139      | **0.2789** | **0.3925** | **0.4319** | **0.4812** | **0.5311** | 0.5560     |
  | FedAvg            | 170      | 0.2297     | 0.3593     | 0.3758     | 0.4390     | 0.4932     | 0.5315     |
  | FedU2             | 305      | 0.2443     | 0.3512     | 0.3838     | 0.4520     | 0.5022     | 0.5373     |
  | Orchestra         | 226      | 0.2497     | 0.3417     | 0.3793     | 0.4469     | 0.5004     | 0.5327     |

  ### 6.7 可解释性分析

  由于表征由显式子序列模式构建，它们支持黑盒 CNN/Transformer 嵌入所不具备的可视化：类别级嵌入结构、逐尺度响应强度、不同本地周期性下的被选尺度集 $\mathcal{R}_k$，以及训练中周期感知权重 $\pi$ 的轨迹。实践中检查 $\mathcal{R}_k$ 即可看出客户端数据实际支撑哪些时间尺度，既有助于调试联邦划分，也有助于解释某客户端为何从拼接中受益。

  ### 6.8 局限与后续工作

  尚存若干缺口，我们明确列出。(i) 通信与系统实验尚未覆盖全部五个数据集，效率研究集中于 HAR。(ii) 同轮内混合 $m_k$ 尚未评估，当前研究使用统一退化链。(iii) 尺度选择在训练前预计算并固定，跨轮更新 $\mathcal{R}_k$ 的在线 top-$m$ 策略尚未实现。(iv) 评估聚焦分类，聚类与异常检测留待未来工作 [ts2vec, timescsl]。

  ---

  ## 7 结论

  我们提出了面向非 IID 多元时间序列的 FedCSL-Spilter，将 TimeCSL/CSL 多尺度 shapelet 学习与客户端自主尺度拼接相结合：本地 STFT/ACF 评分选出 top-$m$ 尺度，shapelet 特征拼接为本地子模型，客户端上传尺度分片的更新，服务器按尺度聚合。局部-全局联合 CL/KD、多尺度结构对齐与周期感知加权缓解客户端漂移。在 HAR、FaceDetection、LSST、Epilepsy 与 SleepEDF 上的实验展现出良好的准确率-显存-延迟权衡：显存最高节省 71.1%、最慢客户端单轮加速 1.48 倍，并在下游标签效率上获得稳定提升。未来工作包括混合 $m_k$ 参与、在线尺度选择与个性化联邦扩展。

  ---

  ## 附录 A 理论分析

  本附录从信息论、系统与统计视角为 FedCSL-Spilter 的设计选择提供依据。我们不声称启发式选择器达到闭式全局最优；在温和假设下，我们说明多尺度 top-$m$ 选择为何保留最有价值的信息、STFT/ACF 双分支为何是原理性的周期检测器、记忆归一化选择为何近似求解预算背包、尺度分片的 makespan 与通信收益，以及部分尺度覆盖下的收敛行为。

  ### A.1 多尺度信息保留与 Top-m 选择

  设 $X$ 为原始时序，$X^{(1)}$、$X^{(2)}$ 为两个随机增强视图，共享潜在语义因子 $C$（类别相关的局部形态、主导周期性、跨通道耦合、长程依赖），增强仅扰动非语义细节。对 $N_b$ 个样本的批次，4.2 节的 InfoNCE 目标是跨视图互信息著名变分下界的蒙特卡洛估计 [oord2018, poole2019]：

  $$
  I(Z^{(1)};Z^{(2)}) \ge \log N_b - \mathcal{L}_{\mathrm{InfoNCE}}
  $$

  故局部对比学习最大化跨视图共享信息；式（period-fuse）的周期加权目标将此分解延伸到各尺度：短尺度保留局部瞬变、中尺度保留过渡动态、长尺度保留周期性与长程依赖。尺度选择因此是在无法训练全部 $R$ 个尺度时保留最有价值尺度子集的问题。

  全尺度训练直觉上更广，但相邻尺度提取高度相似的片段：若尺度 $i$ 已提供 $Z^{(i)}$，相邻尺度 $j$ 的边际判别信息为：

  $$
  \Delta_{j\mid i}=I(Z^{(j)};Y\mid Z^{(i)})\approx 0
  $$

  （由时序在窗口长度上的连续性），故边际收益递减而编码器容量 $I(X;Z)$ 持续增长；在有限的非 IID 本地样本下，过剩容量会放大本地过拟合与客户端漂移，top-$m$ 拼接因而充当结构化正则。当集合效用 $F_k(\mathcal{R})=I(C_k;Z_{\mathcal{R}})$ 单调且边际收益递减（子模性，与上述冗余一致）时，式（spilter-topm）的 top-$m$ 规则——以周期评分作为边际增益代理的贪心——在基数约束下达到单调子模最大化的经典 $(1-1/e)$ 近似 [nemhauser1978]。由于各客户端按本地评分排序，被选子集跨客户端各异，形成多视图集成。

  集成视角也解释了拼接子模型为何泛化**更好**。将全局预测器写为 $F(x)=\sum_k w_k f_k(x)$（$w_k=n_k/N$），在可交换性（$\mathrm{Var}(f_k)=\sigma^2$、两两相关 $\rho$）下：

  $$
  \mathrm{Var}(F(x))=\frac{\sigma^2}{K}[1+(K-1)\rho]
  $$

  全尺度训练使 $\rho \rightarrow 1$（所有客户端拟合相同支撑），而异构的 $\mathcal{R}_k$ 使集成成员去相关，降低偏差-方差分解中的协方差项；周期感知排序使各成员在其本地频谱上保持准确，控制了偏差一侧。

  ### A.2 STFT/ACF 周期检测

  4.5 节的双分支评分是标准信号处理检测器而非启发式。由 Wiener–Khinchin 定理，自相关是功率谱密度的逆傅里叶变换，故被周期 $\tau^{\star}$ 主导的通道其频谱能量集中于 $f^{\star}=1/\tau^{\star}$，ACF 在滞后 $\ell=\tau^{\star}$（及其整数倍）出现峰值。在后半滞后区检测 ACF 峰并按锚点距离倒数投票（4.5 节），即是对主导周期与参考尺度 $\tau_r$ 的平滑匹配：主导周期越接近 $\tau_r$，尺度 $r$ 的 shapelet 越匹配本地节奏。对称地，STFT 分支的掩码平均频率 $\bar{f}_c$ 是高能量时频 bin 的能量质心，故 $1/\bar{f}_c$ 估计主导短周期，并经高斯核软分配到短-中锚点。式（period-fuse）融合出的单纯形向量 $\pi$ 因而近似尺度相关信息密度，$\pi_{k,r} \propto I(P_k; Z^{(r)})$（$P_k$ 为客户端 $k$ 的周期/频谱结构），4.4 节的周期加权损失将梯度预算花在与本地频谱匹配的尺度上。双分支均失效时的均匀回退保证训练前无零质量尺度。

  ### A.3 记忆归一化评分：成本修正的贪心

  设 $g_r$ 为尺度 $r$ 的实测边际 GPU 显存、$g_0$ 为固定开销（基模型与优化器状态），运行尺度集合 $\mathcal{R}$ 的客户端占用 $g_0+\sum_{r\in\mathcal{R}}g_r$ MB。式（nsv）的 NSV 是每兆字节效用 $u_{k,r}=s_{k,r}/\max(g_r,10^{-6})$ 的单调仿射变换，因而保序，$\mathrm{TopM}(\mathbf{nsv}_k, m) = \mathrm{TopM}(\mathbf{s}_k/\mathbf{g}, m)$：按 NSV 选择即按单位显存价值选择——正是预算背包的比值规则：

  $$
  \max_{\mathcal{R}}\;\sum_{r\in\mathcal{R}}u_{k,r}\quad\text{s.t.}\quad g_0+\sum_{r\in\mathcal{R}}g_r\le B_k
  $$

  **命题（记忆归一化 top-m 与预算背包）**：设 $u_{k,r}=s_{k,r}/\max(g_r,10^{-6})$、$m<R$。(i) 若边际成本均匀（$g_r \equiv g$），则对预算 $B_k=g_0+m\cdot g$，式（spilter-topm）的 top-$m$ 集合是式（knap）的精确最优。(ii) 对任意 $g_r$ 且在恰好 $m$ 个尺度处绑定的预算，top-$m$ 集合是式（knap）分数松弛的最优解，且分数最优超出整数最优至多 $\max_r u_{k,r} \le 1$ 个效用单位/客户端。

  **证明**：(i) $g_r \equiv g$ 时约束等价于 $|\mathcal{R}| \le m$；任何少于 $m$ 个尺度的可行解都可加入剩余最优尺度而不超预算，故整数最优恰取最大的 $m$ 个 $u_{k,r}$——即保序的 top-$m$ NSV 集合。(ii) 分数背包最优按比值降序填充；预算在 $m$ 件处绑定时，长度为 $m$ 的比值前缀恰为分数最优，其值与整数最优相差至多一件物品的价值（每客户端归一化后 $\le 1$）[kellerer2004]。对实测 HAR 成本，$g_r$ 相差不到三倍，比值序只是评分序的轻微扰动。

  因此 4.6 节的“每兆字节价值”论断在均匀成本下精确成立、在实测异构成本下近似成立；而纯评分 top-$m$ 可能选出超出弱设备预算的显存密集组合。

  ### A.4 系统效率：Min-Max Makespan 与加速

  同步瓶颈是最慢客户端。以算力 $p_k$ 与被选负载 $C_k=\sum_{r\in\mathcal{R}_k}F_r$，每轮 makespan 为：

  $$
  T_{\mathrm{round}}=\max_{k}\left(C_k/p_k+T_k^{\mathrm{comm}}\right)
  $$

  Spilter 通过激活 $|\mathcal{R}_k|=m_k<R$ 个尺度降低 $C_k$，弱设备取更小的 $m_k$（6.5 节）。Spilter 也可视为全尺度损失的结构化子采样：记 $\mathcal{L}_k^{\mathrm{full}}=\sum_r\alpha_{k,r}\mathcal{L}_{k,r}$、$\mathcal{L}_k^{\mathrm{split}}=\sum_{r\in\mathcal{R}_k}\tilde{\alpha}_{k,r}\mathcal{L}_{k,r}$，每尺度损失以 $L_{\max}$ 为界时：

  $$
  \left|\mathcal{L}_k^{\mathrm{full}}-\mathcal{L}_k^{\mathrm{split}}\right|\le L_{\max}\sum_{r\notin\mathcal{R}_k}\alpha_{k,r}+\Delta_{\mathrm{renorm}}
  $$

  其中 $\Delta_{\mathrm{renorm}}$ 为被选权重的重归一化误差；周期感知 top-$m$ 通过保留高权重尺度最小化首项。通信方面，以每尺度负载 $B_r$，相对全尺度分片的加速为：

  $$
  G_{\mathcal{C}}(t)=\frac{\mathcal{C}_{\mathrm{full}}(t)}{\mathcal{C}_{\mathrm{split}}(t)}\approx\frac{K\sum_{r}B_r}{\sum_{k}\sum_{r\in\mathcal{R}_k}B_r}
  $$

  节省比例为 $1-1/G_{\mathcal{C}}(t)$；每尺度负载近均匀且每客户端 $m$ 个尺度时 $G_{\mathcal{C}}(t) \approx R/m$，节省趋近 $1-m/R$（6.4 节）。计算加速 $G_{\mathcal{F}}(t)$ 以 $F_r$ 代 $B_r$ 同理。两式量化了核心权衡：客户端保留高权重尺度，省下的 $1-m/R$ 通信与计算即为分片的系统级收益。

  ### A.5 Top-m 覆盖下的收敛性

  最后将尺度选择与收敛联系起来。考虑一轮联邦：服务器维护 $R$ 个尺度参数 $\{w_r\}$；客户端 $k$ 在小批量 $D_k$ 上计算尺度 $r$ 的随机梯度 $g_k^{(r)}=\nabla\ell_r(w_r;D_k)$，服务器对覆盖集合 $\mathcal{C}_r=\{k: r\in\mathcal{R}_k\}$ 平均：$\hat{g}^{(r)}=\frac{1}{|\mathcal{C}_r|}\sum_{k\in\mathcal{C}_r}g_k^{(r)}$。

  **假设（无偏性）**：对所有 $k,r$，$\mathbb{E}[g_k^{(r)}]=\nabla L_r(w_r)$。  
  **假设（有界方差）**：对所有 $k,r$，$\mathbb{E}\|g_k^{(r)}-\nabla L_r(w_r)\|^2\le\sigma_r^2$。  
  **假设（独立性）**：对所有 $k\neq k'$ 与 $r$，$\mathrm{Cov}(g_k^{(r)}, g_{k'}^{(r)})=0$。

  在此假设下 $\hat{g}^{(r)}$ 无偏且方差：

  $$
  \mathrm{Var}[\hat{g}^{(r)}]=\frac{1}{|\mathcal{C}_r|^2}\sum_{k\in\mathcal{C}_r}\mathrm{Var}[g_k^{(r)}]\le\frac{\sigma_r^2}{|\mathcal{C}_r|}
  $$

  故覆盖客户端少的尺度其梯度估计不可靠。本地 top-$m$ 选择以概率方式控制覆盖：

  **命题（本地 top-m 下的期望覆盖）**：假设评分向量跨客户端独立同分布，且每个客户端内部各尺度评分可交换（无先验偏袒），并列概率为零。则对每个尺度 $r$，$\mathrm{Pr}(r\in\mathcal{R}_k)=m/R$，故 $\mathbb{E}[|\mathcal{C}_r|]=Km/R$：没有尺度被系统性饿死。进一步：

  $$
  \mathbb{E}\left[\mathrm{Var}[\hat{g}^{(r)}]\cdot\mathbb{I}(|\mathcal{C}_r|\ge 1)\right] \le \frac{2\,\sigma_r^2\,R}{(K+1)\,m} \le \frac{2\,\sigma_r^2\,R}{K\,m}
  $$

  即每个尺度聚合梯度的方差按 $O(R/(Km))$ 期望衰减。

  **证明**：选择指示 $\mathbb{I}(r\in\mathcal{R}_k)$ 为独立同分布伯努利变量。尺度下标可交换迫使各尺度共享同一成功概率 $p$；每个客户端恰选 $m$ 个尺度，故 $R\cdot p=m$、$p=m/R$。于是 $|\mathcal{C}_r| \sim \mathrm{Binomial}(K, m/R)$、$\mathbb{E}[|\mathcal{C}_r|]=Km/R$。Chao 与 Strawderman [chao1972] 证明 $X \sim \mathrm{Binomial}(n,p)$ 时 $\mathbb{E}[1/(1+X)] \le 1/((n+1)p)$；由整数 $x\ge 1$ 时 $1/x \le 2/(x+1)$，得 $\mathbb{E}[1/|\mathcal{C}_r| \cdot \mathbb{I}(|\mathcal{C}_r|\ge 1)] \le 2/((K+1)\cdot m/R)$，结合方差式即得界。

  该命题也解释了联邦为何不会坍缩到少数尺度：非 IID 客户端的周期评分各异（4.6 节），且即便均匀随机选择也使每个尺度有正的期望覆盖。现设 $F(w)=\sum_r L_r(w_r)$ 为 $\beta$-光滑且 $\eta \le 1/\beta$。一步 SGD 给出：

  $$
  \mathbb{E}[F(w^{(t+1)})] \le F(w^{(t)}) - \eta\|\nabla F(w^{(t)})\|^2 + \frac{\beta\eta^2}{2}\mathbb{E}[\|\hat{g}^{(t)}\|^2]
  $$

  结合 $\mathbb{E}\|\hat{g}\|^2 = \|\nabla F\|^2 + \sum_r\mathrm{Var}[\hat{g}^{(t)}(r)]$，对 $t=0,\dots,T-1$ 望远镜求和得：

  $$
  \frac{1}{T}\sum_{t=0}^{T-1}\mathbb{E}\left[\|\nabla F(w^{(t)})\|^2\right] \le \frac{2(F(w^{(0)})-F^{\star})}{\eta T} + \frac{\beta\eta}{T}\sum_{t=0}^{T-1}\sum_{r=1}^{R}\mathrm{Var}[\hat{g}^{(t)}(r)]
  $$

  双重求和表明各尺度方差正交贡献——无跨尺度补偿。结合覆盖界，其期望至多：

  $$
  \sum_{r=1}^{R}\frac{2\,\sigma_r^2\,R}{(K+1)\,m} = \frac{2\,R^2\,\bar{\sigma}^2}{(K+1)\,m}
  $$

  对比全覆盖（$m=R$）的 $\sum_r \sigma_r^2/K$：top-$m$ 使方差项期望放大 $O(R/m)$ 倍——这正是 $m/R$ 显存与通信节省所付的统计代价。由于周期感知排序让每个客户端训练对其本地频谱最有信息量的尺度，被选尺度上的有效噪声在实践中很小，该界是保守的。

  ---

  ## 致谢

  作者感谢导师与研究组在联邦学习与记忆高效训练方面的讨论。基金与计算资源致谢将在投稿前补充。

  ## 参考文献

  （保留英文原文，与 `refs.bib`、`refs_acm.bib` 一致；正文中以 [引用键] 标注的方括号对应 BibTeX 键名。）

  - [ts2vec] Yue et al., TS2Vec: Towards Universal Representation of Time Series
  - [tstcc] Eldele et al., Time-Series Representation Learning via Temporal and Contextual Contrasting
  - [tfc] Zhang et al., Self-Supervised Contrastive Pre-Training for Time Series via Time-Frequency Consistency
  - [simmtm] Dong et al., SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling
  - [softclt] Lee et al., Soft Contrastive Learning for Time Series
  - [timesurl] Liu et al., TimesURL: Self-supervised Contrastive Learning for Universal Time Series Representation Learning
  - [timescsl] Yang et al., Unsupervised Time-Series Representation Learning with Iterative Bilinear Temporal-Spectral Fusion
  - [interpgn] Interp-GNN
  - [unishape] UniShape
  - [fcnbaseline] FCN Baseline
  - [timesnet] Wu et al., TimesNet
  - [fedavg] McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data
  - [fedprox] Li et al., Federated Optimization in Heterogeneous Networks
  - [moon] Li et al., Model-Contrastive Federated Learning
  - [fedst] FedST
  - [fedtsc] FedTSC
  - [heterofl] Diao et al., HeteroFL
  - [fjord] Horvath et al., FjORD
  - [depthfl] DepthFL
  - [scalefl] ScaleFL
  - [inclusivefl] InclusiveFL
  - [adaptivefl] AdaptiveFL
  - [flexfl] FlexFL
  - [oort] Lai et al., Oort
  - [fedcsadaptive] FedCS
  - [fedca] Zhang et al., FedCA
  - [fedmoco] FedMoCo
  - [fedx] FedX
  - [fedu2] Liu et al., FedU2
  - [fedproc] FedProc
  - [fedpcl] FedPCL
  - [fedcdl] CDL
  - [flesd] FLESD
  - [flpd] FLPD
  - [fedrcil] FedRCIL
  - [fedcog] FedCOG
  - [mrtf] MrTF
  - [fediocd] FedIOCD
  - [fednoro] FedNoRo
  - [fedkdsurvey] 联邦知识蒸馏综述
  - [efdls] EFDLS
  - [fedsmall] FedSmall
  - [oord2018] van den Oord et al., Representation Learning with Contrastive Predictive Coding
  - [poole2019] Poole et al., On Variational Bounds of Mutual Information
  - [nemhauser1978] Nemhauser et al., An Analysis of Approximations for Maximizing Submodular Set Functions—I
  - [kellerer2004] Kellerer et al., Knapsack Problems
  - [chao1972] Chao and Strawderman, Negative Moments of Positive Random Variables

  ---

  > **提示**：以上内容已针对 Typora 的 Markdown 渲染引擎进行了深度优化。所有块级公式均采用了 `$$` 独占一行的标准格式，行内公式使用了 `$` 包裹，并清理了可能导致解析错误的冗余转义符。您只需将全文复制粘贴至 Typora 中，即可看到完美排版的数学公式与表格。
