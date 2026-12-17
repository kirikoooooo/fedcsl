如果让我从头设计一套 **Federated Multi-Scale Shapelet Contrastive Learning（Fed-MS-SCL）**，我不会继续沿用传统对比学习的思路，也不会把四五种现成损失简单叠加。

我会围绕 Shapelet 的三个独特属性设计损失：

1. **距离响应具有可解释性**：Shapelet 通过与时间序列的最小匹配距离描述局部模式。
2. **多尺度之间存在结构关系**：短、中、长尺度 Shapelet 可能共同描述同一个潜在事件。
3. **联邦客户端具有异质性**：不同客户端的数据分布不同，学习到的尺度特征和激活关系也不同。

结合你的 FedCSL-Spilter 框架，还有一个必须保留的约束：客户端可能只选择部分尺度训练，并且只上传这些尺度的参数。因此，损失函数不能要求每个客户端都具有完整的多尺度表示。

我设计了五种机制。其中前三种是我认为最值得作为论文核心的，后两种可以作为增强机制。

# **一、先统一 Shapelet 表示定义**

假设客户端 \\(k\\) 获得时间序列：

\\[ X\in\mathbb R^{C\times T} \\]

服务器维护 \\(R\\) 个尺度的 Shapelet 集合：

\\[ \mathcal S^{(r)} = \\{s_1^{(r)},\ldots,s\_{M_r}^{(r)}\\} \\]

对于第 \\(r\\) 个尺度，第 \\(i\\) 个 Shapelet 的最小距离为：

\\[ d_i^{(r)}(X) = \min_t \operatorname{dist} \left( s_i^{(r)},X\_{t:t+L_r} \right) \\]

将一个尺度的距离响应组合起来：

\\[ D_X^{(r)} = [d_1^{(r)}(X),\ldots,d\_{M_r}^{(r)}(X)] \\]

经过尺度特定的投影头：

\\[ Z_X^{(r)}=g_r(D_X^{(r)}) \\]

最终：

\\[ Z_X= [Z_X^{(1)},Z_X^{(2)},\ldots,Z_X^{(R)}] \\]

这里有一个重要原则：

**后面所有涉及实例内部结构的损失，都优先使用最小距离标量、距离响应向量及其统计关系，不直接使用 Shapelet 的时间匹配位置。**

这样可以保留 Shapelet 的位置不变特性。

同时定义客户端实际训练的尺度集合：

\\[ \mathcal R_k\subseteq\\{1,\ldots,R\\} \\]

所有本地损失只对有效尺度及其有效尺度组合计算。

# **二、我设计的五种对比损失**

## **Loss 1：多尺度实例内部关系对比**

Multi-Scale Intra-instance Relational Contrast，简称 **MIRC**

最推荐作为核心损失

### **2.1 核心思想**

传统 InfoNCE 比较的是：

\\[ X_i \leftrightarrow X_j \\]

我希望改变对比对象：

\\[ Z_X^{(r)} \leftrightarrow Z_X^{(s)} \\]

也就是：

**不比较不同时间序列，而是比较同一个时间序列内部不同尺度 Shapelet 的结构关系。**

为什么这样设计？

例如，一段时间序列中：

- 短尺度 Shapelet 检测到了局部尖峰；
- 中尺度 Shapelet 检测到了连续振荡；
- 长尺度 Shapelet 检测到了一个完整周期。

这些距离响应并不是独立的，它们可能具有一定的关联。

我们希望模型学会这种跨尺度关联。

### **2.2 数学设计**

先计算不同尺度之间的关系矩阵：

\\[ G_X(r,s) = \operatorname{sim} \left( Z_X^{(r)},Z_X^{(s)} \right) \\]

其中：

\\[ \operatorname{sim}(a,b) = \frac{a^\top b} {\\|a\\|\\|b\\|+\epsilon} \\]

然后构造两个增强视图：

\\[ X^q=\mathcal T_q(X) \\]

\\[ X^k=\mathcal T_k(X) \\]

分别得到：

\\[ G_X^q,\quad G_X^k \\]

我们希望同一实例经过不同增强后，其跨尺度结构关系保持相对稳定：

\\[ \boxed{ \mathcal L\_{\mathrm{MIRC}} = \sum\_{r,s\in\mathcal R_k} w\_{rs} \left( G_X^q(r,s)-G_X^k(r,s) \right)^2 } \\]

其中 \\(w\_{rs}\\) 是尺度关系权重。

这里有一个关键点：

它不是要求不同尺度的特征相等，而是要求不同尺度之间的关系在增强前后保持一致。

这非常重要。

因为短尺度和长尺度本来就应该学习不同的特征。如果直接要求：

\\[ Z_X^{short}=Z_X^{long} \\]

反而会破坏多尺度表示的差异性。

### **2.3 如何进一步增强？**

可以加入全局关系教师：

\\[ G\_{\mathrm{global}}(r,s) \\]

然后：

\\[ \mathcal L\_{\mathrm{MIRC}}^{\*} = \mathcal L\_{\mathrm{MIRC}} + \eta \sum\_{r,s} w\_{rs} \left( G_X^q(r,s) - G\_{\mathrm{global}}(r,s) \right)^2 \\]

这里不建议让所有样本严格匹配同一个全局关系矩阵。更合理的是使用条件化的关系教师，或者只约束统计分布，以保留客户端个性化结构。

### **2.4 为什么我认为它值得做？**

它有三个优点：

- 不依赖跨客户端样本 ID 对齐。
- 不需要构造传统的实例级负样本。
- 能够直接约束多尺度 Shapelet 的结构关系。

而且，计算主要发生在尺度数量 \\(R\\) 上，而不是全部 Shapelet 参数上。

当尺度数量较小时，关系矩阵开销很低。

**这是我最推荐的第一个核心损失。**

## **Loss 2：全局原型引导的尺度分布对比**

Federated Prototype Distribution Contrast，简称 **FPDC**

最推荐作为联邦核心损失

### **2.5 核心思想**

我不建议直接让客户端本地特征与服务器全局特征做 MSE。

原因是：

不同客户端的 Non-IID 数据可能使得本地表示分布发生变化。

如果强制：

\\[ Z\_{\mathrm{local}}=Z\_{\mathrm{global}} \\]

很可能破坏本地特有的模式。

我更希望：

**客户端不必拥有与全局模型完全相同的表示，但应该理解全局模型中的尺度语义结构。**

因此，引入尺度条件化的全局原型库。

### **2.6 原型构建**

服务器维护：

\\[ \mathcal P^{(r)} = \\{ p_1^{(r)},p_2^{(r)},\ldots,p_K^{(r)} \\} \\]

每个尺度维护 \\(K\\) 个原型。

例如：

**全局尺度原型库**

**Short**

P₁ P₂ P₃

**Middle**

P₁ P₂ P₃

**Long**

P₁ P₂ P₃

每个尺度独立维护原型，避免不同尺度的特征被错误地映射到同一个语义空间。

客户端计算本地表示与全局原型的相似度：

\\[ q\_{i,j}^{(r)} = \frac{ \exp(\operatorname{sim}(z_i^{(r)},p_j^{(r)})/\tau) }{ \sum\_{l=1}^{K} \exp(\operatorname{sim}(z_i^{(r)},p_l^{(r)})/\tau) } \\]

这里 \\(q\\) 是一个软分配分布。

### **2.7 构造全局教师分布**

服务器利用 EMA 更新全局原型，并生成教师分布：

\\[ q\_{i,j}^{G,(r)} = \operatorname{Softmax} \left( \frac{\operatorname{sim}(z\_{i,G}^{(r)},p_j^{(r)})} {\tau_G} \right) \\]

其中全局教师可以是客户端当前模型的 EMA 版本，或服务器聚合模型的停止梯度分支。

然后客户端学习：

\\[ \boxed{ \mathcal L\_{\mathrm{FPDC}} = \sum\_{r\in\mathcal R_k} D\_{\mathrm{KL}} \left( q_i^{G,(r)} \middle\\| q_i^{L,(r)} \right) } \\]

这里有一个需要注意的地方：如果本地和全局教师没有共同输入样本，就不能直接逐样本计算上述 KL。此时应该改成批次级原型分配分布匹配，或者使用共享的无标签公共参考样本。

### **2.8 为什么不用直接 MSE？**

因为 MSE 只关注两个向量的数值距离。

而原型分布对比关注：

- 当前样本属于哪些全局模式；
- 与哪些原型接近；
- 不同原型之间的相对匹配关系。

即使本地特征有一定偏移，只要其语义分配仍然合理，也可以保留。

为了避免所有样本都分配到同一个原型，需要增加适度的原型利用率约束：

\\[ \mathcal L\_{\mathrm{usage}} = D\_{\mathrm{KL}}(\bar q\\|\pi) \\]

其中 \\(\pi\\) 可以是根据历史统计得到的非均匀目标分布，而不一定要求所有原型均匀使用。

**这是我推荐的第二个核心损失。**

## **Loss 3：跨尺度掩码预测对比**

Masked Cross-Scale Predictive Contrast，简称 **MCPC**

最推荐作为实例内部自监督任务

### **2.9 核心思想**

我认为 Shapelet 最大的优势之一，就是它可以自然地分解出不同时间尺度的信息。

那么，我们能不能让模型学习：

**如果知道了一个序列的部分尺度模式，能否推断出它缺失的其他尺度模式？**

这比简单要求短尺度和长尺度特征相似更合理。

例如：

[BLOG | Samsung Research](https://images.openai.com/static-rsc-4/jQNTkX3EnKtDfSXAb0fUlCAcJLB9rNdj2xg-6qlFS773St5dik97LpjNitz6puU-9vR3r7Lv002pm8bVnvMOIaVg_Okv-TbXVkcpiQh4dMhUL_VLbno1sUOCmTCJpOcNv0QLdgT9DvH_pML5tRPZp0mZW0QaIzLqBDbQUGExHqk?purpose=inline)

[research.samsung.com](https://research.samsung.com/blog/The-Resolution-Hypothesis-Discovering-how-Time-Scale-Maps-to-Health-Outcomes?utm_source=chatgpt.com)

假设一个实例有三个尺度：

\\[ Z_X= [ Z_X^{short}, Z_X^{middle}, Z_X^{long} ] \\]

随机遮蔽中尺度：

\\[ \widetilde Z_X= [ Z_X^{short}, \text{MASK}, Z_X^{long} ] \\]

预测：

\\[ \hat Z_X^{middle} = f\_{\theta} \left( Z_X^{short},Z_X^{long},e\_{middle} \right) \\]

然后计算：

\\[ \boxed{ \mathcal L\_{\mathrm{MCPC}} = \sum\_{r\in\mathcal R_k} m_r \left\\| \hat Z_X^{(r)} - \operatorname{sg}(Z_X^{(r)}) \right\\|\_2^2 } \\]

其中：

- \\(m_r\\)：是否遮蔽尺度 \\(r\\)；
- \\(e_r\\)：尺度编码；
- \\(\operatorname{sg}\\)：停止梯度。

### **2.10 它和传统预测编码有什么区别？**

普通预测编码通常强调：

利用局部特征预测其他特征。

这里我希望强调：

利用多尺度 Shapelet 的结构信息预测缺失尺度。

因此它有更强的 Shapelet 解释性。

而且，可以引入全局教师：

\\[ \hat Z_X^{(r)} \rightarrow Z\_{X,G}^{(r)} \\]

让客户端预测的不只是自己的局部目标，还能学习全局模型对该尺度的结构理解。

但我不建议直接让短尺度单独预测全部长尺度。多个尺度联合预测一个被遮蔽的尺度，更符合信息条件。

### **2.11 一个必须处理的细节**

如果客户端只训练：

\\[ \mathcal R_k=\\{1,3,5,7\\} \\]

那么它不能被要求预测根本没有下载、也没有计算的尺度。

因此：

\\[ r\in\mathcal R_k \\]

才允许作为预测目标。

对于缺失尺度，可以由服务器教师提供低成本的蒸馏目标，但不能把缺失响应直接当成零。

**这是我推荐的第三个核心损失。**

## **Loss 4：全局跨尺度软共现对比**

Federated Cross-Scale Soft Co-occurrence Contrast，简称 **FCSC**

最有潜力形成论文特色的机制

### **2.12 核心思想**

前三个损失解决的是：

- 不同尺度之间的关系稳定性；
- 本地与全局语义对齐；
- 缺失尺度的结构预测。

但还有一个问题没有解决：

**不同尺度的 Shapelet 究竟应该以什么样的方式共同激活？**

我希望利用全局共现先验解决这个问题。

首先定义 Shapelet 激活：

\\[ a_i^{(r)}(X) = \exp(-\beta d_i^{(r)}(X)) \\]

然后计算两个尺度的共现概率：

\\[ C\_{ij}^{(r,s)} = \mathbb E_X [ a_i^{(r)}(X)a_j^{(s)}(X) ] \\]

但是，我不建议直接将原始共现概率当作正样本标签。

因为不同 Shapelet 的激活频率可能差异很大。

建议进行归一化：

\\[ \widetilde C\_{ij}^{(r,s)} = \frac{ C\_{ij}^{(r,s)} }{ \sqrt{ C\_{ii}^{(r,r)} C\_{jj}^{(s,s)} }+\epsilon } \\]

然后服务器维护全局共现矩阵：

\\[ M_G^{(r,s)} \\]

客户端维护本地估计：

\\[ M_k^{(r,s)} \\]

### **2.13 设计软关系损失**

定义：

\\[ \boxed{ \mathcal L\_{\mathrm{FCSC}} = \sum\_{r,s} \sum\_{i,j} w\_{ij}^{(r,s)} \left( M_k^{(r,s)}(i,j) - M_G^{(r,s)}(i,j) \right)^2 } \\]

其中：

\\[ w\_{ij}^{(r,s)} = \operatorname{Confidence} \left( M_G^{(r,s)}(i,j) \right) \\]

这样可以实现：

- 高置信度的全局共现关系：强化本地学习；
- 低置信度的共现关系：弱化约束；
- 本地与全局不一致：根据统计置信度进行调整。

### **2.14 我建议增加一个重要设计：个性化残差**

不要让本地共现矩阵完全等于全局共现矩阵。

改为：

\\[ M_k = M_G+\Delta M_k \\]

其中：

\\[ \Delta M_k \\]

代表客户端特有的跨尺度关系。

这样：

\\[ \mathcal L\_{\mathrm{FCSC}} = \\|\Delta M_k\\|\_{\Omega}^2 \\]

这里 \\(\Omega\\) 是根据全局置信度构造的权重矩阵。

它的意义是：

全局先验提供共享结构，本地残差保留个性化信息。

这对 Non-IID 非常重要。

还有一个实现细节：共现统计最好建立在统一原型分配上，而不是客户端原始 Shapelet 编号上，否则跨客户端的矩阵元素未必对应同一种语义。

**我认为 FCSC 是最有机会成为你论文独特贡献的模块。**

## **Loss 5：尺度互补性对比**

Multi-Scale Complementarity Contrast，简称 **MSCC**

适合增强多尺度表示质量

### **2.15 核心思想**

这是我额外提出的一个方向。

传统多尺度学习往往只强调不同尺度之间的一致性。

但实际上：

**多尺度学习不应该让所有尺度学习相同的信息，而应该让不同尺度具有互补性。**

举个例子：

- 短尺度捕捉局部突变；
- 中尺度捕捉局部周期；
- 长尺度捕捉长期趋势。

如果所有尺度最终学习出几乎一样的表示，那么多尺度结构就失去了意义。

因此，我希望同时做到：

1. 相关尺度之间保持一定关联；
2. 不同尺度之间保留各自的特征信息。

### **2.16 数学设计**

先定义不同尺度的特征相关性：

\\[ R\_{rs} = \frac{ \operatorname{Cov}(Z^{(r)},Z^{(s)}) }{ \sigma_r\sigma_s+\epsilon } \\]

然后设计一个互补性约束：

\\[ \mathcal L\_{\mathrm{comp}} = \sum\_{r\neq s} \max(0,R\_{rs}-\rho\_{rs})^2 \\]

其中 \\(\rho\_{rs}\\) 是允许的相关性上限。

但这里不建议对所有尺度使用同一个阈值。

例如：

- 短尺度与中尺度可以具有较高关联；
- 短尺度与长尺度可能具有较低关联；
- 中尺度与长尺度的关联则取决于数据的周期结构。

因此：

\\[ \rho\_{rs} = f(\text{scale distance},\text{global relation}) \\]

可以根据全局共现关系自适应调整。

再结合方差约束：

\\[ \mathcal L\_{\mathrm{MSCC}} = \mathcal L\_{\mathrm{comp}} + \lambda_v\mathcal L\_{\mathrm{var}} \\]

### **2.17 为什么这个损失有价值？**

它试图解决多尺度表示中的一个核心问题：

**如何在共享语义的同时避免尺度表示冗余？**

不过，这个损失不能简单地将不同尺度全部推开，否则会破坏真实存在的跨尺度语义联系。

所以我更建议使用相关性上限，而不是强制正交。

它适合作为增强模块，不建议单独承担整篇论文的核心创新。

# **三、五个损失的横向比较**

这是我建议你重点考虑的部分。

| 损失   | 核心优化对象     | 解决的问题   | 联邦依赖 |
| ---- | ---------- | ------- | ---- |
| MIRC | 实例内部尺度关系   | 结构稳定性   | 低    |
| FPDC | 本地与全局原型分布  | 语义漂移    | 高    |
| MCPC | 被遮蔽的尺度表示   | 跨尺度信息不足 | 低至中  |
| FCSC | 跨尺度共现关系    | 全局关系不一致 | 高    |
| MSCC | 不同尺度的表示相关性 | 尺度冗余    | 低    |

我再从研究价值角度给出一个判断：

**五种机制的研究定位**

**MIRC**

研究优先级

最适合建立实例内部结构学习的主线

**FPDC**

研究优先级

最适合构建联邦全局语义知识

**MCPC**

研究优先级

最适合构建无标签跨尺度预测任务

**FCSC**

研究优先级

最有机会形成区别于普通联邦对比学习的特色

**MSCC**

研究优先级

适合用来改善尺度互补性

这是我的研究设计优先级判断，不是实验性能评分。

# **四、我真正推荐的最终组合**

我不建议五个损失全部加入。

如果要做成一篇有清晰创新主线的论文，我会采用下面这个组合：

# **Fed-MS-SCL**

Federated Multi-Scale Shapelet Structural Contrastive Learning

**Module 1 · Intra-instance Structural Learning**

MIRC + MCPC

同一序列内部不同尺度的结构关系学习，以及尺度掩码预测。

**Module 2 · Federated Semantic Alignment**

FPDC

基于全局多尺度原型，学习跨客户端一致的尺度语义分布。

**Module 3 · Global Relational Transfer**

FCSC

利用服务器端全局共现矩阵指导本地多尺度关系学习。

**Federated Multi-Scale Shapelet Encoder**

对应的总损失：

\\[ \boxed{ \begin{aligned} \mathcal L_k =&\lambda_1\mathcal L\_{\mathrm{MIRC}}^{(k)} +\lambda_2\mathcal L\_{\mathrm{MCPC}}^{(k)}\\\ &+\lambda_3\mathcal L\_{\mathrm{FPDC}}^{(k)} +\lambda_4\mathcal L\_{\mathrm{FCSC}}^{(k)} +\lambda_5\mathcal L\_{\mathrm{reg}}^{(k)} \end{aligned} } \\]

其中 \\(\mathcal L\_{\mathrm{reg}}\\) 包括防止表示坍塌的方差约束。

注意，这个组合是一个待验证的候选方案，不代表五个模块都必须保留。特别是 MIRC 和 FCSC 可能存在一定关系，需要通过消融确认它们是否提供独立收益。
