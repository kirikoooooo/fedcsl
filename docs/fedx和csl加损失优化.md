下面是一段可直接粘贴给 AI 的方法总结，结构化为“问题设定—核心思想—损失—算法—通信—与原型学习区别—局限”。

---

## 方法总结：CSL + FedX 的联邦多尺度对齐与全局蒸馏

**方法名**：Fed-CSL-FedX（CSL 多尺度对齐 + FedX 全局知识蒸馏）

**问题设定**：联邦自监督学习（FedSSL），各客户端持有无标签时间序列数据，non-IID。目标是学习跨客户端可比的表示，同时保留 TimeCSL/CSL 的**可解释形状子（shapelet）** 与**多尺度结构**。通信内容仅限常规模型参数，不传输原型、相关性矩阵、聚类中心等模型之外的统计量。

**核心思想**：CSL 的多尺度对齐损失 \(\mathcal{L}_A\) 原本只在**单个客户端内部**让各尺度表示向本地尺度均值 \(\bar{\boldsymbol{Z}}=\frac{1}{R}\sum_{r=1}^{R}\boldsymbol{Z}_r\) 靠拢。FedX 提供全局模型 \(F\) 对同一批本地数据的表示 \(\boldsymbol{Z}_g=F(\boldsymbol{X}_B)\)，作为**实例级的全局参考视图**。把 \(\boldsymbol{Z}_g\) 引入 \(\mathcal{L}_A\)，使本地多尺度共识不仅由本地数据决定，还向全局模型呈现的表示结构对齐；再叠加 FedX 的尺度级全局对比/关系蒸馏，使对齐发生在每个尺度上。

**总损失（客户端 \(k\)）**：

\[
\mathcal{L}_k
=
\underbrace{\mathcal{L}_{M,k}}_{\text{CSL 多粒度对比}}
+
\lambda
\underbrace{\left(
\mathcal{L}_{A,k}
+
\beta\sum_{\boldsymbol{Z}\in\{\boldsymbol{Z}',\boldsymbol{Z}''\}}
\|\bar{\boldsymbol{Z}}-\boldsymbol{Z}_g\|_F^2
\right)}_{\text{联邦化多尺度对齐}}
+
\gamma
\underbrace{\mathcal{L}_{\text{global-distill}}^{\text{multi-scale}}}_{\text{FedX 尺度级全局蒸馏}}
\]

其中：

- \(\mathcal{L}_{M,k}=\mathcal{L}_{C,k}+\sum_{r=1}^{R}\mathcal{L}_{F,r,k}\)：本地多粒度对比（粗粒度联合空间 + 细粒度各尺度 InfoNCE）；
- \(\mathcal{L}_{A,k}=\sum_{\boldsymbol{Z}\in\{\boldsymbol{Z}',\boldsymbol{Z}''\}}\left(\sum_{r=1}^{R}\|\boldsymbol{Z}_r-\bar{\boldsymbol{Z}}\|_F^2+\lambda_S\sum_{r=1}^{R}\mathcal{L}_S(\boldsymbol{Z}_r)\right)\)：原始多尺度对齐，含尺度间对齐与尺度内软正交；
- \(\bar{\boldsymbol{Z}}\) 是**同一样本跨尺度**的均值，不是类均值；
- \(\boldsymbol{Z}_g=F(\boldsymbol{X}_B)\) 是全局模型对本地 batch 的实例级表示，随样本变化，不是固定原型；
- \(\mathcal{L}_{\text{global-distill}}^{\text{multi-scale}}=\sum_{r=1}^{R}\mathcal{L}_{c,r}^{\text{global}}+\lambda_r\mathcal{L}_{r}^{\text{global,multi}}\)：FedX 全局对比损失与全局关系损失在每个尺度上的扩展；
- \(\beta,\gamma,\lambda,\lambda_S,\lambda_r\) 为权重。

**算法流程**：

1. **服务器**：广播全局模型 \(\theta_g=(f_g,S_g)\)；接收各客户端参数后做 FedAvg：
   \[
   \theta_g^{t+1}=\sum_{k=1}^{K}\frac{n_k}{n}\theta_k^{t+1}
   \]
2. **客户端 \(k\)**：
   - 用全局模型对本地增强视图计算 \(\boldsymbol{Z}_g=F(\boldsymbol{X}_B)\)；
   - 用本地模型计算各尺度表示 \(\boldsymbol{Z}_r\) 与尺度均值 \(\bar{\boldsymbol{Z}}\)；
   - 最小化 \(\mathcal{L}_k\)，其中对齐项同时包含本地尺度间对齐与向 \(\boldsymbol{Z}_g\) 的全局实例级对齐；
   - 若使用 FedX 的预测层 \(h^m\)，它**只作用于本地表示、不参与 FedAvg**，避免把临时投影固化进全局模型。
3. **增强视图一致性**：全局模型对 \(\boldsymbol{Z}'\) 和 \(\boldsymbol{Z}''\) 使用**同一套全局参数 \(F\)**，避免全局参考在增强视图间不一致。

**通信内容**：仅模型参数 \(\theta_g\)（编码器 + 形状子参数）。**无额外通信**：不传原型、质心、相关性矩阵、尺度均值统计量。\(\boldsymbol{Z}_g\) 由客户端用全局模型在本地数据上计算得到，不是服务器下发的统计量。

**与原型学习的区别**：

- 原型学习（如 FedProc）的锚点是**类级别**统计量：同类样本表示的均值，需客户端统计后上传、服务器聚合，属于**额外通信**；
- 本方法的 \(\bar{\boldsymbol{Z}}\) 是**尺度级别**、同一样本跨尺度均值；\(\boldsymbol{Z}_g\) 是**实例级别**、全局模型对每个样本的动态输出；
- 本方法对齐的是“本地多尺度共识 ↔ 全局模型实例表示”，不是“本地表示 ↔ 全局类原型”，因此**不引入原型通信**，属于 FedEMA/FedU 同侧的**纯参数全局参考路线**，但全局信息通过本地损失中的 \(\boldsymbol{Z}_g\) 显式进入，而非仅靠更新规则消化。

**局限**：\(\boldsymbol{Z}_g\) 仍是全局模型在**本地数据**上的表示，带有本地数据分布偏差。当 non-IID 主要来自**数据分布差异**（如类别完全错开）而非编码器漂移时，实例级全局蒸馏的补偿能力有限；此时若需更强对齐，才考虑引入 FedProc 式形状子响应原型或少量统计量聚合，并接受相应额外通信。

**一句话概括**：用全局模型作为实例级、尺度级的全局参考视图，把 CSL 的本地多尺度对齐扩展为跨客户端对齐，并叠加 FedX 的尺度级全局蒸馏；全程只通信模型参数，不传原型或统计量，因此不是原型学习，而是纯参数路线下的全局知识蒸馏。