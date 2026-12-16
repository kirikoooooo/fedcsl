# -*- coding: utf-8 -*-
"""Introduce SCALA; reserve FedCSL for FedAvg+CSL+SCALA+SAX-prune."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

md = md_path.read_text(encoding="utf-8")
tex = tex_path.read_text(encoding="utf-8")

# ----- paper.MD: intro contributions -----
md = md.replace(
    "本文提出 **FedCSL**。贡献如下：\n\n"
    "1. **可插拔的尺度级损失对齐。** 在局部 InfoNCE 与局部–全局联合对比 / 蒸馏之上，加入尺度级对比与蒸馏（可选 STFT/ACF 加权）；聚合仍为全模型、按样本量加权平均，载荷 $\\Theta(|\\theta|)$。\n"
    "2. **可插拔的容量感知剪枝。** 本地 SAX 发现构造尺度边际与槽位分布，解码逐客户端预算；前向跳过非活跃槽位，更高 $\\rho$ 降低训练时间，且不缩小上传参数。\n"
    "3. **按问题链组织的实验。** 异质性动机扫描 → 敏感数据集上的损失消融（Exp1）与损失外挂到联邦 SSL（Exp2）→ 剪枝率下的准确率 / 通信 / 时间（Exp3）→ 剪枝外挂到联邦 SSL（Exp4）→ 逐客户端显存与速度剖面（Exp5）。",
    "本文提出 **FedCSL** $=\\;$ **FedAvg + CSL + SCALA + SAX-prune**。其中 **CSL** 为多尺度 Shapelet 对比主干（局部 InfoNCE、结构约束、局部–全局联合对比 / 蒸馏）；**SCALA**（Scale-level Contrastive Alignment）为可插拔的尺度级对比 / 蒸馏（$\\mathcal{L}_{\\mathrm{sCL}}+\\mathcal{L}_{\\mathrm{sKD}}$，可选 STFT/ACF 加权）；**SAX-prune** 为容量剪枝。后文若只启用损失侧、未开剪枝，一律写作 **FedAvg+CSL+SCALA**（或消融中的 **FedAvg+SCALA**），**不**简称 FedCSL。\n\n"
    "贡献如下：\n\n"
    "1. **可插拔损失 SCALA。** 在 CSL 之上加入尺度级对比与蒸馏；可接到 FedAvg 对齐训练，也可预留给 FedBYOL 等；聚合仍为全模型平均，载荷 $\\Theta(|\\theta|)$。\n"
    "2. **可插拔 SAX 容量剪枝。** 本地 SAX 发现解码逐客户端槽位预算；前向跳过非活跃槽位，更高 $\\rho$ 降低训练时间，且不缩小上传参数。\n"
    "3. **按问题链组织的实验。** 异质性动机 → SCALA 消融（Exp1）与外挂到联邦 SSL（Exp2）→ FedCSL 剪枝率下的准确率 / 通信 / 时间（Exp3）→ 剪枝外挂到联邦 SSL（Exp4）→ 逐客户端剖面（Exp5）。",
)

# representation gap paragraph
md = md.replace(
    "这应由**可插拔的损失模块**解决（尺度级对比 / 蒸馏可叠到 FedCSL，也可预留给 FedBYOL 等）。",
    "这应由**可插拔损失 SCALA**解决（可叠到 FedAvg+CSL，也可预留给 FedBYOL 等）。",
)

# section 4.4 naming
md = md.replace(
    "### 4.4 多尺度结构约束与尺度级蒸馏\n\n"
    "全局层面的蒸馏本身并不能对齐各个尺度子空间。因此加入尺度局部 / 尺度全局项，把本地编码器的每个尺度与全局编码器的同一尺度比较：",
    "### 4.4 多尺度结构约束与 SCALA（尺度级对齐）\n\n"
    "全局层面的蒸馏本身并不能对齐各个尺度子空间。因此加入尺度局部 / 尺度全局项，把本地编码器的每个尺度与全局编码器的同一尺度比较；二者合称 **SCALA**（$\\mathcal{L}_{\\mathrm{SCALA}}=\\mathcal{L}_{\\mathrm{scale\\text{-}CL}}+\\mathcal{L}_{\\mathrm{scale\\text{-}KD}}$）：",
)

# section 5.3 baselines
md = md.replace(
    "- **联邦有监督：** FedAvg、FedProx。\n"
    "- **联邦 SSL：** FedBYOL、FedU2、Orchestra（共享多尺度 Shapelet 编码器 + SVM / 线性探测读出）。\n"
    "- **FedCSL：** 完整损失（局部 + 联合 + 尺度）± STFT/ACF；可选 SAX spread 容量掩码。\n"
    "- **可插拔 A（损失）：** 尺度级对比 / 蒸馏可作为附加项接到其他联邦 SSL（Exp2）。\n"
    "- **可插拔 B（剪枝）：** `--capacity-csv` 槽位预算可接到 FedCSL（原生 mask）或联邦 SSL 共享编码器（Exp4）。",
    "- **联邦有监督：** FedAvg、FedProx。\n"
    "- **联邦 SSL：** FedBYOL、FedU2、Orchestra（共享多尺度 Shapelet 编码器 + SVM / 线性探测读出）。\n"
    "- **命名约定：** **CSL**＝局部 + 结构 + 联合对比 / 蒸馏；**SCALA**＝尺度级对比 / 蒸馏；**FedAvg+CSL+SCALA**＝损失侧完整、**不开** SAX 剪枝；**FedCSL**＝FedAvg + CSL + SCALA + SAX-prune（后文专用此义）。\n"
    "- **可插拔 A（SCALA）：** 可接到 FedAvg+CSL 或其他联邦 SSL（Exp2）。\n"
    "- **可插拔 B（SAX-prune）：** `--capacity-csv` 接到 FedAvg+CSL+SCALA（构成 FedCSL）或联邦 SSL 编码器（Exp4）。",
)

# Table 2 caption and column
md = md.replace(
    "表 2 从设定总表（$\\alpha=0.1$，20 轮）挑选 SSL 相对优势更明显的数据集，给出 Acc(SVM) / Acc(1% FT) / Acc(5% FT)。Epilepsy、SelfRegulationSCP1、UWave、NATOPS 上联邦 SSL 在少标签探测上拉开幅度最大；RacketSports 上完整 FedCSL 的 1% 探测最优。\n\n"
    "**表 2.** 代表性 UEA 数据集精确率（$\\alpha=0.1$，冻结 encoder；加粗为同行最优）。来源：设定总表。\n\n"
    "| 数据集 | 探测 | FedAvg | FedProx | FedBYOL | FedU2 | Orchestra | FedCSL |",
    "表 2 从设定总表（$\\alpha=0.1$，20 轮）挑选 SSL 相对优势更明显的数据集。末列是 **FedAvg+CSL+SCALA**（设定总表中的 FedCSL full，**无** SAX 剪枝），**不是**完整 FedCSL。Epilepsy、SelfRegulationSCP1、UWave、NATOPS 上联邦 SSL 在少标签探测上拉开幅度最大；RacketSports 上 FedAvg+CSL+SCALA 的 1% 探测最优。\n\n"
    "**表 2.** 代表性 UEA 精确率（$\\alpha=0.1$；加粗为同行最优）。末列＝FedAvg+CSL+SCALA（无剪枝）。\n\n"
    "| 数据集 | 探测 | FedAvg | FedProx | FedBYOL | FedU2 | Orchestra | +CSL+SCALA |",
)

# Exp1
md = md.replace(
    "### 6.1 Exp1：尺度级对比损失（可插拔模块）\n\n"
    "表 3 在同一 Shapelet 编码器上，把“仅 FedAvg 对齐的局部训练”与完整 FedCSL（加入联合与**尺度级**对齐）对比。三个数据集上准确率均上升；SleepEDF 增益最大（$0.7797\\rightarrow 0.8052$），与阶段不平衡一致。该实验只改损失，不改容量掩码——尺度级对比是**可插拔**的表示模块，为 Exp2 外挂到 FedBYOL 等预留接口。\n\n"
    "**表 3.** Exp1：尺度级 / 联合对齐消融（平均测试 SVM）。\n\n"
    "| 数据集 | FedAvg 对齐 | FedCSL（+联合+尺度） |",
    "### 6.1 Exp1：SCALA（可插拔损失）\n\n"
    "表 3 在同一 Shapelet 编码器上，把“仅 FedAvg 对齐的局部训练”与 **FedAvg+CSL+SCALA**（加入联合与 SCALA，**无剪枝**）对比。三个数据集上准确率均上升；SleepEDF 增益最大（$0.7797\\rightarrow 0.8052$）。该实验只改损失——SCALA 是可插拔表示模块，为 Exp2 外挂到 FedBYOL 等预留接口。\n\n"
    "**表 3.** Exp1：SCALA / 联合对齐消融（平均测试 SVM；无 SAX 剪枝）。\n\n"
    "| 数据集 | FedAvg 对齐 | FedAvg+CSL+SCALA |",
)

# Exp2
md = md.replace(
    "### 6.2 Exp2：尺度级损失接到联邦 SSL（预留）\n\n"
    "将 Exp1 的尺度级对比 / 蒸馏作为附加损失接到 FedBYOL / FedU2 / Orchestra（共享 encoder，不改其原有 SSL 主干与聚合）。**数据待补；下表留空。**\n\n"
    "**表 4.** Exp2：FedBYOL（及同类）± 尺度级损失（冻结 encoder；敏感焦点集）。— = 未测。\n\n"
    "| 数据集 | 方法 | Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) |\n"
    "| --- | --- | --- | ---: | ---: | ---: |\n"
    "| LSST | FedBYOL | SSL only | — | — | — |\n"
    "| LSST | FedBYOL | + scale CL/KD | — | — | — |\n"
    "| FaceDetection | FedBYOL | SSL only | — | — | — |\n"
    "| FaceDetection | FedBYOL | + scale CL/KD | — | — | — |",
    "### 6.2 Exp2：SCALA 接到联邦 SSL（预留）\n\n"
    "将 SCALA 作为附加损失接到 FedBYOL / FedU2 / Orchestra（共享 encoder，不改其 SSL 主干与聚合）。**数据待补。**\n\n"
    "**表 4.** Exp2：FedBYOL（及同类）± SCALA（冻结 encoder）。— = 未测。\n\n"
    "| 数据集 | 方法 | Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) |\n"
    "| --- | --- | --- | ---: | ---: | ---: |\n"
    "| LSST | FedBYOL | SSL only | — | — | — |\n"
    "| LSST | FedBYOL | + SCALA | — | — | — |\n"
    "| FaceDetection | FedBYOL | SSL only | — | — | — |\n"
    "| FaceDetection | FedBYOL | + SCALA | — | — | — |",
)

# Exp3
md = md.replace(
    "在联邦条件下，容量剪枝是与损失独立的系统旋钮。表 5–7 汇总设定总表中 **FedCSL 完整模型与 SAX spread ρ** 的下游准确率、理论通信与训练时间（α=0.1）。通信：模型载荷均为每轮 2θ（完整向量上下行）；额外通信为一次性容量方案 O(R)（相对 θ 可忽略，表中记 ≈0）。推理时延缺测记为 —。\n\n"
    "**读法：** 随 ρ 增大，Train (s/r) 在 HAR / FaceDetection / LSST 上大体单调下降；SVM 在中等 ρ 上常接近甚至超过完整模型（容量正则），高 ρ 才出现明显跌落（如 LSST ρ=0.875）。\n\n"
    "**表 5.** Exp3：HAR — FedCSL spread 剪枝（Acc 来自设定总表；Train：K=10，6 轮计时协议）。\n\n"
    "| Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra | Infer |",
    "容量剪枝与损失独立。表 5–7 比较 **FedAvg+CSL+SCALA**（full，无剪枝）与加上 SAX spread 后的 **FedCSL（ρ）**（α=0.1）。通信：每轮 2θ；额外一次性 O(R)≈0。推理缺测记 —。\n\n"
    "**读法：** 随 ρ 增大，Train (s/r) 大体单调下降；中等 ρ 上 SVM 常接近甚至超过 full（容量正则）；高 ρ 可能跌落（如 LSST ρ=0.875）。此处起才使用专名 **FedCSL**。\n\n"
    "**表 5.** Exp3：HAR — 从 FedAvg+CSL+SCALA 到 FedCSL（ρ）（设定总表 Acc；Train：K=10，6 轮）。\n\n"
    "| Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra | Infer |",
)

md = md.replace(
    "| full | 0.9179 | 0.7688 | 0.8649 | 38.69 | 1.97× | 2θ | 0 | — |\n"
    "| ρ=0.00 | 0.9389 | 0.7421 | 0.8238 | 39.29 | 2.00× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.25 | 0.9231 | 0.7644 | 0.8450 | 33.62 | 1.71× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.50 | 0.9163 | 0.7583 | 0.8304 | 28.12 | 1.43× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.75 | 0.9203 | 0.7836 | 0.8489 | 23.42 | 1.19× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.875 | 0.9226 | 0.7755 | 0.8447 | **15.29** | 0.78× | 2θ | O(R)≈0 | — |\n\n"
    "**表 6.** Exp3：LSST — FedCSL spread（同协议族；设定总表）。",
    "| FedAvg+CSL+SCALA | 0.9179 | 0.7688 | 0.8649 | 38.69 | 1.97× | 2θ | 0 | — |\n"
    "| FedCSL ρ=0.00 | 0.9389 | 0.7421 | 0.8238 | 39.29 | 2.00× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.25 | 0.9231 | 0.7644 | 0.8450 | 33.62 | 1.71× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.50 | 0.9163 | 0.7583 | 0.8304 | 28.12 | 1.43× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.75 | 0.9203 | 0.7836 | 0.8489 | 23.42 | 1.19× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.875 | 0.9226 | 0.7755 | 0.8447 | **15.29** | 0.78× | 2θ | O(R)≈0 | — |\n\n"
    "**表 6.** Exp3：LSST — FedAvg+CSL+SCALA vs FedCSL（ρ）。",
)

md = md.replace(
    "| full | 0.5736 | 0.2330 | 0.3343 | 10.26 | 1.66× | 2θ | 0 | — |\n"
    "| ρ=0.00 | 0.5811 | 0.1934 | 0.3071 | 10.27 | 1.66× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.25 | 0.5843 | 0.2064 | 0.3171 | 9.19 | 1.49× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.50 | **0.5989** | 0.1983 | 0.3026 | 7.95 | 1.29× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.75 | 0.5908 | 0.1969 | 0.2703 | 6.64 | 1.07× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.875 | 0.5389 | 0.1991 | 0.2753 | 5.58 | 0.90× | 2θ | O(R)≈0 | — |\n\n"
    "**表 7.** Exp3：FaceDetection — FedCSL spread（设定总表）。",
    "| FedAvg+CSL+SCALA | 0.5736 | 0.2330 | 0.3343 | 10.26 | 1.66× | 2θ | 0 | — |\n"
    "| FedCSL ρ=0.00 | 0.5811 | 0.1934 | 0.3071 | 10.27 | 1.66× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.25 | 0.5843 | 0.2064 | 0.3171 | 9.19 | 1.49× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.50 | **0.5989** | 0.1983 | 0.3026 | 7.95 | 1.29× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.75 | 0.5908 | 0.1969 | 0.2703 | 6.64 | 1.07× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.875 | 0.5389 | 0.1991 | 0.2753 | 5.58 | 0.90× | 2θ | O(R)≈0 | — |\n\n"
    "**表 7.** Exp3：FaceDetection — FedAvg+CSL+SCALA vs FedCSL（ρ）。",
)

md = md.replace(
    "| full | 0.5778 | 0.5104 | 0.5315 | 138.85 | 0.55× | 2θ | 0 | — |\n"
    "| ρ=0.00 | 0.5701 | 0.4869 | 0.4904 | 142.33 | 0.57× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.25 | 0.5732 | 0.5005 | 0.5090 | 115.95 | 0.46× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.50 | 0.5613 | 0.5052 | 0.5161 | 89.39 | 0.36× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.75 | 0.5201 | 0.5068 | 0.5137 | 59.95 | 0.24× | 2θ | O(R)≈0 | — |\n"
    "| ρ=0.875 | 0.5054 | 0.5064 | 0.5172 | **37.52** | 0.15× | 2θ | O(R)≈0 | — |",
    "| FedAvg+CSL+SCALA | 0.5778 | 0.5104 | 0.5315 | 138.85 | 0.55× | 2θ | 0 | — |\n"
    "| FedCSL ρ=0.00 | 0.5701 | 0.4869 | 0.4904 | 142.33 | 0.57× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.25 | 0.5732 | 0.5005 | 0.5090 | 115.95 | 0.46× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.50 | 0.5613 | 0.5052 | 0.5161 | 89.39 | 0.36× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.75 | 0.5201 | 0.5068 | 0.5137 | 59.95 | 0.24× | 2θ | O(R)≈0 | — |\n"
    "| FedCSL ρ=0.875 | 0.5054 | 0.5064 | 0.5172 | **37.52** | 0.15× | 2θ | O(R)≈0 | — |",
)

# Exp4
md = md.replace(
    "把同一 SAX spread（ρ=0.50）当作可插拔容量模块接到 FedBYOL / FedU2 / Orchestra（LSST 试点；共享 encoder 均匀收窄槽宽），并与 FedCSL 原生 slot-mask 对照。协议：冻结主干；SVM + 1%/5% 线性探测。\n\n"
    "表 8：联邦 SSL 的 SVM 约掉 0.9–1.1 个百分点，少标签探测掉约 3–5 个百分点；**FedCSL 的 SVM 反而 +0.0253**（容量正则），尺度级对比形式下剪枝负面影响最小。\n\n"
    "**表 8.** Exp4：LSST，ρ=0.50 剪枝代价（Δ=剪枝−完整）。\n\n"
    "| 方法 | SVM（完整） | SVM（ρ=0.50） | ΔSVM | 1%（完整） | 1%（ρ=0.50） | Δ1% | 5%（完整） | 5%（ρ=0.50） | Δ5% |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    "| FedCSL | 0.5736 | 0.5989 | **+0.0253** | 0.2330 | 0.1983 | -0.0347 | 0.3343 | 0.3026 | -0.0317 |",
    "把同一 SAX spread（ρ=0.50）接到 FedBYOL / FedU2 / Orchestra（LSST；均匀收窄槽宽），并与 **FedCSL**（FedAvg+CSL+SCALA 的原生 slot-mask）对照。\n\n"
    "表 8：联邦 SSL 的 SVM 约掉 0.9–1.1 个百分点；**FedCSL** 的 SVM 反而 +0.0253（容量正则），SCALA 形式下剪枝负面影响最小。\n\n"
    "**表 8.** Exp4：LSST，ρ=0.50（Δ＝剪枝−无剪枝；FedCSL 行的“完整”＝FedAvg+CSL+SCALA）。\n\n"
    "| 方法 | SVM（无剪枝） | SVM（ρ=0.50） | ΔSVM | 1%（无剪枝） | 1%（ρ=0.50） | Δ1% | 5%（无剪枝） | 5%（ρ=0.50） | Δ5% |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    "| FedCSL | 0.5736 | 0.5989 | **+0.0253** | 0.2330 | 0.1983 | -0.0347 | 0.3343 | 0.3026 | -0.0317 |",
)

# conclusion snippet
md = md.replace(
    "把 FedCSL 拆成两条可插拔线索——**尺度级损失对齐**与 **SAX 容量剪枝**。Exp1 显示尺度级 / 联合对齐稳定提升表示；",
    "把方法拆成 **SCALA** 与 **SAX-prune** 两条可插拔线索；完整 **FedCSL**＝FedAvg+CSL+SCALA+SAX-prune。Exp1 显示 FedAvg+CSL+SCALA 稳定提升表示；",
)

md_path.write_text(md, encoding="utf-8")
print("paper.MD:", "FedAvg+CSL+SCALA" in md, "SCALA" in md)

# ===================== TEX =====================
tex = tex.replace(
    """We propose \\textbf{FedCSL}. The contributions are:
\\begin{enumerate}
  \\item \\textbf{Pluggable scale-level loss alignment.} On top of local InfoNCE
        and local--global joint contrastive learning / distillation, add
        scale-level contrastive learning and distillation (optional STFT/ACF
        weights). Aggregation remains a full-model, sample-weighted average with
        payload $\\Theta(|\\theta|)$.
  \\item \\textbf{Pluggable capacity-aware pruning.} Local SAX discovery builds a
        scale marginal and slot distribution, then decodes per-client budgets;
        inactive slots are skipped in the forward pass so larger $\\rho$ reduces
        training time without shrinking uploaded parameters.
  \\item \\textbf{Experiments along the problem chain.} Heterogeneity motivation
        scan $\\rightarrow$ loss ablation on sensitive sets (Exp1) and loss
        plug-in to federated SSL (Exp2) $\\rightarrow$ prune-ratio accuracy /
        communication / time (Exp3) $\\rightarrow$ prune plug-in to federated SSL
        (Exp4) $\\rightarrow$ per-client memory and speed profiles (Exp5).
\\end{enumerate}""",
    """We propose \\textbf{FedCSL} $=$ \\textbf{FedAvg + CSL + SCALA + SAX-prune}.
Here \\textbf{CSL} is the multi-scale shapelet contrastive stack (local InfoNCE,
structure, local--global joint CL/KD); \\textbf{SCALA} (Scale-level Contrastive
Alignment) is the pluggable scale-level CL/KD
($\\mathcal{L}_{\\mathrm{sCL}}+\\mathcal{L}_{\\mathrm{sKD}}$, optional STFT/ACF
weights); \\textbf{SAX-prune} is capacity pruning. Stacks without pruning are
written \\textbf{FedAvg+CSL+SCALA} (or \\textbf{FedAvg+SCALA} in ablations) and
are \\emph{not} called FedCSL.

The contributions are:
\\begin{enumerate}
  \\item \\textbf{Pluggable SCALA.} Add scale-level contrastive learning /
        distillation on top of CSL; attachable to FedAvg-aligned training or to
        FedBYOL-style SSL. Aggregation remains full-model averaging with payload
        $\\Theta(|\\theta|)$.
  \\item \\textbf{Pluggable SAX capacity prune.} Local SAX discovery decodes
        per-client slot budgets; inactive slots are skipped so larger $\\rho$
        cuts training time without shrinking uploads.
  \\item \\textbf{Experiments along the problem chain.} Heterogeneity motivation
        $\\rightarrow$ SCALA ablation (Exp1) and SSL plug-in (Exp2)
        $\\rightarrow$ FedCSL prune-ratio accuracy / communication / time (Exp3)
        $\\rightarrow$ prune plug-in to federated SSL (Exp4) $\\rightarrow$
        per-client profiles (Exp5).
\\end{enumerate}""",
)

tex = tex.replace(
    "a \\emph{pluggable loss} (scale-level\ncontrastive learning / distillation) should fix this, and can later attach to\nFedBYOL-style SSL.",
    "a \\emph{pluggable loss} \\textbf{SCALA} (scale-level contrastive alignment)\nshould fix this, and can later attach to FedBYOL-style SSL.",
)

tex = tex.replace(
    r"""\subsection{Multi-Scale Structural Constraints and Scale-Level Distillation}
\label{sec:scale-constr}

Global-level distillation does not by itself align individual scale subspaces.
We therefore add scale-local / scale-global terms that compare each scale of the
local encoder with the same scale of the global encoder:
\begin{equation}
\mathcal{L}_{\text{scale-CL}} = \sum_{r=1}^{R}\alpha_r \,
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
\label{eq:scale-cl}
\end{equation}
\begin{equation}
\mathcal{L}_{\text{scale-KD}} = \sum_{r=1}^{R}\alpha_r \left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
\end{equation}""",
    r"""\subsection{Multi-Scale Structural Constraints and SCALA}
\label{sec:scale-constr}

Global-level distillation does not by itself align individual scale subspaces.
We therefore add scale-local / scale-global terms that compare each scale of the
local encoder with the same scale of the global encoder; together they form
\textbf{SCALA}
($\mathcal{L}_{\mathrm{SCALA}}=\mathcal{L}_{\text{scale-CL}}+\mathcal{L}_{\text{scale-KD}}$):
\begin{equation}
\mathcal{L}_{\text{scale-CL}} = \sum_{r=1}^{R}\alpha_r \,
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
\label{eq:scale-cl}
\end{equation}
\begin{equation}
\mathcal{L}_{\text{scale-KD}} = \sum_{r=1}^{R}\alpha_r \left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
\end{equation}""",
)

# baselines in experimental setup
old_base = r"""  \item \textbf{Federated supervised:} FedAvg~\cite{fedavg}, FedProx~\cite{fedprox}.
  \item \textbf{Federated SSL:} FedBYOL, FedU2~\cite{fedu2}, Orchestra (shared
        multi-scale shapelet encoder + SVM / linear probes).
  \item \textbf{FedCSL:} full loss (local + joint + scale) $\pm$ STFT/ACF; optional
        SAX spread capacity mask.
  \item \textbf{Plug A (loss):} scale-level contrastive / distillation as an
        add-on to other federated SSL (Exp2).
  \item \textbf{Plug B (prune):} \texttt{--capacity-csv} slot budgets on FedCSL
        (native mask) or federated SSL encoders (Exp4)."""

# find actual text
import re
m = re.search(
    r"\\item \\textbf\{Federated supervised:\}.*?Exp4\)\.",
    tex,
    flags=re.S,
)
if not m:
    print("WARN: baselines block not found in tex")
else:
    tex = tex[: m.start()] + r"""  \item \textbf{Federated supervised:} FedAvg~\cite{fedavg}, FedProx~\cite{fedprox}.
  \item \textbf{Federated SSL:} FedBYOL, FedU2~\cite{fedu2}, Orchestra (shared
        multi-scale shapelet encoder + SVM / linear probes).
  \item \textbf{Naming:} \textbf{CSL} = local + structure + joint CL/KD;
        \textbf{SCALA} = scale-level CL/KD; \textbf{FedAvg+CSL+SCALA} = full loss
        stack \emph{without} SAX prune; \textbf{FedCSL} =
        FedAvg+CSL+SCALA+SAX-prune (reserved sense below).
  \item \textbf{Plug A (SCALA):} attachable to FedAvg+CSL or other federated SSL
        (Exp2).
  \item \textbf{Plug B (SAX-prune):} \texttt{--capacity-csv} on
        FedAvg+CSL+SCALA (yielding FedCSL) or federated SSL encoders (Exp4).""" + tex[m.end() :]
    print("tex baselines OK")

# Table 2
tex = tex.replace(
    r"""  \caption{Representative UEA accuracies ($\alpha{=}0.1$, frozen encoder;
  bold = best per row). Source: setting master table.}
  \label{tab:uea_selected}
  \begin{tabular}{llcccccc}
    \toprule
    Dataset & Probe & FedAvg & FedProx & FedBYOL & FedU2 & Orchestra & FedCSL \\""",
    r"""  \caption{Representative UEA accuracies ($\alpha{=}0.1$, frozen encoder;
  bold = best per row). Last column is \textbf{FedAvg+CSL+SCALA} (setting-master
  ``FedCSL full''; \emph{no} SAX prune)---not full FedCSL.}
  \label{tab:uea_selected}
  \begin{tabular}{llcccccc}
    \toprule
    Dataset & Probe & FedAvg & FedProx & FedBYOL & FedU2 & Orchestra & +CSL+SCALA \\""",
)

# Exp1
tex = tex.replace(
    r"""\subsection{Exp1: Scale-Level Contrastive Loss (Pluggable)}
\label{sec:exp-loss}

Table~\ref{tab:ablation} compares FedAvg-matched local training with full FedCSL
(joint + \textbf{scale-level} alignment) on the same shapelet encoder. Accuracy
rises on all three sets; SleepEDF gains most
($0.7797\rightarrow 0.8052$). Only the loss changes---scale-level contrast is a
pluggable representation module and reserves Exp2 for attaching it to FedBYOL-style SSL.

\begin{table}[t]
  \centering
  \caption{Exp1: joint/scale alignment ablation (mean test SVM).}
  \label{tab:ablation}
  \begin{tabular}{lcc}
    \toprule
    Dataset & FedAvg-matched & FedCSL (+joint+scale) \\
    \midrule
    Epilepsy & 0.9804 & 0.9839 \\
    HAR      & 0.9281 & 0.9342 \\
    SleepEDF & 0.7797 & 0.8052 \\
    \bottomrule
  \end{tabular}
\end{table}

\subsection{Exp2: Attaching Scale-Level Loss to Federated SSL (Reserved)}
\label{sec:exp-loss-plug}

Attach Exp1's scale-level contrastive / distillation terms to FedBYOL / FedU2 /
Orchestra without changing their SSL backbone or aggregation.
\textbf{Data pending; placeholders below.}

\begin{table}[t]
  \centering
  \caption{Exp2: FedBYOL-style SSL $\pm$ scale-level loss (frozen encoder;
  sensitive focus sets). --- = not measured.}
  \label{tab:exp2}
  \begin{tabular}{llccc}
    \toprule
    Dataset & Arm & Acc (SVM) & Acc (1\% FT) & Acc (5\% FT) \\
    \midrule
    LSST & FedBYOL SSL only & --- & --- & --- \\
    LSST & + scale CL/KD & --- & --- & --- \\
    FaceDetection & FedBYOL SSL only & --- & --- & --- \\
    FaceDetection & + scale CL/KD & --- & --- & --- \\
    \bottomrule
  \end{tabular}
\end{table}""",
    r"""\subsection{Exp1: SCALA (Pluggable Loss)}
\label{sec:exp-loss}

Table~\ref{tab:ablation} compares FedAvg-matched local training with
\textbf{FedAvg+CSL+SCALA} (joint + SCALA; \emph{no} SAX prune) on the same
shapelet encoder. Accuracy rises on all three sets; SleepEDF gains most
($0.7797\rightarrow 0.8052$). Only the loss changes---SCALA is the pluggable
representation module reserved for Exp2 attachment to FedBYOL-style SSL.

\begin{table}[t]
  \centering
  \caption{Exp1: SCALA / joint alignment ablation (mean test SVM; no SAX prune).}
  \label{tab:ablation}
  \begin{tabular}{lcc}
    \toprule
    Dataset & FedAvg-matched & FedAvg+CSL+SCALA \\
    \midrule
    Epilepsy & 0.9804 & 0.9839 \\
    HAR      & 0.9281 & 0.9342 \\
    SleepEDF & 0.7797 & 0.8052 \\
    \bottomrule
  \end{tabular}
\end{table}

\subsection{Exp2: Attaching SCALA to Federated SSL (Reserved)}
\label{sec:exp-loss-plug}

Attach SCALA to FedBYOL / FedU2 / Orchestra without changing their SSL backbone
or aggregation. \textbf{Data pending; placeholders below.}

\begin{table}[t]
  \centering
  \caption{Exp2: FedBYOL-style SSL $\pm$ SCALA (frozen encoder). --- = not measured.}
  \label{tab:exp2}
  \begin{tabular}{llccc}
    \toprule
    Dataset & Arm & Acc (SVM) & Acc (1\% FT) & Acc (5\% FT) \\
    \midrule
    LSST & FedBYOL SSL only & --- & --- & --- \\
    LSST & + SCALA & --- & --- & --- \\
    FaceDetection & FedBYOL SSL only & --- & --- & --- \\
    FaceDetection & + SCALA & --- & --- & --- \\
    \bottomrule
  \end{tabular}
\end{table}""",
)

# Exp3 intro
tex = tex.replace(
    r"""Capacity pruning is a systems knob independent of the loss. Tables
\ref{tab:exp3-har}--\ref{tab:exp3-fd} summarize FedCSL full versus SAX spread
$\rho$ from the setting master table ($\alpha{=}0.1$): downstream accuracy,
theoretical communication, and training time. Model payload is $2|\theta|$ per
round; extra communication is a one-shot $O(R)$ capacity plan ($\approx 0$).
Inference latency is --- when unmeasured. As $\rho$ grows, Train (s/r) falls
monotonically on HAR / FaceDetection / LSST; mid-range $\rho$ often matches or
beats the full model on SVM (capacity regularization), while high $\rho$ can
hurt (e.g., LSST $\rho{=}0.875$).""",
    r"""Capacity pruning is a systems knob independent of the loss. Tables
\ref{tab:exp3-har}--\ref{tab:exp3-fd} compare \textbf{FedAvg+CSL+SCALA}
(full; no prune) with \textbf{FedCSL} after SAX spread $\rho$
($\alpha{=}0.1$): accuracy, theoretical communication, and training time.
Model payload is $2|\theta|$ per round; extra communication is a one-shot
$O(R)$ plan ($\approx 0$). As $\rho$ grows, Train (s/r) falls on HAR /
FaceDetection / LSST; mid-range $\rho$ often matches or beats the unpruned
stack on SVM, while high $\rho$ can hurt (e.g., LSST $\rho{=}0.875$).
The name \textbf{FedCSL} is used from here on for stacks that include SAX-prune.""",
)

for ds, lab in [
    ("HAR", "har"),
    ("LSST", "lsst"),
    ("FaceDetection", "fd"),
]:
    tex = tex.replace(
        f"Exp3: {ds}---FedCSL spread pruning",
        f"Exp3: {ds}---FedAvg+CSL+SCALA vs.\\ FedCSL ($\\rho$)",
    )
    tex = tex.replace(
        f"Exp3: {ds}---FedCSL spread",
        f"Exp3: {ds}---FedAvg+CSL+SCALA vs.\\ FedCSL ($\\rho$)",
    )

# Replace Arm rows full/rho in tex tables - do carefully
tex = tex.replace("    full ", "    FedAvg+CSL+SCALA ")
# only in tabular contexts - might over-replace. Check.
# Actually "full " at start of tabular rows was "    full &" 
tex = tex.replace("FedAvg+CSL+SCALA &", "FedAvg+CSL+SCALA &")  # noop ensure
# Fix if we broke non-table "full "
# Revert accidental: the replace was "    full " -> might hit few places

# Better: replace table arm tokens
tex = tex.replace("    full &", "    FedAvg+CSL+SCALA &")
tex = tex.replace("    $\\rho{=}0.00$ &", "    FedCSL $\\rho{=}0.00$ &")
tex = tex.replace("    $\\rho{=}0.25$ &", "    FedCSL $\\rho{=}0.25$ &")
tex = tex.replace("    $\\rho{=}0.50$ &", "    FedCSL $\\rho{=}0.50$ &")
tex = tex.replace("    $\\rho{=}0.75$ &", "    FedCSL $\\rho{=}0.75$ &")
tex = tex.replace("    $\\rho{=}0.875$ &", "    FedCSL $\\rho{=}0.875$ &")
# Also without math mode variants
tex = tex.replace("    ρ=0.00 &", "    FedCSL ρ=0.00 &")

# Exp4 caption text
tex = tex.replace(
    "and with FedCSL native slot-mask",
    "and with \\textbf{FedCSL} (native slot-mask on FedAvg+CSL+SCALA)",
)
tex = tex.replace(
    "while FedCSL with\nscale alignment \\emph{gains}",
    "while FedCSL \\emph{gains}",
)

# Abstract scale-level -> SCALA briefly
tex = tex.replace(
    "\\textbf{scale-level contrastive learning / distillation} (optional STFT/ACF\nweights)",
    "\\textbf{SCALA} (scale-level contrastive alignment; optional STFT/ACF weights)",
)

tex = tex.replace(
    "on HAR, spread pruning cuts\nFedCSL per-round training from $38.69$\\,s to $15.29$\\,s at $\\rho{=}0.875$; on\nLSST at $\\rho{=}0.50$, federated SSL loses about $1$\\,pp SVM while FedCSL with\nscale alignment \\emph{gains} about $2.5$\\,pp.",
    "on HAR, SAX-prune cuts FedCSL per-round training from $38.69$\\,s to\n$15.29$\\,s at $\\rho{=}0.875$; on LSST at $\\rho{=}0.50$, federated SSL loses\nabout $1$\\,pp SVM while FedCSL \\emph{gains} about $2.5$\\,pp.",
)

# conclusion
tex = tex.replace(
    "we split FedCSL into two pluggable\nthreads---\\textbf{scale-level loss alignment} and \\textbf{SAX capacity\npruning}. Exp1 shows joint/scale alignment improves representations;",
    "we split the method into two pluggable threads---\\textbf{SCALA} and\n\\textbf{SAX-prune}; full \\textbf{FedCSL} $=$ FedAvg+CSL+SCALA+SAX-prune.\nExp1 shows FedAvg+CSL+SCALA improves representations;",
)

tex_path.write_text(tex, encoding="utf-8")
print("tex written")

# verify key strings
for s in ["FedAvg+CSL+SCALA", "SCALA", "+CSL+SCALA", "FedCSL $\\rho"]:
    print(s, s in tex or s.replace("$\\", "") in tex)
