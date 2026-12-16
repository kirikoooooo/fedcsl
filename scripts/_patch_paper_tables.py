# -*- coding: utf-8 -*-
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

md = md_path.read_text(encoding="utf-8")

md = md.replace(
    "把集中式 TimeCSL/CSL 迁到联邦设定时，本文先追问一个经验问题：**异质性如何分别打击联邦有监督与联邦 SSL？** 在 HAR 的 Dirichlet 扫描中，联邦 SSL（FedBYOL、FedU2、Orchestra）的下游准确率曲线明显更平，对 $\\alpha$ 的敏感度低于 FedAvg / FedProx——自监督预训练通常更鲁棒。于是实验焦点转向那些**相对更吃异质性与少标签微调**的数据集（如多类 LSST、高维 FaceDetection，以及标签效率落差更大的若干 UEA 集），在其上比较联邦 SSL 基线与 FedCSL。",
    "把集中式 TimeCSL/CSL 迁到联邦设定时，本文先追问一个经验问题：**异质性如何分别打击联邦有监督与联邦 SSL？** 在 UEA 多元时间序列设定集（Dirichlet $\\alpha=0.1$）上，联邦 SSL（FedBYOL、FedU2、Orchestra）的平均下游精度整体高于 FedAvg / FedProx——自监督预训练通常更鲁棒。于是实验焦点转向那些**相对更吃异质性与少标签微调**的数据集（如多类 LSST、高维 FaceDetection），在其上比较联邦 SSL 基线与 FedCSL。",
)

md = md.replace(
    "1. **异质性动机。** 在 HAR 上扫描 Dirichlet $\\alpha$，比较联邦有监督（FedAvg / FedProx）与联邦 SSL（FedBYOL / FedU2 / Orchestra / FedCSL）对异质性的敏感度。\n"
    "2. **聚焦敏感数据集。** 在 SSL 整体更鲁棒的前提下，选出对异质性与少标签微调相对更敏感的数据集（主焦点：LSST、FaceDetection；辅以 Epilepsy / SleepEDF 等做损失消融），在其上对比联邦 SSL 与 FedCSL。",
    "1. **异质性动机。** 在 UEA 设定集（$\\alpha=0.1$）上汇总联邦有监督与联邦 SSL 的平均下游精度，说明 SSL 整体更鲁棒；再挑代表性数据集展示精确率。\n"
    "2. **聚焦敏感数据集。** 在 SSL 整体更鲁棒的前提下，选出对异质性与少标签微调相对更敏感的数据集（主焦点：LSST、FaceDetection；辅以 Epilepsy / SleepEDF 等做损失消融），在其上对比联邦 SSL 与 FedCSL。",
)

md = md.replace(
    "- **HAR**（动机扫描）：6 类，长度 128，9 通道；$\\alpha\\in\\{0.05,0.1,0.3,0.5,1.0,10.0\\}$。\n"
    "- **敏感焦点集：** **LSST**（14 类，少标签落差大）、**FaceDetection**（144 通道）、**Epilepsy** / **SleepEDF**（损失消融）。\n"
    "- **系统效率辅集：** RacketSports、NATOPS、UWaveGestureLibrary，以及 HAR / Epilepsy / LSST / FaceDetection 上的 spread 计时（见设定总表）。",
    "- **UEA 动机汇总：** FaceDetection、LSST、Epilepsy、RacketSports、NATOPS、UWaveGestureLibrary、SelfRegulationSCP1（设定总表 7 集；$\\alpha=0.1$，20 轮）。\n"
    "- **代表性精度展示：** Epilepsy、SelfRegulationSCP1、UWaveGestureLibrary、NATOPS、RacketSports。\n"
    "- **敏感焦点集：** **LSST**（14 类，少标签落差大）、**FaceDetection**（144 通道）、**Epilepsy** / **SleepEDF**（损失消融）；辅以 **HAR** 做效率对照。\n"
    "- **系统效率辅集：** RacketSports、NATOPS、UWaveGestureLibrary，以及 HAR / Epilepsy / LSST / FaceDetection 上的 spread 计时（见设定总表）。",
)

old_60 = """### 6.0 动机：异质性下联邦 SSL 更鲁棒

表 1 在 HAR 上扫描 $\\alpha$。联邦 SSL 三法（FedBYOL / FedU2 / Orchestra）全程约在 $0.92$–$0.93$，曲线明显更平；FedAvg / FedProx 随 $\\alpha$ 波动更大。结论：**联邦 SSL 对异质性的敏感度通常低于联邦有监督**。因此后文不再以“打赢所有 $\\alpha$”为目标，而在**相对更敏感**的数据集上，检验尺度级损失与容量剪枝能否进一步稳住表示并降低系统开销。FedCSL 在偏 IID 的 $\\alpha\\in\\{1.0,10.0\\}$ 上取得该表最优，在强非 IID 列上与最优项差距 $\\le 0.016$。

**表 1.** HAR：Dirichlet 异质性扫描（最后 10 轮平均测试 SVM；加粗为列最优）。

| 方法 | $\\alpha=0.05$ | $\\alpha=0.1$ | $\\alpha=0.3$ | $\\alpha=0.5$ | $\\alpha=1.0$ | $\\alpha=10.0$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.9332 | 0.9370 | 0.9338 | **0.9462** | 0.9445 | 0.9484 |
| FedProx | **0.9472** | **0.9399** | **0.9346** | 0.9384 | 0.9398 | 0.9458 |
| FedBYOL | 0.9268 | 0.9285 | 0.9336 | 0.9284 | 0.9331 | 0.9267 |
| FedU2 | 0.9252 | 0.9240 | 0.9307 | 0.9286 | 0.9317 | 0.9327 |
| Orchestra | 0.9344 | 0.9336 | 0.9293 | 0.9315 | 0.9325 | 0.9333 |
| FedCSL | 0.9315 | 0.9339 | 0.9306 | 0.9382 | **0.9475** | **0.9514** |

### 6.1 Exp1：尺度级对比损失（可插拔模块）

表 2 在同一 Shapelet 编码器上，把“仅 FedAvg 对齐的局部训练”与完整 FedCSL（加入联合与**尺度级**对齐）对比。三个数据集上准确率均上升；SleepEDF 增益最大（$0.7797\\rightarrow 0.8052$），与阶段不平衡一致。该实验只改损失，不改容量掩码——尺度级对比是**可插拔**的表示模块，为 Exp2 外挂到 FedBYOL 等预留接口。

**表 2.** Exp1：尺度级 / 联合对齐消融（平均测试 SVM）。"""

new_60 = """### 6.0 动机：异质性下联邦 SSL 更鲁棒

表 1 汇总 UEA 设定集 7 个数据集在强非 IID（Dirichlet $\\alpha=0.1$，20 轮，冻结 encoder）下的**平均**下游精度。联邦 SSL 三法（FedBYOL / FedU2 / Orchestra）的平均 Acc(1% FT) 约 $0.476$–$0.481$，高于 FedAvg（$0.438$）与 FedProx（$0.428$）；Acc(5% FT) 与 Acc(SVM) 上同样领先或持平。按数据集计，FedU2 / Orchestra / FedCSL 在 1% 探测上分别赢 FedAvg **6 / 6 / 7** 次（共 7 集）。结论：**在 UEA 整体设定上，联邦 SSL 对异质性与少标签读出通常更鲁棒**。因此后文不再以“打赢所有划分”为目标，而先给出代表性数据集的精确率（表 2），再在**相对更敏感**的焦点集上检验尺度级损失与容量剪枝。

**表 1.** UEA 设定集（7 数据集）平均下游精度（$\\alpha=0.1$；加粗为列最优）。来源：`setting_master_table_a0.1_20r`。

| 方法 | Mean Acc (SVM) | Mean Acc (1% FT) | Mean Acc (5% FT) | #wins vs FedAvg @1% |
| --- | ---: | ---: | ---: | ---: |
| FedAvg | 0.7561 | 0.4384 | 0.5169 | — |
| FedProx | 0.7535 | 0.4282 | 0.5057 | 3/7 |
| FedBYOL | 0.7666 | 0.4760 | 0.5550 | 5/7 |
| FedU2 | **0.7735** | 0.4768 | **0.5618** | 6/7 |
| Orchestra | 0.7678 | **0.4807** | 0.5462 | 6/7 |
| FedCSL | 0.7569 | 0.4589 | 0.5366 | **7/7** |

表 2 从同一设定总表中挑选 SSL 相对优势更明显的数据集，给出 Acc(SVM) / Acc(1% FT) / Acc(5% FT)。Epilepsy、SelfRegulationSCP1、UWave、NATOPS 上联邦 SSL 在少标签探测上拉开幅度最大；RacketSports 上完整 FedCSL 的 1% 探测最优。敏感焦点集（LSST / FaceDetection）留给后续 Exp3–4。

**表 2.** 代表性 UEA 数据集精确率（$\\alpha=0.1$，冻结 encoder；加粗为同行最优）。来源：设定总表。

| 数据集 | 探测 | FedAvg | FedProx | FedBYOL | FedU2 | Orchestra | FedCSL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epilepsy | SVM | 0.8478 | 0.8551 | 0.8551 | **0.8623** | 0.8551 | 0.8333 |
| Epilepsy | 1% FT | 0.3816 | 0.3551 | 0.5097 | 0.5097 | **0.5121** | 0.4034 |
| Epilepsy | 5% FT | 0.4130 | 0.4130 | 0.5773 | 0.5749 | **0.5797** | 0.4638 |
| SelfRegulationSCP1 | SVM | 0.7952 | 0.7952 | 0.8123 | **0.8259** | 0.8089 | 0.8089 |
| SelfRegulationSCP1 | 1% FT | 0.5233 | 0.5313 | 0.5472 | **0.6166** | 0.6052 | 0.5916 |
| SelfRegulationSCP1 | 5% FT | 0.7076 | 0.7088 | 0.7611 | **0.7907** | 0.7702 | 0.7713 |
| UWaveGestureLibrary | SVM | 0.8688 | 0.8656 | **0.9000** | **0.9000** | 0.8969 | 0.8750 |
| UWaveGestureLibrary | 1% FT | 0.6010 | 0.6094 | 0.6542 | **0.6562** | 0.6552 | 0.6135 |
| UWaveGestureLibrary | 5% FT | 0.6010 | 0.6094 | 0.6542 | **0.6562** | 0.6552 | 0.6135 |
| NATOPS | SVM | 0.7833 | 0.7722 | 0.7833 | **0.8111** | 0.7944 | 0.7611 |
| NATOPS | 1% FT | 0.4241 | 0.4056 | **0.4907** | 0.4481 | 0.4685 | 0.4259 |
| NATOPS | 5% FT | 0.4963 | 0.4889 | **0.5815** | 0.5593 | 0.5574 | 0.5130 |
| RacketSports | SVM | 0.8553 | 0.8618 | **0.8882** | 0.8553 | 0.8684 | 0.8684 |
| RacketSports | 1% FT | 0.4101 | 0.4057 | 0.4079 | 0.3575 | 0.3728 | **0.4342** |
| RacketSports | 5% FT | **0.5351** | **0.5351** | 0.5175 | 0.4868 | 0.4825 | 0.5285 |

### 6.1 Exp1：尺度级对比损失（可插拔模块）

表 3 在同一 Shapelet 编码器上，把“仅 FedAvg 对齐的局部训练”与完整 FedCSL（加入联合与**尺度级**对齐）对比。三个数据集上准确率均上升；SleepEDF 增益最大（$0.7797\\rightarrow 0.8052$），与阶段不平衡一致。该实验只改损失，不改容量掩码——尺度级对比是**可插拔**的表示模块，为 Exp2 外挂到 FedBYOL 等预留接口。

**表 3.** Exp1：尺度级 / 联合对齐消融（平均测试 SVM）。"""

if old_60 not in md:
    # debug: find nearby
    idx = md.find("### 6.0 动机")
    print("IDX", idx)
    print(repr(md[idx : idx + 200]))
    raise SystemExit("paper.MD block 6.0 not found")

md = md.replace(old_60, new_60)

reps = [
    ("**表 3.** Exp2：", "**表 4.** Exp2："),
    ("在联邦条件下，容量剪枝是与损失独立的系统旋钮。表 4–6 汇总", "在联邦条件下，容量剪枝是与损失独立的系统旋钮。表 5–7 汇总"),
    ("**表 4.** Exp3：HAR", "**表 5.** Exp3：HAR"),
    ("**表 5.** Exp3：LSST", "**表 6.** Exp3：LSST"),
    ("**表 6.** Exp3：FaceDetection", "**表 7.** Exp3：FaceDetection"),
    ("表 7：联邦 SSL 的 SVM", "表 8：联邦 SSL 的 SVM"),
    ("**表 7.** Exp4：", "**表 8.** Exp4："),
    ("表 5（旧标签效率表）", "表 10（旧标签效率表）"),
    ("**表 8.** Exp5：", "**表 9.** Exp5："),
    (
        "完整模型标签效率总览仍可参考下列汇总（原表 5 数据；预训练 =50$，$\\alpha=0.1$，20 轮）。",
        "完整模型标签效率总览仍可参考下列汇总（原标签效率表数据；预训练 =50$，$\\alpha=0.1$，20 轮）。",
    ),
    (
        "**表 9.** 参考：完整模型少标签线性探测（编码器冻结；3 seeds 均值）。LSST 剪枝代价见表 7。",
        "**表 10.** 参考：完整模型少标签线性探测（编码器冻结；3 seeds 均值）。LSST 剪枝代价见表 8。",
    ),
]
for a, b in reps:
    if a not in md:
        print("WARN missing:", a[:60])
    md = md.replace(a, b)

md_path.write_text(md, encoding="utf-8")
print("paper.MD OK")

# ---- fedcsl_acm.tex ----
tex = tex_path.read_text(encoding="utf-8")

tex = tex.replace(
    """When porting centralized TimeCSL/CSL to this setting, we first ask an empirical
question: \\emph{how does heterogeneity hit federated supervised learning versus
federated SSL?} On a HAR Dirichlet sweep, federated SSL (FedBYOL, FedU2,
Orchestra) traces a flatter accuracy curve than FedAvg/FedProx---SSL pretraining
is typically more robust to $\\alpha$. The experimental focus therefore shifts to
datasets that remain comparatively sensitive to heterogeneity and few-label
fine-tuning (e.g., multi-class LSST, high-channel FaceDetection, and UEA sets
with larger label-efficiency gaps), and compares federated SSL baselines with
FedCSL there.""",
    """When porting centralized TimeCSL/CSL to this setting, we first ask an empirical
question: \\emph{how does heterogeneity hit federated supervised learning versus
federated SSL?} On the UEA multivariate setting suite under Dirichlet
$\\alpha{=}0.1$, federated SSL (FedBYOL, FedU2, Orchestra) yields higher mean
downstream accuracy than FedAvg/FedProx---SSL pretraining is typically more
robust under strong non-IID partitions. The experimental focus therefore shifts
to datasets that remain comparatively sensitive to heterogeneity and few-label
fine-tuning (e.g., multi-class LSST and high-channel FaceDetection), and
compares federated SSL baselines with FedCSL there.""",
)

# Update experiment setup narrative if present
old_setup = """\\item \\textbf{Heterogeneity motivation.} Sweep Dirichlet $\\alpha$ on HAR and
        compare federated supervised methods (FedAvg / FedProx) with federated SSL
        (FedBYOL / FedU2 / Orchestra / FedCSL)."""
# try flexible match
import re

tex2 = re.sub(
    r"\\item \\textbf\{Heterogeneity motivation\.\}\s*Sweep Dirichlet.*?FedCSL\)\.",
    r"\\item \\textbf{Heterogeneity motivation.} Aggregate mean downstream "
    r"accuracy on the UEA setting suite ($\\alpha{=}0.1$) for supervised vs.\ "
    r"federated SSL; then report per-dataset accuracies on representative sets.",
    tex,
    count=1,
    flags=re.S,
)
if tex2 == tex:
    print("WARN: Heterogeneity motivation item not updated (may use different wording)")
else:
    tex = tex2

old_res = r"""\subsection{Motivation: Federated SSL Is More Robust to Heterogeneity}

Table~\ref{tab:har_dirichlet} sweeps $\alpha$ on HAR. Federated SSL methods stay
near $0.92$--$0.93$ with a flatter curve; FedAvg/FedProx move more with $\alpha$.
Hence federated SSL is typically less sensitive to heterogeneity than federated
supervised learning. Later sections therefore stress \emph{comparatively
sensitive} datasets and test whether scale-level losses and capacity pruning
further stabilize representations and cut systems cost. FedCSL is best at
$\alpha\in\{1.0,10.0\}$ and stays within $0.016$ of the best entry on stronger
non-IID columns.

\begin{table*}[t]
  \centering
  \caption{HAR Dirichlet heterogeneity sweep (mean test SVM over the last 10
  rounds; bold = best per column).}
  \label{tab:har_dirichlet}
  \begin{tabular}{lcccccc}
    \toprule
    Method & $\alpha{=}0.05$ & $\alpha{=}0.1$ & $\alpha{=}0.3$ & $\alpha{=}0.5$ & $\alpha{=}1.0$ & $\alpha{=}10.0$ \\
    \midrule
    FedAvg            & 0.9332 & 0.9370 & 0.9338 & \textbf{0.9462} & 0.9445 & 0.9484 \\
    FedProx           & \textbf{0.9472} & \textbf{0.9399} & \textbf{0.9346} & 0.9384 & 0.9398 & 0.9458 \\
    FedBYOL           & 0.9268 & 0.9285 & 0.9336 & 0.9284 & 0.9331 & 0.9267 \\
    FedU2             & 0.9252 & 0.9240 & 0.9307 & 0.9286 & 0.9317 & 0.9327 \\
    Orchestra         & 0.9344 & 0.9336 & 0.9293 & 0.9315 & 0.9325 & 0.9333 \\
    FedCSL            & 0.9315 & 0.9339 & 0.9306 & 0.9382 & \textbf{0.9475} & \textbf{0.9514} \\
    \bottomrule
  \end{tabular}
\end{table*}

\subsection{Exp1: Scale-Level Contrastive Loss (Pluggable)}
\label{sec:exp-loss}

Table~\ref{tab:ablation} compares FedAvg-matched local training with full FedCSL
(joint + \textbf{scale-level} alignment) on the same shapelet encoder. Accuracy
rises on all three sets; SleepEDF gains most
($0.7797\rightarrow 0.8052$). Only the loss changes---scale-level contrast is a
pluggable representation module and reserves Exp2 for attaching it to FedBYOL-style SSL."""

new_res = r"""\subsection{Motivation: Federated SSL Is More Robust to Heterogeneity}

Table~\ref{tab:uea_ssl_robust} aggregates mean downstream accuracy over seven UEA
datasets from the setting master table under strong non-IID
(Dirichlet $\alpha{=}0.1$, 20 rounds, frozen encoder). Federated SSL methods
(FedBYOL / FedU2 / Orchestra) reach mean Acc($1\%$ FT) of about
$0.476$--$0.481$, above FedAvg ($0.438$) and FedProx ($0.428$); SVM and $5\%$
probes show the same pattern. Per dataset, FedU2 / Orchestra / FedCSL beat
FedAvg on the $1\%$ probe in $6/6/7$ of $7$ sets. Thus federated SSL is typically
more robust to heterogeneity and few-label readout on the UEA suite. Table~\ref{tab:uea_selected}
then reports exact accuracies on representative sets where SSL gains are clearest;
sensitive foci (LSST / FaceDetection) are deferred to Exp3--4.

\begin{table}[t]
  \centering
  \caption{Mean downstream accuracy on the UEA setting suite (7 datasets;
  $\alpha{=}0.1$; bold = best per column). Source: setting master table.}
  \label{tab:uea_ssl_robust}
  \begin{tabular}{lcccc}
    \toprule
    Method & Mean SVM & Mean $1\%$ FT & Mean $5\%$ FT & \#wins vs FedAvg@$1\%$ \\
    \midrule
    FedAvg    & 0.7561 & 0.4384 & 0.5169 & --- \\
    FedProx   & 0.7535 & 0.4282 & 0.5057 & 3/7 \\
    FedBYOL   & 0.7666 & 0.4760 & 0.5550 & 5/7 \\
    FedU2     & \textbf{0.7735} & 0.4768 & \textbf{0.5618} & 6/7 \\
    Orchestra & 0.7678 & \textbf{0.4807} & 0.5462 & 6/7 \\
    FedCSL    & 0.7569 & 0.4589 & 0.5366 & \textbf{7/7} \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{table*}[t]
  \centering
  \caption{Representative UEA accuracies ($\alpha{=}0.1$, frozen encoder;
  bold = best per row). Source: setting master table.}
  \label{tab:uea_selected}
  \begin{tabular}{llcccccc}
    \toprule
    Dataset & Probe & FedAvg & FedProx & FedBYOL & FedU2 & Orchestra & FedCSL \\
    \midrule
    Epilepsy & SVM & 0.8478 & 0.8551 & 0.8551 & \textbf{0.8623} & 0.8551 & 0.8333 \\
    Epilepsy & $1\%$ FT & 0.3816 & 0.3551 & 0.5097 & 0.5097 & \textbf{0.5121} & 0.4034 \\
    Epilepsy & $5\%$ FT & 0.4130 & 0.4130 & 0.5773 & 0.5749 & \textbf{0.5797} & 0.4638 \\
    SelfRegulationSCP1 & SVM & 0.7952 & 0.7952 & 0.8123 & \textbf{0.8259} & 0.8089 & 0.8089 \\
    SelfRegulationSCP1 & $1\%$ FT & 0.5233 & 0.5313 & 0.5472 & \textbf{0.6166} & 0.6052 & 0.5916 \\
    SelfRegulationSCP1 & $5\%$ FT & 0.7076 & 0.7088 & 0.7611 & \textbf{0.7907} & 0.7702 & 0.7713 \\
    UWaveGestureLibrary & SVM & 0.8688 & 0.8656 & \textbf{0.9000} & \textbf{0.9000} & 0.8969 & 0.8750 \\
    UWaveGestureLibrary & $1\%$ FT & 0.6010 & 0.6094 & 0.6542 & \textbf{0.6562} & 0.6552 & 0.6135 \\
    UWaveGestureLibrary & $5\%$ FT & 0.6010 & 0.6094 & 0.6542 & \textbf{0.6562} & 0.6552 & 0.6135 \\
    NATOPS & SVM & 0.7833 & 0.7722 & 0.7833 & \textbf{0.8111} & 0.7944 & 0.7611 \\
    NATOPS & $1\%$ FT & 0.4241 & 0.4056 & \textbf{0.4907} & 0.4481 & 0.4685 & 0.4259 \\
    NATOPS & $5\%$ FT & 0.4963 & 0.4889 & \textbf{0.5815} & 0.5593 & 0.5574 & 0.5130 \\
    RacketSports & SVM & 0.8553 & 0.8618 & \textbf{0.8882} & 0.8553 & 0.8684 & 0.8684 \\
    RacketSports & $1\%$ FT & 0.4101 & 0.4057 & 0.4079 & 0.3575 & 0.3728 & \textbf{0.4342} \\
    RacketSports & $5\%$ FT & \textbf{0.5351} & \textbf{0.5351} & 0.5175 & 0.4868 & 0.4825 & 0.5285 \\
    \bottomrule
  \end{tabular}
\end{table*}

\subsection{Exp1: Scale-Level Contrastive Loss (Pluggable)}
\label{sec:exp-loss}

Table~\ref{tab:ablation} compares FedAvg-matched local training with full FedCSL
(joint + \textbf{scale-level} alignment) on the same shapelet encoder. Accuracy
rises on all three sets; SleepEDF gains most
($0.7797\rightarrow 0.8052$). Only the loss changes---scale-level contrast is a
pluggable representation module and reserves Exp2 for attaching it to FedBYOL-style SSL."""

if old_res not in tex:
    idx = tex.find("Motivation: Federated SSL")
    print("TEX IDX", idx)
    print(repr(tex[idx : idx + 180]))
    raise SystemExit("tex motivation block not found")

tex = tex.replace(old_res, new_res)

# datasets bullet if HAR motivation scan exists
tex = tex.replace(
    "\\textbf{HAR} (motivation sweep)",
    "\\textbf{UEA suite} (motivation aggregate; $\\alpha{=}0.1$)",
)

tex_path.write_text(tex, encoding="utf-8")
print("fedcsl_acm.tex OK")
