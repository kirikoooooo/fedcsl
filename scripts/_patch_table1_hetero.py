# -*- coding: utf-8 -*-
"""Replace Table 1 with UEA Dirichlet hetero sweep (FedAvg + SSL only)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

md = md_path.read_text(encoding="utf-8")

old_md = """### 6.0 动机：异质性下联邦 SSL 更鲁棒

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

表 2 从同一设定总表中挑选 SSL 相对优势更明显的数据集，给出 Acc(SVM) / Acc(1% FT) / Acc(5% FT)。Epilepsy、SelfRegulationSCP1、UWave、NATOPS 上联邦 SSL 在少标签探测上拉开幅度最大；RacketSports 上完整 FedCSL 的 1% 探测最优。敏感焦点集（LSST / FaceDetection）留给后续 Exp3–4。"""

new_md = """### 6.0 动机：异质性下联邦 SSL 更鲁棒

表 1 用 UEA 上已完成全 $\\alpha$ 扫描的 **FaceDetection + LSST**（200 轮，最后 10 轮测试 SVM 均值；两集平均）比较 **FedAvg 与联邦 SSL**。联邦 SSL（FedBYOL / FedU2 / Orchestra）曲线更平：跨 $\\alpha$ 极差约 $0.007$–$0.013$，FedAvg 约 $0.018$；且 SSL 在多数 $\\alpha$ 上高于 FedAvg。结论：**在 UEA 异质性扫描上，联邦 SSL 通常比有监督 FedAvg 更鲁棒**。因此后文先给出代表性数据集精确率（表 2），再在敏感焦点集上检验尺度级损失与容量剪枝。

**表 1.** UEA 异质性扫描（FaceDetection + LSST 平均；最后 10 轮测试 SVM；加粗为列最优）。只列 FedAvg 与联邦 SSL。

| 方法 | $\\alpha=0.05$ | $\\alpha=0.1$ | $\\alpha=0.3$ | $\\alpha=0.5$ | $\\alpha=1.0$ | $\\alpha=10.0$ | range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.5726 | 0.5733 | 0.5680 | 0.5551 | 0.5635 | 0.5558 | 0.0182 |
| FedBYOL | 0.5782 | 0.5842 | 0.5849 | 0.5836 | **0.5907** | 0.5802 | 0.0126 |
| FedU2 | **0.5862** | **0.5868** | 0.5789 | **0.5908** | 0.5876 | **0.5878** | 0.0119 |
| Orchestra | 0.5839 | 0.5798 | **0.5865** | 0.5858 | 0.5806 | 0.5825 | **0.0067** |

表 2 从设定总表（$\\alpha=0.1$，20 轮）挑选 SSL 相对优势更明显的数据集，给出 Acc(SVM) / Acc(1% FT) / Acc(5% FT)。Epilepsy、SelfRegulationSCP1、UWave、NATOPS 上联邦 SSL 在少标签探测上拉开幅度最大；RacketSports 上完整 FedCSL 的 1% 探测最优。"""

if old_md not in md:
    raise SystemExit("paper.MD 6.0 block not found")
md = md.replace(old_md, new_md)

# sync dataset bullets for motivation
md = md.replace(
    "- **UEA 动机汇总：** FaceDetection、LSST、Epilepsy、RacketSports、NATOPS、UWaveGestureLibrary、SelfRegulationSCP1（设定总表 7 集；$\\alpha=0.1$，20 轮）。\n"
    "- **代表性精度展示：** Epilepsy、SelfRegulationSCP1、UWaveGestureLibrary、NATOPS、RacketSports。",
    "- **UEA 异质性扫描（表 1）：** FaceDetection、LSST（完整 $\\alpha\\times$FedAvg/SSL，200 轮 last-10 SVM）。\n"
    "- **代表性精度展示（表 2）：** Epilepsy、SelfRegulationSCP1、UWaveGestureLibrary、NATOPS、RacketSports（设定总表，$\\alpha=0.1$，20 轮）。",
)

md = md.replace(
    "1. **异质性动机。** 在 UEA 设定集（$\\alpha=0.1$）上汇总联邦有监督与联邦 SSL 的平均下游精度，说明 SSL 整体更鲁棒；再挑代表性数据集展示精确率。",
    "1. **异质性动机。** 在 UEA（FaceDetection / LSST）上扫描 Dirichlet $\\alpha$，比较 FedAvg 与联邦 SSL 的敏感度；再挑代表性数据集展示精确率。",
)

md = md.replace(
    "在 UEA 多元时间序列设定集（Dirichlet $\\alpha=0.1$）上，联邦 SSL（FedBYOL、FedU2、Orchestra）的平均下游精度整体高于 FedAvg / FedProx——自监督预训练通常更鲁棒。",
    "在 UEA（FaceDetection / LSST）的 Dirichlet $\\alpha$ 扫描中，联邦 SSL（FedBYOL、FedU2、Orchestra）曲线比 FedAvg 更平、多数 $\\alpha$ 上更高——自监督预训练通常更鲁棒。",
)

md = md.replace(
    "实验暗线为：先用 UEA 设定集整体数据说明联邦 SSL 相对有监督更鲁棒，再在对异质性与微调标签量更敏感的数据集上对比 FedCSL 与联邦 SSL 基线",
    "实验暗线为：先用 UEA 异质性扫描说明联邦 SSL 相对 FedAvg 更鲁棒，再在对异质性与微调标签量更敏感的数据集上对比 FedCSL 与联邦 SSL 基线",
)

md_path.write_text(md, encoding="utf-8")
print("paper.MD OK")

tex = tex_path.read_text(encoding="utf-8")

old_tex = r"""\subsection{Motivation: Federated SSL Is More Robust to Heterogeneity}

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
    Method & Mean SVM & Mean $1\%$ FT & Mean $5\%$ FT & Wins@$1\%$ \\
    \midrule
    FedAvg    & 0.7561 & 0.4384 & 0.5169 & --- \\
    FedProx   & 0.7535 & 0.4282 & 0.5057 & 3/7 \\
    FedBYOL   & 0.7666 & 0.4760 & 0.5550 & 5/7 \\
    FedU2     & \textbf{0.7735} & 0.4768 & \textbf{0.5618} & 6/7 \\
    Orchestra & 0.7678 & \textbf{0.4807} & 0.5462 & 6/7 \\
    FedCSL    & 0.7569 & 0.4589 & 0.5366 & \textbf{7/7} \\
    \bottomrule
  \end{tabular}
\end{table}"""

new_tex = r"""\subsection{Motivation: Federated SSL Is More Robust to Heterogeneity}

Table~\ref{tab:uea_hetero} is a Dirichlet heterogeneity sweep on UEA datasets
with complete $\alpha\times$method archives (\textbf{FaceDetection} +
\textbf{LSST}; 200 rounds; mean last-10 test SVM, averaged over the two sets).
We report only \textbf{FedAvg} and federated SSL (FedBYOL / FedU2 / Orchestra).
SSL curves are flatter (cross-$\alpha$ range $0.007$--$0.013$ vs.\ FedAvg
$0.018$) and usually higher. Thus federated SSL is typically more robust to
heterogeneity than supervised FedAvg on this UEA sweep. Table~\ref{tab:uea_selected}
then reports exact accuracies on representative sets from the setting master
table ($\alpha{=}0.1$, 20 rounds).

\begin{table*}[t]
  \centering
  \caption{UEA heterogeneity sweep (mean of FaceDetection + LSST; last-10 test
  SVM; bold = best per column). FedAvg vs.\ federated SSL only.}
  \label{tab:uea_hetero}
  \begin{tabular}{lccccccd}
    \toprule
    Method & $\alpha{=}0.05$ & $\alpha{=}0.1$ & $\alpha{=}0.3$ & $\alpha{=}0.5$ & $\alpha{=}1.0$ & $\alpha{=}10.0$ & range \\
    \midrule
    FedAvg    & 0.5726 & 0.5733 & 0.5680 & 0.5551 & 0.5635 & 0.5558 & 0.0182 \\
    FedBYOL   & 0.5782 & 0.5842 & 0.5849 & 0.5836 & \textbf{0.5907} & 0.5802 & 0.0126 \\
    FedU2     & \textbf{0.5862} & \textbf{0.5868} & 0.5789 & \textbf{0.5908} & 0.5876 & \textbf{0.5878} & 0.0119 \\
    Orchestra & 0.5839 & 0.5798 & \textbf{0.5865} & 0.5858 & 0.5806 & 0.5825 & \textbf{0.0067} \\
    \bottomrule
  \end{tabular}
\end{table*}"""

if old_tex not in tex:
    raise SystemExit("tex motivation/table1 block not found")
tex = tex.replace(old_tex, new_tex)

tex = tex.replace(
    """When porting centralized TimeCSL/CSL to this setting, we first ask an empirical
question: \\emph{how does heterogeneity hit federated supervised learning versus
federated SSL?} On the UEA multivariate setting suite under Dirichlet
$\\alpha{=}0.1$, federated SSL (FedBYOL, FedU2, Orchestra) yields higher mean
downstream accuracy than FedAvg/FedProx---SSL pretraining is typically more
robust under strong non-IID partitions. The experimental focus therefore shifts
to datasets that remain comparatively sensitive to heterogeneity and few-label
fine-tuning (e.g., multi-class LSST and high-channel FaceDetection), and
compares federated SSL baselines with FedCSL there.""",
    """When porting centralized TimeCSL/CSL to this setting, we first ask an empirical
question: \\emph{how does heterogeneity hit federated supervised learning versus
federated SSL?} On a UEA Dirichlet sweep (FaceDetection + LSST), federated SSL
(FedBYOL, FedU2, Orchestra) traces a flatter, usually higher accuracy curve than
FedAvg---SSL pretraining is typically more robust to $\\alpha$. The experimental
focus therefore shifts to comparatively sensitive / few-label settings and
compares federated SSL baselines with FedCSL there.""",
)

tex = tex.replace(
    r"\item \textbf{Heterogeneity motivation.} Aggregate mean downstream accuracy on the UEA setting suite ($\alpha{=}0.1$) for supervised vs.\ federated SSL; then report per-dataset accuracies on representative sets.",
    r"\item \textbf{Heterogeneity motivation.} Sweep Dirichlet $\alpha$ on UEA (FaceDetection / LSST) for FedAvg vs.\ federated SSL; then report per-dataset accuracies on representative sets.",
)

tex = tex.replace(
    r"""  \item \textbf{UEA motivation suite} ($\alpha{=}0.1$, 20 rounds): FaceDetection,
        LSST, Epilepsy, RacketSports, NATOPS, UWaveGestureLibrary,
        SelfRegulationSCP1 (7 datasets in the setting master table).
  \item \textbf{Representative accuracy:} Epilepsy, SelfRegulationSCP1,
        UWaveGestureLibrary, NATOPS, RacketSports.""",
    r"""  \item \textbf{UEA heterogeneity sweep (Table~\ref{tab:uea_hetero}):}
        FaceDetection, LSST (full $\alpha\times$FedAvg/SSL; 200-round last-10 SVM).
  \item \textbf{Representative accuracy (Table~\ref{tab:uea_selected}):}
        Epilepsy, SelfRegulationSCP1, UWaveGestureLibrary, NATOPS, RacketSports
        (setting master; $\alpha{=}0.1$, 20 rounds).""",
)

tex = tex.replace(
    "aggregate UEA\nheterogeneity evidence for SSL robustness",
    "sweep UEA heterogeneity (FedAvg vs.\\ SSL)",
)

tex_path.write_text(tex, encoding="utf-8")
print("fedcsl_acm.tex OK")
