# -*- coding: utf-8 -*-
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
out = subprocess.check_output(
    [sys.executable, str(ROOT / "scripts/_gen_exp3_table5.py")],
    cwd=str(ROOT),
)
raw = out.decode("utf-8")
md, tex = raw.split("---TEX---")
md = md.strip()
tex = tex.strip()

# --- paper.MD ---
p = ROOT / "docs/paper.MD"
t = p.read_text(encoding="utf-8")
start = t.index("### 6.3 Exp3")
end = t.index("### 6.4 Exp4")
new_sec = (
    "### 6.3 Exp3：系统级容量剪枝（准确率 × 通信 × 时间）\n\n"
    "表 5 在与表 3 相同的 **UWave / SCP1 / Epilepsy / LSST** 上，并列 "
    "**FedAvg / FedProx / FedBYOL / FedU2 / Orchestra** 与 "
    "**FedCSL（full＝未剪枝 FedAvg+CSL+SCALA；SAX-spread "
    "$\\rho\\in\\{0.25,0.50,0.75,0.875\\}$，无 $\\rho{=}0$ 行）**"
    "（$\\alpha{=}0.1$），便于对照 Train、Comm 与 Mem。Comm（理论）："
    "FedAvg/FedProx/FedCSL(full) 为每轮 $2|\\theta|$；联邦 SSL 为 "
    "$2|\\theta_{\\mathrm{agg}}|$（Orchestra 另加 $K_\\ell d$）；剪枝臂为活跃槽双向载荷 "
    "$2|\\theta^{(\\rho)}|$（随 $\\rho$ 增大而减小）加一次性 $O(R)\\approx0$。"
    "**Train / Mem** 来自同机串行干净重测"
    "（K=10、6 round、workers=1；任务间清空 CUDA）。**Mem** 为日志 GPU 峰值相对 "
    "同数据集 FedAvg 的比值（FedAvg$=$100%；更高 $>100\\%$，更低 $<100\\%$；"
    "SSL 路径未打峰值记 —）。\n\n"
    "**读法：** 基线给出同协议时间与通信参照；FedCSL 随 ρ 增大 Train、Mem 与 "
    "理论 Comm（$|\\theta^{(\\rho)}|$）一并下降。此处起才使用专名 **FedCSL**。\n\n"
    "**表 5.** Exp3：UWave / SCP1 / Epilepsy / LSST — 联邦基线 vs FedCSL（ρ）"
    "（Acc＝FedCSL 为 joint_scale 重测、基线为对齐后设定总表；无 ρ=0；"
    "Train/Mem＝串行干净重测，Mem 相对 FedAvg$=$100%）。\n\n"
    "| 数据集 | Method | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) | "
    "Train (s/r) | ×FedAvg | Comm | Mem |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |\n"
    + md
    + "\n\n"
)
p.write_text(t[:start] + new_sec + t[end:], encoding="utf-8")
print("updated", p)

# --- docs/fedcsl_acm.tex ---
tex_path = ROOT / "docs/fedcsl_acm.tex"
tt = tex_path.read_text(encoding="utf-8")
a = tt.index(r"\subsection{Exp3: System-Level Capacity Pruning}")
b = tt.index(r"\subsection{Exp4: Capacity Pruning vs")
new_tex = r"""\subsection{Exp3: System-Level Capacity Pruning}
\label{sec:efficiency}

Table~\ref{tab:exp3-prune} covers the same four datasets as Table~\ref{tab:ablation}
(\textbf{UWave} / \textbf{SCP1} / \textbf{Epilepsy} / \textbf{LSST}) and places
\textbf{FedAvg / FedProx / FedBYOL / FedU2 / Orchestra} next to \textbf{FedCSL}
(full $=$FedAvg+CSL+SCALA without prune; SAX-spread $\rho\in\{0.25,0.50,0.75,0.875\}$,
no $\rho{=}0$ row) for a joint view of accuracy, Train, Comm, and Mem
($\alpha{=}0.1$). Comm (theory) is $2|\theta|$ for FedAvg/FedProx/FedCSL
(full), $2|\theta_{\mathrm{agg}}|$ for FedBYOL/FedU2, and
$2|\theta_{\mathrm{agg}}|{+}K_\ell d$ for Orchestra; pruned FedCSL uses the
active-slot bidirectional payload $2|\theta^{(\rho)}|$ (decreases as $\rho$
grows) plus a one-shot $O(R)\approx0$ plan. \textbf{Train} and \textbf{Mem}
are from a serial clean remesasure ($K{=}10$, $6$ rounds, $1$ worker; CUDA
cleared between jobs). \textbf{Mem} is measured peak GPU relative to
same-dataset FedAvg (FedAvg $=100\%$; higher $>100\%$, lower $<100\%$; SSL
rows without peak logs $=$---). As $\rho$ grows, FedCSL Train, Mem, and
theory Comm all fall. The name \textbf{FedCSL} is used from here on for
stacks that include SAX-prune.

\begin{table*}[t]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{2.4pt}
  \caption{Exp3: federated baselines vs.\ FedCSL ($\rho$) on UWave / SCP1 /
  Epilepsy / LSST (FedCSL Acc from joint\_scale remesasure; baselines from
  aligned master; no $\rho{=}0$ row; Train/Mem from serial clean remesasure;
  Mem $=$ peak vs.\ FedAvg $=100\%$; UWave $=$ UWaveGestureLibrary;
  SCP1 $=$ SelfRegulationSCP1).}
  \label{tab:exp3-prune}
  \begin{tabular}{llccccccc}
    \toprule
    Dataset & Method & 1\% FT & 5\% FT & 100\% FT & Train (s/r) & $\times$FedAvg & Comm & Mem \\
    \midrule
""" + tex + r"""
    \bottomrule
  \end{tabular}
\end{table*}

"""
tex_path.write_text(tt[:a] + new_tex + tt[b:], encoding="utf-8")
print("updated", tex_path)
