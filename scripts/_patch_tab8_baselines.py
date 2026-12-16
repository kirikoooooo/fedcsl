# -*- coding: utf-8 -*-
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "scripts" / "_tab8_dump.txt"
subprocess.check_call(
    [sys.executable, "-u", str(ROOT / "scripts" / "_dump_tab8_rows.py")],
    stdout=DUMP.open("w", encoding="utf-8"),
)
text = DUMP.read_text(encoding="utf-8")
md_rows = []
tex_rows = []
mode = None
for line in text.splitlines():
    if line.strip() == "MD":
        mode = "md"
        continue
    if line.strip() == "TEX":
        mode = "tex"
        continue
    if not line.strip():
        continue
    if mode == "md":
        md_rows.append(line)
    elif mode == "tex":
        tex_rows.append(line)

md_block = (
    "### 6.4 Exp4：全设定集容量剪枝与联邦基线对照\n\n"
    "表 8 覆盖设定总表全部 8 个数据集。对每个集列出 **FedAvg / FedProx / FedBYOL / FedU2 / Orchestra**（均不剪枝）"
    "以及 **FedCSL full** 与 **FedCSL ρ=0.50**（唯一剪枝臂）。列含 1%/5%/100% FT、Mem（有则填）、Train (s/r)、通信阶。\n\n"
    "读法：基线给出同协议精度与系统开销参照；FedCSL 的 ρ=0.50 在多数集上缩短 Train、通信仍为 $2|\\theta|$，"
    "LSST / Epilepsy / UWave 上 100% FT 可高于 full。\n\n"
    "**表 8.** Exp4：全设定集联邦基线（full）与 FedCSL ρ=0.50"
    "（Mem：标签效率表；Train：设定总表；Comm：每轮模型载荷阶）。\n\n"
    "| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) | Mem (MB) | Train (s/r) | Comm |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
    + "\n".join(md_rows)
    + "\n"
)

tex_block = r"""\subsection{Exp4: Capacity Pruning vs.\ Federated Baselines}
\label{sec:prune-acc}

Table~\ref{tab:prune_lsst} covers all eight setting-master datasets.
For each set we list \textbf{FedAvg / FedProx / FedBYOL / FedU2 / Orchestra}
(all unpruned) together with \textbf{FedCSL full} and the only pruned arm
\textbf{FedCSL $\rho{=}0.50$}, reporting $1\%$/$5\%$/$100\%$ FT, Mem (when
available), Train (s/r), and communication order.

Baselines give same-protocol accuracy and systems references; FedCSL at
$\rho{=}0.50$ usually shortens Train at unchanged $2|\theta|$, and $100\%$ FT
can exceed full on LSST / Epilepsy / UWave.

\begin{table*}[t]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{2.4pt}
  \caption{Exp4: federated baselines (full) and FedCSL $\rho{=}0.50$ on all
  setting-master datasets (FedCSL full $=$ FedAvg+CSL+SCALA). Mem from the
  label-efficiency table when available; Train from the setting master; Comm is
  per-round payload order. FaceDet.\ $=$ FaceDetection; Racket $=$ RacketSports;
  UWave $=$ UWaveGestureLibrary; SCP1 $=$ SelfRegulationSCP1.}
  \label{tab:prune_lsst}
  \begin{tabular}{lllcccccl}
    \toprule
    Dataset & Method & Arm & Acc ($1\%$) & Acc ($5\%$) & Acc ($100\%$)
            & Mem & Train & Comm \\
    \midrule
""" + "\n".join(tex_rows) + r"""
    \bottomrule
  \end{tabular}
\end{table*}
"""

md_path = ROOT / "docs" / "paper.MD"
md = md_path.read_text(encoding="utf-8")
start = md.index("### 6.4 Exp4")
end = md.index("### 6.5 Exp5")
md_path.write_text(md[:start] + md_block + "\n" + md[end:], encoding="utf-8")

tex_path = ROOT / "docs" / "fedcsl_acm.tex"
tex = tex_path.read_text(encoding="utf-8")
start = tex.index("\\subsection{Exp4:")
end = tex.index("\\subsection{Exp5:")
tex_path.write_text(tex[:start] + tex_block + "\n" + tex[end:], encoding="utf-8")
print("patched", md_path.name, tex_path.name, "md_rows", len(md_rows), "tex_rows", len(tex_rows))
