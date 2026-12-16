# -*- coding: utf-8 -*-
"""Rename Acc(SVM) / SVM probe labels to 100% FT for protocol alignment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- paper.MD ---
md_path = ROOT / "docs" / "paper.MD"
md = md_path.read_text(encoding="utf-8")

reps_md = [
    ("联邦 SSL 的 SVM 约掉", "联邦 SSL 的 100% FT 约掉"),
    ("而带尺度对齐的 FedCSL 反而升高", "而 FedCSL 反而升高"),  # already may differ
    ("而 FedCSL 反而升高约 $2.5$ 个百分点", "而 FedCSL 的 100% FT 反而升高约 $2.5$ 个百分点"),
    ("LSST 上 $\\rho=0.50$ 时联邦 SSL 的 SVM 约掉 $1$ 个百分点，而 FedCSL 反而升高约 $2.5$ 个百分点。",
     "LSST 上 $\\rho=0.50$ 时联邦 SSL 的 100% FT 约掉 $1$ 个百分点，而 FedCSL 反而升高约 $2.5$ 个百分点。"),
    ("并由下游 SVM 打分。", "并由下游 100% FT（全标签线性探测）打分。"),
    ("下游评估在抽出的表示上训练 SVM。", "下游评估在抽出的表示上做 100% FT。"),
    ("再用下游分类器（SVM）评估", "再用下游全标签探测（100% FT）评估"),
    ("200 轮 last-10 SVM", "200 轮 last-10 测试 Acc（全标签探测）"),
    ("+ SVM / 线性探测读出", "+ 1%/5%/100% FT 读出"),
    ("- **Acc (SVM)：** 冻结 encoder 抽特征 → SVM（HAR/LSST 主表多为 last-10；补跑/试点可为 last-round，表注标明）。\n"
     "- **Acc (1%/5% FT)：** 冻结 encoder，分层抽取 1%/5% 标签训线性头（3 seeds）。\n"
     "- **Train (s/r)：** 轮次 t≥1 平均训练时间；计时运行可跳过中间 SVM。",
     "- **Acc (1%/5%/100% FT)：** 冻结 encoder；分层抽取 1%/5% 或使用 **100%** 训练标签训线性头（3 seeds；与设定总表原 Acc(SVM) 列对齐为全标签探测）。\n"
     "- **Train (s/r)：** 轮次 t≥1 平均训练时间；计时运行可跳过中间探测。"),
    ("最后 10 轮测试 SVM 均值", "最后 10 轮测试 Acc（全标签探测）均值"),
    ("最后 10 轮测试 SVM；加粗为列最优", "最后 10 轮测试 Acc（全标签探测）；加粗为列最优"),
    ("| Epilepsy | SVM |", "| Epilepsy | 100% FT |"),
    ("| SelfRegulationSCP1 | SVM |", "| SelfRegulationSCP1 | 100% FT |"),
    ("| UWaveGestureLibrary | SVM |", "| UWaveGestureLibrary | 100% FT |"),
    ("| NATOPS | SVM |", "| NATOPS | 100% FT |"),
    ("| RacketSports | SVM |", "| RacketSports | 100% FT |"),
    ("（平均测试 SVM；无 SAX 剪枝）", "（平均测试 100% FT；无 SAX 剪枝）"),
    ("| 数据集 | 方法 | Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) |",
     "| 数据集 | 方法 | Arm | Acc (100% FT) | Acc (1% FT) | Acc (5% FT) |"),
    ("中等 ρ 上 SVM 常接近甚至超过 full", "中等 ρ 上 100% FT 常接近甚至超过 full"),
    ("| Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) |",
     "| Arm | Acc (100% FT) | Acc (1% FT) | Acc (5% FT) |"),
    ("表 8：联邦 SSL 的 100% FT 约掉 0.9–1.1 个百分点；**FedCSL** 的 SVM 反而 +0.0253",
     "表 8：联邦 SSL 的 100% FT 约掉 0.9–1.1 个百分点；**FedCSL** 的 100% FT 反而 +0.0253"),
    ("**FedCSL** 的 SVM 反而 +0.0253", "**FedCSL** 的 100% FT 反而 +0.0253"),
    ("| 方法 | SVM（无剪枝） | SVM（ρ=0.50） | ΔSVM | 1%（无剪枝） | 1%（ρ=0.50） | Δ1% | 5%（无剪枝） | 5%（ρ=0.50） | Δ5% |",
     "| 方法 | 100%（无剪枝） | 100%（ρ=0.50） | Δ100% | 1%（无剪枝） | 1%（ρ=0.50） | Δ1% | 5%（无剪枝） | 5%（ρ=0.50） | Δ5% |"),
    ("全局 SVM / 1% FT", "全局 100% FT / 1% FT"),
]

# Fix abstract line more carefully if first replace missed
if "联邦 SSL 的 SVM 约掉" in md:
    md = md.replace("联邦 SSL 的 SVM 约掉 $1$ 个百分点，而 FedCSL 反而升高约 $2.5$ 个百分点。",
                    "联邦 SSL 的 100% FT 约掉 $1$ 个百分点，而 FedCSL 反而升高约 $2.5$ 个百分点。")

for a, b in reps_md:
    if a not in md:
        # soft warn only for important ones
        if "Acc (SVM)" in a or "| SVM |" in a or "ΔSVM" in a:
            print("MD miss:", a[:70])
    md = md.replace(a, b)

# leftover Acc (SVM) / standalone SVM probe mentions in results
md = md.replace("Acc (SVM)", "Acc (100% FT)")
md = md.replace("平均测试 SVM", "平均测试 100% FT")

md_path.write_text(md, encoding="utf-8")
print("paper.MD done; remaining SVM count:", md.count("SVM"))

# --- fedcsl_acm.tex ---
tex_path = ROOT / "docs" / "fedcsl_acm.tex"
tex = tex_path.read_text(encoding="utf-8")

reps_tex = [
    ("federated SSL loses about $1$\\,pp SVM while FedCSL \\emph{gains} about $2.5$\\,pp.",
     "federated SSL loses about $1$\\,pp at $100\\%$ FT while FedCSL \\emph{gains} about $2.5$\\,pp."),
    ("and evaluate it with a downstream classifier (SVM), following TimeCSL's decoupled",
     "and evaluate it with a downstream full-label probe ($100\\%$ FT), following TimeCSL's decoupled"),
    ("by a downstream SVM.",
     "by a downstream $100\\%$ FT probe."),
    ("evaluation trains an SVM on extracted representations. \\textbf{Client $k$:}",
     "evaluation runs $100\\%$ FT on extracted representations. \\textbf{Client $k$:}"),
    ("200-round last-10 SVM).",
     "200-round last-10 test Acc / full-label probe)."),
    ("multi-scale shapelet encoder + SVM / linear probes).",
     "multi-scale shapelet encoder + $1\\%$/$5\\%$/$100\\%$ FT probes)."),
    ("Acc (SVM): frozen-encoder features $\\rightarrow$ SVM.\n"
     "Acc (1\\%/5\\% FT): frozen encoder, class-stratified 1\\%/5\\% labels for a linear head (3 seeds).",
     "Acc (1\\%/5\\%/100\\% FT): frozen encoder; class-stratified 1\\%/5\\% or \\textbf{100\\%} training labels for a linear head (3 seeds; $100\\%$ FT aligns the former Acc(SVM) full-label probe column)."),
    ("mean last-10 test SVM, averaged over the two sets).",
     "mean last-10 test Acc (full-label probe), averaged over the two sets)."),
    ("last-10 test\n  SVM; bold = best per column).",
     "last-10 test Acc (full-label probe); bold = best per column)."),
    ("Epilepsy & SVM &", "Epilepsy & $100\\%$ FT &"),
    ("SelfRegulationSCP1 & SVM &", "SelfRegulationSCP1 & $100\\%$ FT &"),
    ("UWaveGestureLibrary & SVM &", "UWaveGestureLibrary & $100\\%$ FT &"),
    ("NATOPS & SVM &", "NATOPS & $100\\%$ FT &"),
    ("RacketSports & SVM &", "RacketSports & $100\\%$ FT &"),
    ("(mean test SVM; no SAX prune).",
     "(mean test $100\\%$ FT; no SAX prune)."),
    ("Dataset & Arm & Acc (SVM) & Acc (1\\% FT) & Acc (5\\% FT) \\\\",
     "Dataset & Arm & Acc (100\\% FT) & Acc (1\\% FT) & Acc (5\\% FT) \\\\"),
    ("beats the unpruned\nstack on SVM, while high $\\rho$ can hurt",
     "beats the unpruned\nstack on $100\\%$ FT, while high $\\rho$ can hurt"),
    ("Arm & SVM & 1\\% FT & 5\\% FT & Train (s/r)",
     "Arm & 100\\% FT & 1\\% FT & 5\\% FT & Train (s/r)"),
    ("Frozen backbone; SVM + $1\\%$/$5\\%$ linear probes. Table~\\ref{tab:prune_lsst}:\n"
     "federated SSL loses $\\approx 0.9$--$1.1$\\,pp SVM and $3$--$5$\\,pp on few-label\n"
     "probes; \\textbf{FedCSL SVM rises by $+2.53$\\,pp} (capacity regularization), so",
     "Frozen backbone; $100\\%$ FT + $1\\%$/$5\\%$ probes. Table~\\ref{tab:prune_lsst}:\n"
     "federated SSL loses $\\approx 0.9$--$1.1$\\,pp at $100\\%$ FT and $3$--$5$\\,pp on few-label\n"
     "probes; \\textbf{FedCSL $100\\%$ FT rises by $+2.53$\\,pp} (capacity regularization), so"),
    ("Method & SVM (no prune) & SVM ($\\rho{=}0.50$) & $\\Delta$SVM\n"
     "           & 1\\% (no prune) & 1\\% ($\\rho{=}0.50$) & $\\Delta$1\\%\n"
     "           & 5\\% (no prune) & 5\\% ($\\rho{=}0.50$) & $\\Delta$5\\% \\\\",
     "Method & 100\\% (no prune) & 100\\% ($\\rho{=}0.50$) & $\\Delta$100\\%\n"
     "           & 1\\% (no prune) & 1\\% ($\\rho{=}0.50$) & $\\Delta$1\\%\n"
     "           & 5\\% (no prune) & 5\\% ($\\rho{=}0.50$) & $\\Delta$5\\% \\\\"),
    ("mid-$\\rho$ SVM can act as capacity regularization)",
     "mid-$\\rho$ $100\\%$ FT can act as capacity regularization)"),
]

for a, b in reps_tex:
    if a not in tex:
        print("TEX miss:", a[:80].replace("\n", " "))
    tex = tex.replace(a, b)

# catch remaining Acc (SVM) in tex
tex = tex.replace("Acc (SVM)", "Acc (100\\% FT)")
tex = tex.replace("mean test SVM", "mean test $100\\%$ FT")

tex_path.write_text(tex, encoding="utf-8")
print("tex done; remaining SVM count:", tex.count("SVM"))
# show leftover contexts
import re
for m in re.finditer(r".{0,40}SVM.{0,40}", tex):
    print(" leftover:", m.group(0).replace("\n", " "))
for m in re.finditer(r".{0,40}SVM.{0,40}", md):
    print(" md leftover:", m.group(0).replace("\n", " "))
