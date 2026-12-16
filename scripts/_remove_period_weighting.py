# -*- coding: utf-8 -*-
"""Remove Period-Aware Multi-Scale Weighting; SCALA uses equal per-scale weights."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

# ===================== paper.MD =====================
md = md_path.read_text(encoding="utf-8")

# Delete section 4.5 entirely (until 4.6)
md = re.sub(
    r"\n### 4\.5 周期感知的多尺度加权\n.*?(?=\n### 4\.6 )",
    "\n",
    md,
    count=1,
    flags=re.S,
)

md = md.replace("### 4.6 容量感知多尺度剪枝", "### 4.5 容量感知多尺度剪枝")

# SCALA equations: drop alpha_r, say equal weights
old_scala = r"""$$
\mathcal{L}_{\mathrm{scale\text{-}CL}} = \sum_{r=1}^{R}\alpha_r \,
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
$$

$$
\mathcal{L}_{\mathrm{scale\text{-}KD}} = \sum_{r=1}^{R}\alpha_r \left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
$$

启用周期加权时，权重 $\alpha_r$ 随周期变化（第 4.5 节）；否则 $\alpha_r$ 均匀。遵循 CSL/TimeCSL，对 $Z^{(r)}$ 的协方差非对角惩罚降低每个尺度内部的通道冗余，形成结构对齐损失 $\mathcal{L}_{\mathrm{structure}}$，以对抗坍缩与尺度冗余。加载容量掩码后，没有任何活跃槽位的尺度不进入这些求和，因为它不产生特征（第 4.6 节）。"""

new_scala = r"""$$
\mathcal{L}_{\mathrm{scale\text{-}CL}} = \sum_{r=1}^{R}
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
$$

$$
\mathcal{L}_{\mathrm{scale\text{-}KD}} = \sum_{r=1}^{R}\left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
$$

各尺度等权求和：按尺度分槽后，每个活跃尺度特征对 SCALA 的贡献相同，**不再**按周期距离加权。遵循 CSL/TimeCSL，对 $Z^{(r)}$ 的协方差非对角惩罚降低每个尺度内部的通道冗余，形成结构对齐损失 $\mathcal{L}_{\mathrm{structure}}$，以对抗坍缩与尺度冗余。加载容量掩码后，没有任何活跃槽位的尺度不进入这些求和，因为它不产生特征（第 4.5 节）。"""

if old_scala not in md:
    raise SystemExit("md scala block miss")
md = md.replace(old_scala, new_scala)

reps = [
    ("之上加入 SCALA（可选 STFT/ACF 权重）", "之上加入 SCALA（尺度等权）"),
    ("可选 STFT/ACF 加权", "尺度等权，不做周期加权"),
    ("可选的 STFT/ACF 统计量对尺度损失重新加权。与损失相互独立地，", "SCALA 对各尺度等权。与损失相互独立地，"),
    ("对齐节点在得到的嵌入上施加 $\\mathcal{L}_{\\mathrm{local}}$、$\\mathcal{L}_{\\mathrm{joint\\text{-}CL}}$ 与 $\\mathcal{L}_{\\mathrm{joint\\text{-}KD}}$，并在每个尺度内部做尺度级对比学习与知识蒸馏。周期模块（短–中尺度用 STFT，中–长尺度用 ACF）为多尺度损失提供权重 $\\boldsymbol{\\pi}$。上传载荷仍是完整参数向量。",
     "对齐节点在得到的嵌入上施加 $\\mathcal{L}_{\\mathrm{local}}$、$\\mathcal{L}_{\\mathrm{joint\\text{-}CL}}$ 与 $\\mathcal{L}_{\\mathrm{joint\\text{-}KD}}$，并在每个尺度内部做尺度级对比学习与知识蒸馏（SCALA，尺度等权）。上传载荷仍是完整参数向量。"),
    ("第 4.2–4.5 节的对比损失保持不变。", "第 4.2–4.4 节的对比损失保持不变。"),
    ("（第 4.6 节）", "（第 4.5 节）"),
    ("第 4.6 节", "第 4.5 节"),
    ("尺度项使用逐尺度特征，并在启用时使用周期权重 $\\alpha_r$。", "尺度项使用逐尺度特征并对各尺度等权。"),
    ("附录 A 记录多尺度对比的信息论动机、把剪枝视为容量控制的理由，以及 STFT/ACF 周期检测器。",
     "附录 A 记录多尺度对比的信息论动机，以及把剪枝视为容量控制的理由。"),
    ("（若启用则使用周期权重 $\\boldsymbol{\\pi}$）。", "。"),
    ("在本地若干 epoch 上最小化客户端目标。", "在本地若干 epoch 上最小化客户端目标。"),  # noop if already fixed
    ("支持按类结构、$ 的逐尺度响应与周期权重 $\\boldsymbol{\\pi}$ 轨迹的可视化检查。",
     "支持按类结构与逐尺度响应的可视化检查。"),
    ("本附录说明多尺度对比损失为何是互信息目标，STFT/ACF 权重为何跟踪主导周期，以及槽位剪枝为何是对本地计算的容量控制。",
     "本附录说明多尺度对比损失为何是互信息目标，以及槽位剪枝为何是对本地计算的容量控制。"),
    ("局部对比学习因此推动编码器保留跨视图稳定的信息。周期加权的尺度损失把同一下界扩展到每个尺度：短尺度面向局部瞬变，较长尺度面向周期性与长程依赖，第 4.5 节的融合式把梯度质量移向锚点与该批次频谱匹配的尺度。",
     "局部对比学习因此推动编码器保留跨视图稳定的信息。SCALA 把同一下界扩展到每个尺度并对各尺度等权求和：短尺度面向局部瞬变，较长尺度面向周期性与长程依赖。"),
]

for a, b in reps:
    md = md.replace(a, b)

# Fix algorithm step if mangled
md = md.replace(
    "在本地若干 epoch 上最小化客户端目标。",
    "在本地若干 epoch 上最小化客户端目标。",
)
# try common mangled form
md = re.sub(
    r"在本地若干 epoch 上最小化客户端目标（若启用则使用周期权重[^）]*）。",
    "在本地若干 epoch 上最小化客户端目标。",
    md,
)

# Remove A.2 period detection appendix and renumber A.3 -> A.2
md = re.sub(
    r"\n### A\.2 基于 STFT 与 ACF 的周期检测\n.*?(?=\n### A\.3 )",
    "\n",
    md,
    count=1,
    flags=re.S,
)
md = md.replace("### A.3 槽位剪枝下的每轮计算", "### A.2 槽位剪枝下的每轮计算")

# Fix broken viz sentence if still broken
if "按类结构、$" in md:
    md = re.sub(
        r"支持按类结构、\$[^。]*。",
        "支持按类结构与逐尺度响应的可视化检查。",
        md,
    )

md_path.write_text(md, encoding="utf-8")
print("paper.MD: 4.5 gone?", "周期感知的多尺度加权" not in md)
print("paper.MD: A.2 STFT gone?", "基于 STFT 与 ACF" not in md)

# ===================== fedcsl_acm.tex =====================
tex = tex_path.read_text(encoding="utf-8")

# Delete period section
tex = re.sub(
    r"\\subsection\{Period-Aware Multi-Scale Weighting\}\n\\label\{sec:period-score\}.*?(?=\\subsection\{Capacity-Aware Multi-Scale Pruning\})",
    "",
    tex,
    count=1,
    flags=re.S,
)

# Update SCALA equations and surrounding text
old_tex_scala = r"""\begin{equation}
\mathcal{L}_{\text{scale-CL}} = \sum_{r=1}^{R}\alpha_r \,
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
\label{eq:scale-cl}
\end{equation}
\begin{equation}
\mathcal{L}_{\text{scale-KD}} = \sum_{r=1}^{R}\alpha_r \left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
\end{equation}
The weight $\alpha_r$ is period-aware when period weighting is enabled
(Sec.~\ref{sec:period-score}) and uniform otherwise. Following CSL/TimeCSL,
covariance off-diagonal penalties on $Z^{(r)}$ reduce channel redundancy within
each scale, forming a structural alignment loss
$\mathcal{L}_{\text{structure}}$ that counteracts collapse and scale redundancy.
When a capacity mask is loaded, a scale with no active slots is omitted from
these sums because it produces no features (Sec.~\ref{sec:capacity})."""

new_tex_scala = r"""\begin{equation}
\mathcal{L}_{\text{scale-CL}} = \sum_{r=1}^{R}
\mathrm{CE}\!\left(\frac{q_g^{(r)}(k^{(r)})^\top}{\tau}, y\right),
\label{eq:scale-cl}
\end{equation}
\begin{equation}
\mathcal{L}_{\text{scale-KD}} = \sum_{r=1}^{R}\left[
D_{\mathrm{KL}}\!\left(q^{(r)} \,\|\, q_g^{(r)}\right)+
D_{\mathrm{KL}}\!\left(k^{(r)} \,\|\, k_g^{(r)}\right)\right].
\end{equation}
Scales are summed with equal weight: after per-scale slotting, every active
scale feature contributes equally to SCALA, with \textbf{no} period-distance
reweighting. Following CSL/TimeCSL, covariance off-diagonal penalties on
$Z^{(r)}$ reduce channel redundancy within each scale, forming a structural
alignment loss $\mathcal{L}_{\text{structure}}$ that counteracts collapse and
scale redundancy. When a capacity mask is loaded, a scale with no active slots
is omitted from these sums because it produces no features
(Sec.~\ref{sec:capacity})."""

if old_tex_scala not in tex:
    raise SystemExit("tex scala block miss")
tex = tex.replace(old_tex_scala, new_tex_scala)

tex_reps = [
    (
        r"\textbf{SCALA} (scale-level contrastive alignment; optional STFT/ACF weights); the server still averages the full parameter vector, so communication",
        r"\textbf{SCALA} (scale-level contrastive alignment; equal per-scale weights); the server still averages the full parameter vector, so communication",
    ),
    (
        r"($\mathcal{L}_{\mathrm{sCL}}+\mathcal{L}_{\mathrm{sKD}}$, optional STFT/ACF\nweights)",
        r"($\mathcal{L}_{\mathrm{sCL}}+\mathcal{L}_{\mathrm{sKD}}$, equal per-scale\nweights; no period reweighting)",
    ),
    (
        "STFT/ACF statistics reweight the scale losses. Independently of the loss, a",
        "SCALA uses equal per-scale weights. Independently of the loss, a",
    ),
    (
        r"""  CL/KD inside each scale. The period module (STFT for short--medium scales,
  ACF for medium--long scales) supplies weights $\boldsymbol{\pi}$ for the
  multi-scale losses. The uploaded payload remains the full parameter vector.}""",
        r"""  CL/KD inside each scale (SCALA; equal per-scale weights). The uploaded
  payload remains the full parameter vector.}""",
    ),
    (
        r"contrastive losses of Secs.~\ref{sec:local-cl}--\ref{sec:period-score} are\nunchanged.",
        r"contrastive losses of Secs.~\ref{sec:local-cl}--\ref{sec:scale-constr} are\nunchanged.",
    ),
    (
        "per-scale features and the period weights $\\alpha_r$ when enabled. The capacity",
        "per-scale features with equal scale weights. The capacity",
    ),
    (
        "with the STFT/ACF period detector.",
        "for treating pruning as capacity control.",
    ),
    (
        "               (period weights $\\boldsymbol{\\pi}$ if enabled)",
        "",
    ),
    (
        "objective, why the STFT/ACF weights track dominant periods, and why slot pruning\nis a capacity control on local compute.",
        "objective, and why slot pruning is a capacity control on local compute.",
    ),
    (
        """Local contrastive learning therefore pushes the encoder to retain information
that is stable across views. The period-weighted scale losses extend the same
bound per scale: short scales are positioned for local transients, longer scales
for periodicity and long-range dependence, and Eq.~\\eqref{eq:period-fuse} moves
gradient mass toward the scales whose anchors match the batch spectrum.""",
        """Local contrastive learning therefore pushes the encoder to retain information
that is stable across views. SCALA extends the same bound per scale with equal
weights: short scales are positioned for local transients, longer scales for
periodicity and long-range dependence.""",
    ),
]

for a, b in tex_reps:
    if a not in tex:
        print("TEX soft-miss:", a[:70].replace("\n", " "))
    tex = tex.replace(a, b)

# Remove appendix subsection Period Detection
tex = re.sub(
    r"\\subsection\{Period Detection via STFT and ACF\}.*?(?=\\subsection\{Per-Round Compute under Slot Pruning\})",
    "",
    tex,
    count=1,
    flags=re.S,
)

# Clean leftover refs
for bad in ["sec:period-score", "eq:period-fuse", "Period-Aware", "optional STFT/ACF"]:
    if bad in tex:
        print("WARN leftover:", bad)

tex_path.write_text(tex, encoding="utf-8")
print("tex: period section gone?", "Period-Aware Multi-Scale Weighting" not in tex)
print("tex: A.2 STFT gone?", "Period Detection via STFT" not in tex)
print("tex: STFT count", tex.count("STFT"))
print("md: STFT count", md.count("STFT"))
