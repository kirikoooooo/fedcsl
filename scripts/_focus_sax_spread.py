# -*- coding: utf-8 -*-
"""Focus capacity prune narrative on SAX-spread discover only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

md = md_path.read_text(encoding="utf-8")
tex = tex_path.read_text(encoding="utf-8")

old_md_decode = """#### 解码槽位预算

剪枝比例 $\\rho\\in[0,1]$ 是槽位池中被移除的比例。总预算为

$$
B=\\left\\lceil(1-\\rho)\\sum_{r=1}^{R} M_r\\right\\rceil,
$$

因此 $\\rho=0$ 保留全部槽位，$\\rho=1$ 一个都不保留。四种解码器把分布映射为整数 $m_{k,r}\\in\\{0,\\ldots,M_r\\}$：

- **Spread。** 用最大余数法按 $p(r)$ 的比例切分 $B$，每个尺度不超过 $M_r$。质量在各尺度上较平坦时，每个尺度留下少量槽位；质量集中时，先填满少数尺度。
- **Top-$K$。** 把完整宽度 $M_r$ 分给 $p(r)$ 最大的 $K$ 个尺度，其余预算置零。得到的槽位数量与 $\\rho$ 无关。该解码器只改变本地运行哪些槽位。
- **Joint。** 令 $m_r^{(\\tau)}=\\min\\{m:G_r(m)\\ge\\tau G_r^{\\mathrm{tot}}\\}$，$\\tau=0.8$，即覆盖该尺度 motif 质量比例 $\\tau$ 的前导簇个数。用权重 $p(r)\\cdot m_r^{(\\tau)}$，按与 spread 相同的方式分配 $B$。
- **Mass。** 按 $p(r)$ 从大到小遍历尺度，直到累积边际达到保留质量阈值 $0.75$，该前缀之外的尺度预算置零，再在前缀上按 spread 分配 $B$。

计时实验使用 spread 解码器，取 $\\rho\\in\\{0.25,0.50,0.75,0.875\\}$。其余解码器共用同一发现前端。"""

new_md_decode = """#### SAX-spread 预算分配

本文采用 **SAX-spread**：先本地 SAX 发现得到尺度边际 $p(r)$ 与尺度内排序 $p(m\\mid r)$，再用剪枝比例 $\\rho$ 控制总槽位数，并按 $p(r)$ **按比例铺开**到各尺度。

剪枝比例 $\\rho\\in[0,1]$ 表示从全局槽位池中去掉的比例。总预算为

$$
B=\\left\\lceil(1-\\rho)\\sum_{r=1}^{R} M_r\\right\\rceil,
$$

因此 $\\rho=0$ 保留全部槽位，$\\rho\\to 1$ 时预算趋近于空。具体分配：

1. **按尺度切分 $B$。** 用最大余数法按 $p(r)$ 把 $B$ 分到各尺度，得到整数配额 $m_{k,r}$，并截断到 $[0,M_r]$。$p(r)$ 平坦时，多数尺度各留少量槽位；$p(r)$ 集中时，预算优先落到 motif 质量高的尺度。
2. **尺度内取前缀。** 尺度 $r$ 只保留发现阶段得分最高的前 $m_{k,r}$ 个槽位（对应 $\\psi_{r,1}\\ge\\cdots$ 的前缀），后缀槽位在前向 / 反向中跳过。
3. **一次发现、全程固定。** 上述预算在训练开始前由本地序列计算一次，随后冻结；通信仍上传完整参数向量，载荷阶不变。

实验中取 $\\rho\\in\\{0.25,0.50,0.75,0.875\\}$。"""

if old_md_decode not in md:
    raise SystemExit("md decode block miss")
md = md.replace(old_md_decode, new_md_decode)

md = md.replace(
    "2. 解码预算 $m_{k,r}$（在选定 $\\rho$ 下用 spread，或用 top-$K$、joint、mass），并建立槽位掩码。",
    "2. 用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$，并建立槽位掩码。",
)
md = md.replace(
    "1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$。\n"
    "   2. 用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$，并建立槽位掩码。",
    "1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$；再用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。",
)

# If the two-step merge left a dangling empty step numbering, fix algorithm block more carefully
old_alg = """2. **对每个客户端 $k$ 并行：**
   1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$；再用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。
   2. 用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$，并建立槽位掩码。"""
# handle both merged and unmerged
md = md.replace(
    """2. **对每个客户端 $k$ 并行：**
   1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$。
   2. 用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$，并建立槽位掩码。""",
    """2. **对每个客户端 $k$ 并行（可选容量剪枝）：**
   用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$；再用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。""",
)
md = md.replace(
    """2. **对每个客户端 $k$ 并行：**
   1. **可选：** 用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$；再用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。
   2. 用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$，并建立槽位掩码。""",
    """2. **对每个客户端 $k$ 并行（可选容量剪枝）：**
   用 SAX 发现本地 motif，构造 $p(r)$ 与 $p(m\\mid r)$；再用 SAX-spread 在选定 $\\rho$ 下解码预算 $m_{k,r}$ 并建立槽位掩码。""",
)

# Soften appendix "spread maximizes" phrasing is fine to keep
md_path.write_text(md, encoding="utf-8")
print("md ok; topk left?", "Top-$K$" in md or "Top-$K$" in md)
print("joint/mass left?", "Joint。" in md or "**Mass**" in md)

# ===================== TEX =====================
old_tex = r"""\paragraph{Decoding slot budgets.}
The prune ratio $\rho\in[0,1]$ is the fraction of the slot pool removed. The
total budget is
\begin{equation}
B=\left\lceil(1-\rho)\sum_{r=1}^{R} M_r\right\rceil,
\label{eq:budget}
\end{equation}
so $\rho{=}0$ keeps every slot and $\rho{=}1$ keeps none. Four decoders map the
distributions to integers $m_{k,r}\in\{0,\ldots,M_r\}$:
\begin{itemize}[leftmargin=1.1em,itemsep=0.15em]
  \item \textbf{Spread.} Split $B$ in proportion to $p(r)$ by the largest-remainder
        method, capping each scale at $M_r$. Mass that is flat across scales
        leaves a few slots on every scale; mass that concentrates fills a few
        scales first.
  \item \textbf{Top-$K$.} Assign full width $M_r$ to the $K$ scales with the
        largest $p(r)$ and set the other budgets to zero. The resulting slot
        count is independent of $\rho$. This decoder only changes which slots
        run locally.
  \item \textbf{Joint.} Let
        $m_r^{(\tau)}=\min\{m:G_r(m)\ge\tau G_r^{\mathrm{tot}}\}$ with
        $\tau{=}0.8$ be the number of leading clusters that cover a fraction
        $\tau$ of the scale's motif mass. Allocate $B$ as in spread, using
        weights $p(r)\cdot m_r^{(\tau)}$.
  \item \textbf{Mass.} Walk scales in decreasing $p(r)$ until the cumulative
        marginal reaches a kept-mass threshold (0.75), zero every scale outside
        that prefix, and allocate $B$ on the prefix as in spread.
\end{itemize}
The timing experiments use the spread decoder at
$\rho\in\{0.25,0.50,0.75,0.875\}$. The other decoders share the same discovery
front-end."""

new_tex = r"""\paragraph{SAX-spread budget allocation.}
We use \textbf{SAX-spread}: local SAX discovery yields the scale marginal
$p(r)$ and the within-scale ranking $p(m\mid r)$; a prune ratio $\rho$ then
sets the total slot count, which is \emph{spread} across scales in proportion
to $p(r)$.

The prune ratio $\rho\in[0,1]$ is the fraction of the global slot pool removed.
The total budget is
\begin{equation}
B=\left\lceil(1-\rho)\sum_{r=1}^{R} M_r\right\rceil,
\label{eq:budget}
\end{equation}
so $\rho{=}0$ keeps every slot and $\rho\\to 1$ drives the budget toward empty.
Allocation proceeds as follows:
\begin{enumerate}[leftmargin=1.1em,itemsep=0.15em]
  \item \textbf{Split $B$ across scales.} Use the largest-remainder method to
        apportion $B$ by $p(r)$, yielding integers $m_{k,r}$ clipped to
        $[0,M_r]$. When $p(r)$ is flat, most scales keep a few slots; when it
        concentrates, budget prefers scales with higher motif mass.
  \item \textbf{Keep a prefix inside each scale.} Scale $r$ retains only the
        top-$m_{k,r}$ slots from discovery (the prefix of
        $\psi_{r,1}\\ge\\cdots$); suffix slots are skipped in the forward and
        backward passes.
  \item \textbf{Discover once, freeze thereafter.} Budgets are computed once
        from local series before training and then held fixed; uploads remain
        full parameter vectors, so the payload order is unchanged.
\end{enumerate}
Experiments use $\rho\\in\\{0.25,0.50,0.75,0.875\\}$."""

# Fix double-escaped issues in new_tex - I used \\to and \\in incorrectly in raw string
new_tex = r"""\paragraph{SAX-spread budget allocation.}
We use \textbf{SAX-spread}: local SAX discovery yields the scale marginal
$p(r)$ and the within-scale ranking $p(m\mid r)$; a prune ratio $\rho$ then
sets the total slot count, which is \emph{spread} across scales in proportion
to $p(r)$.

The prune ratio $\rho\in[0,1]$ is the fraction of the global slot pool removed.
The total budget is
\begin{equation}
B=\left\lceil(1-\rho)\sum_{r=1}^{R} M_r\right\rceil,
\label{eq:budget}
\end{equation}
so $\rho{=}0$ keeps every slot and $\rho\to 1$ drives the budget toward empty.
Allocation proceeds as follows:
\begin{enumerate}[leftmargin=1.1em,itemsep=0.15em]
  \item \textbf{Split $B$ across scales.} Use the largest-remainder method to
        apportion $B$ by $p(r)$, yielding integers $m_{k,r}$ clipped to
        $[0,M_r]$. When $p(r)$ is flat, most scales keep a few slots; when it
        concentrates, budget prefers scales with higher motif mass.
  \item \textbf{Keep a prefix inside each scale.} Scale $r$ retains only the
        top-$m_{k,r}$ slots from discovery (the prefix of
        $\psi_{r,1}\ge\cdots$); suffix slots are skipped in the forward and
        backward passes.
  \item \textbf{Discover once, freeze thereafter.} Budgets are computed once
        from local series before training and then held fixed; uploads remain
        full parameter vectors, so the payload order is unchanged.
\end{enumerate}
Experiments use $\rho\in\{0.25,0.50,0.75,0.875\}$."""

if old_tex not in tex:
    raise SystemExit("tex decode block miss")
tex = tex.replace(old_tex, new_tex)

tex = tex.replace(
    r"""    \State Decode budgets $m_{k,r}$ (spread at a chosen $\rho$, or top-$K$,
           joint, or mass) and build the slot mask""",
    r"""    \State Decode budgets $m_{k,r}$ by SAX-spread at a chosen $\rho$ and
           build the slot mask""",
)

# Fix duplicated "for treating pruning" sentence if present
tex = tex.replace(
    "multi-scale contrast and for treating pruning as capacity control, together\n"
    "for treating pruning as capacity control.\n",
    "multi-scale contrast and for treating pruning as capacity control.\n",
)

tex_path.write_text(tex, encoding="utf-8")
print("tex ok; Top-K left?", "Top-$K$" in tex)
print("Mass/Joint decoder left?", "\\textbf{Mass.}" in tex or "\\textbf{Joint.}" in tex)
