# -*- coding: utf-8 -*-
"""One-shot rewrite of fedcsl_acm.tex experimental narrative (Exp1--5)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = ROOT / "docs" / "fedcsl_acm.tex"
text = p.read_text(encoding="utf-8")

old_abs_start = text.index("\\begin{abstract}")
old_abs_end = text.index("\\end{abstract}") + len("\\end{abstract}")
new_abs = r"""\begin{abstract}
Multivariate time series (MTS) for activity recognition, industrial monitoring,
and clinical diagnosis live on clients with scarce labels and non-IID
partitions. Federated learning keeps raw series local, yet supervised federated
objectives are typically more sensitive to heterogeneity than federated
self-supervised learning (SSL), which is usually more robust. Even so, on
datasets that remain sensitive to heterogeneity and few-label fine-tuning,
representation alignment and local compute stay bottlenecks: a multi-scale
shapelet encoder averaged without scale-level alignment drifts across clients,
and fixed slot budgets make sliding-window matching dominate local training
time.

We present \textbf{FedCSL}, which separates a \emph{pluggable} loss alignment
from a \emph{pluggable} capacity prune. On the loss side, local InfoNCE is
augmented with local--global joint contrastive learning / distillation and
\textbf{scale-level contrastive learning / distillation} (optional STFT/ACF
weights); the server still averages the full parameter vector, so communication
stays $\Theta(|\theta|)$. On the systems side, one local SAX discovery decodes
per-client slot budgets and skips inactive slots in the forward pass; the mask
does not shrink the uploaded state. The experimental arc is: probe
heterogeneity on HAR, then compare FedCSL with federated SSL on more sensitive
sets---(Exp1) scale-level loss ablation; (Exp2) plugging that loss into
FedBYOL-style SSL; (Exp3) prune-ratio accuracy, communication, and training
time; (Exp4) plugging prune into federated SSL; (Exp5) per-client memory /
speed / accuracy profiles. Representative results: on HAR, spread pruning cuts
FedCSL per-round training from $38.69$\,s to $15.29$\,s at $\rho{=}0.875$; on
LSST at $\rho{=}0.50$, federated SSL loses about $1$\,pp SVM while FedCSL with
scale alignment \emph{gains} about $2.5$\,pp.
\end{abstract}"""
text = text[:old_abs_start] + new_abs + text[old_abs_end:]

port = text.find("Porting centralized TimeCSL")
if port < 0:
    raise SystemExit("Porting paragraph not found")
enum_end = text.find("\\end{enumerate}", port) + len("\\end{enumerate}")
new_intro_tail = r"""When porting centralized TimeCSL/CSL to this setting, we first ask an empirical
question: \emph{how does heterogeneity hit federated supervised learning versus
federated SSL?} On a HAR Dirichlet sweep, federated SSL (FedBYOL, FedU2,
Orchestra) traces a flatter accuracy curve than FedAvg/FedProx---SSL pretraining
is typically more robust to $\alpha$. The experimental focus therefore shifts to
datasets that remain comparatively sensitive to heterogeneity and few-label
fine-tuning (e.g., multi-class LSST, high-channel FaceDetection, and UEA sets
with larger label-efficiency gaps), and compares federated SSL baselines with
FedCSL there.

Even with more robust SSL, two separable gaps remain.
\textbf{Representation:} parameter averaging alone lacks scale-level alignment
for a multi-scale shapelet encoder---a \emph{pluggable loss} (scale-level
contrastive learning / distillation) should fix this, and can later attach to
FedBYOL-style SSL.
\textbf{Systems:} fixed slot budgets make sliding-window matching dominate
local compute while the payload stays $|\theta|$---a \emph{pluggable capacity
prune} (SAX budgets $\rightarrow$ skip inactive slots) should fix this, and can
likewise attach to federated SSL encoders. Prior heterogeneous FL adapts width
or depth or prunes neurons
(HeteroFL~\cite{heterofl}, FjORD~\cite{fjord}, FlexFL~\cite{flexfl}, etc.) for
CNN/Transformer backbones; for shapelets, the natural unit of waste is the
per-scale slot.

We propose \textbf{FedCSL}. The contributions are:
\begin{enumerate}
  \item \textbf{Pluggable scale-level loss alignment.} On top of local InfoNCE
        and local--global joint contrastive learning / distillation, add
        scale-level contrastive learning and distillation (optional STFT/ACF
        weights). Aggregation remains a full-model, sample-weighted average with
        payload $\Theta(|\theta|)$.
  \item \textbf{Pluggable capacity-aware pruning.} Local SAX discovery builds a
        scale marginal and slot distribution, then decodes per-client budgets;
        inactive slots are skipped in the forward pass so larger $\rho$ reduces
        training time without shrinking uploaded parameters.
  \item \textbf{Experiments along the problem chain.} Heterogeneity motivation
        scan $\rightarrow$ loss ablation on sensitive sets (Exp1) and loss
        plug-in to federated SSL (Exp2) $\rightarrow$ prune-ratio accuracy /
        communication / time (Exp3) $\rightarrow$ prune plug-in to federated SSL
        (Exp4) $\rightarrow$ per-client memory and speed profiles (Exp5).
\end{enumerate}"""
text = text[:port] + new_intro_tail + text[enum_end:]

setup = text.find(
    "%%--------------------------------------------------------------------\n\\section{Experimental Setup}"
)
appendix = text.find(
    "%%--------------------------------------------------------------------\n\\appendix"
)
if setup < 0 or appendix < 0:
    raise SystemExit(f"markers missing: {setup} {appendix}")

sec = (ROOT / "scripts" / "tools" / "_rewrite_acm_exp_body.tex").read_text(encoding="utf-8")
text = text[:setup] + sec + text[appendix:]
p.write_text(text, encoding="utf-8")
print("wrote", p, "size", p.stat().st_size)
for key in [
    "sec:exp-loss",
    "tab:exp3-har",
    "tab:prune_lsst",
    "sec:exp5",
    "Pluggable scale-level",
]:
    print(key, key in text)
