# -*- coding: utf-8 -*-
from pathlib import Path
import re

tex_path = Path(__file__).resolve().parents[1] / "docs" / "fedcsl_acm.tex"
tex = tex_path.read_text(encoding="utf-8")

tex_har = r"""  \begin{tabular}{lccccccc}
    \toprule
    Arm & 1\% FT & 5\% FT & 100\% FT & Train (s/r) & $\times$FedAvg & Comm model & Comm extra \\
    \midrule
    FedAvg+CSL+SCALA & 0.7688 & 0.8649 & 0.9179 & 38.69 & 1.97$\times$ & $2|\theta|$ & 0 \\
    FedCSL $\rho{=}0.00$ & 0.7421 & 0.8238 & 0.9389 & 39.29 & 2.00$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.25$ & 0.7644 & 0.8450 & 0.9231 & 33.62 & 1.71$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.50$ & 0.7583 & 0.8304 & 0.9163 & 28.12 & 1.43$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.75$ & 0.7836 & 0.8489 & 0.9203 & 23.42 & 1.19$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.875$ & 0.7755 & 0.8447 & 0.9226 & \textbf{15.29} & 0.78$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    \bottomrule
  \end{tabular}"""

tex_lsst = r"""  \begin{tabular}{lccccccc}
    \toprule
    Arm & 1\% FT & 5\% FT & 100\% FT & Train (s/r) & $\times$FedAvg & Comm model & Comm extra \\
    \midrule
    FedAvg+CSL+SCALA & 0.2330 & 0.3343 & 0.5736 & 10.26 & 1.66$\times$ & $2|\theta|$ & 0 \\
    FedCSL $\rho{=}0.00$ & 0.1934 & 0.3071 & 0.5811 & 10.27 & 1.66$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.25$ & 0.2064 & 0.3171 & 0.5843 & 9.19 & 1.49$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.50$ & 0.1983 & 0.3026 & \textbf{0.5989} & 7.95 & 1.29$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.75$ & 0.1969 & 0.2703 & 0.5908 & 6.64 & 1.07$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.875$ & 0.1991 & 0.2753 & 0.5389 & 5.58 & 0.90$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    \bottomrule
  \end{tabular}"""

tex_fd = r"""  \begin{tabular}{lccccccc}
    \toprule
    Arm & 1\% FT & 5\% FT & 100\% FT & Train (s/r) & $\times$FedAvg & Comm model & Comm extra \\
    \midrule
    FedAvg+CSL+SCALA & 0.5104 & 0.5315 & 0.5778 & 138.85 & 0.55$\times$ & $2|\theta|$ & 0 \\
    FedCSL $\rho{=}0.00$ & 0.4869 & 0.4904 & 0.5701 & 142.33 & 0.57$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.25$ & 0.5005 & 0.5090 & 0.5732 & 115.95 & 0.46$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.50$ & 0.5052 & 0.5161 & 0.5613 & 89.39 & 0.36$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.75$ & 0.5068 & 0.5137 & 0.5201 & 59.95 & 0.24$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    FedCSL $\rho{=}0.875$ & 0.5064 & 0.5172 & 0.5054 & \textbf{37.52} & 0.15$\times$ & $2|\theta|$ & $O(R)\approx0$ \\
    \bottomrule
  \end{tabular}"""


def replace_tabular_after_label(text: str, label: str, new_tab: str) -> str:
    i = text.find(label)
    if i < 0:
        raise SystemExit("label miss " + label)
    t0 = text.find(r"\begin{tabular}", i)
    t1 = text.find(r"\end{tabular}", t0) + len(r"\end{tabular}")
    return text[:t0] + new_tab + text[t1:]


tex = replace_tabular_after_label(tex, r"\label{tab:exp3-har}", tex_har)
tex = replace_tabular_after_label(tex, r"\label{tab:exp3-lsst}", tex_lsst)
tex = replace_tabular_after_label(tex, r"\label{tab:exp3-fd}", tex_fd)

# Rebuild whole table2 body in correct order
table2_body = r"""    \midrule
    Epilepsy & $1\%$ FT & 0.3816 & 0.3551 & 0.5097 & 0.5097 & \textbf{0.5121} & 0.4034 \\
    Epilepsy & $5\%$ FT & 0.4130 & 0.4130 & 0.5773 & 0.5749 & \textbf{0.5797} & 0.4638 \\
    Epilepsy & $100\%$ FT & 0.8478 & 0.8551 & 0.8551 & \textbf{0.8623} & 0.8551 & 0.8333 \\
    SelfRegulationSCP1 & $1\%$ FT & 0.5233 & 0.5313 & 0.5472 & \textbf{0.6166} & 0.6052 & 0.5916 \\
    SelfRegulationSCP1 & $5\%$ FT & 0.7076 & 0.7088 & 0.7611 & \textbf{0.7907} & 0.7702 & 0.7713 \\
    SelfRegulationSCP1 & $100\%$ FT & 0.7952 & 0.7952 & 0.8123 & \textbf{0.8259} & 0.8089 & 0.8089 \\
    UWaveGestureLibrary & $1\%$ FT & 0.6010 & 0.6094 & 0.6542 & \textbf{0.6562} & 0.6552 & 0.6135 \\
    UWaveGestureLibrary & $5\%$ FT & 0.6010 & 0.6094 & 0.6542 & \textbf{0.6562} & 0.6552 & 0.6135 \\
    UWaveGestureLibrary & $100\%$ FT & 0.8688 & 0.8656 & \textbf{0.9000} & \textbf{0.9000} & 0.8969 & 0.8750 \\
    NATOPS & $1\%$ FT & 0.4241 & 0.4056 & \textbf{0.4907} & 0.4481 & 0.4685 & 0.4259 \\
    NATOPS & $5\%$ FT & 0.4963 & 0.4889 & \textbf{0.5815} & 0.5593 & 0.5574 & 0.5130 \\
    NATOPS & $100\%$ FT & 0.7833 & 0.7722 & 0.7833 & \textbf{0.8111} & 0.7944 & 0.7611 \\
    RacketSports & $1\%$ FT & 0.4101 & 0.4057 & 0.4079 & 0.3575 & 0.3728 & \textbf{0.4342} \\
    RacketSports & $5\%$ FT & \textbf{0.5351} & \textbf{0.5351} & 0.5175 & 0.4868 & 0.4825 & 0.5285 \\
    RacketSports & $100\%$ FT & 0.8553 & 0.8618 & \textbf{0.8882} & 0.8553 & 0.8684 & 0.8684 \\
    \bottomrule"""

i = tex.find(r"\label{tab:uea_selected}")
t0 = tex.find(r"\midrule", i)
t1 = tex.find(r"\bottomrule", t0)
t1 = tex.find("\n", t1) + 1
tex = tex[:t0] + table2_body + "\n" + tex[t1:]

if " |\\theta|$" in tex or " & |\\theta|$" in tex:
    raise SystemExit("still corrupted theta")
if "$2|\\theta|$" not in tex:
    raise SystemExit("missing 2|theta|")

tex_path.write_text(tex, encoding="utf-8")
print("ok")
print(re.search(r"FedAvg\+CSL\+SCALA & 0\.7688.*\\\\", tex).group(0))
print("O(R) count", tex.count(r"$O(R)\approx0$"))
