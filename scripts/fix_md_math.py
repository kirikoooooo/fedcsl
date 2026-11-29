# -*- coding: utf-8 -*-
"""把中文版 md 里的数学段（$...$ 与 $$...$$）转换为纯 LaTeX。

原文档混用了 Unicode 数学符号（Σ、‖、∈、α、⁻⁶ 等）与 ASCII 上标（X^(1)），
Typora 的 MathJax 与 VS Code 的 KaTeX 均无法正常渲染。本脚本只处理数学段内部，
正文中文与表格保持不动。

用法:
  python scripts/fix_md_math.py <md文件路径>
"""
import re
import sys
from pathlib import Path

# 顺序敏感：长模式在前
REPLACEMENTS = [
    # ASCII 上标 ^(x) → ^{(x)}（幂次）
    (r"\^\(([^()]+)\)", r"^{(\1)}"),
    # Unicode 数学符号
    ("⁻⁶", "^{-6}"),
    ("Σ", "\\sum"),
    ("‖", "\\|"),
    ("∈", "\\in"),
    ("⊆", "\\subseteq"),
    ("≤", "\\le"),
    ("≥", "\\ge"),
    ("≈", "\\approx"),
    ("≠", "\\neq"),
    ("≡", "\\equiv"),
    ("→", "\\to"),
    ("×", "\\times"),
    ("·", "\\cdot"),
    ("…", "\\ldots"),
    ("⋯", "\\cdots"),
    ("⌊", "\\lfloor"),
    ("⌋", "\\rfloor"),
    ("−", "-"),
    ("∝", "\\propto"),
    ("∞", "\\infty"),
    ("²", "^2"),
    ("³", "^3"),
    # 带变音符与 hat/bar
    ("α̃", "\\tilde{\\alpha}"),
    ("f̄", "\\bar{f}"),
    ("M̄", "\\bar{M}"),
    ("ĝ", "\\hat{g}"),
    # 星号（必须在希腊字母替换前处理 τ*）
    ("τ*", "\\tau^{\\star}"),
    ("τ⋆", "\\tau^{\\star}"),
    (r"([A-Za-z])\*", r"\1^{\\star}"),
    # 希腊字母与常用符号（数学段内）
    ("α", "\\alpha"),
    ("β", "\\beta"),
    ("γ", "\\gamma"),
    ("δ", "\\delta"),
    ("ε", "\\varepsilon"),
    ("ζ", "\\zeta"),
    ("η", "\\eta"),
    ("θ", "\\theta"),
    ("Θ", "\\Theta"),
    ("κ", "\\kappa"),
    ("λ", "\\lambda"),
    ("μ", "\\mu"),
    ("π", "\\pi"),
    ("ρ", "\\rho"),
    ("σ", "\\sigma"),
    ("τ", "\\tau"),
    ("φ", "\\phi"),
    ("ψ", "\\psi"),
    ("Δ", "\\Delta"),
    ("ℓ", "\\ell"),
]

SPAN_RE = re.compile(r"(\$\$[^$]*?\$\$|\$[^$\n]*?\$)", re.S)

# 仅正则模式（字面替换用 str.replace，避免 re.sub 把 \sum 等误当转义）
REGEX_REPLACEMENTS = [
    (r"\^\(([^()]+)\)", r"^{(\1)}"),
    (r"([A-Za-z])\*", lambda m: m.group(1) + r"^{\star}"),
]


def fix_span(span: str) -> str:
    for pat, rep in REGEX_REPLACEMENTS:
        span = re.sub(pat, rep, span)
    for a, b in REPLACEMENTS:
        span = span.replace(a, b)
    return span


def main() -> None:
    p = Path(sys.argv[1])
    text = p.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        return fix_span(m.group(1))

    fixed = SPAN_RE.sub(repl, text)
    p.write_text(fixed, encoding="utf-8")

    # 报告：数学段内残留的非 ASCII 字符（仅允许中日韩全角字符之外的情形需人工检查）
    bad = set()
    for m in SPAN_RE.finditer(fixed):
        for ch in m.group(1):
            if ord(ch) > 127 and not ("一" <= ch <= "鿿"):
                bad.add(ch)
    print(f"math spans processed: {len(SPAN_RE.findall(fixed))}")
    print("non-ASCII chars left in math:", "".join(sorted(bad)) if bad else "NONE")


if __name__ == "__main__":
    main()
