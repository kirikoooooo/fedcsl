# -*- coding: utf-8 -*-
"""修复中文版 md 中残留的"被拆断/嵌套"数学模式（一次性清理脚本）。"""
import re
import sys

p = sys.argv[1]
t = open(p, encoding="utf-8").read()


def m1(m):
    base = m.group(1)
    sub = m.group(2) or ""
    body = m.group(4)
    la = {"θ": "\\theta", "Θ": "\\Theta", "ĝ": "\\hat{g}"}.get(base, base)
    return "$" + la + sub + "^{(" + body + ")}$"


# 1) 修复被拆断的 X_$g^{(...)}​$ 模式 → 合并为完整公式
t = re.sub(r"([A-Za-zθΘĝ])(_[A-Za-z0-9]*)?\$([a-zA-Z]+)\^\{\(([^()]*)\)\}\$", m1, t)

# 2) Θ_k^↓/↑(t)
t = t.replace("Θ_k^↓(t)", r"$\Theta_k^{\downarrow}(t)$")
t = t.replace("Θ_k^↑(t)", r"$\Theta_k^{\uparrow}(t)$")

# 3) 嵌套 ⌊：$\lfloor $...$ ... \rfloor$ → 合并
t = re.sub(r"\$\\lfloor\s+\$([^$]+)\$\s+([^$]*?)\s*\\rfloor\$",
           lambda m: "$\\lfloor " + m.group(1) + " " + m.group(2) + "\\rfloor$", t)
t = re.sub(r"\$\\tau_r\$=\$\\lfloor ([^$]+) \\rfloor\$",
           lambda m: "$\\tau_r=\\lfloor " + m.group(1) + "\\rfloor$", t)

# 4) f*=1/τ* 合并
t = t.replace("$f^{\\star}$=1/$\\tau^{\\star}$", "$f^{\\star}=1/\\tau^{\\star}$")

# 5) S^(r)={s^(r)_j} 合并
t = t.replace("$S^{(r)}$={$s^{(r)}$_j}", "$S^{(r)}=\\{s^{(r)}_j\\}$")

# 6) 剩余 ℓ 散文 → 行内公式
t = t.replace("R_c(ℓ)", "$R_c(\\ell)$")
t = re.sub(r"(?<![A-Za-z$])ℓ_r(?![A-Za-z])", lambda m: "$\\ell_r$", t)
t = t.replace("ℓ=$\\tau^{\\star}$", "$\\ell=\\tau^{\\star}$")

open(p, "w", encoding="utf-8").write(t)
print("cleanup done")
