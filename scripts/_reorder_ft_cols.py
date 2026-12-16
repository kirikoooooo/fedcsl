# -*- coding: utf-8 -*-
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
md_path = ROOT / "docs" / "paper.MD"
tex_path = ROOT / "docs" / "fedcsl_acm.tex"

md = md_path.read_text(encoding="utf-8")

for ds in [
    "Epilepsy",
    "SelfRegulationSCP1",
    "UWaveGestureLibrary",
    "NATOPS",
    "RacketSports",
]:
    m = re.search(
        rf"(\| {re.escape(ds)} \| 100% FT \|[^\n]+\n)"
        rf"(\| {re.escape(ds)} \| 1% FT \|[^\n]+\n)"
        rf"(\| {re.escape(ds)} \| 5% FT \|[^\n]+\n)",
        md,
    )
    if not m:
        print("table2 miss", ds)
        continue
    md = md[: m.start()] + m.group(2) + m.group(3) + m.group(1) + md[m.end() :]
    print("table2", ds)

md = md.replace(
    "| 数据集 | 方法 | Arm | Acc (100% FT) | Acc (1% FT) | Acc (5% FT) |",
    "| 数据集 | 方法 | Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) |",
)

# Exp3 tables: reorder header + numeric rows
lines = md.splitlines(keepends=True)
out = []
in_exp3 = False
for line in lines:
    if line.startswith("| Arm | Acc (100% FT) | Acc (1% FT) | Acc (5% FT) |"):
        out.append(
            line.replace(
                "| Arm | Acc (100% FT) | Acc (1% FT) | Acc (5% FT) |",
                "| Arm | Acc (1% FT) | Acc (5% FT) | Acc (100% FT) |",
            )
        )
        in_exp3 = True
        continue
    if in_exp3 and line.startswith("| ---"):
        out.append(line)
        continue
    if in_exp3 and line.startswith("|"):
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        parts = [p.strip() for p in parts]
        # arm, a100, a1, a5, train, x, comm, extra, infer
        if len(parts) >= 4 and parts[1].replace(".", "").replace("**", "").replace("-", "").isdigit() is False:
            # check second col looks like float
            def is_num(s):
                s2 = s.replace("**", "").replace("×", "x")
                try:
                    float(s2)
                    return True
                except Exception:
                    return False

            if len(parts) >= 4 and is_num(parts[1]) and is_num(parts[2]) and is_num(parts[3]):
                arm, a100, a1, a5 = parts[0], parts[1], parts[2], parts[3]
                rest = parts[4:]
                new_parts = [arm, a1, a5, a100] + rest
                out.append("| " + " | ".join(new_parts) + " |\n")
                continue
        in_exp3 = False
    else:
        if line.startswith("**表") or line.startswith("###") or line.startswith("更多"):
            in_exp3 = False
    out.append(line)

md = "".join(out)

old4 = """| 方法 | 100%（无剪枝） | 100%（ρ=0.50） | Δ100% | 1%（无剪枝） | 1%（ρ=0.50） | Δ1% | 5%（无剪枝） | 5%（ρ=0.50） | Δ5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FedCSL | 0.5736 | 0.5989 | **+0.0253** | 0.2330 | 0.1983 | -0.0347 | 0.3343 | 0.3026 | -0.0317 |
| FedBYOL | 0.5787 | 0.5689 | -0.0098 | 0.2040 | 0.1730 | -0.0310 | 0.2695 | 0.2356 | -0.0339 |
| FedU2 | 0.5750 | 0.5661 | -0.0089 | 0.2034 | 0.1679 | -0.0355 | 0.2740 | 0.2315 | -0.0425 |
| Orchestra | 0.5823 | 0.5714 | -0.0109 | 0.2056 | 0.1718 | -0.0338 | 0.2808 | 0.2290 | -0.0518 |"""

new4 = """| 方法 | 1%（无剪枝） | 1%（ρ=0.50） | Δ1% | 5%（无剪枝） | 5%（ρ=0.50） | Δ5% | 100%（无剪枝） | 100%（ρ=0.50） | Δ100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FedCSL | 0.2330 | 0.1983 | -0.0347 | 0.3343 | 0.3026 | -0.0317 | 0.5736 | 0.5989 | **+0.0253** |
| FedBYOL | 0.2040 | 0.1730 | -0.0310 | 0.2695 | 0.2356 | -0.0339 | 0.5787 | 0.5689 | -0.0098 |
| FedU2 | 0.2034 | 0.1679 | -0.0355 | 0.2740 | 0.2315 | -0.0425 | 0.5750 | 0.5661 | -0.0089 |
| Orchestra | 0.2056 | 0.1718 | -0.0338 | 0.2808 | 0.2290 | -0.0518 | 0.5823 | 0.5714 | -0.0109 |"""

if old4 in md:
    md = md.replace(old4, new4)
    print("exp4 ok")
else:
    print("exp4 miss")

md_path.write_text(md, encoding="utf-8")

# --- tex ---
tex = tex_path.read_text(encoding="utf-8")

# table2 probe labels already 100% FT; reorder rows
for ds in [
    "Epilepsy",
    "SelfRegulationSCP1",
    "UWaveGestureLibrary",
    "NATOPS",
    "RacketSports",
]:
    m = re.search(
        rf"(    {re.escape(ds)} & \$100\\% FT &.*\\\\\n)"
        rf"(    {re.escape(ds)} & \$1\\% FT &.*\\\\\n)"
        rf"(    {re.escape(ds)} & \$5\\% FT &.*\\\\\n)",
        tex,
    )
    if not m:
        # maybe without math
        m = re.search(
            rf"(    {re.escape(ds)} & \$100\\% FT &.*\\\\\n)"
            rf"(    {re.escape(ds)} & \$1\\% FT &.*\\\\\n)"
            rf"(    {re.escape(ds)} & \$5\\% FT &.*\\\\\n)",
            tex,
        )
    if not m:
        print("tex table2 miss", ds)
        continue
    tex = tex[: m.start()] + m.group(2) + m.group(3) + m.group(1) + tex[m.end() :]
    print("tex table2", ds)

tex = tex.replace(
    "Dataset & Arm & Acc (100\\% FT) & Acc (1\\% FT) & Acc (5\\% FT) \\\\",
    "Dataset & Arm & Acc (1\\% FT) & Acc (5\\% FT) & Acc (100\\% FT) \\\\",
)

tex = tex.replace(
    "Arm & 100\\% FT & 1\\% FT & 5\\% FT & Train (s/r)",
    "Arm & 1\\% FT & 5\\% FT & 100\\% FT & Train (s/r)",
)

# Exp3 data rows: swap first three numeric cols after arm
# Pattern: FedAvg+CSL+SCALA & 0.9179 & 0.7688 & 0.8649 &
def swap_tex_exp3_row(m):
    arm, a, b, c, rest = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    return f"{arm} & {b} & {c} & {a} &{rest}"


tex2 = re.sub(
    r"(    (?:FedAvg\+CSL\+SCALA|FedCSL \$\rho\{=\}[0-9.]+) &) ([0-9.]+) & ([0-9.]+) & ((?:\\textbf\{)?[0-9.]+(?:\})?) &(.*\\\\)",
    swap_tex_exp3_row,
    tex,
)
# Also bold forms on first number
tex = re.sub(
    r"(    (?:FedAvg\+CSL\+SCALA|FedCSL \$\rho\{=\}[0-9.]+) &) ((?:\\textbf\{)?[0-9.]+(?:\})?) & ((?:\\textbf\{)?[0-9.]+(?:\})?) & ((?:\\textbf\{)?[0-9.]+(?:\})?) &(.*\\\\)",
    swap_tex_exp3_row,
    tex,
)

# Exp4 header/body
old_tex4_h = """Method & 100\\% (no prune) & 100\\% ($\\rho{=}0.50$) & $\\Delta$100\\%
           & 1\\% (no prune) & 1\\% ($\\rho{=}0.50$) & $\\Delta$1\\%
           & 5\\% (no prune) & 5\\% ($\\rho{=}0.50$) & $\\Delta$5\\% \\\\"""
new_tex4_h = """Method & 1\\% (no prune) & 1\\% ($\\rho{=}0.50$) & $\\Delta$1\\%
           & 5\\% (no prune) & 5\\% ($\\rho{=}0.50$) & $\\Delta$5\\%
           & 100\\% (no prune) & 100\\% ($\\rho{=}0.50$) & $\\Delta$100\\% \\\\"""
if old_tex4_h in tex:
    tex = tex.replace(old_tex4_h, new_tex4_h)
    print("tex exp4 header ok")
else:
    print("tex exp4 header miss")

# Exp4 rows: currently SVM/100, then 1%, then 5%
# FedCSL & 0.5736 & 0.5989 & ... & 0.2330 & ... & 0.3343 & ...
rows = {
    "FedCSL": (
        "0.5736 & 0.5989 & \\textbf{+0.0253} & 0.2330 & 0.1983 & -0.0347 & 0.3343 & 0.3026 & -0.0317",
        "0.2330 & 0.1983 & -0.0347 & 0.3343 & 0.3026 & -0.0317 & 0.5736 & 0.5989 & \\textbf{+0.0253}",
    ),
    "FedBYOL": (
        "0.5787 & 0.5689 & -0.0098 & 0.2040 & 0.1730 & -0.0310 & 0.2695 & 0.2356 & -0.0339",
        "0.2040 & 0.1730 & -0.0310 & 0.2695 & 0.2356 & -0.0339 & 0.5787 & 0.5689 & -0.0098",
    ),
    "FedU2": (
        "0.5750 & 0.5661 & -0.0089 & 0.2034 & 0.1679 & -0.0355 & 0.2740 & 0.2315 & -0.0425",
        "0.2034 & 0.1679 & -0.0355 & 0.2740 & 0.2315 & -0.0425 & 0.5750 & 0.5661 & -0.0089",
    ),
    "Orchestra": (
        "0.5823 & 0.5714 & -0.0109 & 0.2056 & 0.1718 & -0.0338 & 0.2808 & 0.2290 & -0.0518",
        "0.2056 & 0.1718 & -0.0338 & 0.2808 & 0.2290 & -0.0518 & 0.5823 & 0.5714 & -0.0109",
    ),
}
for name, (old, new) in rows.items():
    old_line = f"    {name} & {old} \\\\"
    new_line = f"    {name} & {new} \\\\"
    if old_line in tex:
        tex = tex.replace(old_line, new_line)
        print("tex exp4", name)
    else:
        print("tex exp4 miss", name, old_line[:60])

tex_path.write_text(tex, encoding="utf-8")
print("done", "SVM left md", md.count("SVM"), "tex", tex.count("SVM"))
