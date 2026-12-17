#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate HIT-format graduate mid-term report (aligned with reference doc)."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT_DIR = Path(__file__).resolve().parent / "中期模版"
REF_DOC = OUT_DIR / "17-李雄飞-24S136042-面向联邦场景和显存优化的时序自监督学习.doc"
OUT_DOC = OUT_DIR / "FedCSL-Spilter_研究生中期报告.docx"

PT_TABLE = Pt(10.5)

THESIS_TITLE = (
    "面向非 IID 多变量时间序列的自适应尺度拼接"
    "联邦 Shapelet 表征学习（FedCSL-Spilter）"
)

COVER_INFO = {
    "学院": "计算学部",
    "学科": "电子信息",
    "导师": "王宏志",
    "研究生": "李雄飞",
    "学号": "24S136042",
    "日期": "",
}

SECTION1 = """
本课题为学术研究型工作，题目为《面向非 IID 多变量时间序列的自适应尺度拼接联邦 Shapelet 表征学习》（FedCSL-Spilter）。研究目标是在数据无法集中、标签稀缺且客户端分布异构的联邦场景下，学习可解释、可迁移且系统开销可控的多变量时间序列表征，并在下游分类任务上验证有效性。

截至目前，课题已完成以下主要工作：（1）完成 FedCSL-Spilter 总体框架设计与论文主体撰写；（2）实现联邦训练主程序 FedCSL_All.py，支持 FedCSL 全尺度训练、Spilter 本地 top-m 尺度拼接及 FedAvg/FedProx/FedBYOL/FedU2/Orchestra 等基线；（3）完成 STFT/ACF 双分支周期感知评分，用于多尺度损失加权与 Spilter 尺度选择；（4）在 HAR、FaceDetection、LSST 上完成多 Dirichlet α 非 IID 对比实验，在 Epilepsy、SleepEDF 上完成模块消融，并建立统一 SVM 下游评测协议；（5）完成 HAR 客户端显存与单 epoch 耗时微基准，量化 Spilter 相对 FedCSL 的显存节省与训练加速；（6）完成论文配图与实验结果汇总，论文初稿可编译成稿。

当前整体进度约为学位论文要求的 65%—70%：方法设计与核心实验已基本完成；FaceDetection/LSST 上 Spilter 全矩阵补跑、异构 m_k 混合参与实验及终稿润色仍待推进。
"""

SECTION2 = """
2.1 研究背景与本人承担的任务

多变量时间序列广泛存在于人体活动识别、工业监测、医疗诊断等场景，但数据往往分散在终端侧且存在隐私约束。联邦学习提供了“数据不出域、参数/表示级协同”的路径，然而在 Non-IID 条件下，客户端漂移、表示不一致以及通信/计算开销过高，仍是制约联邦时序表示学习落地的瓶颈。

本人在导师指导下，将课题拆解为三个子问题并独立推进：（1）将 TimeCSL/CSL 的可解释多尺度 shapelet 表征学习迁移到联邦环境；（2）让各客户端依据本地周期/频谱结构自主选取并拼接 top-m 尺度子模型（Spilter）；（3）在精度—显存—时延之间建立可复现实验证据链。

2.2 FedCSL-Spilter 方法实现

2.2.1 联邦 Shapelet 编码与 Joint CL/KD

本人基于 CSL/TimeCSL 思想，实现了多尺度 shapelet 编码器及 FedCSL_All.py 联邦主循环，支持 HAR、FaceDetection、LSST、Epilepsy、SleepEDF 等数据集与 Dirichlet 非 IID 划分。评估统一为：全局 encoder 提取表示后训练 SVM，报告最后 10 轮测试集 SVM 平均准确率。

针对 Non-IID 漂移，在 train.py 中实现了局部—全局联合对比（joint-CL）与联合蒸馏（joint-KD），并引入尺度级对比/蒸馏，使各 shapelet 尺度子空间在聚合后仍能对齐。损失项由配置文件 ablation 字段控制，便于与 FedCSL 全尺度版本、仅 Spilter 版本做逐项消融，验证各模块对最终表示质量的独立贡献。

2.2.2 周期感知 STFT/ACF 评分与 Spilter 尺度拼接

本人实现 utils.py 中的 period_score：STFT 分支提取短—中尺度主频并映射到 R 个尺度锚点，ACF 分支检测长滞后峰值并投票到中长—长尺度，两分支融合为尺度权重 π，用于多尺度损失加权。各客户端进一步按本地评分 s_k 取 top-m 尺度构成激活集合 R_k，将被选尺度的 shapelet 特征拼接为本地子模型，仅上传被训练尺度参数，服务器按尺度级 FedAvg 聚合。

Spilter 强调客户端自主性：尺度排序仅依赖本地周期统计，设备资源差异通过统一降低尺度预算 m（m=4→2→1）体现，而不在评分函数中混入系统代价。该设计使通信量近似按 m/R 下降，本地计算与峰值显存随 m 单调降低。

2.3 实验平台与对比基线

本人搭建两层基线：联邦通用方法（FedAvg、FedProx 等）与联邦自监督方法（FedBYOL、FedU2、Orchestra 等），统一 shapelet backbone 与 SVM 评测。每种算法对应独立 YAML 与 scripts/*_har.sh 脚本；scripts/har_baselines/ 支持多 GPU 调度与批量 α 矩阵实验；dashboard 提供 Web 端实验管理。主实验在 Dirichlet α∈{0.05,0.1,0.3,0.5,1.0,10.0} 下重复，结果汇总于 data/*_results.md 并与论文 LaTeX 表格保持同步，保证正文、Markdown 汇总与可复现脚本三者一致。

2.4 已取得的主要实验结果

2.4.1 HAR 多 α Non-IID 对比

在 HAR 上完成 9 类方法 × 6 个 α 的对比。Spilter-m2/m4 在多数 α 下优于 FedCSL 与其他 SSL 基线：Spilter-m2 在 α=0.1、1.0、10.0 最优（α=10.0 达 0.9655）；Spilter-m4 在 α=0.3、0.5 最优（0.9521、0.9586）。FedBYOL、FedU2、Orchestra 整体处于 0.92—0.95 区间，低于 Spilter 最优变体。Spilter-m1 精度略低但显存最优，形成精度—开销权衡。<!--MEDIA:har_dirichlet-->

2.4.2 系统效率与显存实测

在 HAR、α=0.1、RTX 3090 环境下，FedCSL 平均峰值显存 178.1 MB；Spilter-m1 仅 51.5 MB（节省 71.1%）；Spilter-m4 为 130.3 MB 且精度 0.9446，高于 FedCSL 的 0.9339。Spilter-m1 单 epoch 3.17 s，相对 FedCSL（4.70 s）加速 1.48×。<!--MEDIA:har_memory-->

2.4.3 资源不平衡场景：top-m 退化与 Random 对比

论文 §7.7 将设备资源差异建模为 top-m 基数退化（强设备 m=4，中等 m=2，弱设备 m=1）。在 m=4 下对比 Local-score top-m 与 Random-top-m，Local-score 在全部六个 α 上均优于 Random，强非 IID 时差距最大（α=0.05：0.9372 vs 0.9238；α=0.1：0.9411 vs 0.9247），说明周期感知评分能稳定选出与本地主导周期匹配的尺度组合。<!--MEDIA:random_vs_topm-->

2.4.4 其他数据集与模块消融

FaceDetection 上，本人补跑了 FedAvg/FedProx/FedBYOL/FedU2/Orchestra/FedCSL 六方法 × 六 α 矩阵，FedCSL 在 α=0.05—1.0 五个设置下均为该列最优（0.5646—0.5770），说明在短序列数据上全尺度 shapelet 对比学习仍具优势；Spilter 在该数据集上的 m1/m2/m4 实验尚待补跑。

LSST 天文光变曲线数据集上，FedU2 在全部六个 α 上均为最优（0.6102—0.6201），FedCSL 居中（约 0.59—0.61），Spilter-m4 与 FedBYOL/Orchestra 接近但未超过 FedU2，说明不同数据集的周期结构与类间可分性差异显著，Spilter 并非在所有数据集上统一 dominate。

Epilepsy、HAR、SleepEDF 模块消融表明，在默认 Non-IID 划分下加入联邦对比与 Spilter 自适应尺度拼接后，SleepEDF 精度由 0.8052 提升至 0.8213，Epilepsy 由 0.9839 提升至 0.9852，表明 joint CL/KD 与 Spilter 对长序列、跨通道差异大的数据更具增益。

2.5 论文撰写与工程化成果

本人完成 NeurIPS 格式中文论文初稿（论文撰写/论文overleaf[不含omp，含spilter].tex），含摘要、引言、相关工作、方法、理论分析、实验、结论共约 20+ 页；配置 Tectonic/TeX 一键编译脚本。工程仓库 fedcsl 包含训练主程序、算法模块、配置体系、实验脚本、Dashboard 与 R 作图脚本，具备可复现、可扩展的实验闭环。
"""

SECTION3 = """
（1）FaceDetection 与 LSST 上 Spilter-m1/m2/m4 尚未全部补跑；PatchTST 基线刚接入，系统对比数据仍不完整。

（2）资源异构场景已用 m=4→2→1 退化与 Random-top-m 对比完成 HAR 验证，但同一联邦轮次内客户端异构 m_k 混合参与的收敛与公平性尚未系统评估。

（3）Spilter 尺度选择主要在训练前预计算并固定，尚未实现随训练轮次动态更新的在线 top-m 策略。

（4）方法在 LSST 等数据集上未超过 FedU2，需进一步分析周期结构较弱时的失败案例。

（5）论文终稿仍需完善英文摘要、参考文献格式及导师审阅意见消化。
"""

SECTION4 = """
2025.09—2026.03  完成 FedCSL-Spilter 核心方法实现、HAR 主实验与系统效率微基准；撰写论文初稿并通过中期检查。

2026.03—2026.06  补跑 FaceDetection/LSST Spilter 全矩阵实验；完善资源异构 m_k 混合参与实验；更新论文实验章节。

2026.06—2026.09  深化结果分析与可解释性展示；润色论文各章节，完成英文摘要与参考文献统一。

2026.09—2026.12  导师审阅、查重与格式审查；整理复现说明与答辩 PPT。

2026.12—2027.06  完成学位论文终稿撰写与答辩。
"""

TABLE_HAR_DIRICHLET = {
    "caption": (
        "表1  HAR 数据集不同 Dirichlet 非 IID 强度下的算法准确率"
        "（最后 10 轮测试集 SVM 平均准确率；加粗为各列最优）"
    ),
    "headers": ["Method", "α=0.05", "α=0.1", "α=0.3", "α=0.5", "α=1.0", "α=10.0"],
    "rows": [
        ["FedAvg", "0.9332", "0.9370", "0.9338", "0.9462", "0.9445", "0.9484"],
        ["FedProx", "0.9472", "0.9399", "0.9346", "0.9384", "0.9398", "0.9458"],
        ["FedBYOL", "0.9268", "0.9285", "0.9336", "0.9284", "0.9331", "0.9267"],
        ["FedU2", "0.9252", "0.9240", "0.9307", "0.9286", "0.9317", "0.9327"],
        ["Orchestra", "0.9344", "0.9336", "0.9293", "0.9315", "0.9325", "0.9333"],
        ["FedCSL", "0.9315", "0.9339", "0.9306", "0.9382", "0.9475", "0.9514"],
        ["Spilter (m=1)", "0.9261", "0.9236", "0.9350", "0.9378", "0.9253", "0.9331"],
        ["Spilter (m=2)", "0.9377", "0.9346", "0.9489", "0.9527", "0.9405", "0.9655"],
        ["Spilter (m=4)", "0.9414", "0.9446", "0.9521", "0.9586", "0.9573", "0.9630"],
    ],
    "bold": {(1, 1), (7, 6), (8, 2), (8, 3), (8, 4), (8, 5)},
}

TABLE_HAR_CLIENT_MEMORY = {
    "caption": (
        "表2  HAR 客户端峰值显存与单 epoch 耗时（α=0.1，RTX 3090，K=10；"
        "Mem Saving 以 FedCSL 为基准）"
    ),
    "headers": [
        "Method",
        "m",
        "Mean Peak Mem (MB)",
        "Mem Saving",
        "Slowest Epoch (s)",
    ],
    "rows": [
        ["FedCSL", "8", "178.1", "—", "4.70"],
        ["Spilter-m1", "1", "51.5", "71.1%", "3.17"],
        ["Spilter-m2", "2", "78.7", "55.8%", "3.43"],
        ["Spilter-m4", "4", "130.3", "26.8%", "3.76"],
    ],
    "bold": {(2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (4, 3)},
}

TABLE_RANDOM_VS_TOPM = {
    "caption": (
        "表3  HAR 上 Local-score top-m 与 Random-top-m 精度对比"
        "（m=4；最后 10 轮测试集 SVM 平均准确率；加粗为同 α 下更优）"
    ),
    "headers": ["α", "Random-top-m", "Local-score top-m"],
    "rows": [
        ["0.05", "0.9238", "0.9372"],
        ["0.1", "0.9247", "0.9411"],
        ["0.3", "0.9460", "0.9520"],
        ["0.5", "0.9482", "0.9513"],
        ["1.0", "0.9497", "0.9529"],
        ["10.0", "0.9529", "0.9577"],
    ],
    "bold": {(i, 2) for i in range(6)},
}

MEDIA_ANCHORS = {
    "<!--MEDIA:har_dirichlet-->": "har_dirichlet",
    "<!--MEDIA:har_memory-->": "har_memory",
    "<!--MEDIA:random_vs_topm-->": "random_vs_topm",
}

MEDIA_TABLES = {
    "har_dirichlet": TABLE_HAR_DIRICHLET,
    "har_memory": TABLE_HAR_CLIENT_MEMORY,
    "random_vs_topm": TABLE_RANDOM_VS_TOPM,
}

TOC_ITEMS = [
    ("1. 学术研究进度情况", "toc 1"),
    ("2. 目前已完成的学术研究内容和取得的研究结果", "toc 1"),
    ("2.1 研究背景与本人承担的任务", "toc 2"),
    ("2.2 FedCSL-Spilter 方法实现", "toc 2"),
    ("2.3 实验平台与对比基线", "toc 2"),
    ("2.4 已取得的主要实验结果", "toc 2"),
    ("2.5 论文撰写与工程化成果", "toc 2"),
    ("3. 目前存在的或预期可能出现的问题", "toc 1"),
    ("4. 后期学术研究工作的进度安排", "toc 1"),
]


def clear_document_body(doc: Document) -> None:
    body = doc.element.body
    for child in list(body):
        if child.tag == qn("w:sectPr"):
            continue
        body.remove(child)


def _set_run_font(run, east_asia: str = "宋体", size: Pt | None = None, bold: bool = False) -> None:
    run.bold = bold
    if size is not None:
        run.font.size = size
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)


def _apply_body_indent(p) -> None:
    fmt = p.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    fmt.line_spacing = Pt(20)
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.first_line_indent = Cm(0.74)


def add_styled_paragraph(
    doc: Document,
    text: str,
    style: str = "Normal",
    *,
    indent: bool = True,
    align: WD_ALIGN_PARAGRAPH | None = None,
) -> None:
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if indent and style == "Normal":
        _apply_body_indent(p)
    if p.runs:
        p.runs[0].text = text
    else:
        run = p.add_run(text)
        if style == "Normal":
            _set_run_font(run)


def _set_cell_text(cell, text: str, *, bold: bool = False, align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    run = p.add_run(text)
    _set_run_font(run, bold=bold)


def add_table(doc: Document, spec: dict) -> None:
    cap = doc.add_paragraph(style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.add_run(spec["caption"])

    headers = spec["headers"]
    rows = spec["rows"]
    bold_cells = spec.get("bold", set())
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        table.style = "Table Grid"
    except KeyError:
        pass

    for j, header in enumerate(headers):
        _set_cell_text(table.rows[0].cells[j], header, bold=True)

    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _set_cell_text(table.rows[i + 1].cells[j], value, bold=(i, j) in bold_cells, align=align)

    doc.add_paragraph(style="Normal")


def _strip_media_marker(text: str) -> tuple[str, list[str]]:
    bundles: list[str] = []
    for marker, name in MEDIA_ANCHORS.items():
        if marker in text:
            text = text.replace(marker, "")
            bundles.append(name)
    return text.strip(), bundles


def _heading_style(block: str) -> str | None:
    if re.match(r"^\d+\.\d+\.\d+\s", block):
        return "三级"
    if re.match(r"^\d+\.\d+\s", block):
        return "二级"
    return None


def add_body_blocks(doc: Document, text: str) -> None:
    for block in text.strip().split("\n\n"):
        block = block.strip()
        if not block:
            continue

        heading = _heading_style(block)
        if heading:
            add_styled_paragraph(doc, block, heading, indent=False)
            continue

        display_text, bundles = _strip_media_marker(block)
        add_styled_paragraph(doc, display_text, "Normal")
        for bundle in bundles:
            add_table(doc, MEDIA_TABLES[bundle])


def build_cover(doc: Document) -> None:
    doc.add_paragraph()
    doc.add_paragraph()
    add_styled_paragraph(doc, "哈尔滨工业大学", "Normal", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    add_styled_paragraph(doc, "硕士学位论文中期报告", "Normal", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    add_styled_paragraph(doc, f"题 目：{THESIS_TITLE}", "Normal", indent=False)
    add_styled_paragraph(doc, "（学位论文）", "Normal", indent=False)
    add_styled_paragraph(doc, f"学     院（部）        {COVER_INFO['学院']}", "Normal", indent=False)
    add_styled_paragraph(doc, f"学科/专业学位类别      {COVER_INFO['学科']}", "Normal", indent=False)
    add_styled_paragraph(doc, f"导        师           {COVER_INFO['导师']}", "Normal", indent=False)
    add_styled_paragraph(doc, f"研   究   生           {COVER_INFO['研究生']}", "Normal", indent=False)
    add_styled_paragraph(doc, f"学       号           {COVER_INFO['学号']}", "Normal", indent=False)
    date = COVER_INFO["日期"] or "                    "
    add_styled_paragraph(doc, f"中期报告日期           {date}", "Normal", indent=False)
    for _ in range(5):
        doc.add_paragraph()
    add_styled_paragraph(doc, "研究生院制", "Normal", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()


def build_toc(doc: Document) -> None:
    add_styled_paragraph(doc, "目 录", "TOC Heading", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    for text, style in TOC_ITEMS:
        add_styled_paragraph(doc, text, style, indent=False)
    doc.add_page_break()


def main() -> None:
    if not REF_DOC.is_file():
        raise FileNotFoundError(f"Reference template not found: {REF_DOC}")

    doc = Document(str(REF_DOC))
    clear_document_body(doc)

    build_cover(doc)
    build_toc(doc)

    add_styled_paragraph(doc, "1. 学术研究进度情况", "一级", indent=False)
    add_body_blocks(doc, SECTION1)
    print(f"Section 1 chars: {len(SECTION1.strip())}")

    add_styled_paragraph(doc, "2. 目前已完成的学术研究内容和取得的研究结果", "一级", indent=False)
    add_body_blocks(doc, SECTION2)
    print(f"Section 2 chars: {len(SECTION2.strip())}")

    add_styled_paragraph(doc, "3. 目前存在的或预期可能出现的问题", "一级", indent=False)
    add_body_blocks(doc, SECTION3)

    add_styled_paragraph(doc, "4. 后期学术研究工作的进度安排", "一级", indent=False)
    add_body_blocks(doc, SECTION4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(OUT_DOC)
    except PermissionError:
        alt = OUT_DIR / "FedCSL-Spilter_研究生中期报告_新版.docx"
        doc.save(alt)
        print(f"Target locked; saved to: {alt}")
        return
    print(f"Saved: {OUT_DOC}")


if __name__ == "__main__":
    main()
