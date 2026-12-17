#!/usr/bin/env python3
"""Resume retire: ACF-STFT logs/ckpts + Spilter-paper → short-path archive.

A5/B6 and acfstft configs already done on first run.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Short path to avoid Win32 MAX_PATH on long UEA log names.
DEST = ROOT / "archive" / "retire_acf_spilter"
OLD = ROOT / "archive" / "2026-12-17_retire_acf_stft_spilter"
MANIFEST: list[str] = []
MAP_LINES: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    MANIFEST.append(msg)


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def short_name(src: Path, prefix: str = "") -> str:
    h = hashlib.md5(str(src.relative_to(ROOT)).encode("utf-8", errors="ignore")).hexdigest()[:10]
    ext = src.suffix if src.suffix else ".bin"
    stem = src.stem[:24].replace("=", "_").replace(" ", "_")
    return f"{prefix}{stem}_{h}{ext}"


def win_path(p: Path) -> str:
    s = str(p.resolve())
    if not s.startswith("\\\\?\\"):
        s = "\\\\?\\" + s
    return s


def safe_move(src: Path, dest: Path) -> None:
    if not src.exists():
        log(f"[skip-miss] {src}")
        return
    ensure(dest.parent)
    if dest.exists():
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    src_s, dst_s = win_path(src), win_path(dest)
    try:
        Path(src_s).replace(Path(dst_s))
    except OSError:
        if src.is_dir():
            shutil.copytree(src_s, dst_s)
            shutil.rmtree(src_s)
        else:
            shutil.copy2(src_s, dst_s)
            Path(src_s).unlink()
    try:
        rel_s = str(src.relative_to(ROOT))
    except Exception:
        rel_s = str(src)
    try:
        rel_d = str(dest.relative_to(ROOT))
    except Exception:
        rel_d = str(dest)
    MAP_LINES.append(f"{rel_s}\t{rel_d}")
    log(f"[archive] {rel_s} -> {rel_d}")


def main() -> None:
    ensure(DEST)
    log(f"# Resume retire → {DEST.relative_to(ROOT)}")

    # Merge previously moved configs into short archive.
    if OLD.exists():
        for sub in OLD.rglob("*"):
            if sub.is_file():
                rel = sub.relative_to(OLD)
                # Flatten deep names
                flat = "__".join(rel.parts)
                safe_move(sub, DEST / "from_partial" / flat)
        # remove empty old tree
        try:
            shutil.rmtree(OLD)
            log(f"[delete-empty-tree] {OLD.relative_to(ROOT)}")
        except OSError as e:
            log(f"[warn] could not remove OLD: {e}")

    # ACF-STFT result logs (flat)
    log("## ACF-STFT result logs")
    for ds_dir in sorted((ROOT / "result").glob("*")):
        if not ds_dir.is_dir():
            continue
        for f in sorted(ds_dir.glob("*acfstft*")):
            safe_move(f, DEST / "acf_logs" / short_name(f, prefix=f"{ds_dir.name}_"))

    # ACF-STFT checkpoints (flat, short names)
    log("## ACF-STFT checkpoints")
    for f in sorted((ROOT / "checkpoint").rglob("*acfstft*")):
        safe_move(f, DEST / "acf_ckpt" / short_name(f, prefix=f"{f.parent.name}_"))

    docs_period = ROOT / "docs" / "period_scoring_and_spilter_pruning.txt"
    if docs_period.exists():
        safe_move(docs_period, DEST / "docs" / docs_period.name)

    # Spilter paper configs (keep configSpilter.yml)
    log("## Spilter-paper configs")
    for name in [
        "configSpilterLSSTAbiACF.yml",
        "configSpilterLSSTAbiDual.yml",
        "configSpilterLSSTAbiSTFT.yml",
        "configSpilterLSSTLengthIG.yml",
        "configSpilterMixed.yml",
        "configSpilter_LSST_m1.yml",
        "configSpilter_LSST_m2.yml",
    ]:
        safe_move(ROOT / "config" / name, DEST / "spilter_cfg" / name)

    for name in ["fedcsl_spilter_acm.tex"]:
        safe_move(ROOT / "docs" / name, DEST / "spilter_docs" / name)

    for name in [
        "fine_tuning_Epilepsy_milp.md",
        "fine_tuning_FaceDetection_milp.md",
        "fine_tuning_HAR_milp.md",
        "fine_tuning_LSST_milp.md",
        "spilter_memory_HAR.md",
    ]:
        safe_move(ROOT / "data" / name, DEST / "spilter_data" / name)

    paper_dir = ROOT / "论文撰写"
    log("## Spilter 论文撰写")
    for name in [
        "FedCSL-Spilter_信息论理论分析.md",
        "FedCSL-Spilter_理论附录中文讲解.md",
        "FedCSL-Spilter_研究生中期报告.docx",
        "paper_fedcsl_spilter_en.tex",
        "paper_fedcsl_spilter_en_body.tex",
        "paper_fedcsl_spilter_en.pdf",
        "paper_fedcsl_spilter_en.aux",
        "paper_fedcsl_spilter_en.bbl",
        "paper_fedcsl_spilter_en.blg",
        "paper_fedcsl_spilter_en.log",
        "paper_fedcsl_spilter_en.out",
        "Spilter_架构设计规范.md",
        "备份1含系统感知.pdf",
        "generate_midterm_report.py",
        "FedPCL_NeurIPS2022.pdf",
        "neurips.tex",
        "neurips_2022_sample.pdf",
        "neurips_2023.sty",
    ]:
        safe_move(paper_dir / name, DEST / "spilter_论文撰写" / name)

    acm = paper_dir / "acm_article"
    if acm.is_dir():
        for p in list(acm.glob("fedcsl_spilter*")) + list(acm.glob("*Spilter*")):
            safe_move(p, DEST / "spilter_论文撰写" / "acm_article" / p.name)

    log("## Spilter experiment scripts")
    for rel in [
        "scripts/run_lsst_m1m2_queue.sh",
        "scripts/run_ft_har_milp.sh",
        "scripts/run_fill_missing.sh",
        "scripts/run_ft_lsst_serial.sh",
        "scripts/run_ft_epilepsy_serial.sh",
        "scripts/run_lsst_discovery_50r.py",
        "scripts/measure_all_algos_mem.py",
        "scripts/run_loss_timing_ablation.py",
        "scripts/sleepedf",
        "scripts/run_sleepedf_heterogeneity_20r.sh",
    ]:
        src = ROOT / rel
        safe_move(src, DEST / "spilter_scripts" / Path(rel).name)

    (DEST / "PATH_MAP.tsv").write_text(
        "src\tdest\n" + "\n".join(MAP_LINES) + "\n", encoding="utf-8"
    )
    readme = DEST / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Archived: ACF-STFT dual-branch + Spilter-paper materials",
                "",
                "## Kept active (current FedCSL = CSL + SCALA + SCAP)",
                "- `algo=spilter` / `config/configSpilter.yml` / `--capacity-csv` / SAX-spread",
                "- `docs/paper.MD`, `论文撰写/acm_article/fedcsl_acm.*`",
                "- `ai阅读必读.MD`",
                "",
                "## Already deleted",
                "- `ai指导意见-必读.MD`",
                "- `deploy/`, `observability/`, CI/observability design docs",
                "",
                "See `PATH_MAP.tsv` for original→short archive names.",
                "",
                "## Manifest",
                "",
            ]
            + MANIFEST
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"[wrote] {readme.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
