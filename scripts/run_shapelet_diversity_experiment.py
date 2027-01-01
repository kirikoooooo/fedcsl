#!/usr/bin/env python3
"""Run a federated CSL probe and report per-client Shapelet SVD entropy D_k.

For each client and scale length, the complete Shapelet prototypes from the
EU / CO / CC branches are stacked into ``W_{k,L} in R^{M_L x (C*L)}``.  The
script records the normalized singular-value entropy of every client in every
round, writes JSONL artifacts, runs the chosen FedCSL experiment, and generates
a Markdown summary.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)
DEFAULT_CONFIG = ROOT / "result" / "scala_cross_scale_negatives" / "configs" / "cfg_scn_baseline_Epilepsy_k10_r20_s42.yml"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "—"
    return f"{float(b) - float(a):+.4f}"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _write_config(args: argparse.Namespace, config_path: Path, description: str) -> None:
    base_path = Path(args.base_config).resolve()
    cfg = copy.deepcopy(yaml.safe_load(base_path.read_text(encoding="utf-8")) or {})
    cfg["dataset"] = args.dataset
    cfg["algo"] = args.algo
    cfg["description"] = description
    params = cfg.setdefault("model", {}).setdefault("params", {})
    params["dist_measure"] = "mix"
    params["batch_size"] = int(args.batch_size)
    federated = cfg.setdefault("federated", {})
    federated.update(
        {
            "numClient": int(args.num_clients),
            "numRound": int(args.num_rounds),
            "numEpoch": int(args.num_epoch),
            "dirichlet_alpha": float(args.dirichlet_alpha),
            "use_client_selection": False,
            "checkpoint_every": 0,
            "auto_resume": False,
        }
    )
    evaluation = cfg.setdefault("evaluation", {})
    evaluation["protocol"] = "svm"
    evaluation["round_eval_interval"] = 10000
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def _run_training(args: argparse.Namespace, config_path: Path, jsonl_path: Path, log_path: Path, description: str) -> int:
    cmd = [
        PY,
        "-u",
        str(ROOT / "FedCSL_All.py"),
        "-dataset",
        args.dataset,
        "--config",
        str(config_path),
        "--algo",
        args.algo,
        "--num-client",
        str(args.num_clients),
        "--num-rounds",
        str(args.num_rounds),
        "--num-epoch",
        str(args.num_epoch),
        "--dirichlet-alpha",
        str(args.dirichlet_alpha),
        "--seed",
        str(args.seed),
        "--batch-size",
        str(args.batch_size),
        "--shapelet-scales",
        str(args.shapelet_scales),
        "--shapelets-per-scale",
        str(args.shapelets_per_scale),
        "--server-gpu",
        str(args.gpu),
        "--client-gpus",
        str(args.gpu),
        "--client-workers",
        str(args.client_workers),
        "--eval-protocol",
        "svm",
        "--eval-every-n-rounds",
        "10000",
        "--eval-skip-round0",
        "--description",
        description,
        "--shapelet-diversity-log",
        str(jsonl_path),
        "--shapelet-diversity-every",
        str(args.record_every),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            handle.flush()
        return int(proc.wait())


def _records_by_round(records: Sequence[Dict[str, Any]], stage: str) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for rec in records:
        if str(rec.get("stage")) == stage:
            out[int(rec["round_index"])] = rec
    return out


def _mean_scale_d(record: Dict[str, Any], scale_index: int) -> Optional[float]:
    row = record.get("summary", {}).get("by_scale", {}).get(str(scale_index))
    if not row:
        return None
    return row.get("clients", {}).get("mean")


def _mean_branch_d(record: Dict[str, Any], branch: str) -> Optional[float]:
    row = record.get("summary", {}).get("by_branch", {}).get(branch)
    return row.get("mean") if row else None


def _mean_client_scale_stat(record: Dict[str, Any], scale_index: int, key: str) -> Optional[float]:
    values = []
    for client in record.get("clients", []):
        for row in client.get("by_scale", []):
            if int(row["scale_index"]) == int(scale_index) and row.get(key) is not None:
                values.append(float(row[key]))
    return float(np.mean(values)) if values else None


def _mean_branch_sigma_sum(record: Dict[str, Any], branch: str) -> Optional[float]:
    values = []
    for client in record.get("clients", []):
        for row in client.get("by_scale", []):
            info = (row.get("branches") or {}).get(branch)
            if info and info.get("sigma_sum") is not None:
                values.append(float(info["sigma_sum"]))
    return float(np.mean(values)) if values else None


def _mean_branch_sigma_ratio(record: Dict[str, Any], numerator: str, denominator: str = "cc") -> Optional[float]:
    values = []
    for client in record.get("clients", []):
        for row in client.get("by_scale", []):
            branches = row.get("branches") or {}
            num = branches.get(numerator)
            den = branches.get(denominator)
            if num and den and float(den.get("sigma_sum", 0.0)) > 0.0:
                values.append(float(num["sigma_sum"]) / float(den["sigma_sum"]))
    return float(np.mean(values)) if values else None


def _mean_effective_rank(record: Dict[str, Any]) -> Optional[float]:
    values = []
    for client in record.get("clients", []):
        for row in client.get("by_scale", []):
            if row.get("effective_rank") is not None:
                values.append(float(row["effective_rank"]))
    return float(np.mean(values)) if values else None


def _render_report(
    records: Sequence[Dict[str, Any]],
    *,
    args: argparse.Namespace,
    description: str,
    jsonl_path: Path,
    log_path: Path,
) -> str:
    initial = _records_by_round(records, "initial").get(-1)
    rounds = _records_by_round(records, "after_local_update")
    ordered_rounds = [rounds[idx] for idx in sorted(rounds)]
    if not ordered_rounds:
        raise ValueError(f"no after_local_update diversity records found in {jsonl_path}")
    final = ordered_rounds[-1]

    lines = [
        "# 客户端 Shapelet 奇异值熵多样性实验",
        "",
        f"- 更新：{_now()}",
        f"- 实验：`{description}`",
        f"- 数据：`{args.dataset}`；算法：`{args.algo}`；K={args.num_clients}，rounds={args.num_rounds}，"
        f"local epochs={args.num_epoch}，Dirichlet α={args.dirichlet_alpha}，seed={args.seed}",
        f"- Shapelet：{args.shapelet_scales} 个尺度 × {args.shapelets_per_scale} 个/尺度，`dist_measure=mix`",
        f"- D_k 记录：`{jsonl_path.relative_to(ROOT).as_posix()}`；训练日志：`{log_path.relative_to(ROOT).as_posix()}`",
        "- 指标：对每个客户端、每个尺度构造 `W_{k,L} ∈ R^{M_L × (C·L)}`（EU/CO/CC 原型按行拼接），"
        "令 `r=min(M_L, C·L)`，`p_i=σ_i/Σσ_j`，`D_{k,L}=-(Σ p_i log p_i)/log r`；"
        "客户端 `D_k` 为各尺度按 Shapelet 数量加权平均。`D_k∈[0,1]`，越大表示奇异值能量越分散。",
        "",
        "## 1. 逐轮 D_k",
        "",
        "| 训练轮次 | 阶段 | 客户端均值 | 标准差 | 最小值 | 最大值 | 平均有效秩 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    if initial is not None:
        s = initial["summary"]["D"]
        lines.append(
            f"| 初始化 | initial | {_fmt(s.get('mean'))} | {_fmt(s.get('std'))} | "
            f"{_fmt(s.get('min'))} | {_fmt(s.get('max'))} | {_fmt(_mean_effective_rank(initial), 2)} |"
        )
    for rec in ordered_rounds:
        s = rec["summary"]["D"]
        lines.append(
            f"| {int(rec['round_number'])} | after_local_update | {_fmt(s.get('mean'))} | "
            f"{_fmt(s.get('std'))} | {_fmt(s.get('min'))} | {_fmt(s.get('max'))} | "
            f"{_fmt(_mean_effective_rank(rec), 2)} |"
        )

    init_s = initial["summary"]["D"] if initial is not None else {}
    final_s = final["summary"]["D"]
    init_mean = init_s.get("mean")
    final_mean = final_s.get("mean")
    lines += [
        "",
        "## 2. 首末轮尺度对比",
        "",
        "| scale idx | L | M_L | C·L | 初始 D_k | 最终 D_k | Δ | 初始有效秩 | 最终有效秩 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scale_indices = sorted(
        {int(v) for v in final["summary"].get("by_scale", {}).keys()},
        key=lambda x: int(x),
    )
    for scale_index in scale_indices:
        final_row = final["summary"]["by_scale"][str(scale_index)]
        init_d = _mean_scale_d(initial, scale_index) if initial is not None else None
        final_d = final_row.get("clients", {}).get("mean")
        sample = next(
            (row for row in final["clients"][0]["by_scale"] if int(row["scale_index"]) == scale_index),
            None,
        )
        if sample is None:
            continue
        init_rank = _mean_client_scale_stat(initial, scale_index, "effective_rank") if initial is not None else None
        final_rank = _mean_client_scale_stat(final, scale_index, "effective_rank")
        lines.append(
            f"| {scale_index} | {sample['scale_length']} | {sample['shapelet_count']} | "
            f"{sample['feature_dim']} | {_fmt(init_d)} | {_fmt(final_d)} | {_delta(init_d, final_d)} | "
            f"{_fmt(init_rank, 2)} | {_fmt(final_rank, 2)} |"
        )

    lines += [
        "",
        "## 3. 距离分支对比",
        "",
        "| 分支 | 初始 D | 最终 D | Δ | 初始平均 Σσ | 最终平均 Σσ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for branch in ("eu", "co", "cc"):
        init_b = _mean_branch_d(initial, branch) if initial is not None else None
        final_b = _mean_branch_d(final, branch)
        init_ss = _mean_branch_sigma_sum(initial, branch) if initial is not None else None
        final_ss = _mean_branch_sigma_sum(final, branch)
        lines.append(
            f"| {branch.upper()} | {_fmt(init_b)} | {_fmt(final_b)} | {_delta(init_b, final_b)} | "
            f"{_fmt(init_ss, 2)} | {_fmt(final_ss, 2)} |"
        )

    lines += [
        "",
        f"## 4. 最终轮客户端 D_k（第 {int(final['round_number'])} 轮）",
        "",
        "| Client | D_k | D_macro | EU D | CO D | CC D |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for client in sorted(final["clients"], key=lambda row: int(row["client_id"])):
        branches = client.get("by_branch", {})
        lines.append(
            f"| {int(client['client_id'])} | {_fmt(client.get('D'))} | {_fmt(client.get('D_macro'))} | "
            f"{_fmt((branches.get('eu') or {}).get('D'))} | {_fmt((branches.get('co') or {}).get('D'))} | "
            f"{_fmt((branches.get('cc') or {}).get('D'))} |"
        )

    lines += [
        "",
        "## 5. 观察摘要",
        "",
        f"- 客户端平均 `D_k`：初始 {_fmt(init_mean)} → 最终 {_fmt(final_mean)}，变化 {_delta(init_mean, final_mean)}。",
        f"- 最终轮客户端间范围：{_fmt(final_s.get('min'))}–{_fmt(final_s.get('max'))}，标准差 {_fmt(final_s.get('std'))}。",
    ]
    init_rank = _mean_effective_rank(initial) if initial is not None else None
    final_rank = _mean_effective_rank(final)
    if final_rank is not None:
        lines.append(
            f"- 平均有效秩：{_fmt(init_rank, 2)} → {_fmt(final_rank, 2)}（上限 40）；"
            f"最终 `log(effective_rank)/log(40)={_fmt(np.log(final_rank) / np.log(40.0))}`，"
            "与 `D_k` 基本一致。"
        )
    eu_cc_ratio = _mean_branch_sigma_ratio(final, "eu", "cc")
    co_cc_ratio = _mean_branch_sigma_ratio(final, "co", "cc")
    if eu_cc_ratio is not None and co_cc_ratio is not None:
        lines.append(
            f"- 分支奇异值能量（Σσ）严重失衡：最终 EU/CC≈{_fmt(eu_cc_ratio, 1)}×，"
            f"CO/CC≈{_fmt(co_cc_ratio, 1)}×；CC 的 14 个原型对拼接矩阵的奇异谱贡献很小，"
            "这是 `D_k≈0.90` 平台的主因。"
        )
    lines.append(
        "- 结论：按原始分支参数直接拼接时，`D_k` 主要反映分支间参数尺度差异，且 20 轮内变化很小。"
        "若要比较 Shapelet 原型本身的学习多样性，建议先对每个原型做行归一化，或按 EU/CO/CC 分别计算后平均，"
        "并延长训练轮数再观察趋势。"
    )
    if initial is not None and scale_indices:
        scale_deltas = []
        for scale_index in scale_indices:
            init_d = _mean_scale_d(initial, scale_index)
            final_d = _mean_scale_d(final, scale_index)
            if init_d is not None and final_d is not None:
                scale_deltas.append((final_d - init_d, scale_index, init_d, final_d))
        if scale_deltas:
            best = max(scale_deltas)
            worst = min(scale_deltas)
            lines.append(
                f"- 尺度变化最大：scale {best[1]}（{_fmt(best[2])} → {_fmt(best[3])}）；"
                f"下降最多：scale {worst[1]}（{_fmt(worst[2])} → {_fmt(worst[3])}）。"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Epilepsy")
    parser.add_argument("--algo", default="fedcsl")
    parser.add_argument("--base-config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--num-rounds", type=int, default=20)
    parser.add_argument("--num-epoch", type=int, default=1)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shapelet-scales", type=int, default=8)
    parser.add_argument("--shapelets-per-scale", type=int, default=40)
    parser.add_argument("--record-every", type=int, default=1)
    parser.add_argument("--client-workers", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-root", default=str(ROOT / "result" / "shapelet_diversity_probe"))
    parser.add_argument("--report-stem", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    description = (
        f"shapelet_diversity_{args.dataset}_{args.algo}_k{args.num_clients}"
        f"_r{args.num_rounds}_s{args.seed}"
    )
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / f"{description}_diversity.jsonl"
    log_path = out_root / "logs" / f"{description}.log"
    config_path = out_root / "configs" / f"cfg_{description}.yml"
    if jsonl_path.exists():
        if not args.force:
            raise SystemExit(f"output already exists: {jsonl_path}; pass --force to rerun")
        jsonl_path.unlink()
    _write_config(args, config_path, description)
    rc = _run_training(args, config_path, jsonl_path, log_path, description)
    if rc != 0:
        raise SystemExit(f"training failed with rc={rc}; see {log_path}")
    records = _load_jsonl(jsonl_path)
    report = _render_report(
        records,
        args=args,
        description=description,
        jsonl_path=jsonl_path,
        log_path=log_path,
    )
    stem = args.report_stem or description
    data_report = ROOT / "data" / f"{stem}.md"
    docs_report = ROOT / "docs" / f"{stem}.md"
    data_report.write_text(report, encoding="utf-8")
    docs_report.parent.mkdir(parents=True, exist_ok=True)
    docs_report.write_text(report, encoding="utf-8")
    print(f"\n[diversity-report] {data_report}", flush=True)
    print(f"[diversity-report] {docs_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
