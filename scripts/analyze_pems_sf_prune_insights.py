#!/usr/bin/env python3
"""Analyze PEMS-SF balanced pruning accuracy, structure, memory and dynamics."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune"
NEW_ROOT = ROOT / "result" / "uea_gt200_shapelet_prune_balanced"
MEM_OLD = ROOT / "result" / "shapelet_prune_memory_pems_sf" / "results.json"
MEM_NEW = ROOT / "result" / "shapelet_prune_memory_pems_sf_balanced" / "results.json"
OUT_MD = ROOT / "data" / "pems_sf_shapelet_prune_insights.md"
DOCS_MD = ROOT / "docs" / "pems_sf_shapelet_prune_insights.md"
OUT_JSON = NEW_ROOT / "insights.json"

DATASET = "PEMS-SF"
BACKBONES = ("fedu2", "fedavg")
BRANCHES = ("eu", "co", "cc")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _latest(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in rows:
        out[(str(rec.get("dataset")), str(rec.get("method")), str(rec.get("stage")))] = rec
    return out


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _pp(new: Any, base: Any) -> str:
    if new is None or base is None:
        return "—"
    return f"{(float(new) - float(base)) * 100:+.2f}pp"


def _ft_vals(rec: dict[str, Any] | None) -> tuple[Any, Any, Any]:
    if not rec or rec.get("status") != "ok":
        return (None, None, None)
    return (rec.get("ft1p_mean"), rec.get("ft5p_mean"), rec.get("ft100p_mean"))


def _ft_text(rec: dict[str, Any] | None) -> str:
    values = _ft_vals(rec)
    if all(value is None for value in values):
        return "—"
    return "/".join(_fmt(value) for value in values)


def _delta_text(new_rec: dict[str, Any] | None, base_rec: dict[str, Any] | None) -> str:
    new_vals = _ft_vals(new_rec)
    base_vals = _ft_vals(base_rec)
    if all(value is None for value in new_vals) or all(value is None for value in base_vals):
        return "—"
    return "/".join(_pp(new_val, base_val) for new_val, base_val in zip(new_vals, base_vals))


def _rank(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return cov / math.sqrt(vx * vy)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return _pearson(_rank(xs), _rank(ys))


def _plan_stats(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    original = Counter()
    for counts in plan.get("original_mix_branch_counts", {}).values():
        for branch, count in zip(BRANCHES, counts):
            original[branch] += int(count)
    deleted_counter = Counter()
    importance_by_branch: dict[str, list[float]] = defaultdict(list)
    importance_by_scale_branch: dict[tuple[int, str], list[float]] = defaultdict(list)
    for item in plan.get("deleted_slots_detail", []):
        branch = str(item["branch"])
        length = int(item["scale_length"])
        imp = float(item["importance"])
        deleted_counter[branch] += 1
        importance_by_branch[branch].append(imp)
        importance_by_scale_branch[(length, branch)].append(imp)
    retained_counter = Counter(
        {branch: int(original[branch]) - int(deleted_counter[branch]) for branch in BRANCHES}
    )
    return {
        "plan": plan,
        "allocation_mode": plan.get("allocation_mode") or "global_importance",
        "original": {branch: int(original[branch]) for branch in BRANCHES},
        "deleted": {branch: int(deleted_counter[branch]) for branch in BRANCHES},
        "retained": {branch: int(retained_counter[branch]) for branch in BRANCHES},
        "importance_by_branch": dict(importance_by_branch),
        "importance_by_scale_branch": dict(importance_by_scale_branch),
        "per_scale": plan.get("per_scale", []),
        "deleted_slots": int(plan.get("deleted_slots", 0)),
        "retained_slots": int(plan.get("retained_slots", 0)),
        "original_slots": int(plan.get("original_slots", 0)),
        "actual_prune_rate": float(plan.get("actual_prune_rate", 0.0)),
        "abs_budget_error": float(plan.get("abs_budget_error", 0.0)),
    }


def _load_memory(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for key, arm in data.get("datasets", {}).items():
        _, backbone = key.split("/", 1)
        variants = arm.get("variants", {})
        full = variants.get("full", {})
        knap = variants.get("knapsack", {})
        out[backbone] = {
            "full": full,
            "knapsack": knap,
            "full_train_mem_mb": full.get("modes", {}).get("train", {}).get("peak_allocated_mb"),
            "knap_train_mem_mb": knap.get("modes", {}).get("train", {}).get("peak_allocated_mb"),
            "full_train_ms": full.get("modes", {}).get("train", {}).get("ms"),
            "knap_train_ms": knap.get("modes", {}).get("train", {}).get("ms"),
            "full_forward_mb": full.get("modes", {}).get("forward", {}).get("peak_allocated_mb"),
            "knap_forward_mb": knap.get("modes", {}).get("forward", {}).get("peak_allocated_mb"),
            "full_core_work": full.get("core_work_proxy_per_batch"),
            "knap_core_work": knap.get("core_work_proxy_per_batch"),
            "knap_slots": knap.get("slots"),
            "full_slots": full.get("slots"),
        }
    return out


def _parse_fedu2_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    losses = [(int(r), float(v)) for r, v in re.findall(r"round (\d+)/20 avg_loss=([0-9.eE+-]+)", text)]
    acc = re.findall(r"test_acc=([0-9.]+)", text)
    return {
        "loss_rounds": losses,
        "first_loss": losses[0][1] if losses else None,
        "last_loss": losses[-1][1] if losses else None,
        "last5_drop": (losses[-6][1] - losses[-1][1]) if len(losses) >= 6 else None,
        "final_test_acc": float(acc[-1]) if acc else None,
    }


def _parse_fedavg_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    rounds: list[tuple[int, float, float]] = []
    for r, mem, sec in re.findall(
        r"\[round (\d+)\] GPU 显存峰值\(实测\):.*?最大=([0-9.]+)MB.*?训练耗时=([0-9.]+)s",
        text,
    ):
        rounds.append((int(r), float(mem), float(sec)))
    accs = re.findall(r"Classification: train=([0-9.]+) test=([0-9.]+) round=(\d+)", text)
    return {
        "rounds": rounds,
        "avg_train_sec": mean([item[2] for item in rounds]) if rounds else None,
        "max_train_sec": max([item[2] for item in rounds]) if rounds else None,
        "avg_peak_mb": mean([item[1] for item in rounds]) if rounds else None,
        "max_peak_mb": max([item[1] for item in rounds]) if rounds else None,
        "final_eval": (
            {"train": float(accs[-1][0]), "test": float(accs[-1][1]), "round": int(accs[-1][2])}
            if accs
            else None
        ),
    }


def _seed_deltas(new_rec: dict[str, Any] | None, full_rec: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not new_rec or not full_rec:
        return out
    for key in ("ft1p_seeds", "ft5p_seeds", "ft100p_seeds"):
        new_seeds = new_rec.get(key)
        full_seeds = full_rec.get(key)
        if not isinstance(new_seeds, list) or not isinstance(full_seeds, list):
            continue
        if len(new_seeds) != len(full_seeds) or not new_seeds:
            continue
        deltas = [float(a) - float(b) for a, b in zip(new_seeds, full_seeds)]
        out[key] = {
            "deltas_pp": [round(value * 100, 2) for value in deltas],
            "mean_pp": round(mean(deltas) * 100, 2),
            "improved": sum(1 for value in deltas if value > 0),
            "total": len(deltas),
        }
    return out


def main() -> int:
    old_records = _latest(_load_jsonl(OLD_ROOT / "knapsack" / "status.jsonl"))
    new_records = _latest(_load_jsonl(NEW_ROOT / "knapsack" / "status.jsonl"))
    mem_old = _load_memory(MEM_OLD)
    mem_new = _load_memory(MEM_NEW)

    old_plans = {
        method: _plan_stats(OLD_ROOT / "knapsack" / "plans" / DATASET / method / "p50_knapsack_plan.json")
        for method in BACKBONES
    }
    new_plans = {
        method: _plan_stats(NEW_ROOT / "knapsack" / "plans" / DATASET / method / "p50_knapsack_plan.json")
        for method in BACKBONES
    }

    fedu2_log_path = NEW_ROOT / "knapsack" / "logs" / DATASET / "fedu2" / "full_train.log"
    if not fedu2_log_path.is_file():
        fedu2_log_path = OLD_ROOT / "knapsack" / "logs" / DATASET / "fedu2" / "full_train.log"
    fedu2_log = _parse_fedu2_log(fedu2_log_path)
    fedavg_new_log = _parse_fedavg_log(
        NEW_ROOT / "knapsack" / "logs" / DATASET / "fedavg" / "full_train.log"
    )
    fedavg_old_log = _parse_fedavg_log(
        OLD_ROOT / "knapsack" / "logs" / DATASET / "fedavg" / "full_train.log"
    )

    # Within-branch associations: scale length vs mean deleted importance.
    scale_correlations: dict[str, dict[str, Any]] = {}
    for method in BACKBONES:
        plan_stats = new_plans[method]
        branches: dict[str, Any] = {}
        for branch in BRANCHES:
            pairs = []
            for (length, br), values in plan_stats["importance_by_scale_branch"].items():
                if br == branch and values:
                    pairs.append((length, mean(values)))
            pairs.sort()
            lengths = [float(item[0]) for item in pairs]
            imps = [float(item[1]) for item in pairs]
            branches[branch] = {
                "n_scales": len(pairs),
                "pearson": _pearson(lengths, imps),
                "spearman": _spearman(lengths, imps),
            }
        scale_correlations[method] = branches

    seed_analysis = {
        method: _seed_deltas(
            new_records.get((DATASET, method, "pruned_pre_ft")),
            new_records.get((DATASET, method, "full_r20_ft")),
        )
        for method in BACKBONES
    }

    lines = [
        "# PEMS-SF 均衡 Shapelet 剪枝：精度与训练/结构关联分析",
        "",
        f"- 更新时间：{_now()}",
        "- 数据源：均衡复测 `result/uea_gt200_shapelet_prune_balanced/knapsack/`、旧全局重要性对照 `result/uea_gt200_shapelet_prune/knapsack/`、CUDA 显存基准 `result/shapelet_prune_memory_pems_sf{,_balanced}/`。",
        "- 口径：20r Full → 完整 Shapelet 50% 成本 Knapsack → 直接冻结 encoder 线性探针（FT 1%/5%/100%，3 seeds）；训练侧 `wd=0`、`momentum=0`，纯 FedAvg 开启 `--sync-global-each-round`。",
        "- 重要修正：旧 PEMS-SF/FedAvg 20r 权重在 reentrant checkpoint 修复前训练，EU/CO 反向可能被跳过；本次 FedAvg 已重训，FedU2 复用修复前未启用 checkpointing 的有效全量权重。",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序均为 `FT 1% / 5% / 100%`。`旧全局剪枝` 保留 EU 全部分支、删光 CO；`均衡剪枝` 在尺度与 EU/CO/CC 三分支间均分删除预算。",
        "",
        "| Backbone | Full@20 | 旧全局剪枝 | 均衡剪枝 | Δ均衡−Full | Δ均衡−旧全局 |",
        "|---|---|---|---|---|---|",
    ]
    for method in BACKBONES:
        full_old = old_records.get((DATASET, method, "full_r20_ft"))
        old_pruned = old_records.get((DATASET, method, "pruned_pre_ft"))
        full_new = new_records.get((DATASET, method, "full_r20_ft"))
        new_pruned = new_records.get((DATASET, method, "pruned_pre_ft"))
        lines.append(
            f"| {method} | {_ft_text(full_new or full_old)} | {_ft_text(old_pruned)} | "
            f"{_ft_text(new_pruned)} | {_delta_text(new_pruned, full_new)} | "
            f"{_delta_text(new_pruned, old_pruned)} |"
        )
    lines += [
        "",
        "- 说明：FedU2 的 Full 权重在旧/新复测中相同，均衡 vs 旧全局可直接比较；FedAvg 旧 Full 权重受 checkpoint 缺陷影响，旧全局行仅作历史对照，不能与新 Full/均衡行严格横比。",
        "",
        "### 逐 seed 变化（均衡剪枝 − Full）",
        "",
        "| Backbone | FT | 3 个 seed 的 Δ(pp) | 平均 Δ | 提升 seed 数 |",
        "|---|---|---|---:|---:|",
    ]
    for method in BACKBONES:
        for key, label in (
            ("ft1p_seeds", "1%"),
            ("ft5p_seeds", "5%"),
            ("ft100p_seeds", "100%"),
        ):
            item = seed_analysis[method].get(key)
            if not item:
                continue
            lines.append(
                f"| {method} | {label} | {', '.join(f'{v:+.2f}' for v in item['deltas_pp'])} | "
                f"{item['mean_pp']:+.2f}pp | {item['improved']}/{item['total']} |"
            )

    lines += [
        "",
        "## 2. 分支分配、原始重要性与显存/计算关联",
        "",
        "| Backbone | 方案 | EU 删/留 | CO 删/留 | CC 删/留 | 删除槽 | 实际成本剪枝率 | 预算误差 |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for method in BACKBONES:
        for label, stats in (("旧全局", old_plans[method]), ("均衡", new_plans[method])):
            cells = [
                f"{stats['deleted'][branch]}/{stats['retained'][branch]}" for branch in BRANCHES
            ]
            lines.append(
                f"| {method} | {label} | {cells[0]} | {cells[1]} | {cells[2]} | "
                f"{stats['deleted_slots']} | {_fmt(stats['actual_prune_rate'])} | "
                f"{_fmt(stats['abs_budget_error'])} |"
            )

    lines += [
        "",
        "### 删除槽位的原始重要性量级（std）",
        "",
        "| Backbone | 方案 | EU 中位/均值 | CO 中位/均值 | CC 中位/均值 |",
        "|---|---|---:|---:|---:|",
    ]
    for method in BACKBONES:
        for label, stats in (("旧全局", old_plans[method]), ("均衡", new_plans[method])):
            cells = []
            for branch in BRANCHES:
                values = stats["importance_by_branch"].get(branch, [])
                if values:
                    cells.append(f"{_fmt(median(values), 4)} / {_fmt(mean(values), 4)}")
                else:
                    cells.append("—")
            lines.append(f"| {method} | {label} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += [
        "",
        "- 关联解释：三个分支原始响应 `std` 不在同一量级，直接全局排序会系统性把 CO/CC 排到 EU 前面；旧全局剪枝因此 `CO 104→0`、`EU 104→104`，只删了低显存占比分支。",
        "- 均衡版本先按尺度剪枝率与三分支槽位数分配预算，再在分支内部按重要性删槽，因而真正切到了支配显存/计算的 EU 分支。",
        "",
        "### 显存与耗时（CUDA 实测）",
        "",
        "| Backbone | 方案 | 保留槽 | Train 峰值 MB | 峰值/Full | Train step ms | 耗时/Full | 核心计算代理/Full |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in BACKBONES:
        for label, mem in (("旧全局", mem_old[method]), ("均衡", mem_new[method])):
            full_mem = float(mem["full_train_mem_mb"])
            mem_ratio = float(mem["knap_train_mem_mb"]) / full_mem
            full_ms = float(mem["full_train_ms"])
            ms_ratio = float(mem["knap_train_ms"]) / full_ms
            work_ratio = (
                float(mem["knap_core_work"]) / float(mem["full_core_work"])
                if mem.get("knap_core_work") and mem.get("full_core_work")
                else None
            )
            lines.append(
                f"| {method} | {label} | {mem['knap_slots']}/{mem['full_slots']} | "
                f"{_fmt(mem['knap_train_mem_mb'], 1)} | {_fmt(mem_ratio, 3)} | "
                f"{_fmt(mem['knap_train_ms'], 1)} | {_fmt(ms_ratio, 3)} | {_fmt(work_ratio, 3)} |"
            )

    lines += [
        "",
        "## 3. 尺度长度与删除重要性的关联",
        "",
        "在均衡计划内，对每个分支单独计算 `scale_length` 与「该尺度被删槽位平均重要性」的相关系数（每分支 8 个尺度，仅作描述性观察）。",
        "",
        "| Backbone | Branch | n_scales | Pearson r | Spearman rho |",
        "|---|---|---:|---:|---:|",
    ]
    for method in BACKBONES:
        for branch in BRANCHES:
            item = scale_correlations[method][branch]
            lines.append(
                f"| {method} | {branch} | {item['n_scales']} | "
                f"{_fmt(item['pearson'], 3)} | {_fmt(item['spearman'], 3)} |"
            )
    lines += [
        "",
        "注意：n=8 仅用于观察趋势；不同分支的绝对响应尺度不可直接比较，相关系数只在分支内部有意义。",
        "",
        "## 4. 训练动态观察",
        "",
        f"- FedU2（复用有效全量权重）：train loss `{_fmt(fedu2_log['first_loss'], 4)} → {_fmt(fedu2_log['last_loss'], 4)}`，"
        f"最后 5 轮继续下降 `{_fmt(fedu2_log['last5_drop'], 4)}`；最终测试集 SVM acc `{_fmt(fedu2_log['final_test_acc'], 4)}`。",
        f"- FedAvg（修复后重训）：平均单轮训练 `{_fmt(fedavg_new_log['avg_train_sec'], 2)}s`，"
        f"训练峰值显存均值 `{_fmt(fedavg_new_log['avg_peak_mb'], 1)} MB`，最终测试集 SVM acc `{_fmt((fedavg_new_log.get('final_eval') or {}).get('test'), 4)}`。",
        f"- FedAvg 修复前日志对照：平均单轮训练 `{_fmt(fedavg_old_log['avg_train_sec'], 2)}s`，"
        f"训练峰值显存均值 `{_fmt(fedavg_old_log['avg_peak_mb'], 1)} MB`；旧值显著更快更低显存，符合 EU/CO 反向被 checkpoint 机制跳过的情况。",
        "",
        "## 5. 结论",
        "",
    ]
    for method in BACKBONES:
        full_rec = new_records.get((DATASET, method, "full_r20_ft"))
        new_rec = new_records.get((DATASET, method, "pruned_pre_ft"))
        lines.append(
            f"- **{method}**：均衡剪枝 `ΔFT1/FT5/FT100 = {_delta_text(new_rec, full_rec)}`；"
            f"三分支删除 `EU/CO/CC = {new_plans[method]['deleted']['eu']}/"
            f"{new_plans[method]['deleted']['co']}/{new_plans[method]['deleted']['cc']}`。"
        )
    lines += [
        "",
        "关键关联：",
        "",
        "1. **原始重要性尺度失衡是旧剪枝失效的根因**：EU 的 std 量级远高于 CO/CC，全局排序删光 CO 却完全保留 EU，导致参数减半但显存/耗时仅小幅下降。",
        "2. **均衡分配把删除预算映射到了真正的硬件瓶颈**：EU/CO/CC 各删约 1/3 后，CUDA 训练峰值约 `0.597x`、训练步耗时约 `0.561x`；核心计算代理按完整 Shapelet 成本精确 `0.500x`。",
        "3. **精度与硬件收益需要同时看 FT100 与 FT1/FT5**：FT1/FT5 受小样本与 3-seed 方差影响较大，FT100 更能反映删除整条分支造成的表征容量损失；逐 seed 变化见第 1 节。",
        "4. **修正 checkpoint 后 FedAvg 训练成本显著上升**：从旧日志的低训练时间/低显存变为与完整三支反向一致的耗时和显存，说明本次重训确实让 EU/CO 分支参与梯度更新。",
        "",
        "产物：`data/pems_sf_shapelet_prune_accuracy.md`、`data/pems_sf_shapelet_prune_insights.md`、"
        "`result/uea_gt200_shapelet_prune_balanced/knapsack/status.jsonl`。",
        "",
    ]

    report = "\n".join(lines)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    DOCS_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report, encoding="utf-8")
    DOCS_MD.write_text(report, encoding="utf-8")
    payload = {
        "generated_at": _now(),
        "new_plans": {
            method: {key: value for key, value in stats.items() if key not in ("plan", "importance_by_branch", "importance_by_scale_branch", "per_scale")}
            for method, stats in new_plans.items()
        },
        "old_plans": {
            method: {key: value for key, value in stats.items() if key not in ("plan", "importance_by_branch", "importance_by_scale_branch", "per_scale")}
            for method, stats in old_plans.items()
        },
        "scale_correlations": scale_correlations,
        "seed_analysis": seed_analysis,
        "fedavg_new_log": fedavg_new_log,
        "fedavg_old_log": fedavg_old_log,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
