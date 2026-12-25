#!/usr/bin/env python
"""Extract module-selection and scorer dynamics metrics from MoE run logs.

Scans completed 200-round `moe_knapsack` logs under:
  log/moe_knapsack_cosine_200r/
  log/moe_vs_random_rising/

Writes:
  design/moe_dynamic_selection_metrics.json
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent
OUT_JSON = BASE / "design" / "moe_dynamic_selection_metrics.json"

MOE_LINE = re.compile(
    r"\[moe_knapsack\] round=(\d+) client=(\d+) logits=\{([^}]*)\}"
    r" values=\{([^}]*)\} selected=\[([^\]]*)\]"
)
UTIL_LINE = re.compile(
    r"\[moe_scorer\] round=(\d+) client=(\d+) scorer_loss=([-+0-9.eE]+)"
    r" utilities=\{([^}]*)\}"
)
SERVER_SLOTS = re.compile(
    r"\[server\] round \d+ client \d+: .*?kept_slots=\[([^\]]*)\]"
)
DICT_ITEM = re.compile(
    r"(\d+):\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)
SLOT_ITEM = re.compile(r"(\d+):([^:,\]]+):([^,\]]+)")


def parse_float_dict(text: str) -> Dict[int, float]:
    return {int(k): float(v) for k, v in DICT_ITEM.findall(text)}


def rankdata(values: Sequence[float]) -> List[float]:
    """Average ranks (1-based)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) != len(b) or len(a) < 2:
        return None
    ra, rb = rankdata(a), rankdata(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if da < 1e-12 or db < 1e-12:
        return None
    return num / (da * db)


def mean(vals: Sequence[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    return float(statistics.mean(vals)) if vals else None


def pstdev(vals: Sequence[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    return float(statistics.pstdev(vals)) if vals else None


def normalized_entropy(counts: Sequence[int], n_categories: int) -> Optional[float]:
    total = sum(counts)
    if total <= 0 or n_categories < 2:
        return None
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log(p)
    return ent / math.log(n_categories)


def longest_true_run(seq: Sequence[bool]) -> int:
    best = cur = 0
    for x in seq:
        if x:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def parse_cmd(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for tok in text.split():
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
            else:
                out[tok] = "1"
    return out


def classify_group(rel: str) -> Optional[str]:
    if rel.startswith("log/moe_knapsack_cosine_200r/"):
        if "/seeds/seed" in rel:
            return "cosine_seeds_a1"
        if "/noisy/scale_sweep/" in rel:
            return "cosine_noise_sweep"
        if "/noisy/scale0p25/" in rel:
            return "cosine_noise_scale0p25"
        if "/noisy/seed" in rel:
            return "cosine_noise_scale1"
        if "/alpha0p1/seed" in rel:
            return "cosine_alpha0p1"
        if re.search(r"/budget\d+_200r/run\.log$", rel):
            return "cosine_main_a1"
        return None
    if rel.startswith("log/moe_vs_random_rising/alpha0p1/"):
        if "/seeds/" in rel:
            return None
        return "rising_alpha0p1"
    if rel.startswith("log/moe_vs_random_rising/"):
        if "/seeds/" in rel or "/alpha0p1/" in rel:
            return None
        return "rising_a1"
    return None


def noise_scale_from(rel: str, cfg: Dict, cmd: Dict[str, str], group: str) -> float:
    if "scale" in rel:
        m = re.search(r"scale(\d+)p(\d+)", rel)
        if m:
            return float(f"{m.group(1)}.{m.group(2)}")
    if "scale" in str(group):
        m = re.search(r"scale(\d+)p(\d+)", group)
        if m:
            return float(f"{m.group(1)}.{m.group(2)}")
    if "--scorer-noise-scale" in cmd:
        try:
            return float(cmd["--scorer-noise-scale"])
        except ValueError:
            pass
    return 1.0 if ("noise" in group) else 0.0


def load_slot_types(cfg: Dict, run_log_lines: Sequence[str], n_modules: int) -> Dict[int, str]:
    path = cfg.get("memory_profile_json")
    if path:
        p = Path(path)
        if p.exists():
            try:
                prof = json.loads(p.read_text(encoding="utf-8"))
                return {int(s["index"]): str(s["dist_type"]) for s in prof.get("stats", [])}
            except Exception:
                pass
    types: Dict[int, str] = {}
    for line in run_log_lines:
        m = SERVER_SLOTS.search(line)
        if not m:
            continue
        for idx, typ, _name in SLOT_ITEM.findall(m.group(1)):
            types[int(idx)] = typ
    return types


def read_performance(run_dir: Path) -> Dict:
    metrics_path = run_dir / "metrics.csv"
    out: Dict = {}
    if not metrics_path.exists():
        return out
    rows = list(csv.DictReader(metrics_path.open(encoding="utf-8", errors="ignore")))
    eval_pts: List[Tuple[int, float]] = []
    losses: List[Tuple[int, float]] = []
    r0_acc = None
    for row in rows:
        try:
            r = int(float(row.get("round", "")))
        except ValueError:
            continue
        acc = row.get("linear_test_acc", "")
        if acc not in ("", None):
            try:
                val = float(acc)
                eval_pts.append((r, val))
                if r == 0:
                    r0_acc = val
            except ValueError:
                pass
        loss = row.get("avg_loss", "")
        if loss not in ("", None):
            try:
                losses.append((r, float(loss)))
            except ValueError:
                pass
    if eval_pts:
        out["r0_linear_acc"] = r0_acc
        out["final_linear_acc"] = eval_pts[-1][1]
        out["best_linear_acc"] = max(v for _, v in eval_pts)
        last5 = [v for r, v in eval_pts if 160 <= r <= 200 and r % 10 == 0]
        out["last5_linear_acc"] = mean(last5)
        out["last5_n"] = len(last5)
        out["n_eval_points"] = len(eval_pts)
    if losses:
        out["final_loss"] = losses[-1][1]
        max_r = losses[-1][0]
        tail = [v for r, v in losses if r > max_r - 20]
        out["last20_loss_mean"] = mean(tail)
        out["last20_loss_std"] = pstdev(tail)
        deltas = [
            abs(losses[i][1] - losses[i - 1][1])
            for i in range(1, len(losses))
            if losses[i][0] == losses[i - 1][0] + 1
        ]
        out["mean_abs_delta_loss"] = mean(deltas)
    return out


def analyze_run(run_log: Path) -> Optional[Dict]:
    rel = run_log.relative_to(BASE).as_posix()
    group = classify_group(rel)
    if group is None:
        return None
    run_dir = run_log.parent
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("value_algorithm") != "moe_knapsack":
        return None

    lines = run_log.read_text(encoding="utf-8", errors="ignore").splitlines()
    cmd = parse_cmd(lines[0]) if lines else {}
    noisy = bool("--scorer-noisy-gating" in cmd or "noise" in group)
    noise_scale = noise_scale_from(rel, cfg, cmd, group)

    logits: Dict[Tuple[int, int], Dict[int, float]] = {}
    selected: Dict[Tuple[int, int], Tuple[int, ...]] = {}
    utilities: Dict[Tuple[int, int], Dict[int, float]] = {}
    scorer_loss: Dict[Tuple[int, int], float] = {}
    for line in lines:
        m = MOE_LINE.search(line)
        if m:
            r, c = int(m.group(1)), int(m.group(2))
            lg = parse_float_dict(m.group(3))
            sel_text = m.group(5).strip()
            sel = tuple(int(x) for x in sel_text.split(",") if x.strip())
            if lg:
                logits[(c, r)] = lg
            selected[(c, r)] = sel
            continue
        m = UTIL_LINE.search(line)
        if m:
            r, c = int(m.group(1)), int(m.group(2))
            utilities[(c, r)] = parse_float_dict(m.group(4))
            try:
                scorer_loss[(c, r)] = float(m.group(3))
            except ValueError:
                pass
    if not selected or not logits:
        return None

    rounds = sorted({r for _, r in selected})
    if len(rounds) < 50:
        return None
    n_rounds = len(rounds)
    round_set = set(rounds)
    client_ids = sorted({c for c, _ in selected})

    # Module count / names
    max_idx = max(max(v.keys()) for v in logits.values())
    profile_len = 0
    prof_path = cfg.get("memory_profile_json")
    if prof_path and Path(prof_path).exists():
        try:
            profile_len = len(json.loads(Path(prof_path).read_text(encoding="utf-8")).get("stats", []))
        except Exception:
            profile_len = 0
    n_modules = max(max_idx + 1, profile_len)
    slot_types = load_slot_types(cfg, lines, n_modules)
    for i in range(n_modules):
        slot_types.setdefault(i, "unknown")

    # Per-client selection time series (restricted to available rounds)
    masks: Dict[int, Dict[int, frozenset]] = {}
    for c in client_ids:
        masks[c] = {r: frozenset(selected[(c, r)]) for r in rounds if (c, r) in selected}
    avail_rounds = [r for r in rounds if all(r in masks[c] for c in client_ids)]
    if len(avail_rounds) < 50:
        return None

    # Kept counts
    kept = [len(masks[c][r]) for c in client_ids for r in avail_rounds]
    kept_mean = mean(kept)

    # Adjacent changes
    adj_changes = []
    adj_transitions = 0
    joints = {}
    for r in avail_rounds:
        joints[r] = tuple(tuple(sorted(masks[c][r])) for c in client_ids)
    joint_changes = [
        r for i, r in enumerate(avail_rounds[1:], 1)
        if joints[r] != joints[avail_rounds[i - 1]]
    ]
    per_client_change_rates = []
    for c in client_ids:
        ch = sum(
            1 for i, r in enumerate(avail_rounds[1:], 1)
            if masks[c][r] != masks[c][avail_rounds[i - 1]]
        )
        adj_changes.append(ch)
        adj_transitions += len(avail_rounds) - 1
        per_client_change_rates.append(ch / max(1, len(avail_rounds) - 1))
    all_changes = sum(adj_changes)
    adj_change_rate_all = all_changes / max(1, adj_transitions)

    # Unique masks / freeze lengths
    uniq_client = [len(set(masks[c][r] for r in avail_rounds)) for c in client_ids]
    uniq_joint = len(set(joints.values()))
    longest_series = []
    for c in client_ids:
        seq = [masks[c][r] for r in avail_rounds]
        same = [seq[i] == seq[i - 1] for i in range(1, len(seq))]
        # longest consecutive unchanged transitions -> rounds frozen
        longest_series.append(longest_true_run(same) + 1 if same else 1)
    joint_seq = [joints[r] for r in avail_rounds]
    joint_same = [joint_seq[i] == joint_seq[i - 1] for i in range(1, len(joint_seq))]
    longest_joint = longest_true_run(joint_same) + 1 if joint_same else 1
    last_change = joint_changes[-1] if joint_changes else None

    # Early / late windows
    early_rounds = [r for r in avail_rounds if r <= 50]
    late_rounds = [r for r in avail_rounds if r >= 151]
    if not early_rounds:
        early_rounds = avail_rounds[: min(50, len(avail_rounds))]
    if not late_rounds:
        late_rounds = avail_rounds[-min(50, len(avail_rounds)):]

    def unique_late(rs):
        return mean([len(set(masks[c][r] for r in rs if r in masks[c])) for c in client_ids])

    def change_rate_in(rs):
        if len(rs) < 2:
            return None
        rs_idx = [r for r in avail_rounds if r in set(rs)]
        ch = sum(1 for i in range(1, len(rs_idx)) if joints[rs_idx[i]] != joints[rs_idx[i - 1]])
        return ch / (len(rs_idx) - 1)

    # Swap size metrics
    symdiff_all = []
    symdiff_changed = []
    single_swaps = 0
    changed_trans = 0
    for c in client_ids:
        for i, r in enumerate(avail_rounds[1:], 1):
            prev = masks[c][avail_rounds[i - 1]]
            cur = masks[c][r]
            d = len(prev.symmetric_difference(cur))
            symdiff_all.append(d)
            if d > 0:
                symdiff_changed.append(d)
                changed_trans += 1
                if d == 2:
                    single_swaps += 1

    # Transition/re-entry statistics
    sel_then_sel = sel_then_unsel = unsel_then_unsel = unsel_then_sel = 0
    reentry_hits = reentry_total = 0
    for c in client_ids:
        for r in avail_rounds:
            s = masks[c][r]
            # Selection shares counts
        for i in range(1, len(avail_rounds)):
            r_prev, r = avail_rounds[i - 1], avail_rounds[i]
            prev, cur = masks[c][r_prev], masks[c][r]
            for k in range(n_modules):
                p, q = k in prev, k in cur
                if p and q:
                    sel_then_sel += 1
                elif p and not q:
                    sel_then_unsel += 1
                    # dropped at r; re-entry within next 10 rounds after r (incl. r? no)
                    reentry_total += 1
                    future = avail_rounds[i + 1: i + 11]
                    if any(k in masks[c][fr] for fr in future):
                        reentry_hits += 1
                elif not p and not q:
                    unsel_then_unsel += 1
                else:
                    unsel_then_sel += 1
    persistence = sel_then_sel / max(1, sel_then_sel + sel_then_unsel)
    drop_rate = sel_then_unsel / max(1, sel_then_sel + sel_then_unsel)
    reentry_rate_10 = reentry_hits / max(1, reentry_total)

    # Module shares and entropy
    counts = [0] * n_modules
    counts_early = [0] * n_modules
    counts_late = [0] * n_modules
    for c in client_ids:
        for r in avail_rounds:
            for k in masks[c][r]:
                if 0 <= k < n_modules:
                    counts[k] += 1
    for c in client_ids:
        for r in early_rounds:
            for k in masks[c][r]:
                if 0 <= k < n_modules:
                    counts_early[k] += 1
        for r in late_rounds:
            for k in masks[c][r]:
                if 0 <= k < n_modules:
                    counts_late[k] += 1
    total_picks = sum(counts)
    shares = [c / total_picks if total_picks else 0.0 for c in counts]
    top1_share = max(shares) if shares else None
    top3_share = sum(sorted(shares, reverse=True)[:3]) if shares else None
    entropy_all = normalized_entropy(counts, n_modules)
    entropy_early = normalized_entropy(counts_early, n_modules)
    entropy_late = normalized_entropy(counts_late, n_modules)
    top1_early = max(counts_early) / max(1, sum(counts_early))
    top1_late = max(counts_late) / max(1, sum(counts_late))
    share_cv = (
        statistics.pstdev(shares) / statistics.mean(shares)
        if shares and statistics.mean(shares) > 0 else None
    )
    never_selected_cm = sum(
        1 for c in client_ids for k in range(n_modules)
        if counts[k] == 0  # also count module not selected at all; client-specific below
    )
    # client-module never selected
    cm_counts = {(c, k): 0 for c in client_ids for k in range(n_modules)}
    for c in client_ids:
        for r in avail_rounds:
            for k in masks[c][r]:
                if (c, k) in cm_counts:
                    cm_counts[(c, k)] += 1
    never_selected_cm = sum(1 for v in cm_counts.values() if v == 0)

    share_by_type: Dict[str, float] = {}
    type_picks: Dict[str, int] = Counter()
    for k, cnt in enumerate(counts):
        typ = slot_types.get(k, "unknown")
        type_picks[typ] += cnt
    for typ, cnt in type_picks.items():
        share_by_type[typ] = cnt / total_picks if total_picks else 0.0

    # Score / logit / utility dynamics
    def phase_score(rs: Sequence[int]) -> Dict:
        rs_set = list(rs)
        delta_logit = []
        gaps = []
        boundary_margins = []
        logit_util_corrs = []
        abs_logits = []
        cross_sds = []
        util_max = []
        util_delta = []
        util_abs = []
        ranks_consec = []
        scorer_losses = []
        inactive_same = inactive_total = active_changed = active_total = 0
        for c in client_ids:
            prev_l = None
            for r in rs_set:
                if (c, r) not in logits:
                    continue
                lg = logits[(c, r)]
                vals = [lg.get(k, 0.0) for k in range(n_modules)]
                abs_logits.extend(abs(v) for v in vals)
                cross_sds.append(pstdev(vals) or 0.0)
                if prev_l is not None:
                    prev_vals = [prev_l.get(k, 0.0) for k in range(n_modules)]
                    delta_logit.extend(abs(a - b) for a, b in zip(vals, prev_vals))
                    sp = spearman(prev_vals, vals)
                    if sp is not None:
                        ranks_consec.append(sp)
                prev_l = lg
                sel = masks[c][r]
                if 0 < len(sel) < n_modules:
                    gaps.append(
                        statistics.mean(lg.get(k, 0.0) for k in sel)
                        - statistics.mean(lg.get(k, 0.0) for k in range(n_modules) if k not in sel)
                    )
                    boundary_margins.append(
                        min(lg.get(k, 0.0) for k in sel)
                        - max(lg.get(k, 0.0) for k in range(n_modules) if k not in sel)
                    )
                if (c, r) in utilities:
                    ut = utilities[(c, r)]
                    if ut:
                        util_max.append(max(ut.values()))
                        util_abs.extend(abs(v) for v in ut.values())
                        if len(ut) == n_modules:
                            corr = spearman(
                                [lg.get(k, 0.0) for k in range(n_modules)],
                                [ut.get(k, 0.0) for k in range(n_modules)],
                            )
                            if corr is not None:
                                logit_util_corrs.append(corr)
                    if (c, r - 1) in utilities and rs_set.index(r) > 0:
                        prev_ut = utilities[(c, r - 1)]
                        for k in range(n_modules):
                            if k not in ut or k not in prev_ut:
                                continue
                            same = abs(ut[k] - prev_ut[k]) < 1e-9
                            if k in masks[c][r]:
                                active_total += 1
                                active_changed += (not same)
                            else:
                                inactive_total += 1
                                inactive_same += same
                        util_delta.extend(abs(ut.get(k, 0.0) - prev_ut.get(k, 0.0)) for k in range(n_modules))
                if (c, r) in scorer_loss:
                    scorer_losses.append(scorer_loss[(c, r)])
        return {
            "delta_logit": mean(delta_logit),
            "sel_unsel_gap": mean(gaps),
            "boundary_logit_margin": mean(boundary_margins),
            "logit_utility_spearman": mean(logit_util_corrs),
            "abs_logit": mean(abs_logits),
            "cross_sd": mean(cross_sds),
            "utility_max": mean(util_max),
            "delta_utility": mean(util_delta),
            "abs_utility": mean(util_abs),
            "rank_spearman_consecutive": mean(ranks_consec),
            "scorer_loss": mean(scorer_losses),
            "inactive_utility_frozen_rate": (
                inactive_same / inactive_total if inactive_total else None
            ),
            "active_utility_change_rate": (
                active_changed / active_total if active_total else None
            ),
        }

    early = phase_score(early_rounds)
    late = phase_score(late_rounds)

    # early-vs-late module mean logits / utilities and rank correlation
    mod_logit_early, mod_logit_late = [], []
    mod_util_early, mod_util_late = [], []
    for k in range(n_modules):
        le = [logits[(c, r)][k] for c in client_ids for r in early_rounds if (c, r) in logits and k in logits[(c, r)]]
        ll = [logits[(c, r)][k] for c in client_ids for r in late_rounds if (c, r) in logits and k in logits[(c, r)]]
        ue = [utilities[(c, r)][k] for c in client_ids for r in early_rounds if (c, r) in utilities and k in utilities[(c, r)]]
        ul = [utilities[(c, r)][k] for c in client_ids for r in late_rounds if (c, r) in utilities and k in utilities[(c, r)]]
        mod_logit_early.append(mean(le))
        mod_logit_late.append(mean(ll))
        mod_util_early.append(mean(ue))
        mod_util_late.append(mean(ul))
    rank_early_late = []
    for c in client_ids:
        le = [mean([logits[(c, r)][k] for r in early_rounds if (c, r) in logits and k in logits[(c, r)]]) for k in range(n_modules)]
        ll = [mean([logits[(c, r)][k] for r in late_rounds if (c, r) in logits and k in logits[(c, r)]]) for k in range(n_modules)]
        sp = spearman([x if x is not None else 0.0 for x in le], [x if x is not None else 0.0 for x in ll])
        if sp is not None:
            rank_early_late.append(sp)

    perf = read_performance(run_dir)

    return {
        "group": group,
        "dataset": cfg.get("dataset"),
        "dist_measure": cfg.get("dist_measure"),
        "budget_pct": int(re.search(r"budget(\d+)", rel).group(1)) if re.search(r"budget(\d+)", rel) else None,
        "alpha": cfg.get("dirichlet_alpha"),
        "seed": cfg.get("seed"),
        "noisy": noisy,
        "noise_scale": noise_scale if noisy else 0.0,
        "rounds": cfg.get("rounds"),
        "rel_log": rel,
        "n_clients": len(client_ids),
        "n_modules": n_modules,
        "module_types": slot_types,
        "selection": {
            "kept_mean": kept_mean,
            "kept_min": min(kept) if kept else None,
            "kept_max": max(kept) if kept else None,
            "adj_change_rate_all": adj_change_rate_all,
            "adj_change_rate_per_client_mean": mean(per_client_change_rates),
            "joint_change_rate": len(joint_changes) / max(1, len(avail_rounds) - 1),
            "unique_masks_per_client_mean": mean(uniq_client),
            "unique_masks_per_client_min": min(uniq_client) if uniq_client else None,
            "unique_masks_per_client_max": max(uniq_client) if uniq_client else None,
            "unique_joint_masks": uniq_joint,
            "longest_freeze_client_mean": mean(longest_series),
            "longest_freeze_client_max": max(longest_series) if longest_series else None,
            "longest_freeze_joint": longest_joint,
            "last_change_round_joint": last_change,
            "unique_masks_early50_per_client": unique_late(early_rounds),
            "unique_masks_late50_per_client": unique_late(late_rounds),
            "joint_change_rate_early50": change_rate_in(early_rounds),
            "joint_change_rate_late50": change_rate_in(late_rounds),
            "swap_symdiff_mean_all": mean(symdiff_all),
            "swap_symdiff_mean_changed": mean(symdiff_changed),
            "single_swap_share_changed": single_swaps / max(1, changed_trans),
            "persistence_selected_to_selected": persistence,
            "drop_rate": drop_rate,
            "reentry_rate_within10": reentry_rate_10,
            "module_share_entropy_norm": entropy_all,
            "module_share_entropy_early50": entropy_early,
            "module_share_entropy_late50": entropy_late,
            "module_share_cv": share_cv,
            "top1_module_share": top1_share,
            "top3_module_share": top3_share,
            "top1_share_early50": top1_early,
            "top1_share_late50": top1_late,
            "never_selected_client_modules": never_selected_cm,
            "selection_counts_per_module": counts,
            "selection_counts_early50_per_module": counts_early,
            "selection_counts_late50_per_module": counts_late,
            "selection_share_per_module": shares,
            "share_by_dist_type": share_by_type,
        },
        "score": {
            "early": early,
            "late": late,
            "rank_spearman_early_vs_late": mean(rank_early_late),
            "module_mean_logit_early": mod_logit_early,
            "module_mean_logit_late": mod_logit_late,
            "module_mean_utility_early": mod_util_early,
            "module_mean_utility_late": mod_util_late,
            "logit_sd_early": early.get("cross_sd"),
            "logit_sd_late": late.get("cross_sd"),
        },
        "performance": perf,
    }


def main() -> None:
    roots = [
        BASE / "log" / "moe_knapsack_cosine_200r",
    ]
    allowed_datasets = {"Epilepsy", "Handwriting"}
    logs: List[Path] = []
    for root in roots:
        if root.exists():
            logs.extend(sorted(root.rglob("run.log")))
    results = []
    skipped = 0
    for p in logs:
        try:
            rec = analyze_run(p)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip-error] {p}: {exc}")
            skipped += 1
            continue
        if rec is not None and rec.get("dataset") in allowed_datasets:
            results.append(rec)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    groups = Counter(r["group"] for r in results)
    print(f"wrote {len(results)} runs -> {OUT_JSON}")
    print("groups:", dict(sorted(groups.items())))
    print("skipped:", skipped)


if __name__ == "__main__":
    main()
