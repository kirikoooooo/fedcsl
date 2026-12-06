"""Fixed-m, memory-agnostic global coverage planning for Spilter.

This planner is intentionally separate from ``_plan_unified_milp``.  It keeps
the NSV objective and the total number of selected scales unchanged, then
progressively tightens a memory-agnostic coverage envelope.  A strength of
zero reproduces local top-m exactly.  A strength of one requires every scale
to receive either ``floor(K*m/R)`` or ``ceil(K*m/R)`` clients.  Intermediate
strengths interpolate the envelope, so NSV remains the primary objective while
coverage influence increases continuously.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np


def _normalise_scores(scores: Sequence[float], num_scales: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64).ravel()
    if values.size < num_scales:
        padded = np.zeros(num_scales, dtype=np.float64)
        padded[: values.size] = values
        values = padded
    elif values.size > num_scales:
        values = values[:num_scales]
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _topm_plan(client_scores: Sequence[Sequence[float]], top_ms: Sequence[int]) -> List[List[int]]:
    num_scales = len(client_scores[0]) if client_scores else 0
    selected: List[List[int]] = []
    for scores, m in zip(client_scores, top_ms):
        values = _normalise_scores(scores, num_scales)
        if np.any(values > 0):
            order = np.lexsort((np.arange(num_scales), -values))
        else:
            order = np.arange(num_scales)
        selected.append(sorted(int(scale) for scale in order[:m]))
    return selected


def _coverage(selected: Sequence[Sequence[int]], num_scales: int) -> np.ndarray:
    counts = np.zeros(num_scales, dtype=np.int64)
    for scales in selected:
        for scale in scales:
            counts[int(scale)] += 1
    return counts


def plan_fixed_m_coverage_topm(
    client_scores: Sequence[Sequence[float]],
    top_m: Union[int, Sequence[int]],
    strength: float = 1.0,
) -> Tuple[List[List[int]], np.ndarray, dict]:
    """Select exactly ``m_c`` scales per client with adjustable coverage.

    The objective is the sum of the same per-client scores used by local top-m.
    ``strength`` interpolates the allowed coverage range from the range induced
    by local top-m (0) to ``[floor(Q/R), ceil(Q/R)]`` (1), where
    ``Q = sum_c m_c`` and ``R`` is the number of scales.  The planner has no
    memory or communication constraint.
    """
    num_clients = len(client_scores)
    num_scales = len(client_scores[0]) if num_clients else 0
    if num_clients == 0 or num_scales == 0:
        return [], np.zeros(num_scales, dtype=np.int64), {
            "before_coverage": np.zeros(num_scales, dtype=np.int64),
            "fixed_m": [],
            "total_selections": 0,
            "objective": 0.0,
        }

    if isinstance(top_m, (list, tuple)):
        top_ms = [max(1, min(int(m), num_scales)) for m in top_m]
        if len(top_ms) < num_clients:
            fill = top_ms[0] if top_ms else 1
            top_ms.extend([fill] * (num_clients - len(top_ms)))
        top_ms = top_ms[:num_clients]
    else:
        top_ms = [max(1, min(int(top_m), num_scales))] * num_clients

    scores = np.vstack([
        _normalise_scores(client_scores[client], num_scales)
        for client in range(num_clients)
    ])
    before_selected = _topm_plan(client_scores, top_ms)
    before_coverage = _coverage(before_selected, num_scales)

    total_selections = int(sum(top_ms))
    fair_lo = total_selections // num_scales
    fair_hi = (total_selections + num_scales - 1) // num_scales
    strength = float(np.clip(float(strength), 0.0, 1.0))
    if strength <= 1e-12:
        info = {
            "before_coverage": before_coverage,
            "fixed_m": top_ms,
            "total_selections": total_selections,
            "coverage_strength": 0.0,
            "coverage_bounds": (int(before_coverage.min()), int(before_coverage.max())),
            "fair_coverage_bounds": (fair_lo, fair_hi),
            "objective": float(sum(
                scores[client, scale]
                for client, scales in enumerate(before_selected)
                for scale in scales
            )),
            "local_objective": float(sum(
                scores[client, scale]
                for client, scales in enumerate(before_selected)
                for scale in scales
            )),
        }
        return before_selected, before_coverage, info

    local_lo = int(before_coverage.min())
    local_hi = int(before_coverage.max())
    coverage_lo = int(np.floor((1.0 - strength) * local_lo + strength * fair_lo))
    coverage_hi = int(np.ceil((1.0 - strength) * local_hi + strength * fair_hi))
    coverage_lo = max(0, min(coverage_lo, num_scales))
    coverage_hi = max(0, min(coverage_hi, num_scales))
    if total_selections < num_scales * coverage_lo or total_selections > num_scales * coverage_hi:
        raise ValueError("fixed-m coverage bounds are infeasible")
    if coverage_lo > coverage_hi:
        raise ValueError("fixed-m coverage lower bound exceeds upper bound")

    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise RuntimeError("coverage-topm requires scipy.optimize.milp") from exc

    num_variables = num_clients * num_scales
    objective = -scores.reshape(-1)
    rows: List[int] = []
    cols: List[int] = []
    values: List[float] = []
    constraint_lo: List[float] = []
    constraint_hi: List[float] = []

    row = 0
    for client in range(num_clients):
        for scale in range(num_scales):
            rows.append(row)
            cols.append(client * num_scales + scale)
            values.append(1.0)
        constraint_lo.append(float(top_ms[client]))
        constraint_hi.append(float(top_ms[client]))
        row += 1

    for scale in range(num_scales):
        for client in range(num_clients):
            rows.append(row)
            cols.append(client * num_scales + scale)
            values.append(1.0)
        constraint_lo.append(float(coverage_lo))
        constraint_hi.append(float(coverage_hi))
        row += 1

    matrix = coo_matrix((values, (rows, cols)), shape=(row, num_variables))
    result = milp(
        c=objective,
        integrality=np.ones(num_variables, dtype=np.uint8),
        bounds=Bounds(np.zeros(num_variables), np.ones(num_variables)),
        constraints=LinearConstraint(
            matrix,
            np.asarray(constraint_lo, dtype=np.float64),
            np.asarray(constraint_hi, dtype=np.float64),
        ),
        options={"time_limit": 10.0, "mip_rel_gap": 0.0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(
            f"coverage-topm MILP failed: status={result.status} message={result.message}"
        )

    assignment = result.x.reshape(num_clients, num_scales) > 0.5
    selected = [
        sorted(int(scale) for scale in np.flatnonzero(assignment[client]))
        for client in range(num_clients)
    ]
    after_coverage = _coverage(selected, num_scales)
    if any(len(scales) != top_ms[client] for client, scales in enumerate(selected)):
        raise RuntimeError("coverage-topm MILP violated per-client fixed-m constraints")
    if np.any(after_coverage < coverage_lo) or np.any(after_coverage > coverage_hi):
        raise RuntimeError("coverage-topm MILP violated global coverage constraints")

    info = {
        "before_coverage": before_coverage,
        "fixed_m": top_ms,
        "total_selections": total_selections,
        "coverage_strength": strength,
        "coverage_bounds": (coverage_lo, coverage_hi),
        "fair_coverage_bounds": (fair_lo, fair_hi),
        "objective": float(np.sum(scores[assignment])),
        "local_objective": float(sum(
            scores[client, scale]
            for client, scales in enumerate(before_selected)
            for scale in scales
        )),
    }
    return selected, after_coverage, info
