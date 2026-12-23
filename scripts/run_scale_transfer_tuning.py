#!/usr/bin/env python3
"""Staged tuning for the generic per-scale ScaleCL transfer loss.

The tuner is resumable and separates three concerns:

1. Baseline jobs are cached once per dataset/protocol/method.
2. Candidate search uses representative baseline methods first, then refines
   the best candidates with per-scale weighting profiles.
3. The selected configuration is validated with the full paired protocol and
   written into the main ``result/scale_loss_transfer_all`` experiment.

Selection favors broad effectiveness across baselines.  The default objective
uses complete pairs, net positive SVM methods (wins - losses), positive SVM
count, mean/min SVM deltas, then FT5/FT1 deltas.  Datasets can opt into a
1%-FT-first objective (used for HAR) so low-label transfer is optimized before
full-label SVM accuracy is used as a robustness check.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
PY = "/opt/conda/envs/fedcsl/bin/python"
TUNE_ROOT = ROOT / "result" / "scale_transfer_tuning"
MAIN_OUT = ROOT / "result" / "scale_loss_transfer_all"
MAIN_STATUS = MAIN_OUT / "status.jsonl"

SCRIPTS_DIR = str(ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_scale_loss_transfer as runner  # noqa: E402


SCALE_METHODS = list(runner.DEFAULT_METHODS)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


@dataclass(frozen=True)
class Protocol:
    k: int
    batch_size: int
    client_workers: int
    num_rounds: int
    eval_last_n: int
    ft_ratios: str
    ft_seeds: int
    ft_val_split: float
    alpha: float = 0.1
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Candidate:
    slug: str
    weight: float
    temperature: float
    symmetric: bool = False
    scale_weights: tuple[float, ...] | None = None
    reduction: str = "mean"
    normalize_full: bool = True
    replace_existing: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "weight": float(self.weight),
            "temperature": float(self.temperature),
            "symmetric": bool(self.symmetric),
            "scale_weights": (
                None
                if self.scale_weights is None
                else [float(value) for value in self.scale_weights]
            ),
            "reduction": str(self.reduction),
            "normalize_full": bool(self.normalize_full),
            "replace_existing": bool(self.replace_existing),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], slug: str | None = None) -> "Candidate":
        raw_weights = data.get("scale_weights")
        weights = None if raw_weights is None else tuple(float(v) for v in raw_weights)
        return cls(
            slug=str(slug or data.get("slug") or "candidate"),
            weight=float(data.get("weight", 0.2)),
            temperature=float(data.get("temperature", 0.1)),
            symmetric=bool(data.get("symmetric", False)),
            scale_weights=weights,
            reduction=str(data.get("reduction", "mean")),
            normalize_full=bool(data.get("normalize_full", True)),
            replace_existing=bool(data.get("replace_existing", True)),
        )


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    full: Protocol
    screen: Protocol
    screen_methods: tuple[str, ...]
    coarse_candidates: tuple[Candidate, ...]
    refine_profiles: bool = True
    refine_sym_flip: bool = False
    refine_weight_neighbors: bool = False
    refine_temperature_neighbors: bool = False
    refine_coexist_flip: bool = False
    rank_mode: str = "svm"


def _scale_profile(kind: str, num_scales: int = 8) -> tuple[float, ...]:
    if num_scales <= 1:
        return (1.0,) * max(1, num_scales)
    values = [
        round(0.4 + (1.4 * idx) / max(1, num_scales - 1), 4)
        for idx in range(num_scales)
    ]
    if kind == "long_focus":
        return tuple(values)
    if kind == "short_focus":
        return tuple(reversed(values))
    raise ValueError(f"unknown scale profile: {kind}")


def _coarse_candidates() -> tuple[Candidate, ...]:
    return (
        Candidate("default_w020_t010", 0.2, 0.1, False),
        Candidate("w010_t010", 0.1, 0.1, False),
        Candidate("w005_t010", 0.05, 0.1, False),
        Candidate("w010_t020", 0.1, 0.2, False),
        Candidate("w020_t020", 0.2, 0.2, False),
        Candidate("w010_t010_sym", 0.1, 0.1, True),
    )


def _spec_for_dataset(dataset: str) -> DatasetSpec:
    epilepsy_full = Protocol(
        k=10,
        batch_size=32,
        client_workers=1,
        num_rounds=20,
        eval_last_n=10,
        ft_ratios="0.01,0.05",
        ft_seeds=3,
        ft_val_split=0.2,
    )
    if dataset == "Epilepsy":
        return DatasetSpec(
            name="Epilepsy",
            full=epilepsy_full,
            screen=epilepsy_full,
            screen_methods=("fedavg", "fedbyol", "fedcsl", "scaffold", "moon"),
            coarse_candidates=_coarse_candidates(),
            refine_profiles=True,
            refine_sym_flip=True,
            refine_weight_neighbors=True,
        )
    if dataset == "FaceDetection":
        full = Protocol(
            k=50,
            batch_size=16,
            client_workers=2,
            num_rounds=20,
            eval_last_n=10,
            ft_ratios="0.01,0.05",
            ft_seeds=3,
            ft_val_split=0.2,
        )
        screen = Protocol(
            k=50,
            batch_size=16,
            client_workers=2,
            num_rounds=6,
            eval_last_n=1,
            ft_ratios="0.01,0.05",
            ft_seeds=1,
            ft_val_split=0.2,
        )
        return DatasetSpec(
            name="FaceDetection",
            full=full,
            screen=screen,
            screen_methods=("fedavg", "fedbyol", "scaffold"),
            coarse_candidates=_coarse_candidates(),
            refine_profiles=True,
            refine_sym_flip=False,
            refine_weight_neighbors=False,
        )
    if dataset == "HAR":
        full = Protocol(
            k=10,
            batch_size=32,
            client_workers=2,
            num_rounds=20,
            eval_last_n=10,
            ft_ratios="0.01,0.05",
            ft_seeds=3,
            ft_val_split=0.2,
            alpha=0.1,
            seed=42,
        )
        screen = Protocol(
            k=10,
            batch_size=32,
            client_workers=2,
            num_rounds=10,
            eval_last_n=1,
            ft_ratios="0.01,0.05",
            ft_seeds=3,
            ft_val_split=0.2,
            alpha=0.1,
            seed=42,
        )
        return DatasetSpec(
            name="HAR",
            full=full,
            screen=screen,
            screen_methods=("fedavg",),
            coarse_candidates=(
                Candidate("w002_t010", 0.02, 0.1, False),
                Candidate("w005_t010", 0.05, 0.1, False),
                Candidate("w010_t010", 0.1, 0.1, False),
                Candidate("w020_t010", 0.2, 0.1, False),
                Candidate("w010_t020", 0.1, 0.2, False),
                Candidate("w010_t010_sym", 0.1, 0.1, True),
                Candidate(
                    "w010_t010_long_focus",
                    0.1,
                    0.1,
                    False,
                    scale_weights=_scale_profile("long_focus"),
                ),
                Candidate(
                    "w010_t010_short_focus",
                    0.1,
                    0.1,
                    False,
                    scale_weights=_scale_profile("short_focus"),
                ),
            ),
            refine_profiles=True,
            refine_sym_flip=True,
            refine_weight_neighbors=True,
            refine_coexist_flip=False,
            rank_mode="ft1",
        )
    raise SystemExit(f"no tuning profile configured for dataset {dataset!r}")


def _paths_for(root: Path) -> dict[str, Path]:
    paths = runner._paths(root)
    runner._ensure_dirs(paths)
    return paths


def _candidate_paths(dataset: str, slug: str) -> dict[str, Path]:
    root = TUNE_ROOT / dataset / "candidates" / runner._sanitize(slug)
    return _paths_for(root)


def _screen_baseline_paths(spec: DatasetSpec) -> tuple[dict[str, Path], str]:
    if spec.screen == spec.full:
        return _paths_for(MAIN_OUT), "main"
    return _paths_for(TUNE_ROOT / spec.name / "baseline_screen"), "screen"


def _load_records(status_path: Path) -> list[dict[str, Any]]:
    if not status_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _float_equal(left: Any, right: Any, tol: float = 1e-9) -> bool:
    if left is None or right is None:
        return left is right
    return abs(float(left) - float(right)) <= tol


def _int_field(record: dict[str, Any], key: str, default: int) -> int:
    value = record.get(key, default)
    return int(default if value is None else value)


def _float_field(record: dict[str, Any], key: str, default: float) -> float:
    value = record.get(key, default)
    return float(default if value is None else value)


def _record_matches_protocol(
    record: dict[str, Any],
    *,
    dataset: str,
    method: str,
    variant: str,
    protocol: Protocol,
) -> bool:
    if record.get("dataset") != dataset:
        return False
    if record.get("method") != method or record.get("variant") != variant:
        return False
    if _int_field(record, "k", -1) != int(protocol.k):
        return False
    if _int_field(record, "rounds", -1) != int(protocol.num_rounds):
        return False
    if _int_field(record, "seed", -1) != int(protocol.seed):
        return False
    if not _float_equal(_float_field(record, "alpha", protocol.alpha), protocol.alpha):
        return False
    if _int_field(record, "batch_size", protocol.batch_size) != int(protocol.batch_size):
        return False
    if _int_field(record, "eval_last_n", protocol.eval_last_n) != int(protocol.eval_last_n):
        return False
    if "ft_ratios" in record and record.get("ft_ratios") is not None:
        if str(record.get("ft_ratios")) != str(protocol.ft_ratios):
            return False
    if _int_field(record, "ft_seeds", protocol.ft_seeds) != int(protocol.ft_seeds):
        return False
    if not _float_equal(
        _float_field(record, "ft_val_split", protocol.ft_val_split), protocol.ft_val_split
    ):
        return False
    return True


def _latest_matching(
    paths: dict[str, Path],
    *,
    dataset: str,
    method: str,
    variant: str,
    protocol: Protocol,
    candidate: Candidate | None = None,
    require_ok: bool = True,
) -> dict[str, Any] | None:
    records = _load_records(paths["status"])
    for record in reversed(records):
        if require_ok and record.get("status") != "ok":
            continue
        if not _record_matches_protocol(
            record,
            dataset=dataset,
            method=method,
            variant=variant,
            protocol=protocol,
        ):
            continue
        if variant == "scalecl" and candidate is not None:
            if not runner._transfer_params_match(
                record,
                weight=candidate.weight,
                reduction=candidate.reduction,
                temperature=candidate.temperature,
                normalize_full=candidate.normalize_full,
                scale_weights=(
                    None
                    if candidate.scale_weights is None
                    else [float(v) for v in candidate.scale_weights]
                ),
                symmetric=candidate.symmetric,
                replace_existing=candidate.replace_existing,
            ):
                continue
        return record
    return None


def _execute_job(
    *,
    paths: dict[str, Path],
    dataset: str,
    method: str,
    variant: str,
    protocol: Protocol,
    candidate: Candidate | None,
    tag: str = "",
) -> dict[str, Any]:
    transfer = candidate or Candidate("baseline", 0.2, 0.1, False)
    previous = _latest_matching(
        paths,
        dataset=dataset,
        method=method,
        variant=variant,
        protocol=protocol,
        candidate=transfer if variant == "scalecl" else None,
        require_ok=True,
    )
    if previous is not None:
        log(f"SKIP ok {dataset}/{method}/{variant} ({previous.get('pretrain_log')})")
        return previous

    label = f"{dataset}/{method}/{variant}"
    if candidate is not None:
        label += f" candidate={candidate.slug}"
    log(f"START {label} K={protocol.k} R={protocol.num_rounds} eval_last={protocol.eval_last_n} ft_seeds={protocol.ft_seeds}")
    started = time.time()
    try:
        record = runner._run_job(
            paths=paths,
            dataset=dataset,
            method=method,
            variant=variant,
            num_clients=protocol.k,
            num_rounds=protocol.num_rounds,
            seed=protocol.seed,
            alpha=protocol.alpha,
            batch_size=protocol.batch_size,
            eval_last_n=protocol.eval_last_n,
            ft_ratios=protocol.ft_ratios,
            ft_seeds=protocol.ft_seeds,
            ft_val_split=protocol.ft_val_split,
            client_workers=protocol.client_workers,
            transfer_weight=transfer.weight,
            transfer_reduction=transfer.reduction,
            transfer_temperature=transfer.temperature,
            transfer_normalize_full=transfer.normalize_full,
            transfer_scale_weights=(
                None
                if transfer.scale_weights is None
                else [float(v) for v in transfer.scale_weights]
            ),
            transfer_symmetric=transfer.symmetric,
            transfer_replace_existing=transfer.replace_existing,
            tag=tag,
        )
    except Exception as exc:
        record = {
            "ts": now(),
            "dataset": dataset,
            "method": method,
            "variant": variant,
            "k": int(protocol.k),
            "rounds": int(protocol.num_rounds),
            "seed": int(protocol.seed),
            "alpha": float(protocol.alpha),
            "batch_size": int(protocol.batch_size),
            "eval_last_n": int(protocol.eval_last_n),
            "ft_ratios": str(protocol.ft_ratios),
            "ft_seeds": int(protocol.ft_seeds),
            "ft_val_split": float(protocol.ft_val_split),
            "status": "fail",
            "error": f"{type(exc).__name__}:{exc}",
        }
    runner._append_status(paths["status"], record)
    log(
        f"END {label} status={record.get('status')} "
        f"svm={record.get('svm_last10')} ft1={record.get('ft1p_mean')} ft5={record.get('ft5p_mean')} "
        f"wall={time.time() - started:.1f}s error={record.get('error')}"
    )
    return record


def _ensure_jobs(
    *,
    paths: dict[str, Path],
    dataset: str,
    protocol: Protocol,
    variant: str,
    methods: Iterable[str],
    candidate: Candidate | None = None,
    tag: str = "",
    passes: int = 2,
) -> None:
    method_list = list(methods)
    for pass_no in range(1, passes + 1):
        pending: list[str] = []
        for method in method_list:
            transfer = candidate if variant == "scalecl" else None
            if _latest_matching(
                paths,
                dataset=dataset,
                method=method,
                variant=variant,
                protocol=protocol,
                candidate=transfer,
                require_ok=True,
            ) is None:
                pending.append(method)
        if not pending:
            return
        log(
            f"{dataset}/{variant} pass {pass_no}/{passes}: "
            f"{len(pending)} pending method(s): {', '.join(pending)}"
        )
        for method in pending:
            _execute_job(
                paths=paths,
                dataset=dataset,
                method=method,
                variant=variant,
                protocol=protocol,
                candidate=candidate,
                tag=tag,
            )


def _load_selected_candidate(dataset: str) -> list[Candidate]:
    path = TUNE_ROOT / dataset / "selected.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = payload.get("candidate") or {}
        if not data:
            return []
        prefix = f"{dataset.lower()}_best"
        candidate = Candidate.from_dict(data, slug=f"{prefix}_{data.get('slug', 'cfg')}")
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        log(f"WARNING: failed to load {dataset} selected candidate: {exc}")
        return []
    return [candidate]


def _candidate_key(candidate: Candidate) -> tuple[Any, ...]:
    weights = (
        None
        if candidate.scale_weights is None
        else tuple(round(float(v), 6) for v in candidate.scale_weights)
    )
    return (
        round(float(candidate.weight), 6),
        round(float(candidate.temperature), 6),
        bool(candidate.symmetric),
        weights,
        str(candidate.reduction),
        bool(candidate.normalize_full),
        bool(candidate.replace_existing),
    )


def _dedupe_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    out: list[Candidate] = []
    seen: set[tuple[Any, ...]] = set()
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _score_candidate(
    candidate: Candidate,
    *,
    dataset: str,
    protocol: Protocol,
    methods: Iterable[str],
    baseline_paths: dict[str, Path],
    candidate_paths: dict[str, Path],
) -> dict[str, Any]:
    method_list = list(methods)
    per_method: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    svm_deltas: list[float] = []
    ft1_deltas: list[float] = []
    ft5_deltas: list[float] = []

    for method in method_list:
        baseline = _latest_matching(
            baseline_paths,
            dataset=dataset,
            method=method,
            variant="baseline",
            protocol=protocol,
        )
        scalecl = _latest_matching(
            candidate_paths,
            dataset=dataset,
            method=method,
            variant="scalecl",
            protocol=protocol,
            candidate=candidate,
        )
        if baseline is None or scalecl is None:
            missing.append(method)
            continue
        delta_svm = runner._delta(scalecl.get("svm_last10"), baseline.get("svm_last10"))
        delta_ft1 = runner._delta(scalecl.get("ft1p_mean"), baseline.get("ft1p_mean"))
        delta_ft5 = runner._delta(scalecl.get("ft5p_mean"), baseline.get("ft5p_mean"))
        per_method[method] = {
            "baseline": {
                "svm_last10": baseline.get("svm_last10"),
                "ft1p_mean": baseline.get("ft1p_mean"),
                "ft5p_mean": baseline.get("ft5p_mean"),
            },
            "scalecl": {
                "svm_last10": scalecl.get("svm_last10"),
                "ft1p_mean": scalecl.get("ft1p_mean"),
                "ft5p_mean": scalecl.get("ft5p_mean"),
            },
            "delta": {
                "svm_last10": delta_svm,
                "ft1p_mean": delta_ft1,
                "ft5p_mean": delta_ft5,
            },
        }
        if delta_svm is not None:
            svm_deltas.append(float(delta_svm))
        if delta_ft1 is not None:
            ft1_deltas.append(float(delta_ft1))
        if delta_ft5 is not None:
            ft5_deltas.append(float(delta_ft5))

    wins = sum(1 for value in svm_deltas if value > 1e-9)
    losses = sum(1 for value in svm_deltas if value < -1e-9)
    ft1_wins = sum(1 for value in ft1_deltas if value > 1e-9)
    ft1_losses = sum(1 for value in ft1_deltas if value < -1e-9)
    ft1_regressions = sum(1 for value in ft1_deltas if value < -0.005)
    ft5_regressions = sum(1 for value in ft5_deltas if value < -0.005)
    mean_svm = _mean(svm_deltas)
    mean_ft1 = _mean(ft1_deltas)
    mean_ft5 = _mean(ft5_deltas)
    min_svm = round(min(svm_deltas), 6) if svm_deltas else None
    min_ft1 = round(min(ft1_deltas), 6) if ft1_deltas else None
    min_ft5 = round(min(ft5_deltas), 6) if ft5_deltas else None
    return {
        "candidate": candidate.to_dict(),
        "candidate_slug": candidate.slug,
        "protocol": protocol.to_dict(),
        "methods": method_list,
        "complete": len(method_list) - len(missing),
        "expected": len(method_list),
        "missing_methods": missing,
        "wins_svm": wins,
        "losses_svm": losses,
        "net_wins_svm": wins - losses,
        "wins_ft1": ft1_wins,
        "losses_ft1": ft1_losses,
        "net_wins_ft1": ft1_wins - ft1_losses,
        "ft1_regressions": ft1_regressions,
        "ft5_regressions": ft5_regressions,
        "mean_delta_svm": mean_svm,
        "min_delta_svm": min_svm,
        "mean_delta_ft1": mean_ft1,
        "mean_delta_ft5": mean_ft5,
        "min_delta_ft1": min_ft1,
        "min_delta_ft5": min_ft5,
        "per_method": per_method,
    }


def _selection_metric_text(rank_mode: str) -> str:
    if rank_mode == "ft1":
        return (
            "complete, net FT1 wins, positive FT1 wins, fewer FT1 regressions, "
            "mean ΔFT1, min ΔFT1, mean ΔSVM, min ΔSVM, mean ΔFT5"
        )
    return (
        "complete, net SVM wins, positive SVM wins, mean ΔSVM, min ΔSVM, "
        "mean ΔFT5, mean ΔFT1"
    )


def _rank_metrics(metrics: dict[str, Any], rank_mode: str = "svm") -> tuple[Any, ...]:
    if rank_mode == "ft1":
        return (
            int(metrics.get("complete") or 0),
            int(metrics.get("net_wins_ft1") or 0),
            int(metrics.get("wins_ft1") or 0),
            -int(metrics.get("ft1_regressions") or 0),
            float(metrics.get("mean_delta_ft1") if metrics.get("mean_delta_ft1") is not None else -999.0),
            float(metrics.get("min_delta_ft1") if metrics.get("min_delta_ft1") is not None else -999.0),
            float(metrics.get("mean_delta_svm") if metrics.get("mean_delta_svm") is not None else -999.0),
            float(metrics.get("min_delta_svm") if metrics.get("min_delta_svm") is not None else -999.0),
            float(metrics.get("mean_delta_ft5") if metrics.get("mean_delta_ft5") is not None else -999.0),
        )
    return (
        int(metrics.get("complete") or 0),
        int(metrics.get("net_wins_svm") or 0),
        int(metrics.get("wins_svm") or 0),
        float(metrics.get("mean_delta_svm") if metrics.get("mean_delta_svm") is not None else -999.0),
        float(metrics.get("min_delta_svm") if metrics.get("min_delta_svm") is not None else -999.0),
        float(metrics.get("mean_delta_ft5") if metrics.get("mean_delta_ft5") is not None else -999.0),
        float(metrics.get("mean_delta_ft1") if metrics.get("mean_delta_ft1") is not None else -999.0),
    )


def _candidate_from_metrics(metrics: dict[str, Any]) -> Candidate:
    return Candidate.from_dict(metrics["candidate"], slug=metrics["candidate_slug"])


def _evaluate_candidates(
    *,
    spec: DatasetSpec,
    candidates: Iterable[Candidate],
    protocol: Protocol,
    baseline_paths: dict[str, Path],
    methods: Iterable[str],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        cpaths = _candidate_paths(spec.name, candidate.slug)
        metrics = _score_candidate(
            candidate,
            dataset=spec.name,
            protocol=protocol,
            methods=methods,
            baseline_paths=baseline_paths,
            candidate_paths=cpaths,
        )
        metrics["rank_key"] = list(_rank_metrics(metrics, spec.rank_mode))
        ranked.append(metrics)
    ranked.sort(key=lambda item: _rank_metrics(item, spec.rank_mode), reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked


def _fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "—"
    if signed:
        return f"{float(value):+.{digits}f}"
    return f"{float(value):.{digits}f}"


def _write_summary(
    *,
    spec: DatasetSpec,
    protocol: Protocol,
    methods: Iterable[str],
    ranked: list[dict[str, Any]],
    stage: str,
) -> None:
    out_dir = TUNE_ROOT / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": now(),
        "dataset": spec.name,
        "stage": stage,
        "protocol": protocol.to_dict(),
        "methods": list(methods),
        "selection_metric": _selection_metric_text(spec.rank_mode),
        "ranking": ranked,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"# ScaleCL transfer tuning — {spec.name}",
        "",
        f"- Updated: {payload['generated_at']}",
        f"- Stage: {stage}",
        f"- Protocol: K={protocol.k}, R={protocol.num_rounds}, eval_last={protocol.eval_last_n}, "
        f"FT seeds={protocol.ft_seeds}, α={protocol.alpha}, seed={protocol.seed}",
        f"- Screening methods: {', '.join(methods)}",
        f"- Ranking: {_selection_metric_text(spec.rank_mode)}",
        "",
        "| Rank | Candidate | Weight | Temp | Sym | Scale weights | Replace | FT1 W/L/Net | Mean ΔSVM | Min ΔSVM | Mean ΔFT1 | Min ΔFT1 | Mean ΔFT5 | Complete |",
        "|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in ranked:
        cand = item["candidate"]
        weights = "uniform" if cand.get("scale_weights") is None else ",".join(
            f"{float(v):g}" for v in cand["scale_weights"]
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("rank", "")),
                    cand.get("slug", ""),
                    f"{float(cand.get('weight', 0.0)):g}",
                    f"{float(cand.get('temperature', 0.0)):g}",
                    "yes" if cand.get("symmetric") else "no",
                    weights,
                    "yes" if cand.get("replace_existing", True) else "no",
                    f"{item.get('wins_ft1', 0)}/{item.get('losses_ft1', 0)}/{item.get('net_wins_ft1', 0)}",
                    _fmt(item.get("mean_delta_svm"), signed=True),
                    _fmt(item.get("min_delta_svm"), signed=True),
                    _fmt(item.get("mean_delta_ft1"), signed=True),
                    _fmt(item.get("min_delta_ft1"), signed=True),
                    _fmt(item.get("mean_delta_ft5"), signed=True),
                    f"{item.get('complete', 0)}/{item.get('expected', 0)}",
                ]
            )
            + " |"
        )

    top_items = ranked[:3]
    if top_items:
        lines.extend(
            [
                "",
                "## Per-method deltas (top candidates)",
                "",
                "| Candidate | Method | ΔSVM | ΔFT1 | ΔFT5 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for item in top_items:
            for method, pair in item.get("per_method", {}).items():
                delta = pair.get("delta") or {}
                lines.append(
                    f"| {item['candidate_slug']} | {method} | "
                    f"{_fmt(delta.get('svm_last10'), signed=True)} | "
                    f"{_fmt(delta.get('ft1p_mean'), signed=True)} | "
                    f"{_fmt(delta.get('ft5p_mean'), signed=True)} |"
                )
    lines.append("")
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    log(f"wrote {out_dir / 'summary.md'}")


def _write_selected(
    *,
    spec: DatasetSpec,
    candidate: Candidate,
    metrics: dict[str, Any],
    protocol: Protocol,
    methods: Iterable[str],
) -> Path:
    out_dir = TUNE_ROOT / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "selected_at": now(),
        "dataset": spec.name,
        "candidate": candidate.to_dict(),
        "selection_metrics": metrics,
        "screen_protocol": protocol.to_dict(),
        "full_protocol": spec.full.to_dict(),
        "screen_methods": list(methods),
        "selection_metric": _selection_metric_text(spec.rank_mode),
    }
    path = out_dir / "selected.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        f"# Selected ScaleCL transfer config — {spec.name}",
        "",
        f"- Selected: {payload['selected_at']}",
        f"- Candidate: `{candidate.slug}`",
        f"- weight={candidate.weight}, temperature={candidate.temperature}, "
        f"symmetric={str(candidate.symmetric).lower()}, reduction={candidate.reduction}, "
        f"normalize_full={str(candidate.normalize_full).lower()}, "
        f"replace_existing={str(candidate.replace_existing).lower()}",
        f"- scale_weights={candidate.to_dict()['scale_weights']}",
        f"- Screen complete: {metrics.get('complete')}/{metrics.get('expected')}",
        f"- SVM wins/losses/net: {metrics.get('wins_svm')}/{metrics.get('losses_svm')}/{metrics.get('net_wins_svm')}",
        f"- FT1 wins/losses/net: {metrics.get('wins_ft1')}/{metrics.get('losses_ft1')}/{metrics.get('net_wins_ft1')}",
        f"- Mean ΔFT1={_fmt(metrics.get('mean_delta_ft1'), signed=True)}, "
        f"min ΔFT1={_fmt(metrics.get('min_delta_ft1'), signed=True)}",
        f"- Mean ΔSVM={_fmt(metrics.get('mean_delta_svm'), signed=True)}, "
        f"min ΔSVM={_fmt(metrics.get('min_delta_svm'), signed=True)}, "
        f"mean ΔFT5={_fmt(metrics.get('mean_delta_ft5'), signed=True)}, "
        f"mean ΔFT1={_fmt(metrics.get('mean_delta_ft1'), signed=True)}",
        "",
    ]
    (out_dir / "selected.md").write_text("\n".join(md), encoding="utf-8")
    log(f"selected {spec.name}: {candidate.slug} ({path})")
    return path


def _refine_candidates(
    *,
    spec: DatasetSpec,
    best: Candidate,
    existing: list[Candidate],
) -> list[Candidate]:
    proposals: list[Candidate] = []
    if spec.refine_profiles:
        if best.scale_weights is None:
            for kind in ("long_focus", "short_focus"):
                proposals.append(
                    replace(
                        best,
                        slug=f"{best.slug}_{kind}",
                        scale_weights=_scale_profile(kind),
                    )
                )
        else:
            proposals.append(
                replace(best, slug=f"{best.slug}_uniform", scale_weights=None)
            )
    if spec.refine_sym_flip:
        proposals.append(
            replace(best, slug=f"{best.slug}_symflip", symmetric=not best.symmetric)
        )
    if spec.refine_weight_neighbors:
        for factor, label in ((0.5, "whalf"), (2.0, "wdouble")):
            new_weight = round(best.weight * factor, 4)
            if 0.02 <= new_weight <= 0.5 and abs(new_weight - best.weight) > 1e-6:
                proposals.append(
                    replace(best, slug=f"{best.slug}_{label}", weight=new_weight)
                )
    if spec.refine_temperature_neighbors:
        for factor, label in ((0.5, "thalf"), (2.0, "tdouble")):
            new_temperature = round(best.temperature * factor, 4)
            if 0.02 <= new_temperature <= 1.0 and abs(new_temperature - best.temperature) > 1e-6:
                proposals.append(
                    replace(
                        best,
                        slug=f"{best.slug}_{label}",
                        temperature=new_temperature,
                    )
                )
    if spec.refine_coexist_flip:
        proposals.append(
            replace(
                best,
                slug=f"{best.slug}_coexist",
                replace_existing=not best.replace_existing,
            )
        )
    seen = {_candidate_key(c) for c in existing}
    out: list[Candidate] = []
    for candidate in proposals:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _run_screen_phase(spec: DatasetSpec) -> tuple[list[Candidate], list[dict[str, Any]], Protocol, dict[str, Path]]:
    baseline_paths, baseline_source = _screen_baseline_paths(spec)
    baseline_methods = SCALE_METHODS if spec.screen == spec.full else list(spec.screen_methods)
    log(
        f"===== {spec.name} screen baselines: source={baseline_source} "
        f"methods={','.join(baseline_methods)} ====="
    )
    _ensure_jobs(
        paths=baseline_paths,
        dataset=spec.name,
        protocol=spec.screen,
        variant="baseline",
        methods=baseline_methods,
    )

    candidates = list(spec.coarse_candidates)
    if spec.name == "FaceDetection":
        candidates.extend(_load_selected_candidate("Epilepsy"))
    candidates = _dedupe_candidates(candidates)

    log(f"===== {spec.name} coarse screen: {len(candidates)} candidates =====")
    for candidate in candidates:
        cpaths = _candidate_paths(spec.name, candidate.slug)
        _ensure_jobs(
            paths=cpaths,
            dataset=spec.name,
            protocol=spec.screen,
            variant="scalecl",
            methods=spec.screen_methods,
            candidate=candidate,
            tag=candidate.slug,
        )

    ranked = _evaluate_candidates(
        spec=spec,
        candidates=candidates,
        protocol=spec.screen,
        baseline_paths=baseline_paths,
        methods=spec.screen_methods,
    )
    _write_summary(
        spec=spec,
        protocol=spec.screen,
        methods=spec.screen_methods,
        ranked=ranked,
        stage="coarse_screen",
    )
    return candidates, ranked, spec.screen, baseline_paths


def _run_refine_phase(
    spec: DatasetSpec,
    candidates: list[Candidate],
    ranked: list[dict[str, Any]],
    baseline_paths: dict[str, Path],
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    if not ranked:
        return candidates, ranked
    best = _candidate_from_metrics(ranked[0])
    refinements = _refine_candidates(spec=spec, best=best, existing=candidates)
    if not refinements:
        return candidates, ranked
    log(
        f"===== {spec.name} refine: best={best.slug}; "
        f"new candidates={','.join(c.slug for c in refinements)} ====="
    )
    for candidate in refinements:
        cpaths = _candidate_paths(spec.name, candidate.slug)
        _ensure_jobs(
            paths=cpaths,
            dataset=spec.name,
            protocol=spec.screen,
            variant="scalecl",
            methods=spec.screen_methods,
            candidate=candidate,
            tag=candidate.slug,
        )
    all_candidates = _dedupe_candidates([*candidates, *refinements])
    all_ranked = _evaluate_candidates(
        spec=spec,
        candidates=all_candidates,
        protocol=spec.screen,
        baseline_paths=baseline_paths,
        methods=spec.screen_methods,
    )
    _write_summary(
        spec=spec,
        protocol=spec.screen,
        methods=spec.screen_methods,
        ranked=all_ranked,
        stage="refined",
    )
    return all_candidates, all_ranked


def _export_selected_screen_records(
    *,
    spec: DatasetSpec,
    candidate: Candidate,
) -> int:
    if spec.screen != spec.full:
        return 0
    main_paths = _paths_for(MAIN_OUT)
    candidate_paths = _candidate_paths(spec.name, candidate.slug)
    exported = 0
    for method in spec.screen_methods:
        existing = _latest_matching(
            main_paths,
            dataset=spec.name,
            method=method,
            variant="scalecl",
            protocol=spec.full,
            candidate=candidate,
        )
        if existing is not None:
            continue
        record = _latest_matching(
            candidate_paths,
            dataset=spec.name,
            method=method,
            variant="scalecl",
            protocol=spec.full,
            candidate=candidate,
        )
        if record is None:
            continue
        runner._append_status(main_paths["status"], record)
        exported += 1
    if exported:
        log(f"exported {exported} full-protocol {spec.name} screen records into {MAIN_STATUS}")
    return exported


def _full_main_command(spec: DatasetSpec, candidate: Candidate) -> list[str]:
    cmd = [
        PY,
        "-u",
        "scripts/run_scale_loss_transfer.py",
        "--dataset",
        spec.name,
        "--methods",
        ",".join(SCALE_METHODS),
        "--variants",
        "baseline,scalecl",
        "--num-clients",
        str(spec.full.k),
        "--num-rounds",
        str(spec.full.num_rounds),
        "--seed",
        str(spec.full.seed),
        "--dirichlet-alpha",
        str(spec.full.alpha),
        "--batch-size",
        str(spec.full.batch_size),
        "--eval-last-n-rounds",
        str(spec.full.eval_last_n),
        "--ft-ratios",
        str(spec.full.ft_ratios),
        "--ft-seeds",
        str(spec.full.ft_seeds),
        "--ft-val-split",
        str(spec.full.ft_val_split),
        "--client-workers",
        str(spec.full.client_workers),
        "--scale-transfer-weight",
        str(candidate.weight),
        "--scale-transfer-reduction",
        str(candidate.reduction),
        "--scale-transfer-temperature",
        str(candidate.temperature),
        "--out-dir",
        str(MAIN_OUT.relative_to(ROOT)),
        "--tag",
        f"tuned_{runner._sanitize(candidate.slug)}",
    ]
    if not candidate.normalize_full:
        cmd.append("--no-scale-transfer-normalize-full")
    if candidate.symmetric:
        cmd.append("--scale-transfer-symmetric")
    if candidate.scale_weights is None:
        cmd.extend(["--scale-transfer-scale-weights", "none"])
    else:
        cmd.extend(
            [
                "--scale-transfer-scale-weights",
                ",".join(f"{float(v):g}" for v in candidate.scale_weights),
            ]
        )
    if not candidate.replace_existing:
        cmd.append("--scale-transfer-coexist")
    return cmd


def _count_main_pairs(spec: DatasetSpec, candidate: Candidate) -> tuple[int, int]:
    paths = _paths_for(MAIN_OUT)
    ok = 0
    for method in SCALE_METHODS:
        for variant in ("baseline", "scalecl"):
            record = _latest_matching(
                paths,
                dataset=spec.name,
                method=method,
                variant=variant,
                protocol=spec.full,
                candidate=candidate if variant == "scalecl" else None,
            )
            if record is not None:
                ok += 1
    return ok, len(SCALE_METHODS) * 2


def _run_final_phase(spec: DatasetSpec, candidate: Candidate) -> int:
    log(
        f"===== {spec.name} full paired validation: candidate={candidate.slug} "
        f"K={spec.full.k} R={spec.full.num_rounds} eval_last={spec.full.eval_last_n} ====="
    )
    exported = _export_selected_screen_records(spec=spec, candidate=candidate)
    if exported:
        log(f"reused {exported} full-protocol screen record(s); remaining jobs will run")

    cmd = _full_main_command(spec, candidate)
    for attempt in range(1, 3):
        ok, total = _count_main_pairs(spec, candidate)
        if ok >= total:
            log(f"{spec.name} full paired validation already complete ({ok}/{total})")
            return 0
        log(f"RUN full paired pass {attempt}: {spec.name} ({ok}/{total} complete)")
        log("RUN " + " ".join(cmd))
        rc = subprocess.run(cmd, cwd=str(ROOT), check=False).returncode
        ok, total = _count_main_pairs(spec, candidate)
        log(f"END full paired pass {attempt} rc={rc} {spec.name}: {ok}/{total} complete")
        if ok >= total:
            return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["Epilepsy", "FaceDetection", "HAR"])
    parser.add_argument(
        "--stage",
        choices=["all", "screen", "refine", "final"],
        default="all",
    )
    args = parser.parse_args()

    spec = _spec_for_dataset(args.dataset)
    (TUNE_ROOT / spec.name).mkdir(parents=True, exist_ok=True)
    log(
        f"===== SCALE TRANSFER TUNING START dataset={spec.name} stage={args.stage} "
        f"screen_R={spec.screen.num_rounds} full_R={spec.full.num_rounds} ====="
    )

    candidates = list(spec.coarse_candidates)
    if spec.name == "FaceDetection":
        candidates.extend(_load_selected_candidate("Epilepsy"))
    candidates = _dedupe_candidates(candidates)
    ranked: list[dict[str, Any]] = []
    baseline_paths: dict[str, Path] = {}
    selected: Candidate | None = None

    if args.stage == "final":
        selected_candidates = _load_selected_candidate(spec.name)
        if selected_candidates:
            selected = selected_candidates[0]
            log(f"loaded selected candidate for final validation: {selected.slug}")

    if args.stage in {"all", "screen", "refine"}:
        candidates, ranked, _, baseline_paths = _run_screen_phase(spec)

    if args.stage in {"all", "refine"} and ranked:
        candidates, ranked = _run_refine_phase(spec, candidates, ranked, baseline_paths)

    if args.stage == "screen":
        log("===== SCREEN STAGE COMPLETE =====")
        return 0

    if selected is None:
        if not ranked:
            baseline_paths, _ = _screen_baseline_paths(spec)
            ranked = _evaluate_candidates(
                spec=spec,
                candidates=candidates,
                protocol=spec.screen,
                baseline_paths=baseline_paths,
                methods=spec.screen_methods,
            )
        complete_ranked = [item for item in ranked if item.get("complete", 0) > 0]
        if not complete_ranked:
            log("ERROR: no candidate has a comparable baseline/scalecl pair")
            return 1

        full_ranked = [
            item
            for item in complete_ranked
            if item.get("expected", 0) > 0
            and item.get("complete", 0) == item.get("expected")
        ]
        selected_metrics = (full_ranked or complete_ranked)[0]
        selected = _candidate_from_metrics(selected_metrics)
        _write_selected(
            spec=spec,
            candidate=selected,
            metrics=selected_metrics,
            protocol=spec.screen,
            methods=spec.screen_methods,
        )

    if args.stage == "refine":
        log("===== REFINE STAGE COMPLETE (selection written; final validation deferred) =====")
        return 0

    rc = _run_final_phase(spec, selected)
    if rc == 0:
        log(f"===== {spec.name} TUNING + FULL VALIDATION COMPLETE =====")
    else:
        log(f"ERROR: {spec.name} full paired validation incomplete")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
