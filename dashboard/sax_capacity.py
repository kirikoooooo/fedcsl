# -*- coding: utf-8 -*-
"""Dashboard SAX-spread capacity discovery (lightweight wrapper).

Reuses scripts/tools/discover_capacity.py scoring + decode_budget_capacity.
Caches motif discovery without ρ so prune-ratio changes are cheap to re-decode.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_DISC_PATH = PROJECT_ROOT / "scripts" / "tools" / "discover_capacity.py"
_LOCK = threading.Lock()
# base discovery (no rho) → decoded results keyed by rho
_BASE_CACHE: Dict[str, Dict[str, Any]] = {}
_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_discover():
    spec = importlib.util.spec_from_file_location("discover_capacity_dash", _DISC_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_fed_partition(dataset: str, k: int, alpha: float):
    """Return (X_fed, y_fed, T). Supports built-in + private_<id> uploads."""
    if dataset.startswith("private_"):
        try:
            from dashboard import private_data
        except ImportError:
            import private_data  # type: ignore

        return private_data.load_fed_partition(dataset, k, alpha)

    import dataset_utils

    if dataset == "HAR":
        _, _, _, _, X_fed, y_fed = dataset_utils.LoadDataset_HAR(k, dirchlet_alpha=alpha)
    elif dataset in ("Epilepsy", "Epilepsy-TSTCC"):
        _, _, _, _, X_fed, y_fed = dataset_utils.LoadDataset_Epilepsy(k, dirchlet_alpha=alpha)
    else:
        _, _, _, _, X_fed, y_fed = dataset_utils.LoadDataset_UEA(
            dataset, k, dirchlet_alpha=alpha
        )
    x0 = np.asarray(X_fed[0][0])
    T = int(x0.shape[-1])
    return X_fed, y_fed, T


def _base_key(
    dataset: str,
    k: int,
    alpha: float,
    max_capacity: int,
    windows_per_scale: int,
    seed: int,
) -> str:
    return hashlib.sha1(
        f"{dataset}|{k}|{alpha}|{max_capacity}|{windows_per_scale}|{seed}".encode()
    ).hexdigest()[:16]


def _run_base_discovery(
    dataset: str,
    k: int,
    alpha: float,
    max_capacity: int,
    windows_per_scale: int,
    seed: int,
    client_limit: Optional[int],
) -> Dict[str, Any]:
    key = _base_key(dataset, k, alpha, max_capacity, windows_per_scale, seed)
    with _LOCK:
        if key in _BASE_CACHE:
            return _BASE_CACHE[key]

    disc = _load_discover()
    rng = np.random.default_rng(seed)
    X_fed, _y_fed, T = _load_fed_partition(dataset, k, alpha)
    scale_pool = disc.build_scale_pool(T)
    R = len(scale_pool)
    n_clients = len(X_fed)
    if client_limit is not None:
        n_clients = min(n_clients, int(client_limit))

    raw_clients: List[Dict[str, Any]] = []
    for cid in range(n_clients):
        Xc = list(X_fed[cid])
        scale_results = {}
        for s in scale_pool:
            W = disc.extract_windows(Xc, s, windows_per_scale, rng)
            labels, _ = disc.cluster_scale(
                W, min_cluster_size=6, eps_percentile=10.0, rng=rng
            )
            if labels is None:
                scale_results[s] = []
            else:
                scale_results[s] = disc.score_clusters(W, labels)
        per_scale, joint = disc.build_distributions(
            scale_results, scale_pool, max_capacity
        )
        p_s = [float(per_scale[s]["p_s"]) for s in scale_pool]
        h_hat = [int(per_scale[s]["h_hat"]) for s in scale_pool]
        raw_clients.append(
            {
                "cid": int(cid),
                "n": int(len(Xc)),
                "p_s": p_s,
                "h_hat": h_hat,
                "per_scale": per_scale,
                "joint": joint.tolist(),
            }
        )

    base = {
        "key": key,
        "dataset": dataset,
        "k": k,
        "alpha": alpha,
        "T": int(T),
        "scale_lengths": [int(s) for s in scale_pool],
        "scale_pool": scale_pool,
        "max_capacity": max_capacity,
        "full_slots": int(R * max_capacity),
        "R": R,
        "raw_clients": raw_clients,
        "mean_p_s": [
            round(float(x), 4)
            for x in np.mean([c["p_s"] for c in raw_clients], axis=0).tolist()
        ],
    }
    with _LOCK:
        _BASE_CACHE[key] = base
        while len(_BASE_CACHE) > 4:
            _BASE_CACHE.pop(next(iter(_BASE_CACHE)))
    return base


def _decode_with_rho(base: Dict[str, Any], rho: float) -> Dict[str, Any]:
    rho = float(np.clip(rho, 0.0, 0.99))
    result_key = f"{base['key']}|{rho:.4f}"
    with _LOCK:
        if result_key in _RESULT_CACHE:
            return _RESULT_CACHE[result_key]

    disc = _load_discover()
    scale_pool = base["scale_pool"]
    max_capacity = base["max_capacity"]
    R = base["R"]

    clients: List[Dict[str, Any]] = []
    for raw in base["raw_clients"]:
        plan, pruned = disc.decode_budget_capacity(
            raw["per_scale"], scale_pool, max_capacity, rho
        )
        slots = [int(plan[s]) for s in scale_pool]
        clients.append(
            {
                "cid": raw["cid"],
                "n": raw["n"],
                "slots": slots,
                "total_slots": int(sum(slots)),
                "p_s": raw["p_s"],
                "h_hat": raw["h_hat"],
                "pruned_scales": [int(s) for s in pruned],
                "joint": raw["joint"],
            }
        )

    slot_mat = np.array([c["slots"] for c in clients], dtype=float)
    total_budget = int(np.ceil((1.0 - rho) * R * max_capacity))
    out = {
        "key": result_key,
        "base_key": base["key"],
        "dataset": base["dataset"],
        "k": base["k"],
        "alpha": base["alpha"],
        "rho": rho,
        "T": base["T"],
        "scale_lengths": base["scale_lengths"],
        "max_capacity": max_capacity,
        "total_budget": total_budget,
        "full_slots": base["full_slots"],
        "mean_slots": [round(float(x), 2) for x in slot_mat.mean(axis=0).tolist()],
        "mean_p_s": base["mean_p_s"],
        "clients": clients,
    }
    with _LOCK:
        _RESULT_CACHE[result_key] = out
        while len(_RESULT_CACHE) > 12:
            _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)))
    return out


def discover_sax(
    dataset: str,
    k: int = 10,
    alpha: float = 0.1,
    rho: float = 0.5,
    max_capacity: int = 40,
    windows_per_scale: int = 240,
    seed: int = 42,
    client_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run SAX motif discovery + SAX-spread budget decode."""
    k = max(2, min(int(k), 50))
    alpha = float(alpha)
    rho = float(np.clip(rho, 0.0, 0.99))
    max_capacity = max(4, min(int(max_capacity), 40))
    windows_per_scale = max(40, min(int(windows_per_scale), 800))

    base = _run_base_discovery(
        dataset, k, alpha, max_capacity, windows_per_scale, seed, client_limit
    )
    return _decode_with_rho(base, rho)


def rebudget_sax(base_key: str, rho: float) -> Dict[str, Any]:
    """Re-decode slot budgets for a cached discovery under a new ρ."""
    with _LOCK:
        base = _BASE_CACHE.get(base_key)
    if base is None:
        raise KeyError(f"discovery cache miss: {base_key}; run discover first")
    return _decode_with_rho(base, float(rho))
