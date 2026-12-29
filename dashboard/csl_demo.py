# -*- coding: utf-8 -*-
"""CSL dashboard service layer.

This module keeps the CSL demo isolated from the legacy FedCSL_All pipeline.
It provides dataset/profile/checkpoint discovery, partition previews, live
training-log parsing, and MoE-weighted inference visualisation.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import pickle
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent
CSL_DIR = PROJECT_ROOT / "CSL"
CSL_DATA_DIR = CSL_DIR / "Multivariate_ts"
UEA_DATA_DIR = PROJECT_ROOT / "Multivariate_ts"
CSL_LOG_DIR = CSL_DIR / "log"
CACHE_DIR = DASHBOARD_DIR / ".csl_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_META_CACHE_FILE = CACHE_DIR / "datasets_meta.json"
_PARTITION_CACHE_MAX = 4

_LOCK = threading.RLock()
_DATA_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_ENCODER_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_PROBE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_PARTITION_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_CHECKPOINT_CACHE: Dict[str, Dict[str, Any]] = {}
_OFFICIAL_MEMORY_CACHE: "OrderedDict[str, Tuple[Tuple[int, int], Dict[str, Any]]]" = OrderedDict()
_CSL_MODULE_CACHE: Optional[SimpleNamespace] = None
_DATA_LOAD_LOCKS: Dict[str, threading.Lock] = {}

_ALGORITHM_INFO = [
    {
        "id": "moe_knapsack",
        "name": "MoE 0-1 knapsack",
        "kind": "moe",
        "description": "客户端 MoE 线性打分器输出 logits 值，服务端按价值密度做背包选择。",
    },
    {
        "id": "moe_topk",
        "name": "MoE top-k fill",
        "kind": "moe",
        "description": "按 MoE logit 排名依次保留模块，超出预算时跳过并继续尝试后续模块。",
    },
    {
        "id": "dynamic_magnitude",
        "name": "Dynamic magnitude",
        "kind": "server",
        "description": "首轮随机，后续按 RMS 权重幅值作为价值做显存背包选择。",
    },
    {
        "id": "large_memory_first",
        "name": "Large-memory first",
        "kind": "server",
        "description": "优先裁剪显存占用大的距离模块。",
    },
    {
        "id": "small_memory_first",
        "name": "Small-memory first",
        "kind": "server",
        "description": "优先保留显存占用大的距离模块。",
    },
    {
        "id": "random",
        "name": "Random fill",
        "kind": "server",
        "description": "每轮随机抽取模块，直到加入下一模块会超过预算为止。",
    },
    {
        "id": "random_static",
        "name": "Random static",
        "kind": "server",
        "description": "首轮随机决定模块集合，后续轮次固定不变。",
    },
]
_ALGORITHM_DESCRIPTIONS = {item["id"]: item for item in _ALGORITHM_INFO}


def _rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def _safe_under(root: Path, raw_path: str) -> Path:
    value = (raw_path or "").strip().replace("\\", "/")
    candidate = (PROJECT_ROOT / value).resolve() if not Path(value).is_absolute() else Path(value).resolve()
    if not _is_under(candidate, root):
        raise ValueError("path escapes allowed root")
    if not candidate.exists():
        raise FileNotFoundError(raw_path)
    return candidate


def _cache_pop(cache: "OrderedDict[str, Any]", max_items: int) -> None:
    while len(cache) > max_items:
        cache.popitem(last=False)


def _class_names_from_ts(path: Path) -> List[str]:
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if "@classLabel" in line:
                    parts = line.strip().split()
                    return parts[2:] if len(parts) > 2 else []
    except OSError:
        return []
    return []


def _scan_ts_file(path: Path) -> Dict[str, Any]:
    samples = 0
    channels: Optional[int] = None
    length: Optional[int] = None
    labels = set()
    reading = False
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if not reading:
                    if line.lower().startswith("@data"):
                        reading = True
                    continue
                samples += 1
                labels.add(line.rsplit(":", 1)[-1].strip())
                if channels is None:
                    parts = line.split(":")
                    channels = max(1, len(parts) - 1)
                    if parts:
                        length = max(1, parts[0].count(",") + 1)
    except OSError:
        return {"samples": 0, "channels": 0, "length": 0, "classes": 0}
    return {
        "samples": int(samples),
        "channels": int(channels or 0),
        "length": int(length or 0),
        "classes": int(len(labels)),
    }


def list_datasets() -> List[Dict[str, Any]]:
    datasets: List[Dict[str, Any]] = []
    seen = set()
    for root, source in ((CSL_DATA_DIR, "CSL"), (UEA_DATA_DIR, "UEA")):
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            name = folder.name
            train = folder / f"{name}_TRAIN.ts"
            test = folder / f"{name}_TEST.ts"
            if name in seen or not train.is_file():
                continue
            seen.add(name)
            datasets.append(
                {
                    "id": name,
                    "name": name,
                    "source": source,
                    "dataset_path": _rel(root),
                    "has_test": test.is_file(),
                }
            )
    return datasets


def resolve_dataset(dataset: str) -> Dict[str, Any]:
    if (
        not dataset
        or dataset in (".", "..")
        or "/" in dataset
        or "\\" in dataset
    ):
        raise KeyError(f"invalid dataset name: {dataset}")
    for root, source in ((CSL_DATA_DIR, "CSL"), (UEA_DATA_DIR, "UEA")):
        folder = root / dataset
        if (folder / f"{dataset}_TRAIN.ts").is_file() and (folder / f"{dataset}_TEST.ts").is_file():
            return {
                "name": dataset,
                "root": root,
                "abs_dir": folder,
                "dataset_path": _rel(root),
                "source": source,
            }
    raise KeyError(f"dataset not found in CSL/UEA data roots: {dataset}")


def _load_meta_cache() -> Dict[str, Any]:
    try:
        return json.loads(_META_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_meta_cache(payload: Dict[str, Any]) -> None:
    try:
        _META_CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def dataset_meta(dataset: str) -> Dict[str, Any]:
    resolved = resolve_dataset(dataset)
    train = resolved["abs_dir"] / f"{dataset}_TRAIN.ts"
    test = resolved["abs_dir"] / f"{dataset}_TEST.ts"
    cache = _load_meta_cache()
    dirty = False
    stats: Dict[str, Dict[str, Any]] = {}
    for split, path in (("train", train), ("test", test)):
        st = path.stat()
        key = f"{path.resolve()}|{st.st_mtime:.3f}|{st.st_size}"
        if key in cache and isinstance(cache[key], dict):
            stats[split] = cache[key]
        else:
            stats[split] = _scan_ts_file(path)
            cache[key] = stats[split]
            dirty = True
    if dirty:
        _save_meta_cache(cache)
    tr, te = stats["train"], stats["test"]
    return {
        "id": dataset,
        "name": dataset,
        "source": resolved["source"],
        "dataset_path": resolved["dataset_path"],
        "n_train": tr["samples"],
        "n_test": te["samples"],
        "channels": tr["channels"] or te["channels"],
        "length": tr["length"] or te["length"],
        "classes": tr["classes"] or te["classes"],
        "class_names": _class_names_from_ts(train)[: (tr["classes"] or te["classes"])],
    }


def list_algorithms() -> List[Dict[str, Any]]:
    return list(_ALGORITHM_INFO)


def _budget_presets(
    full_peak_bytes: int,
    pre_forward_bytes: int,
    budget_doc: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    presets: List[Dict[str, Any]] = []
    budgets_gb = (budget_doc or {}).get("budgets_gb") if isinstance(budget_doc, dict) else None
    fractions = (budget_doc or {}).get("fractions") if isinstance(budget_doc, dict) else None
    if isinstance(budgets_gb, dict):
        for label, gb in budgets_gb.items():
            if gb is None:
                continue
            frac = None
            if isinstance(fractions, dict):
                frac = fractions.get(label)
            presets.append(
                {
                    "label": str(label),
                    "fraction": float(frac) if frac is not None else None,
                    "budget_gb": float(gb),
                    "budget_mb": float(gb) * 1024.0,
                }
            )
    if presets:
        return sorted(presets, key=lambda x: x["budget_gb"])
    for frac, label in ((0.25, "25%"), (0.50, "50%"), (0.75, "75%")):
        gb = max(0.001, (full_peak_bytes * frac) / (1024 ** 3))
        presets.append(
            {
                "label": label,
                "fraction": frac,
                "budget_gb": gb,
                "budget_mb": gb * 1024.0,
            }
        )
    return presets


def _profile_payload(path: Path, payload: Mapping[str, Any]) -> Dict[str, Any]:
    budget_file = path.parent / f"{path.stem.replace('_profile', '')}_budgets.json"
    budget_doc: Optional[Dict[str, Any]] = None
    if budget_file.is_file() and budget_file != path:
        try:
            budget_doc = json.loads(budget_file.read_text(encoding="utf-8"))
        except Exception:
            budget_doc = None
    full_peak = int(payload.get("full_step_peak_bytes") or 0)
    pre_forward = int(payload.get("pre_forward_bytes") or 0)
    estimated_full = full_peak
    if isinstance(budget_doc, dict):
        estimated_full = int(budget_doc.get("full_estimated_peak_bytes") or full_peak)
    dataset = None
    if isinstance(budget_doc, dict):
        dataset = budget_doc.get("dataset_key")
    if not dataset:
        dataset = path.stem.replace("_profile", "")
    stats = []
    for item in payload.get("stats") or []:
        stats.append(
            {
                "index": int(item.get("index", len(stats))),
                "dist_type": str(item.get("dist_type", "euclidean")),
                "length": int(item.get("length", 0)),
                "num_shapelets": int(item.get("num_shapelets", 0)),
                "block_index": int(item.get("block_index", 0)),
                "forward_peak_mb": float(item.get("forward_peak_bytes", 0)) / (1024 ** 2),
                "backward_peak_mb": float(item.get("backward_peak_bytes", 0)) / (1024 ** 2),
                "retained_mb": float(item.get("retained_bytes", 0)) / (1024 ** 2),
                "param_mb": float(item.get("param_bytes", 0)) / (1024 ** 2),
            }
        )
    return {
        "path": _rel(path),
        "name": path.name,
        "dataset": str(dataset),
        "group": path.parent.relative_to(CSL_LOG_DIR).as_posix() if _is_under(path.parent, CSL_LOG_DIR) else "",
        "mtime": float(path.stat().st_mtime),
        "pre_forward_mb": pre_forward / (1024 ** 2),
        "full_step_peak_mb": full_peak / (1024 ** 2),
        "estimated_full_peak_mb": estimated_full / (1024 ** 2),
        "module_count": len(stats),
        "budgets": _budget_presets(estimated_full or full_peak, pre_forward, budget_doc),
        "stats": stats,
    }


def list_profiles() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if not CSL_LOG_DIR.is_dir():
        return results
    for path in sorted(CSL_LOG_DIR.rglob("*profile*.json")):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict) or "stats" not in payload or "pre_forward_bytes" not in payload:
            continue
        try:
            item = _profile_payload(path, payload)
        except Exception:
            continue
        item.pop("stats", None)
        results.append(item)
    results.sort(key=lambda x: x["mtime"], reverse=True)
    return results


def get_profile(rel_path: str) -> Dict[str, Any]:
    path = _safe_under(CSL_LOG_DIR, rel_path)
    if path.suffix.lower() != ".json":
        raise ValueError("profile must be a JSON file")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "stats" not in payload:
        raise ValueError("invalid memory profile JSON")
    return _profile_payload(path, payload)


def mast_estimate(
    rel_path: str,
    budget_gb: Optional[float] = None,
    algorithm: str = "large_memory_first",
    active: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run CSL's real MAST lifetime estimator on a cached memory profile.

    The returned peak is computed by ``ModuleMemoryProfile.estimated_peak_bytes``
    from ``CSL/distance_module.py`` (the same estimator used by server pruning
    and training-time logging). When ``budget_gb`` is supplied and ``active``
    is not pinned, ``select_active_modules`` packs a feasible slot set under
    the budget; otherwise the full module set is estimated.
    """
    path = _safe_under(CSL_LOG_DIR, rel_path)
    if path.suffix.lower() != ".json":
        raise ValueError("profile must be a JSON file")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "stats" not in payload:
        raise ValueError("invalid memory profile JSON")

    mods = _csl_modules()
    profile = mods.distance.ModuleMemoryProfile(
        stats=tuple(
            mods.distance.ModuleMemoryStat(
                module=mods.distance.DistanceModule(
                    index=int(item["index"]),
                    dist_type=str(item["dist_type"]),
                    length=int(item["length"]),
                    num_shapelets=int(item["num_shapelets"]),
                    block_index=int(item["block_index"]),
                ),
                forward_peak_bytes=int(item["forward_peak_bytes"]),
                backward_peak_bytes=int(item["backward_peak_bytes"]),
                retained_bytes=int(item["retained_bytes"]),
                param_bytes=int(item["param_bytes"]),
            )
            for item in payload["stats"]
        ),
        full_step_peak_bytes=int(payload.get("full_step_peak_bytes", 0)),
        pre_forward_bytes=int(payload["pre_forward_bytes"]),
    )
    all_indices = [int(stat.module.index) for stat in profile.stats]
    all_set = set(all_indices)
    mib = 1024.0 ** 2

    budget_bytes: Optional[int] = None
    if budget_gb is not None:
        budget_gb = float(budget_gb)
        if budget_gb <= 0:
            raise ValueError("budget_gb must be > 0")
        budget_bytes = int(round(budget_gb * (1024 ** 3)))

    selected_source = "full"
    effective_algorithm = str(algorithm or "large_memory_first")
    if active is not None:
        selected = sorted({int(idx) for idx in active})
        unknown = set(selected) - all_set
        if unknown:
            raise ValueError(f"Unknown distance-module slots: {sorted(unknown)}")
        selected_source = "active"
    elif budget_bytes is not None:
        if effective_algorithm not in ("large_memory_first", "small_memory_first"):
            effective_algorithm = "large_memory_first"
        selected = sorted(
            mods.fedavg.select_active_modules(
                profile, budget_bytes, effective_algorithm
            )
        )
        selected_source = "budget"
    else:
        selected = list(all_indices)

    selected_peak = int(profile.estimated_peak_bytes(selected))
    full_peak = int(profile.estimated_peak_bytes(all_indices))
    empty_peak = int(profile.estimated_peak_bytes(set()))
    removed = sorted(all_set - set(selected))
    module_costs = []
    for stat in profile.stats:
        idx = int(stat.module.index)
        module_costs.append(
            {
                "index": idx,
                "dist_type": stat.module.dist_type,
                "length": int(stat.module.length),
                "solo_mb": float(profile.module_solo_cost_bytes(idx)) / mib,
                "forward_peak_mb": float(stat.forward_peak_bytes) / mib,
                "backward_peak_mb": float(stat.backward_peak_bytes) / mib,
                "retained_mb": float(stat.retained_bytes) / mib,
            }
        )

    meta = _profile_payload(path, payload)
    return {
        "path": meta["path"],
        "name": path.name,
        "dataset": meta["dataset"],
        "full_estimated_peak_mb": full_peak / mib,
        "measured_full_peak_mb": float(getattr(profile, "full_step_peak_bytes", 0)) / mib,
        "pre_forward_mb": float(profile.pre_forward_bytes) / mib,
        "empty_peak_mb": empty_peak / mib,
        "budget_gb": budget_gb,
        "budget_mb": (budget_bytes / mib) if budget_bytes is not None else None,
        "estimated_peak_mb": selected_peak / mib,
        "active_modules": selected,
        "removed_modules": removed,
        "selected_count": len(selected),
        "total_count": len(all_indices),
        "skipped_count": len(removed),
        "selected_source": selected_source,
        "algorithm": effective_algorithm,
        "feasible": bool(budget_bytes is None or selected_peak <= budget_bytes),
        "estimator": "ModuleMemoryProfile.estimated_peak_bytes",
        "module_costs": module_costs,
    }


def _infer_algorithm(parts: Sequence[str]) -> Optional[str]:
    names = sorted([item["id"] for item in _ALGORITHM_INFO], key=len, reverse=True)
    for part in reversed(list(parts)[-2:]):
        low = part.lower()
        for name in names:
            if low == name or low.startswith(name + "_") or low.startswith(name + "-"):
                return name
    return None


def _infer_dataset(parts: Sequence[str], known: Sequence[str]) -> Tuple[Optional[str], bool]:
    exact = set(parts)
    for name in known:
        if name in exact:
            return name, True
    for name in sorted(known, key=len, reverse=True):
        for part in parts:
            if part.startswith(name + "_") or part.startswith(name + "-"):
                return name, False
    return None, False


def list_checkpoints(
    moe_only: bool = False,
    infer_ready: bool = False,
    dataset: Optional[str] = None,
) -> List[Dict[str, Any]]:
    known = [d["id"] for d in list_datasets()]
    results: List[Dict[str, Any]] = []
    if not CSL_LOG_DIR.is_dir():
        return results
    for path in CSL_LOG_DIR.rglob("fedavg_model.pt"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(CSL_LOG_DIR).parts
        algo = _infer_algorithm(rel_parts[:-1])
        dataset, exact = _infer_dataset(rel_parts[:-1], known)
        budget_match = re.search(r"(\d+(?:\.\d+)?)xfull", "/".join(rel_parts))
        seed_match = re.search(r"seed[_-]?(\d+)", "/".join(rel_parts))
        is_moe = algo in ("moe_knapsack", "moe_topk")
        item = {
            "path": _rel(path),
            "name": path.relative_to(CSL_LOG_DIR).as_posix(),
            "mtime": float(path.stat().st_mtime),
            "size_mb": round(path.stat().st_size / (1024 ** 2), 2),
            "is_moe": bool(is_moe),
            "infer_ready": bool(dataset and exact),
            "dataset": dataset or "",
            "dataset_exact": bool(exact),
            "algorithm": algo or "full",
            "budget": budget_match.group(0) if budget_match else "",
            "seed": int(seed_match.group(1)) if seed_match else None,
        }
        if moe_only and not item["is_moe"]:
            continue
        if infer_ready and not item["infer_ready"]:
            continue
        if dataset and item["dataset"] != dataset:
            continue
        label_parts = [item["dataset"] or "dataset?", item["algorithm"]]
        if item["budget"]:
            label_parts.append(item["budget"])
        if item["seed"] is not None:
            label_parts.append(f"seed={item['seed']}")
        item["label"] = " · ".join(label_parts)
        results.append(item)
    if infer_ready:
        results.sort(key=lambda x: (not x["is_moe"], -x["mtime"]))
    else:
        results.sort(key=lambda x: x["mtime"], reverse=True)
    return results


def _torch():
    import torch

    return torch


def checkpoint_meta(rel_path: str) -> Dict[str, Any]:
    path = _safe_under(CSL_LOG_DIR, rel_path)
    if path.suffix.lower() not in (".pt", ".pth"):
        raise ValueError("checkpoint must be a .pt/.pth file")
    st = path.stat()
    key = f"{path.resolve()}|{st.st_mtime:.3f}|{st.st_size}"
    with _LOCK:
        if key in _CHECKPOINT_CACHE:
            return dict(_CHECKPOINT_CACHE[key])
    torch = _torch()
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("checkpoint has no state_dict")
    args = ckpt.get("args") or {}
    shapelets = {int(k): int(v) for k, v in (ckpt.get("shapelets_size_and_len") or {}).items()}
    dist = str(args.get("dist_measure", "mix"))
    n_modules = len(shapelets) * (3 if dist == "mix" else 1)
    dataset = str(args.get("dataset", ""))
    try:
        dataset_info = resolve_dataset(dataset)
        dataset_available = True
        dataset_path = dataset_info["dataset_path"]
    except KeyError:
        dataset_available = False
        dataset_path = ""
    meta = {
        "path": _rel(path),
        "dataset": dataset,
        "dataset_available": dataset_available,
        "dataset_path": dataset_path,
        "dist_measure": dist,
        "n_modules": int(n_modules),
        "shapelets_size_and_len": shapelets,
        "in_channels": int(ckpt.get("in_channels", 0)),
        "num_classes": int(ckpt.get("num_classes", 0)),
        "has_moe": "aggregated_scorer_state" in ckpt,
        "has_client_scorers": bool(ckpt.get("client_scorer_states")),
        "value_algorithm": args.get("value_algorithm"),
        "memory_budget": args.get("memory_budget"),
        "seed": args.get("seed"),
        "rounds": args.get("rounds"),
    }
    with _LOCK:
        _CHECKPOINT_CACHE[key] = meta
    return dict(meta)


def _csl_modules() -> SimpleNamespace:
    global _CSL_MODULE_CACHE
    if _CSL_MODULE_CACHE is not None:
        return _CSL_MODULE_CACHE

    with _LOCK:
        if _CSL_MODULE_CACHE is not None:
            return _CSL_MODULE_CACHE
        csl_root = CSL_DIR.resolve()
        csl_str = str(csl_root)
        local_names = (
            "train",
            "blocks",
            "utils",
            "distance_module",
            "moe_scorer",
            "random_pruning",
            "magnitude_pruning",
            "fedavg_train",
        )
        saved_modules = {name: sys.modules.pop(name, None) for name in local_names}
        saved_path = list(sys.path)
        try:
            sys.path.insert(0, csl_str)
            import fedavg_train as csl_fedavg  # type: ignore
            import distance_module as csl_distance  # type: ignore
            import moe_scorer as csl_moe  # type: ignore
            import train as csl_train  # type: ignore
            import utils as csl_utils  # type: ignore
            result = SimpleNamespace(
                fedavg=csl_fedavg,
                distance=csl_distance,
                moe=csl_moe,
                train=csl_train,
                utils=csl_utils,
            )
        finally:
            for name in local_names:
                sys.modules.pop(name, None)
            for name, module in saved_modules.items():
                if module is not None:
                    sys.modules[name] = module
            sys.path[:] = saved_path
        _CSL_MODULE_CACHE = result
        return result


def partition_preview(
    dataset: str,
    k: int = 3,
    partition: str = "dirichlet",
    alpha: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    k = max(2, min(int(k), 100))
    alpha = float(alpha)
    partition = "iid" if partition == "iid" else "dirichlet"
    if partition == "dirichlet" and alpha <= 0:
        raise ValueError("dirichlet alpha must be > 0")
    key = hashlib.sha1(f"{dataset}|{k}|{partition}|{alpha}|{seed}".encode()).hexdigest()[:16]
    with _LOCK:
        if key in _PARTITION_CACHE:
            _PARTITION_CACHE.move_to_end(key)
            return dict(_PARTITION_CACHE[key])
    mods = _csl_modules()
    data = _load_dataset_arrays(dataset)
    X_train = data["raw_train"]
    y_train = data["y_train"]
    X_test = data["raw_test"]
    y_train = np.asarray(y_train).astype(np.int64)
    rng = np.random.default_rng(int(seed))
    ns = SimpleNamespace(
        num_clients=k,
        partition=partition,
        dirichlet_alpha=alpha,
        min_client_samples=2,
    )
    partitions = mods.fedavg.build_client_partitions(y_train, ns, rng)
    clients = []
    for cid, indices in enumerate(partitions):
        yc = y_train[np.asarray(indices, dtype=np.int64)]
        labs, counts = np.unique(yc, return_counts=True)
        clients.append(
            {
                "cid": int(cid),
                "n": int(len(indices)),
                "label_dist": [
                    {"label": int(lab), "count": int(cnt)} for lab, cnt in zip(labs, counts)
                ],
            }
        )
    classes = int(len(set(y_train.tolist())))
    class_names = list(data["class_names"])[:classes]
    summary = {
        "key": key,
        "dataset": dataset,
        "k": k,
        "partition": partition,
        "alpha": alpha,
        "seed": int(seed),
        "n_train": int(X_train.shape[0]),
        "n_test": int(np.asarray(X_test).shape[0]),
        "channels": int(X_train.shape[1]),
        "length": int(X_train.shape[2]),
        "classes": classes,
        "class_names": class_names[:classes],
        "clients": clients,
    }
    with _LOCK:
        _PARTITION_CACHE[key] = summary
        _PARTITION_CACHE.move_to_end(key)
        _cache_pop(_PARTITION_CACHE, _PARTITION_CACHE_MAX)
    return dict(summary)


def _load_dataset_arrays(dataset: str) -> Dict[str, Any]:
    with _LOCK:
        if dataset in _DATA_CACHE:
            _DATA_CACHE.move_to_end(dataset)
            return _DATA_CACHE[dataset]
    with _LOCK:
        load_lock = _DATA_LOAD_LOCKS.get(dataset)
        if load_lock is None:
            load_lock = threading.Lock()
            _DATA_LOAD_LOCKS[dataset] = load_lock
    with load_lock:
        with _LOCK:
            if dataset in _DATA_CACHE:
                _DATA_CACHE.move_to_end(dataset)
                return _DATA_CACHE[dataset]
        resolved = resolve_dataset(dataset)
        mods = _csl_modules()
        X_train, y_train, X_test, y_test = mods.utils.TSC_multivariate_data_loader(
            str(resolved["root"]), dataset
        )
        X_train = np.asarray(X_train, dtype=np.float32)
        X_test = np.asarray(X_test, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        y_test = np.asarray(y_test, dtype=np.int64)
        class_names = _class_names_from_ts(resolved["abs_dir"] / f"{dataset}_TRAIN.ts")
        n_classes = int(max(int(y_train.max()) + 1, int(y_test.max()) + 1, 1))
        if len(class_names) < n_classes:
            class_names = [str(i) for i in range(n_classes)]
        payload = {
            "dataset": dataset,
            "raw_train": X_train,
            "raw_test": X_test,
            "z_train": None,
            "z_test": None,
            "y_train": y_train,
            "y_test": y_test,
            "class_names": class_names[:n_classes],
        }
        with _LOCK:
            _DATA_CACHE[dataset] = payload
            _DATA_CACHE.move_to_end(dataset)
            _cache_pop(_DATA_CACHE, 2)
        return payload


def _ensure_z(data: Mapping[str, Any], split: str) -> np.ndarray:
    key = "z_train" if split == "train" else "z_test"
    cached = data.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = data.get(key)
        if cached is None:
            raw_key = "raw_train" if split == "train" else "raw_test"
            mods = _csl_modules()
            cached = mods.utils.z_normalize(data[raw_key]).astype(np.float32)
            data[key] = cached
    return cached


def _downsample(values: np.ndarray, max_points: int = 420) -> List[float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size <= max_points:
        return [round(float(x), 5) for x in arr.tolist()]
    idx = np.linspace(0, arr.size - 1, max_points).astype(np.int64)
    return [round(float(x), 5) for x in arr[idx].tolist()]


def sample_waveform(dataset: str, index: int = 0, split: str = "test") -> Dict[str, Any]:
    data = _load_dataset_arrays(dataset)
    split = "train" if split == "train" else "test"
    raw = data["raw_train"] if split == "train" else data["raw_test"]
    labels = data["y_train"] if split == "train" else data["y_test"]
    index = int(index)
    if not 0 <= index < raw.shape[0]:
        raise IndexError(f"index {index} out of range [0, {raw.shape[0]})")
    sample = raw[index]
    variances = np.var(sample, axis=1)
    order = np.argsort(-variances)[: min(4, sample.shape[0])]
    label = int(labels[index])
    class_names = data["class_names"]
    return {
        "dataset": dataset,
        "split": split,
        "index": index,
        "n_samples": int(raw.shape[0]),
        "channels": int(sample.shape[0]),
        "length": int(sample.shape[1]),
        "label": label,
        "label_name": class_names[label] if 0 <= label < len(class_names) else str(label),
        "series": [
            {"channel": int(ch), "values": _downsample(sample[ch])} for ch in order
        ],
    }


def _shapelet_modules(ckpt: Mapping[str, Any]) -> List[Dict[str, Any]]:
    shapelets = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    lengths = sorted(shapelets)
    dist = str((ckpt.get("args") or {}).get("dist_measure", "mix"))
    modules: List[Dict[str, Any]] = []
    if dist == "mix":
        for dist_type in ("euclidean", "cosine", "cross-correlation"):
            for length in lengths:
                total = shapelets[length]
                if dist_type == "cross-correlation":
                    count = total - 2 * (total // 3)
                else:
                    count = total // 3
                modules.append(
                    {
                        "index": len(modules),
                        "dist_type": dist_type,
                        "length": int(length),
                        "num_shapelets": int(count),
                    }
                )
    else:
        for length in lengths:
            modules.append(
                {
                    "index": len(modules),
                    "dist_type": dist,
                    "length": int(length),
                    "num_shapelets": int(shapelets[length]),
                }
            )
    return modules


def _module_slices(
    feat: np.ndarray,
    dist: str,
    shapelets_size_and_len: Mapping[int, int],
) -> List[np.ndarray]:
    lengths = sorted(int(k) for k in shapelets_size_and_len)
    n_lengths = len(lengths)
    if dist != "mix":
        width = feat.shape[1] // n_lengths
        if width * n_lengths != feat.shape[1]:
            raise RuntimeError("feature dimension is not divisible by scale count")
        view = feat.reshape(feat.shape[0], n_lengths, width)
        return [view[:, i, :] for i in range(n_lengths)]
    per_length = feat.shape[1] // n_lengths
    if per_length * n_lengths != feat.shape[1]:
        raise RuntimeError("mix feature dimension is not divisible by scale count")
    view = feat.reshape(feat.shape[0], n_lengths, per_length)
    eu_slices: List[np.ndarray] = []
    cos_slices: List[np.ndarray] = []
    cc_slices: List[np.ndarray] = []
    for i, length in enumerate(lengths):
        total = int(shapelets_size_and_len[length])
        eu_n = total // 3
        cos_n = total // 3
        eu_slices.append(view[:, i, :eu_n])
        cos_slices.append(view[:, i, eu_n : eu_n + cos_n])
        cc_slices.append(view[:, i, eu_n + cos_n :])
    return eu_slices + cos_slices + cc_slices


def _apply_module_weights(
    feat: np.ndarray,
    weights: np.ndarray,
    dist: str,
    shapelets_size_and_len: Mapping[int, int],
) -> np.ndarray:
    lengths = sorted(int(k) for k in shapelets_size_and_len)
    n_lengths = len(lengths)
    weights = np.asarray(weights, dtype=np.float32)
    if dist != "mix":
        width = feat.shape[1] // n_lengths
        view = feat.reshape(feat.shape[0], n_lengths, width)
        pieces = [view[:, i, :] * weights[:, i : i + 1] for i in range(n_lengths)]
        return np.concatenate(pieces, axis=1)
    per_length = feat.shape[1] // n_lengths
    view = feat.reshape(feat.shape[0], n_lengths, per_length)
    pieces = []
    for i, length in enumerate(lengths):
        total = int(shapelets_size_and_len[length])
        eu_n = total // 3
        cos_n = total // 3
        block = view[:, i, :]
        pieces.append(block[:, :eu_n] * weights[:, i : i + 1])
        pieces.append(block[:, eu_n : eu_n + cos_n] * weights[:, n_lengths + i : n_lengths + i + 1])
        pieces.append(
            block[:, eu_n + cos_n :]
            * weights[:, 2 * n_lengths + i : 2 * n_lengths + i + 1]
        )
    return np.concatenate(pieces, axis=1)


def _l2_rows(feat: np.ndarray) -> np.ndarray:
    arr = np.asarray(feat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - arr.max(axis=-1, keepdims=True)
    exp = np.exp(arr)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def _build_encoder(ckpt_rel: str) -> Any:
    path = _safe_under(CSL_LOG_DIR, ckpt_rel)
    st = path.stat()
    key = f"{path.resolve()}|{st.st_mtime:.3f}|{st.st_size}"
    with _LOCK:
        if key in _ENCODER_CACHE:
            _ENCODER_CACHE.move_to_end(key)
            return _ENCODER_CACHE[key]
    torch = _torch()
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    mods = _csl_modules()
    args = ckpt.get("args") or {}
    shapelets = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    encoder = mods.train.LearningShapeletsCL(
        shapelets_size_and_len=shapelets,
        loss_func=None,
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        dist_measure=str(args.get("dist_measure", "mix")),
        to_cuda=False,
        verbose=0,
        l3=float(args.get("lmd", 0.01)),
        l4=float(args.get("lmd_s", 1.0)),
        T=float(args.get("temperature", 0.1)),
        alpha=float(args.get("cov_alpha", 0.5)),
        is_ddp=False,
        checkpoint=False,
        seed=args.get("seed", 42),
        base_loss_weight=float(args.get("loss_base_weight", 1.0)),
        scale_loss_weight=float(args.get("loss_scale_weight", 1.0)),
    )
    encoder.model.load_state_dict(ckpt["state_dict"])
    encoder.model.eval()
    with _LOCK:
        _ENCODER_CACHE[key] = encoder
        _ENCODER_CACHE.move_to_end(key)
        _cache_pop(_ENCODER_CACHE, 2)
    return encoder


def _build_scorer(ckpt_rel: str) -> Tuple[Optional[Any], Dict[str, Any]]:
    torch = _torch()
    path = _safe_under(CSL_LOG_DIR, ckpt_rel)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("aggregated_scorer_state")
    args = ckpt.get("args") or {}
    shapelets = {int(k): int(v) for k, v in (ckpt.get("shapelets_size_and_len") or {}).items()}
    dist = str(args.get("dist_measure", "mix"))
    n_modules = len(shapelets) * (3 if dist == "mix" else 1)
    if not state:
        return None, ckpt
    mods = _csl_modules()
    noisy = "noise_linear.weight" in state
    scorer = mods.moe.MoELinearModuleScorer(
        in_channels=int(ckpt["in_channels"]),
        n_modules=n_modules,
        noisy_gating=noisy,
        noise_epsilon=float(args.get("scorer_noise_epsilon", 1e-2)),
        noise_scale=float(args.get("scorer_noise_scale", 1.0)),
    )
    scorer.load_state_dict(state)
    scorer.eval()
    return scorer, ckpt


def _scorer_logits(scorer: Any, series: np.ndarray, batch_size: int = 512) -> np.ndarray:
    torch = _torch()
    arr = np.asarray(series, dtype=np.float32)
    parts = []
    with torch.no_grad():
        for start in range(0, len(arr), batch_size):
            xb = torch.as_tensor(arr[start : start + batch_size], dtype=torch.float32)
            logits = scorer(xb, apply_noise=False)
            parts.append(logits.cpu().numpy())
    return np.concatenate(parts, axis=0)


def _probe_key(dataset: str, ckpt_path: Path) -> str:
    st = ckpt_path.stat()
    return f"{dataset}|{ckpt_path.resolve()}|{st.st_mtime:.3f}|{st.st_size}"


def _prepare_probe(dataset: str, checkpoint: str) -> Dict[str, Any]:
    ckpt_path = _safe_under(CSL_LOG_DIR, checkpoint)
    key = _probe_key(dataset, ckpt_path)
    with _LOCK:
        if key in _PROBE_CACHE:
            _PROBE_CACHE.move_to_end(key)
            return _PROBE_CACHE[key]
    torch = _torch()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    data = _load_dataset_arrays(dataset)
    encoder = _build_encoder(checkpoint)
    scorer, _ = _build_scorer(checkpoint)
    args = ckpt.get("args") or {}
    dist = str(args.get("dist_measure", "mix"))
    shapelets = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    modules = _shapelet_modules(ckpt)

    y_train = data["y_train"]
    n_total = int(y_train.shape[0])
    max_probe = 8000
    if n_total > max_probe:
        rng = np.random.default_rng(int(args.get("seed", 42)))
        idx = np.sort(rng.choice(n_total, size=max_probe, replace=False))
    else:
        idx = np.arange(n_total, dtype=np.int64)
    z_train = _ensure_z(data, "train")[idx]
    raw_train = data["raw_train"][idx]
    y_sub = y_train[idx]

    base_feat = encoder.transform(
        z_train, batch_size=512, result_type="numpy", normalize=False
    ).astype(np.float32)
    equal_feat = _l2_rows(base_feat)
    from sklearn.linear_model import RidgeClassifier

    clfs: Dict[str, Any] = {
        "equal": RidgeClassifier(alpha=1.0).fit(equal_feat, y_sub),
    }
    if scorer is not None:
        logits_train = _scorer_logits(scorer, z_train)
        logits_raw = _scorer_logits(scorer, raw_train)
        weights_train = _softmax_np(logits_train)
        weights_raw = _softmax_np(logits_raw)
        weighted_train = _l2_rows(
            _apply_module_weights(base_feat, weights_train, dist, shapelets)
        )
        weighted_raw = _l2_rows(
            _apply_module_weights(base_feat, weights_raw, dist, shapelets)
        )
        clfs["training"] = RidgeClassifier(alpha=1.0).fit(weighted_train, y_sub)
        clfs["raw"] = RidgeClassifier(alpha=1.0).fit(weighted_raw, y_sub)
    payload = {
        "modules": modules,
        "clfs": clfs,
        "class_names": data["class_names"],
        "probe_n": int(len(idx)),
        "probe_total": n_total,
        "has_moe": bool(scorer is not None),
    }
    with _LOCK:
        _PROBE_CACHE[key] = payload
        _PROBE_CACHE.move_to_end(key)
        _cache_pop(_PROBE_CACHE, 2)
    return payload


def _relative_scores(clf: Any, feat: np.ndarray, class_names: Sequence[str]) -> Dict[str, Any]:
    scores = np.asarray(clf.decision_function(np.asarray(feat).reshape(1, -1))).reshape(-1)
    classes = list(clf.classes_)
    n_classes = len(class_names)
    if len(scores) == 1 and n_classes == 2 and len(classes) == 2:
        full = np.zeros(2, dtype=np.float64)
        full[int(classes[0])] = -float(scores[0]) * 0.5
        full[int(classes[1])] = float(scores[0]) * 0.5
    else:
        full = np.full(max(n_classes, len(classes)), -20.0, dtype=np.float64)
        for idx, cls in zip(range(len(classes)), classes):
            full[int(cls)] = float(scores[idx])
        full = full[:n_classes]
    probs = _softmax_np(full.reshape(1, -1))[0]
    rows = []
    for idx in range(len(class_names)):
        rows.append(
            {
                "label": int(idx),
                "name": str(class_names[idx]),
                "score": float(probs[idx]),
            }
        )
    rows.sort(key=lambda x: x["score"], reverse=True)
    return {
        "label": int(rows[0]["label"]) if rows else -1,
        "name": rows[0]["name"] if rows else "?",
        "score": float(rows[0]["score"]) if rows else 0.0,
        "scores": rows,
    }


def infer_sample(
    dataset: str,
    checkpoint: str,
    index: int = 0,
    split: str = "test",
) -> Dict[str, Any]:
    data = _load_dataset_arrays(dataset)
    split = "train" if split == "train" else "test"
    raw = data["raw_train"] if split == "train" else data["raw_test"]
    z = _ensure_z(data, split)
    labels = data["y_train"] if split == "train" else data["y_test"]
    index = int(index)
    if not 0 <= index < raw.shape[0]:
        raise IndexError(f"index {index} out of range [0, {raw.shape[0]})")

    ckpt_path = _safe_under(CSL_LOG_DIR, checkpoint)
    ckpt = _torch().load(str(ckpt_path), map_location="cpu", weights_only=False)
    args = ckpt.get("args") or {}
    dist = str(args.get("dist_measure", "mix"))
    shapelets = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    modules = _shapelet_modules(ckpt)
    encoder = _build_encoder(checkpoint)
    scorer, _ = _build_scorer(checkpoint)
    probe = _prepare_probe(dataset, checkpoint)
    class_names = probe["class_names"]

    raw_sample = raw[index]
    z_sample = z[index]
    feat = encoder.transform(
        z_sample[None, ...], batch_size=1, result_type="numpy", normalize=False
    ).astype(np.float32)
    equal_feat = _l2_rows(feat)
    equal_pred = _relative_scores(probe["clfs"]["equal"], equal_feat, class_names)

    weighted_preds: Optional[Dict[str, Any]] = None
    module_rows: List[Dict[str, Any]] = []
    cosine_similarity: Dict[str, float] = {}
    if scorer is not None:
        logits_z = _scorer_logits(scorer, z_sample[None, ...])[0]
        logits_raw = _scorer_logits(scorer, raw_sample[None, ...])[0]
        weights_z = _softmax_np(logits_z.reshape(1, -1))[0]
        weights_raw = _softmax_np(logits_raw.reshape(1, -1))[0]
        weighted_z_feat = _l2_rows(_apply_module_weights(feat, weights_z.reshape(1, -1), dist, shapelets))
        weighted_raw_feat = _l2_rows(
            _apply_module_weights(feat, weights_raw.reshape(1, -1), dist, shapelets)
        )
        weighted_preds = {
            "training": _relative_scores(probe["clfs"]["training"], weighted_z_feat, class_names),
            "raw": _relative_scores(probe["clfs"]["raw"], weighted_raw_feat, class_names),
        }
        cosine_similarity = {
            "training": float(np.sum(equal_feat[0] * weighted_z_feat[0])),
            "raw": float(np.sum(equal_feat[0] * weighted_raw_feat[0])),
        }
        slices = _module_slices(feat, dist, shapelets)
        norms = np.asarray([float(np.linalg.norm(sl[0])) for sl in slices], dtype=np.float64)
        contrib_z = norms * weights_z
        contrib_raw = norms * weights_raw
        sum_z = max(float(contrib_z.sum()), 1e-12)
        sum_raw = max(float(contrib_raw.sum()), 1e-12)
        for i, info in enumerate(modules):
            module_rows.append(
                {
                    **info,
                    "logit_training": float(logits_z[i]),
                    "weight_training": float(weights_z[i]),
                    "logit_raw": float(logits_raw[i]),
                    "weight_raw": float(weights_raw[i]),
                    "feature_norm": float(norms[i]),
                    "weighted_norm_training": float(contrib_z[i]),
                    "weighted_norm_raw": float(contrib_raw[i]),
                    "share_training": float(contrib_z[i] / sum_z),
                    "share_raw": float(contrib_raw[i] / sum_raw),
                }
            )

    true_label = int(labels[index])
    return {
        "dataset": dataset,
        "checkpoint": checkpoint,
        "split": split,
        "index": index,
        "true_label": true_label,
        "true_name": class_names[true_label] if 0 <= true_label < len(class_names) else str(true_label),
        "has_moe": bool(scorer is not None),
        "gate_mode": "training" if scorer is not None else "equal",
        "equal_prediction": equal_pred,
        "weighted_predictions": weighted_preds,
        "cosine_similarity": cosine_similarity,
        "modules": module_rows,
        "probe_n": probe["probe_n"],
        "probe_total": probe["probe_total"],
        "checkpoint_meta": checkpoint_meta(checkpoint),
    }


def _literal(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return ast.literal_eval(raw)
    except Exception:
        return default


def _dict_to_list(raw: Any, n_modules: int) -> List[float]:
    out = [0.0] * max(int(n_modules), 1)
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                idx = int(key)
                val = float(value)
            except (TypeError, ValueError):
                continue
            if idx >= len(out):
                out.extend([0.0] * (idx + 1 - len(out)))
            out[idx] = val
    return out


def _float_or_none(raw: Optional[str]) -> Optional[float]:
    if raw is None or str(raw).strip().lower() in ("", "none", "null"):
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _arg_value(args_list: Sequence[str], flag: str) -> Optional[str]:
    for idx, item in enumerate(args_list):
        if item == flag and idx + 1 < len(args_list):
            return str(args_list[idx + 1])
        if str(item).startswith(flag + "="):
            return str(item).split("=", 1)[1]
    return None


def _load_cuda_profile_samples(raw_save_dir: Optional[str]) -> List[Dict[str, Any]]:
    if not raw_save_dir:
        return []
    save_dir = (PROJECT_ROOT / str(raw_save_dir)).resolve()
    if not _is_under(save_dir, PROJECT_ROOT):
        return []
    path = save_dir / "cuda_profile.csv"
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    if len(lines) <= 1:
        return []
    header = lines[0]
    body = lines[1:]
    if len(body) > 12000:
        stride = (len(body) - 1) / 11999.0
        body = [body[round(idx * stride)] for idx in range(12000)]
    reader = csv.DictReader([header] + body)
    samples: List[Dict[str, Any]] = []
    for row in reader:
        try:
            round_val = int(float(row.get("round") or 0))
            client_raw = row.get("client")
            client_val = (
                int(float(client_raw)) if client_raw not in (None, "") else -1
            )
            allocated_mb = float(row.get("allocated_mb") or 0.0)
            peak_mb = float(row.get("peak_mb") or 0.0)
            reserved_mb = float(row.get("reserved_mb") or 0.0)
            total_mb = float(row.get("total_mb") or 0.0)
        except (TypeError, ValueError):
            continue
        round_progress = _float_or_none(row.get("round_progress"))
        if round_progress is not None:
            round_progress = max(0.0, min(1.0, round_progress))
        phase = str(row.get("phase") or "").strip() or None
        x_value = (
            max(0.0, round_val - 1 + round_progress)
            if round_progress is not None else None
        )
        samples.append(
            {
                "phase": phase,
                "round": round_val,
                "client": client_val,
                "client_pos": _float_or_none(row.get("client_pos")),
                "client_count": _float_or_none(row.get("client_count")),
                "round_progress": round_progress,
                "x": x_value,
                "local_epoch": _float_or_none(row.get("local_epoch")),
                "batch_progress": _float_or_none(row.get("batch_progress")),
                "allocated_mb": allocated_mb,
                "peak_mb": peak_mb,
                "reserved_mb": reserved_mb,
                "total_mb": total_mb,
                "budget_mb": _float_or_none(row.get("budget_mb")),
                "est_peak_mb": _float_or_none(row.get("est_peak_mb")),
                "elapsed_s": _float_or_none(row.get("elapsed_s")),
            }
        )
    return samples


def _official_memory_site_label(frames: Any) -> str:
    if not isinstance(frames, (list, tuple)) or not frames:
        return "trace 开启前 / 无调用栈"
    first = frames[0]
    if not isinstance(first, dict):
        return "未知调用栈"
    name = str(first.get("name") or "<unknown>")
    filename = str(first.get("filename") or "")
    basename = Path(filename).name if filename else "unknown"
    line = first.get("line")
    suffix = f":{int(line)}" if isinstance(line, (int, float)) and int(line) > 0 else ""
    return f"{name} · {basename}{suffix}"


def _downsample_official_points(
    raw_points: Sequence[Tuple[float, float, float]],
    max_points: int,
    special_indices: Iterable[int],
) -> List[Tuple[float, float, float]]:
    count = len(raw_points)
    if count <= max_points:
        indices = list(range(count))
    else:
        stride = (count - 1) / float(max_points - 1)
        indices = sorted({int(round(idx * stride)) for idx in range(max_points)})
    selected = {idx for idx in special_indices if 0 <= idx < count}
    selected.update(indices)
    selected.add(0)
    selected.add(count - 1)
    return [raw_points[idx] for idx in sorted(selected)]


def load_official_memory_profile(raw_save_dir: Optional[str]) -> Dict[str, Any]:
    """Build a browser-friendly timeline from PyTorch's official allocator snapshot."""
    if not raw_save_dir:
        raise FileNotFoundError("run has no save dir")
    save_dir = Path(str(raw_save_dir))
    if not save_dir.is_absolute():
        save_dir = PROJECT_ROOT / save_dir
    save_dir = save_dir.resolve()
    if not _is_under(save_dir, PROJECT_ROOT):
        raise ValueError("save dir escapes project root")
    snapshot_path = save_dir / "memory_snapshot.pickle"
    if not snapshot_path.is_file():
        raise FileNotFoundError("official memory snapshot not ready")

    stat = snapshot_path.stat()
    signature = (int(stat.st_mtime_ns), int(stat.st_size))
    cache_key = str(snapshot_path)
    with _LOCK:
        cached = _OFFICIAL_MEMORY_CACHE.get(cache_key)
        if cached is not None and cached[0] == signature:
            _OFFICIAL_MEMORY_CACHE.move_to_end(cache_key)
            return cached[1]

    try:
        with snapshot_path.open("rb") as fh:
            snapshot = pickle.load(fh)
    except Exception as exc:
        raise ValueError(f"无法解析官方显存快照: {exc}") from exc
    if not isinstance(snapshot, dict):
        raise ValueError("官方显存快照格式无效")

    segments = snapshot.get("segments") or []
    device_traces = snapshot.get("device_traces") or []
    segments_by_device: Dict[int, List[Dict[str, Any]]] = {}
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        try:
            device = int(segment.get("device") or 0)
        except (TypeError, ValueError):
            device = 0
        segments_by_device.setdefault(device, []).append(segment)

    traces_by_device: Dict[int, List[Dict[str, Any]]] = {}
    for device, trace in enumerate(device_traces):
        if trace:
            traces_by_device[device] = [event for event in trace if isinstance(event, dict)]

    event_times: List[int] = []
    events_count = 0
    initial_allocated = 0
    initial_reserved = 0
    timeline_events: List[Tuple[int, int, str, int]] = []
    sequence = 0
    active_blocks_count = 0
    active_blocks_with_frames = 0
    site_totals: Dict[str, List[int]] = {}

    for device in sorted(set(segments_by_device) | set(traces_by_device)):
        device_segments = segments_by_device.get(device, [])
        final_active = 0
        final_reserved = 0
        for segment in device_segments:
            try:
                final_reserved += int(segment.get("total_size") or 0)
            except (TypeError, ValueError):
                pass
            for block in segment.get("blocks") or []:
                if not isinstance(block, dict) or block.get("state") != "active_allocated":
                    continue
                try:
                    block_size = int(block.get("size") or block.get("requested_size") or 0)
                except (TypeError, ValueError):
                    block_size = 0
                final_active += block_size
                active_blocks_count += 1
                frames = block.get("frames") or []
                if frames:
                    active_blocks_with_frames += 1
                label = _official_memory_site_label(frames)
                site = site_totals.setdefault(label, [0, 0])
                site[0] += block_size
                site[1] += 1

        trace = traces_by_device.get(device, [])
        trace_alloc_net = 0
        trace_reserved_net = 0
        for event in trace:
            events_count += 1
            action = str(event.get("action") or "")
            try:
                size = int(event.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            try:
                event_time = int(event["time_us"]) if event.get("time_us") is not None else None
            except (TypeError, ValueError):
                event_time = None
            if event_time is not None:
                event_times.append(event_time)
            if action == "alloc":
                trace_alloc_net += size
            elif action == "free_completed":
                trace_alloc_net -= size
            elif action in ("segment_alloc", "segment_map"):
                trace_reserved_net += size
            elif action in ("segment_free", "segment_unmap"):
                trace_reserved_net -= size
            if action in (
                "alloc",
                "free_completed",
                "segment_alloc",
                "segment_free",
                "segment_map",
                "segment_unmap",
            ):
                sequence += 1
                timeline_events.append((event_time if event_time is not None else 0, sequence, action, size))

        initial_allocated += max(0, final_active - trace_alloc_net)
        initial_reserved += max(0, final_reserved - trace_reserved_net)

    base_time = min(event_times) if event_times else 0
    duration_s = (max(event_times) - base_time) / 1_000_000.0 if event_times else 0.0
    allocated = initial_allocated
    reserved = initial_reserved
    raw_points: List[Tuple[float, float, float]] = [(0.0, allocated, reserved)]
    peak_allocated = allocated
    peak_reserved = reserved
    peak_allocated_index = 0
    peak_reserved_index = 0
    reserved_change_indices: List[int] = []

    for event_time, _seq, action, size in sorted(timeline_events, key=lambda item: (item[0], item[1])):
        if action == "alloc":
            allocated += size
        elif action == "free_completed":
            allocated = max(0, allocated - size)
        elif action in ("segment_alloc", "segment_map"):
            reserved += size
            reserved_change_indices.append(len(raw_points))
        elif action in ("segment_free", "segment_unmap"):
            reserved = max(0, reserved - size)
            reserved_change_indices.append(len(raw_points))
        rel_s = max(0.0, (event_time - base_time) / 1_000_000.0) if event_times else 0.0
        raw_points.append((rel_s, allocated, reserved))
        if allocated > peak_allocated:
            peak_allocated = allocated
            peak_allocated_index = len(raw_points) - 1
        if reserved > peak_reserved:
            peak_reserved = reserved
            peak_reserved_index = len(raw_points) - 1

    special_indices = [peak_allocated_index, peak_reserved_index, *reserved_change_indices]
    sampled_points = _downsample_official_points(raw_points, 4000, special_indices)
    mb = 1024.0 * 1024.0
    points = [
        {
            "t": round(rel_s, 4),
            "allocated_mb": round(allocated_bytes / mb, 4),
            "reserved_mb": round(reserved_bytes / mb, 4),
        }
        for rel_s, allocated_bytes, reserved_bytes in sampled_points
    ]
    top_sites = [
        {
            "label": label,
            "size_mb": round(total[0] / mb, 4),
            "count": int(total[1]),
        }
        for label, total in sorted(site_totals.items(), key=lambda item: (-item[1][0], item[0]))[:8]
    ]
    result = {
        "available": True,
        "events_count": int(events_count),
        "state_events_count": int(len(timeline_events)),
        "sample_count": int(len(points)),
        "duration_s": round(duration_s, 4),
        "initial_allocated_mb": round(initial_allocated / mb, 4),
        "peak_allocated_mb": round(peak_allocated / mb, 4),
        "final_allocated_mb": round(allocated / mb, 4),
        "initial_reserved_mb": round(initial_reserved / mb, 4),
        "peak_reserved_mb": round(peak_reserved / mb, 4),
        "final_reserved_mb": round(reserved / mb, 4),
        "active_blocks": int(active_blocks_count),
        "active_blocks_with_frames": int(active_blocks_with_frames),
        "points": points,
        "top_sites": top_sites,
    }
    with _LOCK:
        _OFFICIAL_MEMORY_CACHE[cache_key] = (signature, result)
        _OFFICIAL_MEMORY_CACHE.move_to_end(cache_key)
        _cache_pop(_OFFICIAL_MEMORY_CACHE, 4)
    return result


def parse_training_log(run: Mapping[str, Any], log_text: str) -> Dict[str, Any]:
    args_list = list(run.get("args") or [])
    save_dir = _arg_value(args_list, "--save-dir")
    config: Dict[str, Any] = {
        "dataset": _arg_value(args_list, "--dataset") or "",
        "clients": _arg_value(args_list, "--num-clients"),
        "rounds_total": int(_arg_value(args_list, "--rounds") or 0) or None,
        "partition": _arg_value(args_list, "--partition") or "dirichlet",
        "alpha": _float_or_none(_arg_value(args_list, "--dirichlet-alpha")),
        "dist_measure": _arg_value(args_list, "--dist-measure") or "mix",
        "value_algorithm": _arg_value(args_list, "--value-algorithm") or _arg_value(args_list, "--prune-strategy"),
        "memory_budget_gb": _arg_value(args_list, "--memory-budget"),
        "eval_method": _arg_value(args_list, "--eval-method") or "linear",
        "eval_every": int(_arg_value(args_list, "--eval-every") or 0) or None,
        "device": _arg_value(args_list, "--device") or "auto",
    }
    profile: Dict[str, Any] = {
        "reference_batch": None,
        "measured_full_peak_mb": None,
        "mast_estimated_full_peak_mb": None,
        "pre_forward_mb": None,
        "stats": [],
        "enabled_n_modules": None,
    }
    rounds_by_idx: Dict[int, Dict[str, Any]] = {}
    baseline_metrics: Dict[str, float] = {}
    moe_events: List[Dict[str, Any]] = []
    scorer_events: Dict[Tuple[int, int], Dict[str, Any]] = {}
    server_plans: List[Dict[str, Any]] = []
    memory_samples: List[Dict[str, Any]] = []
    save_paths: List[str] = []
    notes: List[str] = []

    profile_line_re = re.compile(
        r"reference batch=(\d+).*measured_full_step_peak=([0-9.]+) MB, "
        r"mast_estimated_full_peak=([0-9.]+) MB, pre_forward=([0-9.]+) MB"
    )
    table_re = re.compile(
        r"^(euclidean|cosine|cross(?:-correlation)?)\s+(\d+)\s+(\d+)\s+"
        r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)$"
    )
    round_re = re.compile(
        r"^\[round\s+(\d+)/(\d+)\]\s+avg_loss=([0-9.eE+-]+)"
        r"(?:\s+smooth_loss=([0-9.eE+-]+))?\s+selected=(\[[^\]]*\])?(.*)$"
    )
    server_re = re.compile(
        r"^\[server\]\s+round\s+(\d+)\s+client\s+(\d+):\s+(.*)$"
    )

    for raw_line in (log_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[config] dataset="):
            for key, value in re.findall(r"(\w+)=([^\s]+)", line):
                config[key] = value
            continue
        if line.startswith("[config] pure FedAvg:"):
            segment = line.split("pure FedAvg:", 1)[1]
            for key, value in re.findall(r"(\w+)=([^\s]+)", segment):
                config[key] = value
            part = config.get("partition", "")
            m_alpha = re.search(r"alpha=([0-9.]+)", str(part))
            if m_alpha:
                config["alpha"] = float(m_alpha.group(1))
                config["partition"] = str(part).split("(", 1)[0]
            continue
        if line.startswith("[config] CSL local objective:"):
            m_shapelets = re.search(r"shapelets=(\{.*\})", line)
            if m_shapelets:
                config["shapelets"] = _literal(m_shapelets.group(1), {})
            for key in ("T", "lmd", "lmd_s", "cov_alpha"):
                m_val = re.search(rf"\b{re.escape(key)}=([0-9.eE+-]+)", line)
                if m_val:
                    config[key] = float(m_val.group(1))
            continue
        if line.startswith("[moe_scorer] enabled:"):
            for key, value in re.findall(r"(\w+)=([^\s]+)", line):
                config["moe_" + key] = value
            if "n_modules" in config:
                try:
                    profile["enabled_n_modules"] = int(config["n_modules"])
                except (TypeError, ValueError):
                    pass
            continue
        m_profile = profile_line_re.search(line)
        if m_profile:
            profile["reference_batch"] = int(m_profile.group(1))
            profile["measured_full_peak_mb"] = float(m_profile.group(2))
            profile["mast_estimated_full_peak_mb"] = float(m_profile.group(3))
            profile["pre_forward_mb"] = float(m_profile.group(4))
            continue
        m_table = table_re.match(line)
        if m_table:
            dist_type = m_table.group(1)
            if dist_type == "cross":
                dist_type = "cross-correlation"
            profile["stats"].append(
                {
                    "index": len(profile["stats"]),
                    "dist_type": dist_type,
                    "length": int(m_table.group(2)),
                    "num_shapelets": int(m_table.group(3)),
                    "forward_peak_mb": float(m_table.group(4)),
                    "backward_peak_mb": float(m_table.group(5)),
                    "retained_mb": float(m_table.group(6)),
                    "param_mb": float(m_table.group(7)),
                }
            )
            continue
        if line.startswith("[eval round 0]"):
            segment = line.split("[eval round 0]", 1)[1]
            for key, value in re.findall(r"(\w+)=([0-9.eE+-]+)", segment):
                baseline_metrics[key] = float(value)
            continue
        if line.startswith("[moe_knapsack]") or line.startswith("[moe_topk]"):
            kind = "moe_knapsack" if line.startswith("[moe_knapsack]") else "moe_topk"
            m_round = re.search(r"round=(\d+)", line)
            m_client = re.search(r"client=(\d+)", line)
            m_logits = re.search(r"logits=(\{[^}]*\})", line)
            m_values = re.search(r"values=(\{[^}]*\})", line)
            m_selected = re.search(r"selected=(\[[^\]]*\])", line)
            m_skipped = re.search(r"skipped=(\[[^\]]*\])", line)
            m_est = re.search(r"est_peak_MB=([0-9.]+)", line)
            m_budget = re.search(r"budget_MB=([0-9.]+)", line)
            if m_round and m_client:
                moe_events.append(
                    {
                        "kind": kind,
                        "round": int(m_round.group(1)),
                        "client": int(m_client.group(1)),
                        "logits_map": _literal(m_logits.group(1) if m_logits else None, {}),
                        "values_map": _literal(m_values.group(1) if m_values else None, None),
                        "selected": [int(x) for x in _literal(m_selected.group(1) if m_selected else None, [])],
                        "skipped": [int(x) for x in _literal(m_skipped.group(1) if m_skipped else None, [])],
                        "est_peak_mb": float(m_est.group(1)) if m_est else None,
                        "budget_mb": float(m_budget.group(1)) if m_budget else None,
                    }
                )
            continue
        if line.startswith("[moe_scorer] round="):
            m_scorer = re.search(
                r"round=(\d+)\s+client=(\d+)\s+scorer_loss=([0-9.eE+-]+)\s+utilities=(\{[^}]*\})",
                line,
            )
            if m_scorer:
                key = (int(m_scorer.group(1)), int(m_scorer.group(2)))
                scorer_events[key] = {
                    "scorer_loss": float(m_scorer.group(3)),
                    "utilities_map": _literal(m_scorer.group(4), {}),
                }
            continue
        m_server = server_re.match(line)
        if m_server:
            rest = m_server.group(3)
            action = "changed" if rest.startswith("changed") else (
                "dispatch" if rest.startswith("dispatch") else (
                    "disabled" if "pruning disabled" in rest else "plan"
                )
            )
            m_kept = re.search(r"kept=(\d+)/(\d+)", rest)
            m_budget = re.search(r"budget=([0-9.]+) MB", rest)
            m_est = re.search(r"est_peak=([0-9.]+) MB", rest)
            m_slots = re.search(r"kept_slots=\[(.*)\]", rest)
            server_plans.append(
                {
                    "round": int(m_server.group(1)),
                    "client": int(m_server.group(2)),
                    "action": action,
                    "kept": int(m_kept.group(1)) if m_kept else None,
                    "total": int(m_kept.group(2)) if m_kept else None,
                    "budget_mb": float(m_budget.group(1)) if m_budget else None,
                    "est_peak_mb": float(m_est.group(1)) if m_est else None,
                    "kept_slots": m_slots.group(1) if m_slots else "",
                    "message": rest[:500],
                }
            )
            continue
        if line.startswith("[memory] round="):
            pairs = dict(re.findall(r"(\w+)=([^\s]+)", line))
            try:
                sample = {
                    "phase": "train",
                    "round": int(pairs.get("round", 0)),
                    "client": int(pairs.get("client", 0)),
                    "allocated_mb": float(pairs.get("allocated_MB", 0)),
                    "peak_mb": float(pairs.get("peak_MB", 0)),
                    "reserved_mb": float(pairs.get("reserved_MB", 0)),
                    "total_mb": float(pairs.get("total_MB", 0)),
                    "budget_mb": _float_or_none(pairs.get("budget_MB")),
                    "est_peak_mb": _float_or_none(pairs.get("est_peak_MB")),
                }
            except (TypeError, ValueError):
                sample = None
            if sample is not None:
                memory_samples.append(sample)
            continue
        m_round = round_re.match(line)
        if m_round:
            metrics: Dict[str, float] = {}
            rest = m_round.group(6) or ""
            m_linear = re.search(r"linear_probe\s+(.*?)(?:\||$)", rest)
            if m_linear:
                for key, value in re.findall(r"(\w+)=([0-9.eE+-]+)", m_linear.group(1)):
                    if key == "train" or key == "train_acc":
                        metrics["linear_train_acc"] = float(value)
                    elif key == "test" or key == "test_acc":
                        metrics["linear_test_acc"] = float(value)
                    else:
                        metrics["linear_" + key] = float(value)
            m_svm = re.search(r"svm\s+(.*?)(?:\||$)", rest)
            if m_svm:
                for key, value in re.findall(r"(\w+)=([0-9.eE+-]+)", m_svm.group(1)):
                    if key == "train":
                        metrics["svm_train_acc"] = float(value)
                    elif key == "test":
                        metrics["svm_test_acc"] = float(value)
                    else:
                        metrics["svm_" + key] = float(value)
            rno = int(m_round.group(1))
            rounds_by_idx[rno] = {
                "round": rno,
                "rounds_total": int(m_round.group(2)),
                "avg_loss": float(m_round.group(3)),
                "smooth_loss": float(m_round.group(4)) if m_round.group(4) else None,
                "selected_clients": [int(x) for x in _literal(m_round.group(5), [])],
                "metrics": metrics,
            }
            continue
        if line.startswith("[save] wrote "):
            save_paths.append(line.split("[save] wrote ", 1)[1].strip())
            continue
        if line.startswith("[r10-gate]") or line.startswith("[early-stop]"):
            notes.append(line)

    n_modules = 0
    if profile.get("enabled_n_modules"):
        n_modules = max(n_modules, int(profile["enabled_n_modules"]))
    if profile["stats"]:
        n_modules = max(n_modules, len(profile["stats"]))
    shapelets = config.get("shapelets")
    if isinstance(shapelets, dict) and shapelets:
        n_modules = max(
            n_modules,
            len(shapelets) * (3 if config.get("dist_measure") == "mix" else 1),
        )
    for event in moe_events:
        for key in ("logits_map", "values_map"):
            mapping = event.get(key)
            if isinstance(mapping, dict) and mapping:
                n_modules = max(n_modules, max(int(k) for k in mapping) + 1)
        if event["selected"]:
            n_modules = max(n_modules, max(event["selected"]) + 1)
    if not n_modules:
        n_modules = len(profile["stats"])

    normalized_moe: List[Dict[str, Any]] = []
    for event in sorted(moe_events, key=lambda e: (e["round"], e["client"])):
        logits = _dict_to_list(event.pop("logits_map"), n_modules)
        values_map = event.pop("values_map")
        values = _dict_to_list(values_map, n_modules) if values_map is not None else None
        weights = _softmax_np(np.asarray(logits, dtype=np.float64)).tolist() if logits else []
        scorer = scorer_events.get((event["round"], event["client"]))
        if scorer is not None:
            event["scorer_loss"] = scorer["scorer_loss"]
            event["utilities"] = _dict_to_list(scorer["utilities_map"], n_modules)
        event["logits"] = logits
        event["values"] = values
        event["weights"] = weights
        normalized_moe.append(event)

    prev_selected: Dict[int, set] = {}
    for event in normalized_moe:
        cid = int(event["client"])
        selected = set(int(x) for x in event.get("selected") or [])
        previous = prev_selected.get(cid)
        if previous is None:
            event["added"] = []
            event["removed"] = []
            event["changed"] = False
        else:
            added = sorted(selected - previous)
            removed = sorted(previous - selected)
            event["added"] = added
            event["removed"] = removed
            event["changed"] = bool(added or removed)
        prev_selected[cid] = selected

    rounds_list = [rounds_by_idx[k] for k in sorted(rounds_by_idx)]
    log_memory_samples = memory_samples
    log_memory_latest = log_memory_samples[-1] if log_memory_samples else None
    log_peak_by_client = {
        (int(sample["round"]), int(sample["client"])): float(sample["peak_mb"])
        for sample in log_memory_samples
        if sample.get("client", -1) >= 0 and sample.get("peak_mb") is not None
    }
    dense_memory_samples = _load_cuda_profile_samples(save_dir)
    if dense_memory_samples:
        for sample in dense_memory_samples:
            if sample.get("phase"):
                continue
            if int(sample.get("client", -1)) < 0:
                sample["phase"] = "idle"
                continue
            ref_peak = log_peak_by_client.get(
                (int(sample["round"]), int(sample["client"]))
            )
            if ref_peak is not None and float(sample.get("peak_mb") or 0.0) > ref_peak + 1.0:
                sample["phase"] = "evaluate"
            else:
                sample["phase"] = "train"
        memory_samples = dense_memory_samples
    latest_memory = memory_samples[-1] if memory_samples else None
    training_samples = [
        sample
        for sample in memory_samples
        if sample.get("phase") in (None, "", "train")
    ]
    evaluate_samples = [
        sample for sample in memory_samples if sample.get("phase") == "evaluate"
    ]
    training_peak_mb = max(
        (
            float(sample["peak_mb"])
            for sample in training_samples
            if sample.get("peak_mb") is not None
        ),
        default=None,
    )
    evaluate_peak_mb = max(
        (
            float(sample["peak_mb"])
            for sample in evaluate_samples
            if sample.get("peak_mb") is not None
        ),
        default=None,
    )
    latest_moe = normalized_moe[-1] if normalized_moe else None
    latest_plan = server_plans[-1] if server_plans else None
    est_peak_mb = None
    budget_mb = None
    for source in (latest_memory, log_memory_latest, latest_moe, latest_plan):
        if source and est_peak_mb is None:
            est_peak_mb = source.get("est_peak_mb")
        if source and budget_mb is None:
            budget_mb = source.get("budget_mb")
    if budget_mb is None and config.get("memory_budget_gb"):
        try:
            budget_mb = float(str(config["memory_budget_gb"]).split(",")[0]) * 1024.0
        except ValueError:
            budget_mb = None
    if config.get("rounds_total") is None and rounds_list:
        config["rounds_total"] = rounds_list[-1].get("rounds_total")
    if config.get("clients") is not None:
        try:
            config["clients"] = int(config["clients"])
        except (TypeError, ValueError):
            pass

    final_checkpoint = save_paths[-1] if save_paths else None
    if not final_checkpoint:
        save_dir = _arg_value(args_list, "--save-dir")
        if save_dir:
            candidate = (PROJECT_ROOT / save_dir / "fedavg_model.pt").resolve()
            if candidate.is_file() and _is_under(candidate, PROJECT_ROOT):
                final_checkpoint = _rel(candidate)

    official_memory = {
        "snapshot_available": False,
        "viz_available": False,
        "snapshot_path": None,
        "viz_path": None,
    }
    if save_dir:
        snapshot_candidate = (
            PROJECT_ROOT / save_dir / "memory_snapshot.pickle"
        ).resolve()
        viz_candidate = (PROJECT_ROOT / save_dir / "memory_viz.html").resolve()
        if snapshot_candidate.is_file() and _is_under(snapshot_candidate, PROJECT_ROOT):
            official_memory["snapshot_available"] = True
            official_memory["snapshot_path"] = _rel(snapshot_candidate)
        if viz_candidate.is_file() and _is_under(viz_candidate, PROJECT_ROOT):
            official_memory["viz_available"] = True
            official_memory["viz_path"] = _rel(viz_candidate)

    return {
        "config": config,
        "baseline": {"metrics": baseline_metrics},
        "profile": profile,
        "n_modules": int(n_modules),
        "rounds": rounds_list,
        "moe": normalized_moe,
        "server_plans": server_plans,
        "memory": {
            "samples": memory_samples,
            "training_peak_mb": training_peak_mb,
            "evaluate_peak_mb": evaluate_peak_mb,
            "latest": {
                "phase": latest_memory.get("phase") if latest_memory else None,
                "allocated_mb": latest_memory.get("allocated_mb") if latest_memory else None,
                "peak_mb": latest_memory.get("peak_mb") if latest_memory else None,
                "reserved_mb": latest_memory.get("reserved_mb") if latest_memory else None,
                "device_total_mb": latest_memory.get("total_mb") if latest_memory else None,
                "budget_mb": budget_mb,
                "est_peak_mb": est_peak_mb,
                "training_peak_mb": training_peak_mb,
                "evaluate_peak_mb": evaluate_peak_mb,
            },
            "official": official_memory,
        },
        "notes": notes,
        "checkpoint": final_checkpoint,
    }


def _quick_log_meta(path: Path, text: str) -> Dict[str, Any]:
    name = path.relative_to(CSL_LOG_DIR).as_posix()
    dataset_match = re.search(r"(?:^|/)([^/]+)\.log$", name)
    algorithm = _infer_algorithm(path.relative_to(CSL_LOG_DIR).parts)
    config_dataset = ""
    m_dataset = re.search(r"^\[config\] dataset=([^\s]+)", text, re.MULTILINE)
    if m_dataset:
        config_dataset = m_dataset.group(1)
    m_rounds = re.search(r"^\[config\] pure FedAvg:.*?\brounds=(\d+)", text, re.MULTILINE)
    m_budget = re.search(r"^\[moe_(?:knapsack|topk)\].*?\bbudget_MB=([0-9.]+)", text, re.MULTILINE)
    if m_budget is None:
        m_budget = re.search(r"\[memory\] .*?\bbudget_MB=([^\s]+)", text)
    has_scorer = bool(
        re.search(r"^\[moe_(?:knapsack|topk)\]", text, re.MULTILINE)
        or re.search(r"^\[moe_scorer\] round=", text, re.MULTILINE)
    )
    has_memory = bool(re.search(r"^\[memory\] round=", text, re.MULTILINE))
    stem = dataset_match.group(1) if dataset_match else path.stem
    budget_label = ""
    m_budget_label = re.search(r"(\d+(?:\.\d+)?)xfull", name)
    if m_budget_label:
        budget_label = m_budget_label.group(0)
    dataset = config_dataset or _infer_dataset(path.relative_to(CSL_LOG_DIR).parts, [d["id"] for d in list_datasets()])[0] or ""
    label_parts = [dataset or "dataset?", algorithm or stem]
    if budget_label:
        label_parts.append(budget_label)
    if m_rounds:
        label_parts.append(f"{m_rounds.group(1)} rounds")
    return {
        "path": _rel(path),
        "name": name,
        "label": " · ".join(label_parts),
        "dataset": dataset,
        "algorithm": algorithm or "",
        "budget": budget_label,
        "rounds": int(m_rounds.group(1)) if m_rounds else None,
        "budget_mb": float(m_budget.group(1)) if m_budget and m_budget.group(1) not in ("none", "None") else None,
        "has_scorer": has_scorer,
        "has_memory": has_memory,
        "size_kb": round(path.stat().st_size / 1024.0, 1),
        "mtime": float(path.stat().st_mtime),
    }


def list_training_logs(moe_only: bool = True, limit: int = 60) -> List[Dict[str, Any]]:
    if not CSL_LOG_DIR.is_dir():
        return []
    paths = [p for p in CSL_LOG_DIR.rglob("*.log") if p.is_file()]
    if moe_only:
        paths = [
            p
            for p in paths
            if "moe_knapsack" in p.name.lower() or "moe_topk" in p.name.lower()
        ]
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    results: List[Dict[str, Any]] = []
    max_bytes = 12 * 1024 * 1024
    for path in paths:
        if len(results) >= max(1, int(limit)):
            break
        try:
            if path.stat().st_size <= max_bytes:
                text = path.read_text(encoding="utf-8", errors="ignore")
            else:
                with path.open("rb") as fh:
                    head = fh.read(64 * 1024).decode("utf-8", errors="ignore")
                    fh.seek(max(0, path.stat().st_size - 64 * 1024))
                    tail = fh.read().decode("utf-8", errors="ignore")
                text = head + "\n" + tail
            meta = _quick_log_meta(path, text)
        except OSError:
            continue
        if moe_only and not meta["has_scorer"]:
            continue
        results.append(meta)
    return results


def training_log_state(rel_path: str, tail_lines: int = 4000) -> Dict[str, Any]:
    path = _safe_under(CSL_LOG_DIR, rel_path)
    if path.suffix.lower() != ".log":
        raise ValueError("training log must be a .log file")
    max_bytes = 16 * 1024 * 1024
    if path.stat().st_size > max_bytes:
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - max_bytes))
            text = fh.read().decode("utf-8", errors="ignore")
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    parsed = parse_training_log({}, text)
    log_lines = text.splitlines()
    return {
        "log": {
            **_quick_log_meta(path, text),
            "parsed": parsed,
        },
        "log_tail": "\n".join(log_lines[-max(200, int(tail_lines)) :]),
    }


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]

