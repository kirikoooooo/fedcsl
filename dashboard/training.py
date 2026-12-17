# -*- coding: utf-8 -*-
"""训练页后端：真实 Dirichlet 分区（与 FedCSL_All 数据加载同口径）。

compute_partition()：LoadDataset_*(K, α) → 每客户端样本数 / 标签分布。
容量尺度由 SAX Discover（步骤 c）决定，这里不再算 period_score / top-m。
结果按 (dataset, K, α) 缓存在进程内存。
"""
import hashlib
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = Path(__file__).resolve().parent / ".training_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_LOCK = threading.Lock()
_PART_CACHE: Dict[str, Dict[str, Any]] = {}  # key -> partition（内存缓存，含原始样本）


class PartitionCancelled(Exception):
    """Raised when a dashboard partition job is stopped mid-flight."""


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise PartitionCancelled("partition cancelled")

_DATASET_DISPLAY = {
    "HAR": "HAR",
    "Epilepsy-TSTCC": "Epilepsy-TSTCC",
    "FaceDetection": "FaceDetection",
    "LSST": "LSST",
    "Epilepsy": "Epilepsy",
    "UWaveGestureLibrary": "UWaveGestureLibrary",
    "SelfRegulationSCP1": "SelfRegulationSCP1",
    "NATOPS": "NATOPS",
    "RacketSports": "RacketSports",
}
ALLOWED_DATASETS = set(_DATASET_DISPLAY)


def _is_allowed(dataset: str) -> bool:
    return dataset in ALLOWED_DATASETS or dataset.startswith("private_")


def _load_partition(dataset: str, k: int, alpha: float):
    """与 FedCSL_All 数据加载分支一致，返回 (X_all, y_all, X_test, y_test, X_fed, y_fed)。"""
    if dataset.startswith("private_"):
        try:
            from dashboard import private_data
        except ImportError:
            import private_data  # type: ignore

        X_fed, y_fed, _T = private_data.load_fed_partition(dataset, k, alpha)
        X_all = np.concatenate([np.asarray(x) for x in X_fed], axis=0)
        y_all = np.concatenate([np.asarray(y).ravel() for y in y_fed], axis=0)
        # demo: use train as test stub
        return X_all, y_all, X_all, y_all, X_fed, y_fed

    shapelet_weight_X = np.load(str(PROJECT_ROOT / "algoutils" / "shapelet_weight_All.npy"))
    if dataset == "HAR":
        from dataset_utils import LoadDataset_HAR
        return LoadDataset_HAR(k, alpha, scoreX=shapelet_weight_X, scoreY=None)
    if dataset in ("Epilepsy", "Epilepsy-TSTCC"):
        from dataset_utils import LoadDataset_Epilepsy
        return LoadDataset_Epilepsy(k, alpha, scoreX=shapelet_weight_X, scoreY=None)
    from dataset_utils import LoadDataset_UEA
    return LoadDataset_UEA(dataset, k, dirchlet_alpha=alpha, scoreX=shapelet_weight_X, scoreY=None)


def _label_to_json(lab: Any) -> Any:
    try:
        return int(lab)
    except (TypeError, ValueError):
        return str(lab)


def compute_partition(
    dataset: str,
    k: int,
    alpha: float,
    m: int = 2,
    cancel_event: Any = None,
) -> Dict[str, Any]:
    """真实 Dirichlet 分区。返回结构：
    {key, dataset, k, alpha, m, n_train, n_classes, seq_len, channels,
     clients: [{cid, n, label_dist: [{label, count}]}]}

    ``m`` 仅保留 API 兼容（Spilter top-m 在 Pretrain 里用）；分区本身不再算 period score。
    ``cancel_event`` 若被 set，则抛 ``PartitionCancelled``。
    """
    if not _is_allowed(dataset):
        raise KeyError(f"unsupported dataset: {dataset}")
    k = max(2, min(int(k), 100))
    alpha = float(alpha)
    m = max(1, min(int(m), 8))

    key = hashlib.sha1(f"{dataset}|{k}|{alpha}".encode()).hexdigest()[:12]
    with _LOCK:
        if key in _PART_CACHE:
            return _PART_CACHE[key]["summary"]

        _check_cancel(cancel_event)
        X_all, y_all, X_test, y_test, X_fed, y_fed = _load_partition(dataset, k, alpha)
        _check_cancel(cancel_event)
        n_train = len(y_all) if hasattr(y_all, "__len__") else len(X_all)
        # 注意：UEA 分支 y_all 是字符串标签（如 LSST '15'..'95'），类别数必须用集合大小，
        # 与 FedCSL_All 的 num_classes = len(set(y_all)) 同口径
        n_classes = len(set(y_all)) if len(y_all) else 0
        if hasattr(X_all, "shape"):
            channels, seq_len = int(X_all.shape[1]), int(X_all.shape[2])
        else:
            arr0 = np.asarray(X_all[0]); channels, seq_len = int(arr0.shape[0]), int(arr0.shape[1])

        clients: List[Dict[str, Any]] = []
        for cid in range(len(X_fed)):
            _check_cancel(cancel_event)
            Xc = np.asarray(X_fed[cid], dtype=np.float32)
            yc = np.asarray(y_fed[cid]).ravel()
            labels, counts = np.unique(yc, return_counts=True)
            clients.append({
                "cid": int(cid),
                "n": int(Xc.shape[0]),
                "label_dist": [
                    {"label": _label_to_json(l), "count": int(c)}
                    for l, c in zip(labels, counts)
                ],
            })

        _check_cancel(cancel_event)
        summary = {
            "key": key, "dataset": dataset, "k": k, "alpha": alpha, "m": m,
            "n_train": int(n_train), "n_classes": int(n_classes),
            "channels": channels, "seq_len": seq_len,
            "clients": clients,
        }
        _PART_CACHE[key] = {"summary": summary, "X_fed": X_fed, "y_fed": y_fed}
        # 内存只保留最近 3 个分区
        while len(_PART_CACHE) > 3:
            _PART_CACHE.pop(next(iter(_PART_CACHE)))
        return summary


def client_sample(dataset: str, k: int, alpha: float, cid: int, idx: int) -> Dict[str, Any]:
    """客户端 cid 的第 idx 条本地样本（仅序列 + 标签，不做 period score）。"""
    summary = compute_partition(dataset, k, alpha, m=2)
    key = summary["key"]
    entry = _PART_CACHE.get(key)
    if entry is None:
        raise KeyError("partition cache evicted, recompute first")
    X_fed, y_fed = entry["X_fed"], entry["y_fed"]
    if not 0 <= cid < len(X_fed):
        raise IndexError(f"client {cid} out of range [0, {len(X_fed)})")
    Xc = np.asarray(X_fed[cid], dtype=np.float32)
    yc = np.asarray(y_fed[cid]).ravel()
    if not 0 <= idx < Xc.shape[0]:
        raise IndexError(f"local sample {idx} out of range [0, {Xc.shape[0]})")
    return {
        "dataset": dataset, "client": int(cid), "local_index": int(idx),
        "client_n": int(Xc.shape[0]),
        "channels": Xc[idx].tolist(),
        "label": _label_to_json(yc[idx]),
    }
