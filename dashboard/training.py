# -*- coding: utf-8 -*-
"""训练页后端：真实数据分区 + 每客户端周期评分（与 FedCSL_All Round 0 同口径）。

compute_partition() 复刻训练代码的 Round 0 流程：
  LoadDataset_*(numClient, α) 真实 Dirichlet 分区 → 每客户端取前 32 条样本
  → period_score(STFT+ACF) → top-m 尺度选择。
结果按 (dataset, K, α) 缓存到 dashboard/.training_cache/。
"""
import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from utils import period_score  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent / ".training_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_LOCK = threading.Lock()
_PART_CACHE: Dict[str, Dict[str, Any]] = {}  # key -> partition（内存缓存，含原始样本）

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


def _scores_for_client(X) -> np.ndarray:
    """与 _client_scale_scores_batch 一致：取前 32 条样本做 period_score（无监督、与模型无关）。"""
    arr = np.asarray(X[:32], dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return np.zeros(8, dtype=np.float32)
    x = torch.from_numpy(arr)
    pscore = np.asarray(period_score(x, alpha=0.4), dtype=np.float64).ravel()
    pscore = np.nan_to_num(pscore, nan=0.0)
    if pscore.shape[0] != 8:
        pscore = np.resize(pscore, 8)
    return pscore


def compute_partition(dataset: str, k: int, alpha: float, m: int) -> Dict[str, Any]:
    """真实分区 + 每客户端尺度评分/选择。返回结构：
    {key, dataset, k, alpha, m, n_train, n_classes, seq_len, channels,
     clients: [{cid, n, label_dist: [{label, count}], scores[8], selected[m]}]}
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

        X_all, y_all, X_test, y_test, X_fed, y_fed = _load_partition(dataset, k, alpha)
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
            Xc = np.asarray(X_fed[cid], dtype=np.float32)
            yc = np.asarray(y_fed[cid]).ravel()
            labels, counts = np.unique(yc, return_counts=True)
            scores = _scores_for_client(Xc)
            order = np.argsort(-scores)[:m].tolist()
            clients.append({
                "cid": int(cid),
                "n": int(Xc.shape[0]),
                "label_dist": [{"label": int(l), "count": int(c)} for l, c in zip(labels, counts)],
                "scores": [round(float(s), 4) for s in scores],
                "selected": sorted(int(o) for o in order),
            })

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
    """客户端 cid 的第 idx 条本地样本 + 周期分析（复用 inference.period_analysis）。"""
    summary = compute_partition(dataset, k, alpha, m=2)  # m 不参与样本读取，仅触发缓存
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
    try:
        from dashboard import inference
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import inference
    analysis = inference.period_analysis(Xc[idx], g_costs=_scale_memory_costs(dataset))
    return {
        "dataset": dataset, "client": int(cid), "local_index": int(idx),
        "client_n": int(Xc.shape[0]),
        "channels": Xc[idx].tolist(),
        "label": int(yc[idx]),
        **analysis,
    }


def _scale_memory_costs(dataset: str):
    """每尺度边际显存 g_r（MB）。优先实测标定 data/scale_memory/<tag>_scale_memory.json；
    缺失时按 shapelet 长度线性代理（此时调用方应提示为近似值）。"""
    tag = dataset.replace("-", "_")
    p = PROJECT_ROOT / "data" / "scale_memory" / f"{tag}_scale_memory.json"
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            costs = d.get("scale_costs")
            if isinstance(costs, list) and len(costs) == 8:
                return [float(c) for c in costs]
        except Exception:
            pass
    return None
