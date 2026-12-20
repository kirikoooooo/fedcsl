# -*- coding: utf-8 -*-
"""推理演示后端：加载训练好的 checkpoint，对单条样本做分类推理。

设计约束：
  * 全部在 CPU 上运行（训练任务可能正占用 GPU，推理演示不应抢占显存）；
  * 特征提取 + 线性分类器按 (数据集, checkpoint) 缓存到 dashboard/.inference_cache/，
    首次推理 ~几十秒，之后毫秒级；
  * 与 FedCSL_All.py 的构造口径一致：dist_measure="mix"、8 尺度 × 40 shapelets、
    shapelet 长度 = linspace(0.1T, 0.8T, 8)，state_dict 以 strict=False 加载。
"""

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = Path(__file__).resolve().parent / ".inference_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 本地存在 train.pt 的数据集（目录名 -> 展示名）
LOCAL_DATASETS = {
    "HAR": "HAR",
    "Epilepsy": "Epilepsy",
}

# UEA .ts 格式数据集（Multivariate_ts/<name>/<name>_TRAIN.ts），动态发现
_UEA_DIR = PROJECT_ROOT / "Multivariate_ts"

_IMPORT_ERROR: Optional[str] = None
try:
    import torch  # noqa: F401
except Exception as e:  # pragma: no cover
    _IMPORT_ERROR = f"torch import failed: {e}"

_LOCK = threading.Lock()  # 推理链路整体串行，避免并发加载模型/特征缓存竞态

_ENCODER_CACHE: Dict[str, Any] = {}  # ckpt_rel -> 已加载的 CPU 编码器（LRU，最多 2 个）

_DATA_CACHE: Dict[str, tuple] = {}  # dataset -> (samples, labels)，1 项 LRU
_META_CACHE_FILE = CACHE_DIR / "datasets_meta.json"


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
def _uea_datasets() -> List[str]:
    if not _UEA_DIR.is_dir():
        return []
    out = []
    for d in sorted(_UEA_DIR.iterdir()):
        if (d / f"{d.name}_TRAIN.ts").is_file():
            out.append(d.name)
    return out


def _load_meta_cache() -> Dict[str, Dict[str, Any]]:
    try:
        return json.loads(_META_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_meta_cache(meta: Dict[str, Dict[str, Any]]) -> None:
    try:
        _META_CACHE_FILE.write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


def _uea_meta_light(ts_path: Path, name: str) -> Optional[Dict[str, Any]]:
    """轻量解析 .ts 头部统计元数据（不解析数值）：样本数、通道数、类别数、首行长度。

    对 DuckDuckGeese/MotorImagery 这类大文件，完整解析需要几十秒；
    这里每行只做一次 rsplit 取标签 + 首行数 ':' 数通道，秒级完成。
    """
    samples = 0
    channels = None
    length = None
    labels = set()
    try:
        with ts_path.open(encoding="utf-8", errors="ignore") as f:
            reading = False
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if not reading:
                    if line.lower().startswith("@data"):
                        reading = True
                    continue
                samples += 1
                labels.add(line.rsplit(":", 1)[-1])
                if channels is None:
                    parts = line.split(":")
                    channels = len(parts) - 1
                    if channels and parts:
                        length = parts[0].count(",") + 1
    except OSError:
        return None
    if samples == 0:
        return None
    return {
        "name": name,
        "samples": samples,
        "channels": max(1, channels or 1),
        "length": max(1, length or 1),
        "classes": len(labels),
    }


def list_datasets() -> List[Dict[str, Any]]:
    """扫描本地 *.pt 与 Multivariate_ts/*.ts 数据集，返回样本数/通道数/长度/类别数。

    元数据按 (路径, mtime, size) 缓存到 dashboard/.inference_cache/datasets_meta.json，
    文件没变时不重新解析（首次秒级，之后毫秒级）。
    """
    meta = _load_meta_cache()
    out: List[Dict[str, Any]] = []
    dirty = False

    for name, dir_name in LOCAL_DATASETS.items():
        p = PROJECT_ROOT / dir_name / "train.pt"
        if not p.is_file():
            continue
        key = f"{name}|{p.stat().st_mtime:.3f}|{p.stat().st_size}"
        if key in meta:
            out.append(meta[key])
            continue
        try:
            data = torch.load(p, map_location="cpu", weights_only=True)
            samples = data["samples"]
            labels = data["labels"]
            m = {
                "name": name,
                "samples": int(samples.shape[0]),
                "channels": int(samples.shape[1]),
                "length": int(samples.shape[2]),
                "classes": int(labels.max().item()) + 1,
            }
        except Exception:
            continue
        meta[key] = m
        out.append(m)
        dirty = True

    for name in _uea_datasets():
        ts = _UEA_DIR / name / f"{name}_TRAIN.ts"
        key = f"{name}|{ts.stat().st_mtime:.3f}|{ts.stat().st_size}"
        if key in meta:
            out.append(meta[key])
            continue
        m = _uea_meta_light(ts, name)
        if m is None:
            continue
        meta[key] = m
        out.append(m)
        dirty = True

    if dirty:
        _save_meta_cache(meta)
    return out


def _load_uea(dataset: str):
    """加载 Multivariate_ts/<dataset>/*.ts（与 dataset_utils.LoadDataset_UEA 口径一致）。"""
    from utils import TSC_multivariate_data_loader, z_normalize

    X_train, y_train, _, _ = TSC_multivariate_data_loader(str(_UEA_DIR), dataset)
    X_train = np.asarray(X_train, dtype=np.float32)
    X_train = z_normalize(X_train)
    y_train = np.asarray(y_train).astype(int).ravel()
    return X_train, y_train


def load_train_data(dataset: str):
    """返回 (samples, labels) numpy 数组。优先 *.pt，其次 UEA .ts。

    结果带 1 项 LRU 内存缓存：大 UEA 数据集（如 MotorImagery ~200MB）只解析一次，
    切换数据集后旧缓存自动释放。
    """
    if dataset in _DATA_CACHE:
        return _DATA_CACHE[dataset]

    dir_name = LOCAL_DATASETS.get(dataset)
    if dir_name:
        p = PROJECT_ROOT / dir_name / "train.pt"
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found")
        data = torch.load(p, map_location="cpu", weights_only=True)
        samples = data["samples"].float().numpy()
        labels = data["labels"].int().numpy()
    elif dataset in _uea_datasets():
        samples, labels = _load_uea(dataset)
    else:
        raise KeyError(f"unknown dataset: {dataset}")

    _DATA_CACHE.clear()
    _DATA_CACHE[dataset] = (samples, labels)
    return samples, labels


def load_sample(dataset: str, index: int) -> Dict[str, Any]:
    """返回单条样本的通道序列 + 周期/尺度分析（用于前端画图与可视化）。"""
    samples, labels = load_train_data(dataset)
    if not 0 <= index < samples.shape[0]:
        raise IndexError(f"sample index {index} out of range [0, {samples.shape[0]})")
    arr = samples[index]  # (C, T)
    analysis = period_analysis(arr)
    return {
        "index": int(index),
        "channels": arr.tolist(),
        "label": int(labels[index]),
        **analysis,
    }


# ---------------------------------------------------------------------------
# 周期分析（复用论文 period_score 的 STFT/ACF 口径）
# ---------------------------------------------------------------------------
_SCALE_ANCHORS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


def period_analysis(sample: np.ndarray, g_costs=None) -> Dict[str, Any]:
    """对单条样本 (C, T) 计算：
      * scale_lengths —— 8 个参考 shapelet 长度（与 FedCSL_All.py 的锚点一致）
      * scale_scores —— period_score 给出的 8 维得分
      * selected_scales —— 得分 top-2 的尺度下标（演示用 m=2）
      * periods —— 每通道主导周期 {stft, acf, best}
      * nsv_scores —— NSV（得分÷边际显存，逐客户端 min-max 归一化到 [0,1]），
        仅当传入 g_costs（每尺度边际显存 MB，len=8）时计算
    """
    from utils import period_score

    sample = np.asarray(sample, dtype=np.float64)
    C, L = sample.shape
    scale_lengths = (_SCALE_ANCHORS * L).astype(int).tolist()

    # 尺度得分（论文口径：period_score(1, C, L) -> 8 维）
    try:
        x = torch.from_numpy(sample[None].astype(np.float32))
        scores = np.asarray(period_score(x, alpha=0.4), dtype=np.float64).ravel()
        scores = np.nan_to_num(scores, nan=0.0)
    except Exception:
        scores = np.zeros(8)
    selected = sorted(np.argsort(-scores)[:2].tolist())

    periods = []
    k = min(9, C)
    for i in range(k):
        row = sample[i]
        # STFT：高能量 bins 的能量质心 -> 主导短周期
        try:
            from scipy.signal import stft

            window_size = max(4, L // 2)
            f, _, Zxx = stft(
                row, fs=1, nperseg=window_size,
                noverlap=window_size - window_size // 4, nfft=8 * window_size,
            )
            power = np.abs(Zxx) ** 2
            bright = power >= np.percentile(power, 95)
            denom = np.sum(power * bright)
            if denom > 1e-12:
                wf = float(np.sum(f[:, None] * power * bright) / denom)
                stft_period = 1.0 / wf if wf > 1e-12 else None
            else:
                stft_period = None
        except Exception:
            stft_period = None
        # ACF：后半滞后区最强峰 -> 主导长周期
        acf_period = None
        if float(np.var(row)) >= 1e-12:
            try:
                from statsmodels.tsa.stattools import acf
                from scipy.signal import find_peaks

                acf_vals = np.nan_to_num(acf(row, nlags=L - 1, fft=True))
                peaks, props = find_peaks(acf_vals[L // 2:], height=0.2)
                if len(peaks):
                    best = peaks[int(np.argmax(props["peak_heights"]))] + L // 2
                    acf_period = int(best)
            except Exception:
                acf_period = None
        best = acf_period if acf_period is not None else stft_period
        periods.append(
            {
                "stft": round(stft_period, 1) if stft_period else None,
                "acf": int(acf_period) if acf_period else None,
                "best": round(best, 1) if best else None,
            }
        )

    result = {
        "scale_lengths": scale_lengths,
        "scale_scores": [round(float(s), 4) for s in scores],
        "selected_scales": selected,
        "periods": periods,
    }
    # NSV = 得分 ÷ 边际显存，min-max 归一化（论文 Eq. (nsv) 口径）
    if g_costs is not None and len(g_costs) == 8:
        g = np.asarray(g_costs, dtype=np.float64)
        raw = scores / np.maximum(g, 1e-6)
        rmin, rmax = raw.min(), raw.max()
        nsv = (raw - rmin) / max(rmax - rmin, 1e-12)
        result["nsv_scores"] = [round(float(v), 4) for v in nsv]
    return result


# ---------------------------------------------------------------------------
# 模型构造与特征提取
# ---------------------------------------------------------------------------
def _shapelets_config(len_ts: int) -> Dict[int, int]:
    """与 FedCSL_All.py 一致：8 尺度，每尺度 40 个 shapelet。"""
    return {
        int(i): 40
        for i in np.linspace(
            min(128, max(3, int(0.1 * len_ts))), int(0.8 * len_ts), 8, dtype=int
        )
    }


def _build_encoder(dataset: str):
    """在 CPU 上构造 LearningShapeletsCL（dist_measure='mix'）并返回实例。"""
    from train import LearningShapeletsCL

    samples, labels = load_train_data(dataset)
    n_ts, n_channels, len_ts = samples.shape
    num_classes = int(labels.max()) + 1
    encoder = LearningShapeletsCL(
        shapelets_size_and_len=_shapelets_config(len_ts),
        in_channels=n_channels,
        num_classes=num_classes,
        loss_func=None,  # 只做特征提取，不需要 loss
        dist_measure="mix",
        to_cuda=False,
        verbose=0,
        device=torch.device("cpu"),
    )
    return encoder


def _load_checkpoint(encoder, ckpt_rel: str) -> None:
    """strict=False 加载 checkpoint（与 FedCSL_All.py 的 _load_state_to_model 一致）。"""
    ckpt_path = _safe_ckpt_path(ckpt_rel)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "server_state" in state:
        state = state["server_state"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    encoder.model.load_state_dict(state, strict=False)
    encoder.model.eval()


def _safe_ckpt_path(ckpt_rel: str) -> Path:
    """checkpoint 相对路径 -> 绝对路径（限定在项目根内）。"""
    raw = (ckpt_rel or "").strip().replace("\\", "/")
    p = (PROJECT_ROOT / raw).resolve()
    try:
        p.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        raise ValueError("checkpoint path escapes project root")
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_rel}")
    return p


def extract_features(dataset: str, ckpt_rel: str) -> np.ndarray:
    """提取训练集全部特征 (N, D)。结果缓存为 .npy。"""
    ckpt_path = _safe_ckpt_path(ckpt_rel)
    samples, _ = load_train_data(dataset)

    cache_key = hashlib.sha1(
        f"{dataset}|{ckpt_rel}|{ckpt_path.stat().st_mtime:.3f}|{ckpt_path.stat().st_size}".encode()
    ).hexdigest()[:16]
    feat_path = CACHE_DIR / f"feat_{cache_key}.npy"
    if feat_path.is_file():
        return np.load(feat_path)

    encoder = _build_encoder(dataset)
    _load_checkpoint(encoder, ckpt_rel)

    t0 = time.time()
    feats = []
    batch = 256
    x = torch.from_numpy(samples)
    with torch.no_grad():
        for i in range(0, len(x), batch):
            feats.append(encoder.model(x[i : i + batch], optimize=None).numpy())
    feats = np.concatenate(feats, 0)
    np.save(feat_path, feats)
    print(
        f"[inference] features cached: {dataset} {ckpt_rel} -> {feats.shape} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    return feats


# ---------------------------------------------------------------------------
# 分类器（per-checkpoint 缓存）
# ---------------------------------------------------------------------------
def _fit_classifier(feats: np.ndarray, labels: np.ndarray):
    from sklearn.svm import LinearSVC

    clf = LinearSVC(C=1.0, max_iter=2000, dual="auto")
    clf.fit(feats, labels)
    return clf


def _classifier_cache_path(dataset: str, ckpt_rel: str) -> Path:
    ckpt_path = _safe_ckpt_path(ckpt_rel)
    key = hashlib.sha1(
        f"clf|{dataset}|{ckpt_rel}|{ckpt_path.stat().st_mtime:.3f}|{ckpt_path.stat().st_size}".encode()
    ).hexdigest()[:16]
    return CACHE_DIR / f"clf_{key}.pkl"


def get_classifier(dataset: str, ckpt_rel: str):
    import pickle

    p = _classifier_cache_path(dataset, ckpt_rel)
    if p.is_file():
        with p.open("rb") as f:
            return pickle.load(f)
    feats = extract_features(dataset, ckpt_rel)
    _, labels = load_train_data(dataset)
    clf = _fit_classifier(feats, labels)
    with p.open("wb") as f:
        pickle.dump(clf, f)
    return clf


def get_shapelets(dataset: str, ckpt_rel: str, scale_idx: int, limit: int = 12):
    """读取训练好的 shapelet 参数并返回波形（供前端可视化）。

    真实参数形状 (C, N, L) = (通道, shapelet, 长度)，前向用跨通道欧氏距离编码。
    返回该尺度前 ``limit`` 个 shapelet 的：
      * waves —— 真实参数切片：能量前 9 的通道 × 每个 shapelet 的波形 (channels[i], s, :)
      * channels —— 参与展示的通道下标（按该尺度总能量排序取前 9）
      * mean —— 跨通道平均（仅视觉摘要，非模型实际使用的量）
      * dominant —— 主能量通道波形（真实参数切片）
      * length —— shapelet 长度
    """
    with _LOCK:
        encoder = _get_encoder_cached(dataset, ckpt_rel)
        blocks = encoder.model.shapelets_euclidean.blocks
        if not 0 <= scale_idx < len(blocks):
            raise IndexError(f"scale {scale_idx} out of range [0, {len(blocks)})")
        blk = blocks[scale_idx]
        W = blk.shapelets.detach().numpy()  # (C, N, L)
        C, N, L = W.shape
        ch_energy = (W ** 2).sum(axis=(1, 2))  # (C,)
        ch_order = np.argsort(-ch_energy)
        show_ch = ch_order[: min(9, C)].tolist()
        dom_ch = int(ch_order[0])
        mean_w = W.mean(axis=0)  # (N, L) 仅视觉摘要
        n_show = min(int(limit), N)
        return {
            "dataset": dataset,
            "scale": int(scale_idx),
            "length": int(blk.shapelets_size),
            "num_shapelets": int(N),
            "channels": int(C),
            "shown_channels": show_ch,
            "dominant_channel": dom_ch,
            "shown": n_show,
            "shapelets": [
                {
                    "idx": int(i),
                    "mean": [round(float(v), 4) for v in mean_w[i]],
                    "dominant": [round(float(v), 4) for v in W[dom_ch, i]],
                    "waves": [
                        [round(float(v), 4) for v in W[ch, i]]
                        for ch in show_ch
                    ],
                }
                for i in range(n_show)
            ],
        }


def _mix_sub_blocks(model) -> List[tuple]:
    """mix 距离模型的三个子块（eu/cosine/cross-correlation），按槽位拼接顺序返回。

    每个尺度 40 槽被拆成 13 + 13 + 14 三份（blocks.py LearningShapeletsModelMixDistances），
    只看 shapelets_euclidean 会漏掉 2/3 的槽位。
    """
    if hasattr(model, "shapelets_euclidean"):
        return [
            ("eu", model.shapelets_euclidean),
            ("co", model.shapelets_cosine),
            ("cc", model.shapelets_cross_correlation),
        ]
    if hasattr(model, "shapelets_blocks"):
        return [("mix", model.shapelets_blocks)]
    raise ValueError("unknown shapelet model layout")


def get_shapelet_grid(dataset: str, ckpt_rel: str, points: int = 48) -> Dict[str, Any]:
    """全尺度 × 全槽位的 shapelet 波形摘要（供前端网格弹窗可视化）。

    读 encoder 的全部槽位（mix 模型 = eu + cosine + cross-correlation 三子块拼接，
    共 40/尺度 × 8 = 320 槽），每个槽位取跨通道均值 ``W.mean(axis=0)``
    （纯视觉摘要，非模型实际使用量），再用 np.interp 降采样到 ``points`` 个点。

    返回：
      * scales —— 每尺度 {scale, length, num_shapelets, waves: N×(points,),
        sources: N×(子块名)}
      * points —— 降采样点数
    前端叠加每客户端裁剪掩码（SAX plan / topm）后渲染，灰格 = 被裁剪的槽位。
    """
    points = max(8, min(int(points), 128))
    with _LOCK:
        encoder = _get_encoder_cached(dataset, ckpt_rel)
        model = encoder.model
        subs = _mix_sub_blocks(model)
        scales: List[Dict[str, Any]] = []
        n_scales = len(subs[0][1].blocks)
        for si in range(n_scales):
            length = int(subs[0][1].blocks[si].shapelets_size)
            waves: List[List[float]] = []
            sources: List[str] = []
            for name, sub in subs:
                blk = sub.blocks[si]
                raw = blk.shapelets
                if isinstance(raw, torch.nn.Conv1d):
                    # cross-correlation 块：Conv1d 权重 (N, C, L) -> (C, N, L)
                    W = raw.weight.detach().numpy().transpose(1, 0, 2)
                else:
                    W = raw.detach().numpy()  # (C, N, L)
                C, N, L = W.shape
                mean_w = W.mean(axis=0)  # (N, L) 仅视觉摘要
                xs = np.linspace(0, L - 1, points)
                idx = np.arange(L, dtype=np.float64)
                sub_waves = np.stack(
                    [np.interp(xs, idx, mean_w[i]) for i in range(N)]
                )
                waves += [[round(float(v), 4) for v in w] for w in sub_waves]
                sources += [name] * N
            scales.append(
                {
                    "scale": int(si),
                    "length": length,
                    "num_shapelets": len(waves),
                    "sources": sources,
                    "waves": waves,
                }
            )
        return {
            "dataset": dataset,
            "points": int(points),
            "scales": scales,
        }


# ---------------------------------------------------------------------------
# 对外推理接口
# ---------------------------------------------------------------------------
def _get_encoder_cached(dataset: str, ckpt_rel: str):
    """加载 encoder（内存 LRU 缓存 2 个）。构建+load 约 2-4s，仅首次发生。"""
    if ckpt_rel not in _ENCODER_CACHE:
        encoder = _build_encoder(dataset)
        _load_checkpoint(encoder, ckpt_rel)
        if len(_ENCODER_CACHE) >= 2:
            _ENCODER_CACHE.pop(next(iter(_ENCODER_CACHE)))
        _ENCODER_CACHE[ckpt_rel] = encoder
    return _ENCODER_CACHE[ckpt_rel]


def predict(dataset: str, ckpt_rel: str, index: int) -> Dict[str, Any]:
    """真实 bs=1 前向推理：单条样本过编码器 -> LinearSVC 打分 -> softmax。

    耗时分段返回：load_ms / forward_ms / svm_ms。
    分类器（LinearSVC）本身仍按论文评估口径在全训练集特征上拟合一次并缓存，
    因为无监督 checkpoint 不含分类头。
    """
    with _LOCK:
        t0 = time.time()
        samples, labels = load_train_data(dataset)
        if not 0 <= index < samples.shape[0]:
            raise IndexError(f"sample index {index} out of range [0, {samples.shape[0]})")

        encoder = _get_encoder_cached(dataset, ckpt_rel)
        clf = get_classifier(dataset, ckpt_rel)  # 首次拟合+缓存；之后毫秒级
        load_ms = int((time.time() - t0) * 1000)

        # ── 真实 bs=1 前向 ──
        t1 = time.time()
        x = torch.from_numpy(samples[index][None]).float()
        with torch.no_grad():
            feat = encoder.model(x, optimize=None).numpy()  # (1, D)
        forward_ms = int((time.time() - t1) * 1000)

        t2 = time.time()
        scores = clf.decision_function(feat)[0]  # (C,)
        if scores.ndim == 0:  # 二分类时 decision_function 返回标量
            scores = np.array([-float(scores), float(scores)])
        z = scores - scores.max()
        prob = np.exp(z) / np.exp(z).sum()
        order = np.argsort(-prob)
        svm_ms = int((time.time() - t2) * 1000)

        return {
            "dataset": dataset,
            "index": int(index),
            "label": int(labels[index]),
            "pred_class": int(order[0]),
            "correct": bool(order[0] == labels[index]),
            "scores": [{"class": int(c), "prob": float(prob[c])} for c in order],
            "feature_dim": int(feat.shape[1]),
            "load_ms": load_ms,
            "forward_ms": forward_ms,
            "svm_ms": svm_ms,
            "elapsed_ms": int((time.time() - t0) * 1000),
        }
