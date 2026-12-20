"""Shared time-series augmentation helpers for federated SSL and transfer runs."""
from __future__ import annotations

import numpy as np
import torch

try:
    import tsaug  # type: ignore
except Exception:  # pragma: no cover
    tsaug = None


def _make_aug(name: str, ts_l: int):
    if tsaug is None:
        return None
    seed = int(np.random.randint(2**31 - 1, dtype=np.int64))
    if name == "AddNoise":
        return tsaug.AddNoise(seed=seed)
    if name == "Crop":
        return tsaug.Crop(max(2, int(0.9 * ts_l)), seed=seed)
    if name == "Pool":
        return tsaug.Pool(seed=seed)
    if name == "Quantize":
        return tsaug.Quantize(seed=seed)
    if name == "TimeWarp":
        return tsaug.TimeWarp(seed=seed)
    raise ValueError(f"unknown augmentation: {name}")


def _resize_1d(vec: np.ndarray, out_len: int) -> np.ndarray:
    in_len = int(vec.shape[0])
    if in_len == out_len:
        return vec.copy()
    x_old = np.linspace(0.0, 1.0, in_len)
    x_new = np.linspace(0.0, 1.0, out_len)
    return np.interp(x_new, x_old, vec)


def _fallback_augment(name: str, arr: np.ndarray, ts_l: int) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    rng = np.random.default_rng(int(np.random.randint(2**31 - 1)))

    if name == "AddNoise":
        noise_scale = float(np.std(out) + 1e-6) * 0.03
        return out + rng.normal(0.0, noise_scale, size=out.shape).astype(np.float32)

    if name == "Crop":
        crop_len = max(2, int(0.9 * ts_l))
        for i in range(out.shape[0]):
            start = int(rng.integers(0, max(1, ts_l - crop_len + 1)))
            seg = out[i, start:start + crop_len, :]
            for c in range(out.shape[2]):
                out[i, :, c] = _resize_1d(seg[:, c], ts_l)
        return out

    if name == "Pool":
        if ts_l < 2:
            return out
        left = out[:, 0::2, :]
        right = out[:, 1::2, :]
        pair_len = min(left.shape[1], right.shape[1])
        pooled = 0.5 * (left[:, :pair_len, :] + right[:, :pair_len, :])
        for i in range(out.shape[0]):
            for c in range(out.shape[2]):
                out[i, :, c] = _resize_1d(pooled[i, :, c], ts_l)
        return out

    if name == "Quantize":
        levels = 16.0
        x_min = out.min(axis=1, keepdims=True)
        x_max = out.max(axis=1, keepdims=True)
        denom = np.maximum(x_max - x_min, 1e-6)
        norm = (out - x_min) / denom
        quant = np.round(norm * (levels - 1.0)) / (levels - 1.0)
        return quant * denom + x_min

    if name == "TimeWarp":
        scale = float(rng.uniform(0.8, 1.2))
        warped_len = max(2, int(ts_l * scale))
        for i in range(out.shape[0]):
            for c in range(out.shape[2]):
                warped = _resize_1d(out[i, :, c], warped_len)
                out[i, :, c] = _resize_1d(warped, ts_l)
        return out

    raise ValueError(f"unknown fallback augmentation: {name}")


def _ensure_ts_length(arr: np.ndarray, ts_l: int) -> np.ndarray:
    """Ensure augmented batch keeps the original temporal length ``ts_l``.

    tsaug 的某些增广（尤其是 Crop）会改变时间维长度；联邦训练与当前模型实现都要求
    输入保持固定长度，因此这里统一把结果 resize 回原始长度。
    输入/输出形状均约定为 ``(N, T, C)``。
    """
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 3:
        raise ValueError(f"expected 3D array (N,T,C), got shape={out.shape}")
    if out.shape[1] == ts_l:
        return out

    resized = np.empty((out.shape[0], ts_l, out.shape[2]), dtype=np.float32)
    for i in range(out.shape[0]):
        for c in range(out.shape[2]):
            resized[i, :, c] = _resize_1d(out[i, :, c], ts_l)
    return resized


def make_two_views(x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ops = ["AddNoise", "Crop", "Pool", "Quantize", "TimeWarp"]
    ts_l = int(x.size(2))
    arr = x.transpose(1, 2).detach().cpu().numpy()

    aug1 = str(np.random.choice(ops))
    aug2 = str(np.random.choice(ops))
    while aug2 == aug1:
        aug2 = str(np.random.choice(ops))

    aug1_impl = _make_aug(aug1, ts_l)
    aug2_impl = _make_aug(aug2, ts_l)
    if aug1_impl is not None and aug2_impl is not None:
        x_q = aug1_impl.augment(arr)
        x_k = aug2_impl.augment(arr)
    else:
        x_q = _fallback_augment(aug1, arr, ts_l)
        x_k = _fallback_augment(aug2, arr, ts_l)

    x_q = _ensure_ts_length(x_q, ts_l)
    x_k = _ensure_ts_length(x_k, ts_l)

    x_q = torch.from_numpy(np.asarray(x_q)).float().transpose(1, 2).to(device)
    x_k = torch.from_numpy(np.asarray(x_k)).float().transpose(1, 2).to(device)
    return x_q, x_k


def make_labeled_view(
    x: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    ops = ["AddNoise", "Crop", "Pool", "Quantize", "TimeWarp"]
    ts_l = int(x.size(2))
    arr = x.transpose(1, 2).detach().cpu().numpy()
    labels = np.random.randint(0, len(ops), size=arr.shape[0])
    out = np.asarray(arr, dtype=np.float32).copy()
    for idx, op_idx in enumerate(labels):
        op_name = ops[int(op_idx)]
        aug_impl = _make_aug(op_name, ts_l)
        if aug_impl is not None:
            aug_out = np.asarray(aug_impl.augment(arr[idx:idx + 1]), dtype=np.float32)
        else:
            aug_out = _fallback_augment(op_name, arr[idx:idx + 1], ts_l)
        out[idx:idx + 1] = _ensure_ts_length(aug_out, ts_l)
    x_deg = torch.from_numpy(out).float().transpose(1, 2).to(device)
    y_deg = torch.as_tensor(labels, dtype=torch.long, device=device)
    return x_deg, y_deg


__all__ = ["make_two_views", "make_labeled_view"]
