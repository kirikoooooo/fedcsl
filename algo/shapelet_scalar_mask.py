"""Scalar-parameter pruning masks for complete-Shapelet baselines.

The two baselines in this module do not prune whole Shapelet slots.  Instead,
they prune individual scalar entries inside the Shapelet template tensors
(``D * L`` entries per complete Shapelet) and match the exact number of scalar
parameters deleted by the reference global Knapsack plan.  Tensor shapes and
slot counts remain unchanged.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Sequence

import numpy as np
import torch

from .shapelet_knapsack import (
    _BLOCK_KEY_RE,
    extract_encoder_state,
    infer_shapelet_layout,
    torch_load,
    unwrap_state_dict,
)
from blocks import normalize_scalar_mask_mode, iter_scalar_mask_blocks


_BRANCH_RANK = {"euclidean": 0, "cosine": 1, "cross_correlation": 2}
_BRANCH_NAME = {"euclidean": "eu", "cosine": "co", "cross_correlation": "cc"}


class ScalarMask(OrderedDict):
    """Ordered mapping of Shapelet tensor masks with persisted mode metadata."""

    def __init__(
        self,
        masks: Mapping[str, Any] | None = None,
        *,
        mask_mode: str = "zero_fill",
        metadata: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        self.mask_mode = normalize_scalar_mask_mode(mask_mode)
        self.metadata = dict(metadata or {})
        if masks:
            for key, value in masks.items():
                self[str(key)] = torch.as_tensor(value, dtype=torch.bool).detach().cpu()


def mask_mode_of(mask_map: Mapping[str, Any] | None, default: str = "zero_fill") -> str:
    if mask_map is None:
        return normalize_scalar_mask_mode(default)
    mode = getattr(mask_map, "mask_mode", None)
    if mode is None and isinstance(mask_map, Mapping):
        mode = mask_map.get("mask_mode") if set(mask_map.keys()) == {"mask_mode"} else None
    return normalize_scalar_mask_mode(mode or default)


def coerce_scalar_mask(
    value: str | Mapping[str, Any] | "ScalarMask" | None,
    *,
    mask_mode: str | None = None,
) -> "ScalarMask" | None:
    if value is None:
        return None
    if isinstance(value, str):
        loaded = load_scalar_mask(value)
        if mask_mode is not None:
            loaded.mask_mode = normalize_scalar_mask_mode(mask_mode)
        return loaded
    if isinstance(value, ScalarMask):
        return ScalarMask(
            value,
            mask_mode=mask_mode if mask_mode is not None else value.mask_mode,
            metadata=value.metadata,
        )
    if isinstance(value, Mapping) and "masks" in value:
        payload = dict(value)
        raw_masks = payload.pop("masks")
        return ScalarMask(
            raw_masks,
            mask_mode=mask_mode if mask_mode is not None else payload.get("mask_mode", "zero_fill"),
            metadata={k: v for k, v in payload.items() if k != "mask_mode"},
        )
    if isinstance(value, Mapping):
        return ScalarMask(value, mask_mode=mask_mode or "zero_fill")
    raise TypeError(f"unsupported scalar mask object: {type(value).__name__}")


def _shapelet_key_meta(key: str, layout: Mapping[str, Any]):
    match = _BLOCK_KEY_RE.match(str(key))
    if not match:
        return None
    branch_raw, block_raw = match.groups()
    block_index = int(block_raw)
    scale_lengths = list(layout["scale_lengths"])
    if block_index < 0 or block_index >= len(scale_lengths):
        return None
    return (
        int(scale_lengths[block_index]),
        int(_BRANCH_RANK[branch_raw]),
        str(_BRANCH_NAME[branch_raw]),
        int(block_index),
    )


def ordered_shapelet_tensor_keys(
    encoder_state: Mapping[str, Any], layout: Mapping[str, Any] | None = None
) -> list[tuple[str, torch.Tensor]]:
    """Return Shapelet-template tensor keys in deterministic scale/branch order."""
    if layout is None:
        layout = infer_shapelet_layout(encoder_state)
    found = []
    for key, value in encoder_state.items():
        if not torch.is_tensor(value):
            continue
        meta = _shapelet_key_meta(str(key), layout)
        if meta is None:
            continue
        found.append((meta, str(key), value))
    found.sort(key=lambda item: (item[0][0], item[0][1], item[0][2], item[1]))
    return [(key, value) for _, key, value in found]


def shapelet_parameter_count(encoder_state: Mapping[str, Any]) -> int:
    layout = infer_shapelet_layout(encoder_state)
    return int(sum(int(value.numel()) for _, value in ordered_shapelet_tensor_keys(encoder_state, layout)))


def build_scalar_prune_masks(
    encoder_state: Mapping[str, Any],
    n_prune: int,
    *,
    method: str = "magnitude",
    seed: int = 42,
    mask_mode: str = "zero_fill",
) -> dict[str, Any]:
    """Build scalar masks that prune exactly ``n_prune`` Shapelet-template entries.

    ``method='magnitude'`` removes the globally smallest absolute Shapelet
    weights.  ``method='random'`` removes a uniformly random subset of the same
    size.  Both operate on individual scalar parameter points and leave the
    complete Shapelet tensor shape and slot count unchanged.
    """
    method = str(method).lower()
    if method not in {"magnitude", "random"}:
        raise ValueError("scalar prune method must be 'magnitude' or 'random'")

    layout = infer_shapelet_layout(encoder_state)
    entries = ordered_shapelet_tensor_keys(encoder_state, layout)
    if not entries:
        raise ValueError("no Shapelet template parameters found in encoder state")

    flat_arrays = []
    key_slices: list[tuple[str, tuple[int, ...], int, int]] = []
    offset = 0
    for key, tensor in entries:
        flat = tensor.detach().cpu().float().reshape(-1).numpy()
        flat_arrays.append(flat)
        key_slices.append((key, tuple(int(d) for d in tensor.shape), offset, offset + int(flat.size)))
        offset += int(flat.size)

    total_parameters = int(offset)
    n_prune = int(n_prune)
    if n_prune < 0 or n_prune > total_parameters:
        raise ValueError(
            f"n_prune={n_prune} is outside [0, {total_parameters}] Shapelet parameters"
        )

    if n_prune == 0:
        selected = np.empty(0, dtype=np.int64)
    elif method == "magnitude":
        scores = np.concatenate([np.abs(arr) for arr in flat_arrays], axis=0)
        selected = np.argsort(scores, kind="stable")[:n_prune].astype(np.int64, copy=False)
    else:
        rng = np.random.default_rng(int(seed))
        selected = rng.permutation(total_parameters)[:n_prune].astype(np.int64, copy=False)

    selected_flat = np.zeros(total_parameters, dtype=bool)
    if n_prune:
        selected_flat[selected] = True

    masks: Dict[str, torch.Tensor] = OrderedDict()
    per_branch = {
        branch: {"original_parameters": 0, "deleted_parameters": 0, "retained_parameters": 0}
        for branch in ("eu", "co", "cc")
    }
    per_scale_map: Dict[int, dict[str, int]] = OrderedDict()
    for length in layout["scale_lengths"]:
        per_scale_map[int(length)] = {
            "scale_length": int(length),
            "original_parameters": 0,
            "deleted_parameters": 0,
            "retained_parameters": 0,
            "original_slots": int(layout["shapelets_size_and_len"][int(length)]),
            "deleted_slots": 0,
            "retained_slots": int(layout["shapelets_size_and_len"][int(length)]),
        }

    for key, shape, start, end in key_slices:
        chunk = selected_flat[start:end]
        keep = (~chunk).reshape(shape)
        masks[key] = torch.from_numpy(keep.copy())
        meta = _shapelet_key_meta(key, layout)
        length = int(meta[0])
        branch = str(meta[2])
        n_orig = int(end - start)
        n_del = int(chunk.sum())
        n_keep = n_orig - n_del
        per_branch[branch]["original_parameters"] += n_orig
        per_branch[branch]["deleted_parameters"] += n_del
        per_branch[branch]["retained_parameters"] += n_keep
        per_scale_map[length]["original_parameters"] += n_orig
        per_scale_map[length]["deleted_parameters"] += n_del
        per_scale_map[length]["retained_parameters"] += n_keep

    stats = {
        "pruning_unit": "scalar_parameter",
        "slot_policy": "unchanged",
        "mask_mode": normalize_scalar_mask_mode(mask_mode),
        "total_parameters": int(total_parameters),
        "deleted_parameters": int(n_prune),
        "retained_parameters": int(total_parameters - n_prune),
        "actual_prune_rate": float(n_prune) / float(total_parameters) if total_parameters else 0.0,
        "deleted_slots": 0,
        "slot_prune_rate": 0.0,
        "per_scale": list(per_scale_map.values()),
        "per_branch": per_branch,
    }
    return {
        "masks": ScalarMask(masks, mask_mode=mask_mode, metadata=stats),
        "stats": stats,
        "layout": layout,
        "entries": entries,
    }


def build_partial_block_masks(
    pruned_encoder_state: Mapping[str, Any],
    partial_specs: Sequence[Mapping[str, Any]],
) -> ScalarMask:
    """Build a skipmask in the physically-pruned layout for partial Shapelet slots."""
    layout = infer_shapelet_layout(pruned_encoder_state)
    entries = ordered_shapelet_tensor_keys(pruned_encoder_state, layout)
    masks: Dict[str, torch.Tensor] = OrderedDict()
    for key, tensor in entries:
        masks[str(key)] = torch.ones(tuple(tensor.shape), dtype=torch.bool)

    for spec in partial_specs:
        key = str(spec["key"])
        if key not in masks:
            raise KeyError(f"partial block mask key not found in pruned encoder: {key}")
        mask = masks[key]
        slot_index = int(spec["slot_index"])
        coords = torch.as_tensor(spec["coordinate_indices"], dtype=torch.long).reshape(-1)
        if coords.numel() == 0:
            continue
        match = _BLOCK_KEY_RE.match(key)
        if not match:
            raise ValueError(f"partial block mask key is not a Shapelet tensor: {key}")
        branch_raw = match.group(1)
        if branch_raw == "cross_correlation":
            if slot_index < 0 or slot_index >= int(mask.shape[0]):
                raise IndexError(f"{key}: slot {slot_index} outside {mask.shape[0]}")
            length = int(mask.shape[2])
            channels = int(mask.shape[1])
            total_block = channels * length
            if int(coords.max().item()) >= total_block:
                raise IndexError(f"{key}: coordinate outside block size {total_block}")
            channel = torch.div(coords, length, rounding_mode="floor")
            time_index = coords - channel * length
            mask[slot_index, channel, time_index] = False
        else:
            if slot_index < 0 or slot_index >= int(mask.shape[1]):
                raise IndexError(f"{key}: slot {slot_index} outside {mask.shape[1]}")
            channels = int(mask.shape[0])
            length = int(mask.shape[2])
            total_block = channels * length
            if int(coords.max().item()) >= total_block:
                raise IndexError(f"{key}: coordinate outside block size {total_block}")
            channel = torch.div(coords, length, rounding_mode="floor")
            time_index = coords - channel * length
            mask[channel, slot_index, time_index] = False
    return ScalarMask(masks, mask_mode="skipmask")


def _mask_for_name(name: str, mask_map: Mapping[str, Any]) -> torch.Tensor | None:
    key = str(name)
    if key in mask_map:
        return torch.as_tensor(mask_map[key], dtype=torch.bool)
    if key.startswith("encoder."):
        sub = key[len("encoder."):]
        if sub in mask_map:
            return torch.as_tensor(mask_map[sub], dtype=torch.bool)
    if key.startswith("target_encoder."):
        sub = key[len("target_encoder."):]
        if sub in mask_map:
            return torch.as_tensor(mask_map[sub], dtype=torch.bool)
    return None


def apply_scalar_masks_to_state_dict(
    state_dict: Mapping[str, Any],
    mask_map: Mapping[str, Any],
    *,
    clone: bool = True,
) -> Dict[str, Any]:
    """Return a state dict with masked Shapelet tensor entries zeroed."""
    raw = unwrap_state_dict(dict(state_dict))
    out: Dict[str, Any] = OrderedDict()
    matched: set[str] = set()
    for key, value in raw.items():
        mask = _mask_for_name(str(key), mask_map) if torch.is_tensor(value) else None
        if mask is not None:
            if tuple(mask.shape) != tuple(value.shape):
                raise ValueError(
                    f"scalar mask shape mismatch for {key}: {tuple(mask.shape)} != {tuple(value.shape)}"
                )
            matched_key = str(key)
            if matched_key.startswith("encoder."):
                matched_key = matched_key[len("encoder."):]
            elif matched_key.startswith("target_encoder."):
                matched_key = matched_key[len("target_encoder."):]
            matched.add(matched_key)
            mask_cast = mask.to(device=value.device, dtype=value.dtype)
            out[key] = value * mask_cast
        elif torch.is_tensor(value) and clone:
            out[key] = value.detach().clone()
        else:
            out[key] = value
    missing = set(str(k) for k in mask_map) - matched
    if missing:
        raise KeyError(f"scalar mask keys not found in state dict: {sorted(missing)[:5]}")
    return out


def apply_scalar_masks_to_param_mapping(
    param_map: MutableMapping[str, torch.Tensor],
    mask_map: Mapping[str, Any],
) -> int:
    """Zero masked entries in-place for a name->tensor mapping (e.g. public_model_params)."""
    matched: set[str] = set()
    changed = 0
    for name, tensor in list(param_map.items()):
        mask = _mask_for_name(str(name), mask_map)
        if mask is None or not torch.is_tensor(tensor):
            continue
        if tuple(mask.shape) != tuple(tensor.shape):
            raise ValueError(
                f"scalar mask shape mismatch for {name}: {tuple(mask.shape)} != {tuple(tensor.shape)}"
            )
        mask_cast = mask.to(device=tensor.device, dtype=tensor.dtype)
        with torch.no_grad():
            tensor.mul_(mask_cast)
        matched_key = str(name)
        if matched_key.startswith("encoder."):
            matched_key = matched_key[len("encoder."):]
        elif matched_key.startswith("target_encoder."):
            matched_key = matched_key[len("target_encoder."):]
        matched.add(matched_key)
        changed += 1
    missing = set(str(k) for k in mask_map) - matched
    if missing:
        raise KeyError(f"scalar mask keys not found in parameter mapping: {sorted(missing)[:5]}")
    return changed


def apply_scalar_masks_to_model(
    model: torch.nn.Module,
    mask_map: Mapping[str, Any],
    mask_mode: str | None = None,
) -> int:
    """Zero masked Shapelet parameters and keep them zero via gradient hooks.

    The hook multiplies gradients by the same 0/1 mask.  With the experiment
    protocol's SGD settings (``weight_decay=0`` and ``momentum=0``), masked
    entries are therefore fixed at zero throughout recovery training.
    """
    mode = mask_mode_of(mask_map) if mask_mode is None else normalize_scalar_mask_mode(mask_mode)
    params = {str(name): param for name, param in model.named_parameters()}
    matched: set[str] = set()
    changed = 0
    for key, raw_mask in mask_map.items():
        sub = str(key)
        candidates = [sub, f"encoder.{sub}", f"target_encoder.{sub}"]
        key_matches = 0
        for name in candidates:
            param = params.get(name)
            if param is None:
                continue
            key_matches += 1
            mask = torch.as_tensor(raw_mask, dtype=torch.bool)
            if tuple(mask.shape) != tuple(param.shape):
                raise ValueError(
                    f"scalar mask shape mismatch for {name}: {tuple(mask.shape)} != {tuple(param.shape)}"
                )
            mask_cast = mask.to(device=param.device, dtype=param.dtype)
            with torch.no_grad():
                param.data.mul_(mask_cast)
            mask_float = mask.to(dtype=torch.float32).detach().clone()
            if param.requires_grad and not getattr(param, "_shapelet_scalar_mask_hooked", False):

                def _grad_hook(grad, _param=param):
                    active = getattr(_param, "_shapelet_scalar_mask_float", None)
                    if active is None:
                        return grad
                    return grad * active.to(device=grad.device, dtype=grad.dtype)

                param.register_hook(_grad_hook)
                try:
                    param._shapelet_scalar_mask_hooked = True
                except Exception:
                    pass
            try:
                param._shapelet_scalar_mask_float = mask_float
            except Exception:
                pass
            changed += 1
        if key_matches:
            matched.add(sub)
    missing = set(str(k) for k in mask_map) - matched
    if missing:
        raise KeyError(f"scalar mask keys not found in model parameters: {sorted(missing)[:5]}")

    blocks = dict(iter_scalar_mask_blocks(model))
    block_updated = 0
    for key, raw_mask in mask_map.items():
        match = _BLOCK_KEY_RE.match(str(key))
        if not match:
            continue
        branch_raw, block_index = match.groups()
        expected_suffix = f"shapelets_{branch_raw}.blocks.{int(block_index)}"
        for mod_name, block in blocks.items():
            if (
                mod_name == expected_suffix
                or mod_name.endswith("." + expected_suffix)
                or mod_name.startswith("encoder." + expected_suffix)
                or mod_name.startswith("target_encoder." + expected_suffix)
            ):
                block.set_scalar_mask(raw_mask, mode)
                block_updated += 1
    return changed


def save_scalar_mask(mask_map: Mapping[str, Any], path: str, **metadata: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    mode = normalize_scalar_mask_mode(metadata.pop("mask_mode", mask_mode_of(mask_map)))
    existing_metadata = dict(getattr(mask_map, "metadata", {}) or {})
    existing_metadata.update(metadata)
    payload = {
        "schema_version": 1,
        "unit": "scalar_parameter",
        "mask_mode": mode,
        **existing_metadata,
        "masks": {
            str(key): torch.as_tensor(value, dtype=torch.bool).detach().cpu()
            for key, value in mask_map.items()
        },
    }
    torch.save(payload, path)


def load_scalar_mask(path: str) -> ScalarMask:
    obj = torch_load(path)
    if isinstance(obj, dict) and "masks" in obj:
        raw_masks = obj["masks"]
        mask_mode = obj.get("mask_mode", "zero_fill")
        metadata = {k: v for k, v in obj.items() if k not in {"masks", "mask_mode"}}
    elif isinstance(obj, dict):
        raw_masks = obj
        mask_mode = "zero_fill"
        metadata = {}
    else:
        raise ValueError(f"invalid scalar mask file: {path}")
    if not isinstance(raw_masks, dict) or not raw_masks:
        raise ValueError(f"scalar mask file has no masks: {path}")
    return ScalarMask(raw_masks, mask_mode=mask_mode, metadata=metadata)


def state_dict_masked_positions_zero(
    state_dict: Mapping[str, Any], mask_map: Mapping[str, Any]
) -> dict[str, int]:
    """Check that all masked positions are exactly zero in a checkpoint state dict."""
    raw = unwrap_state_dict(dict(state_dict))
    checked: Dict[str, int] = {}
    for key, value in raw.items():
        if not torch.is_tensor(value) or not value.is_floating_point():
            continue
        mask = _mask_for_name(str(key), mask_map)
        if mask is None:
            continue
        if tuple(mask.shape) != tuple(value.shape):
            raise ValueError(f"mask shape mismatch for {key}")
        pruned_values = value.detach().cpu()[~mask]
        n_nonzero = int((pruned_values != 0).sum().item())
        checked[str(key)] = n_nonzero
    return checked
