#!/usr/bin/env python3
"""Extract a task-model encoder state dict from an SSL checkpoint.

Usage:
    strip_ssl_ckpt.py <input-glob> <output.pt>

SSL runners save states with prefixes such as ``encoder.`` plus auxiliary
teacher/projector parameters. The downstream federated model expects the
bare encoder keys. This utility accepts one or more shell-expanded inputs
(or an unexpanded glob), chooses the newest file, normalizes common state
wrappers, and writes a plain PyTorch state dict.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch


def _load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _state_candidates(obj):
    if not isinstance(obj, dict):
        return
    yield obj
    for key in (
        "state_dict",
        "model_state_dict",
        "encoder_state",
        "encoder_state_dict",
        "server_state",
        "server_model_state",
    ):
        value = obj.get(key)
        if isinstance(value, dict):
            yield value


def _normalize(state: dict) -> dict:
    items = [(str(key), value) for key, value in state.items() if hasattr(value, "shape")]
    for prefix in ("module.", "model."):
        if items and all(name.startswith(prefix) for name, _ in items):
            items = [(name[len(prefix):], value) for name, value in items]
    has_wrapper_encoder = any(name.startswith("encoder.") for name, _ in items)
    out = {}
    for name, value in items:
        if has_wrapper_encoder:
            if not name.startswith("encoder."):
                continue
            name = name[len("encoder."):]
        elif name.startswith("encoder."):
            name = name[len("encoder."):]
        if name.startswith((
            "target_encoder.",
            "target_projector.",
            "predictor.",
            "projector.",
            "prototypes.",
            "queue_ptr",
            "feature_queue",
        )):
            continue
        out[name] = value.detach().cpu()
    return out


def _expand_inputs(paths):
    resolved = []
    for pattern in paths:
        matches = glob.glob(pattern)
        resolved.extend(matches if matches else [pattern])
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="checkpoint files or glob pattern(s)")
    parser.add_argument("output", help="destination .pt path")
    args = parser.parse_args()

    candidates = [p for p in _expand_inputs(args.inputs) if os.path.isfile(p)]
    if not candidates:
        print(f"[strip-ssl] no checkpoint matched: {args.inputs}", file=sys.stderr)
        return 2
    source = max(candidates, key=lambda p: os.path.getmtime(p))
    obj = _load(source)

    best = {}
    for candidate in _state_candidates(obj):
        normalized = _normalize(candidate)
        if len(normalized) > len(best):
            best = normalized
    if not best:
        print(f"[strip-ssl] no tensor state found in {source}", file=sys.stderr)
        return 3

    parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(parent, exist_ok=True)
    tmp = args.output + ".tmp"
    torch.save(best, tmp)
    os.replace(tmp, args.output)
    print(f"[strip-ssl] {source} -> {args.output} ({len(best)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
