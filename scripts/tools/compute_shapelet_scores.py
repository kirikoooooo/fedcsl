#!/usr/bin/env python3
"""Compute opt-in Shapelet scores for structural pruning.

Subcommands
  sax-bank  Build SAX motif banks (sax_ig / sax_freq) on the training split.
  sax       Score a checkpoint's Shapelets against a SAX motif bank.
  dynamic   Score Shapelet update activity from consecutive round checkpoints.

All outputs are isolated JSON files; the default response-std pruner is not
modified.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.shapelet_knapsack import (  # noqa: E402
    extract_encoder_state,
    infer_shapelet_layout,
    torch_load,
    unwrap_state_dict,
)
from algo.shapelet_scoring import (  # noqa: E402
    build_sax_motif_banks,
    compute_dynamic_activity_scores,
    find_round_checkpoints,
    load_sax_motif_bank,
    save_sax_motif_bank,
    score_payload,
    score_shapelets_with_sax,
)


def _write_json(obj, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    os.replace(tmp, path)


def _load_checkpoint_layout(path: str):
    state = unwrap_state_dict(torch_load(path))
    encoder_state, is_wrapper = extract_encoder_state(state)
    layout = infer_shapelet_layout(encoder_state)
    return encoder_state, layout, is_wrapper


def _load_training_data(dataset: str, num_clients: int, alpha: float, seed: int):
    from dataset_utils import LoadDataset_Epilepsy, LoadDataset_HAR, LoadDataset_UEA

    warnings.filterwarnings("ignore")
    np.random.seed(int(seed) + 1)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        if dataset == "HAR":
            X_all, y_all, _Xt, _yt, _Xf, _yf = LoadDataset_HAR(num_clients, alpha)
        elif dataset == "Epilepsy-TSTCC":
            X_all, y_all, _Xt, _yt, _Xf, _yf = LoadDataset_Epilepsy(num_clients, alpha)
        else:
            X_all, y_all, _Xt, _yt, _Xf, _yf = LoadDataset_UEA(
                dataset, num_clients, dirchlet_alpha=alpha
            )
    if hasattr(X_all, "detach"):
        X_all = X_all.detach().cpu().numpy()
    return np.asarray(X_all, dtype=np.float32), np.asarray(y_all)


def _cmd_sax_bank(args) -> int:
    _state, layout, _is_wrapper = _load_checkpoint_layout(args.load_state)
    scale_lengths = [int(v) for v in layout["scale_lengths"]]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    t0 = time.perf_counter()
    X_all, y_all = _load_training_data(
        args.dataset, int(args.num_client), float(args.dirichlet_alpha), int(args.seed)
    )
    data_load_sec = float(time.perf_counter() - t0)
    if int(X_all.shape[1]) != int(layout["in_channels"]):
        raise SystemExit(
            f"dataset channels {X_all.shape[1]} != model channels {layout['in_channels']}"
        )
    print(
        f"[sax-bank] dataset={args.dataset} X={tuple(X_all.shape)} "
        f"scales={scale_lengths} methods={methods} data_load={data_load_sec:.1f}s",
        flush=True,
    )
    built = build_sax_motif_banks(
        X_all,
        y_all,
        scale_lengths,
        methods=methods,
        max_windows=int(args.max_windows),
        alphabet=int(args.alphabet),
        max_motifs=int(args.max_motifs),
        min_word_count=int(args.min_word_count),
        seed=int(args.seed),
    )
    os.makedirs(args.out_dir, exist_ok=True)
    paths = {}
    for method, bank in built["banks"].items():
        out_path = os.path.join(args.out_dir, f"motif_bank_{method}.json")
        bank = dict(bank)
        bank["data_load_sec"] = round(data_load_sec, 4)
        bank["build_sec"] = built["meta"]["build_sec"]
        save_sax_motif_bank(bank, out_path)
        paths[method] = out_path
        scale_stats = {
            str(scale): {
                "n_motifs": int(entry["stats"]["n_motifs"]),
                "n_windows": int(entry["stats"]["n_windows"]),
                "selected_coverage": round(float(entry["stats"]["selected_coverage"]), 4),
                "max_ig": round(float(entry["stats"]["max_ig"]), 5),
                "mean_ig": round(float(entry["stats"]["mean_ig"]), 5),
            }
            for scale, entry in bank["scales"].items()
        }
        print(f"[sax-bank] {method} -> {out_path} scales={scale_stats}", flush=True)
    meta = dict(built["meta"])
    meta.update(
        {
            "dataset": args.dataset,
            "data_load_sec": round(data_load_sec, 4),
            "outputs": paths,
        }
    )
    _write_json(meta, os.path.join(args.out_dir, "motif_bank_meta.json"))
    print(
        f"[sax-bank] DONE total={time.perf_counter() - t0:.1f}s "
        f"build={built['meta']['build_sec']:.1f}s",
        flush=True,
    )
    return 0


def _cmd_sax(args) -> int:
    encoder_state, layout, is_wrapper = _load_checkpoint_layout(args.load_state)
    bank = load_sax_motif_bank(args.motif_bank)
    print(
        f"[sax-score] load_state={args.load_state} wrapper={is_wrapper} "
        f"method={args.method} scales={list(layout['shapelets_size_and_len'].items())}",
        flush=True,
    )
    result = score_shapelets_with_sax(
        encoder_state,
        bank,
        layout,
        method=args.method,
        max_channels=args.max_channels,
    )
    payload = {
        "schema_version": 1,
        "dataset": args.dataset,
        "source_checkpoint": os.path.abspath(args.load_state),
        "motif_bank": os.path.abspath(args.motif_bank),
        "score_source": "sax_pattern_prior",
        "method": args.method,
        "scores": score_payload(result["scores"]),
        "aux": {
            str(int(length)): {
                str(branch): values for branch, values in branch_map.items()
            }
            for length, branch_map in result["aux"].items()
        },
        "meta": result["meta"],
        "pooled_channel_stats": {
            str(int(length)): {
                str(branch): values for branch, values in branch_map.items()
            }
            for length, branch_map in result["pooled_channel_stats"].items()
        },
    }
    _write_json(payload, args.out)
    print(
        f"[sax-score] DONE -> {args.out} scoring_sec={result['meta']['scoring_sec']:.2f} "
        f"summary={result['meta']['score_summary_by_branch']}",
        flush=True,
    )
    return 0


def _resolve_rounds(args):
    if args.round_checkpoints:
        items = []
        for token in args.round_checkpoints.split(","):
            token = token.strip()
            if not token:
                continue
            match = __import__("re").search(r"_round(\d+)\.pt$", os.path.basename(token))
            if not match:
                raise SystemExit(f"cannot infer round number from {token}")
            items.append((int(match.group(1)), token))
        items.sort(key=lambda item: item[0])
        return items
    if not args.round_dir:
        raise SystemExit("provide --round-dir or --round-checkpoints")
    items = find_round_checkpoints(args.round_dir, args.pattern)
    if not items:
        raise SystemExit(f"no round checkpoints found in {args.round_dir} matching {args.pattern}")
    return items


def _cmd_dynamic(args) -> int:
    rounds = _resolve_rounds(args)
    if len(rounds) < 2:
        raise SystemExit(f"need at least two round checkpoints, found {len(rounds)}")
    layout_source = args.load_state or rounds[-1][1]
    _state, layout, _is_wrapper = _load_checkpoint_layout(layout_source)
    print(
        f"[dynamic-score] rounds={len(rounds)} ({rounds[0][0]}..{rounds[-1][0]}) "
        f"device={args.device} layout_source={layout_source}",
        flush=True,
    )
    result = compute_dynamic_activity_scores(
        rounds,
        layout,
        device=args.device,
        include_cc_bias=not bool(args.no_include_cc_bias),
    )
    cost = result["scoring_cost"]
    meta = dict(result["meta"])
    meta.update(
        {
            "dataset": args.dataset,
            "layout_source": os.path.abspath(layout_source),
            "scoring_cost_summary": {
                key: cost.get(key)
                for key in (
                    "device",
                    "cuda_measured",
                    "n_transitions",
                    "score_cuda_sec",
                    "extract_to_device_sec",
                    "checkpoint_load_sec",
                    "total_per_transition_sec",
                    "cuda_peak_total_mb",
                    "cuda_peak_extra_mb",
                    "total_wall_sec",
                )
            },
        }
    )
    payload = {
        "schema_version": 1,
        "dataset": args.dataset,
        "source_rounds": [int(r) for r, _ in rounds],
        "score_source": "dynamic_activity",
        "method": "dynamic_activity",
        "scores": score_payload(result["scores"]),
        "aux": {
            str(int(length)): {
                str(branch): values for branch, values in branch_map.items()
            }
            for length, branch_map in result["aux"].items()
        },
        "meta": meta,
        "scoring_cost": cost,
        "round_manifest": result["round_manifest"],
    }
    _write_json(payload, args.out)
    if args.cost_out:
        _write_json(cost, args.cost_out)
    print(
        f"[dynamic-score] DONE -> {args.out} "
        f"score_cuda={cost['score_cuda_sec']} extract={cost['extract_to_device_sec']} "
        f"peak_extra_mb={cost['cuda_peak_extra_mb']} "
        f"summary={result['meta']['score_summary_by_branch']}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_bank = sub.add_parser("sax-bank", help="Build SAX motif bank(s) on training data")
    p_bank.add_argument("--dataset", required=True)
    p_bank.add_argument("--load-state", required=True, help="Checkpoint used only to infer scales/channels")
    p_bank.add_argument("--out-dir", required=True)
    p_bank.add_argument("--methods", default="sax_ig,sax_freq")
    p_bank.add_argument("--num-client", type=int, default=10)
    p_bank.add_argument("--dirichlet-alpha", type=float, default=0.1)
    p_bank.add_argument("--max-windows", type=int, default=4096)
    p_bank.add_argument("--alphabet", type=int, default=4)
    p_bank.add_argument("--max-motifs", type=int, default=64)
    p_bank.add_argument("--min-word-count", type=int, default=4)
    p_bank.add_argument("--seed", type=int, default=42)
    p_bank.set_defaults(func=_cmd_sax_bank)

    p_sax = sub.add_parser("sax", help="Score Shapelets against a SAX motif bank")
    p_sax.add_argument("--dataset", default="")
    p_sax.add_argument("--load-state", required=True)
    p_sax.add_argument("--motif-bank", required=True)
    p_sax.add_argument("--method", choices=["sax_ig", "sax_freq"], required=True)
    p_sax.add_argument("--out", required=True)
    p_sax.add_argument("--max-channels", type=int, default=None)
    p_sax.set_defaults(func=_cmd_sax)

    p_dyn = sub.add_parser("dynamic", help="Score Shapelet update activity from round checkpoints")
    p_dyn.add_argument("--dataset", default="")
    p_dyn.add_argument("--round-dir", default=None)
    p_dyn.add_argument("--pattern", default="*_round*.pt")
    p_dyn.add_argument("--round-checkpoints", default=None, help="Comma-separated checkpoint paths")
    p_dyn.add_argument("--load-state", default=None, help="Optional checkpoint used only for layout")
    p_dyn.add_argument("--out", required=True)
    p_dyn.add_argument("--cost-out", default=None)
    p_dyn.add_argument("--device", default="cuda:0")
    p_dyn.add_argument("--no-include-cc-bias", action="store_true")
    p_dyn.set_defaults(func=_cmd_dynamic)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
