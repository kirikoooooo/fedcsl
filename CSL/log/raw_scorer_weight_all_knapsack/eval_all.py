"""Inference-only raw-stat MoE weighting on every knapsack-MoE checkpoint."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CSL = HERE.parents[1]
LOG = CSL / "log"
sys.path.insert(0, str(CSL))
sys.path.insert(0, str(LOG / "scorer_weight_multi_infer"))

from eval_multi_infer import (  # noqa: E402
    apply_module_weights,
    build_encoder,
    encode_all,
    l2,
    leak_raw,
    load_series,
    pool_mean_std,
    probe,
    scorer_logits,
    softmax_np,
    weight_stats,
)
from moe_scorer import MoELinearModuleScorer  # noqa: E402

ALGO_DIRS = (
    "moe_knapsack",
    "moe_knapsack_noise",
    "moe_knapsack_noise_s0p25",
)


def discover_jobs():
    jobs = []
    for path in sorted(LOG.rglob("fedavg_model.pt")):
        algo = path.parent.name
        if algo not in ALGO_DIRS:
            continue
        rel = path.relative_to(LOG)
        jobs.append(
            {
                "ckpt": path,
                "algo_dir": algo,
                "rel": str(rel).replace("\\", "/"),
            }
        )
    return jobs


def build_scorer(ckpt: dict, device: torch.device) -> MoELinearModuleScorer:
    n_modules = len(ckpt["shapelets_size_and_len"])
    if ckpt["args"].get("dist_measure") == "mix":
        n_modules *= 3
    state = ckpt["aggregated_scorer_state"]
    noisy = "noise_linear.weight" in state
    scorer = MoELinearModuleScorer(
        in_channels=int(ckpt["in_channels"]),
        n_modules=n_modules,
        noisy_gating=noisy,
        noise_epsilon=float(ckpt["args"].get("scorer_noise_epsilon", 1e-2)),
        noise_scale=float(ckpt["args"].get("scorer_noise_scale", 1.0)),
    )
    scorer.load_state_dict(state)
    scorer.to(device)
    scorer.eval()
    return scorer


def parse_meta(job: dict, ckpt: dict) -> dict:
    args = ckpt["args"]
    rel = Path(job["rel"])
    parts = rel.parts
    group = parts[0]
    if len(parts) > 1 and parts[1] in ("alpha0p1", "seeds", "noisy"):
        group = f"{parts[0]}/{parts[1]}"
        if parts[1] == "noisy" and len(parts) > 2 and parts[2] in ("scale0p25", "scale_sweep"):
            group = f"{group}/{parts[2]}"
    budget = next((p for p in parts if p.startswith("budget")), "")
    return {
        "group": group,
        "dataset": args.get("dataset"),
        "seed": int(args.get("seed", 42)),
        "alpha": float(args.get("alpha", 1.0)),
        "budget": budget,
        "dist_measure": args.get("dist_measure"),
        "algo_dir": job["algo_dir"],
    }


def eval_one(job: dict, data: dict, device: torch.device) -> dict:
    ckpt = torch.load(job["ckpt"], map_location="cpu")
    encoder = build_encoder(ckpt, device)
    scorer = build_scorer(ckpt, device)
    dist = ckpt["args"]["dist_measure"]
    ssl = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    t0 = time.time()
    feat_tr = encode_all(encoder, data["z_train"], device)
    feat_te = encode_all(encoder, data["z_test"], device)
    raw_w_tr = softmax_np(scorer_logits(scorer, pool_mean_std(data["raw_train"]), device))
    raw_w_te = softmax_np(scorer_logits(scorer, pool_mean_std(data["raw_test"]), device))
    ytr, yte = data["y_train"], data["y_test"]
    eq_tr, eq_te = l2(feat_tr), l2(feat_te)
    raw_tr = apply_module_weights(feat_tr, raw_w_tr, dist, ssl)
    raw_te = apply_module_weights(feat_te, raw_w_te, dist, ssl)
    leak_tr = leak_raw(feat_tr, data["raw_train"])
    leak_te = leak_raw(feat_te, data["raw_test"])
    equal_acc = probe(eq_tr, eq_te, ytr, yte, device)[1]
    raw_acc = probe(raw_tr, raw_te, ytr, yte, device)[1]
    leak_acc = probe(leak_tr, leak_te, ytr, yte, device)[1]
    raw_std = float(data["raw_test"].mean(axis=-1).std(axis=0).mean())
    return {
        **parse_meta(job, ckpt),
        "equal_test_acc": equal_acc,
        "raw_test_acc": raw_acc,
        "raw_delta": raw_acc - equal_acc,
        "leak_test_acc": leak_acc,
        "leak_delta": leak_acc - equal_acc,
        "raw_weight": weight_stats(raw_w_te),
        "raw_mean_sample_std": raw_std,
        "already_z_like": bool(raw_std < 1e-3),
        "n_test": int(len(yte)),
        "sec": round(time.time() - t0, 2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = discover_jobs()
    cache = {}
    rows = []
    print(f"ALL START arms={len(jobs)} device={device}", flush=True)
    for job in jobs:
        print(f"[start] {job['rel']}", flush=True)
        ckpt_preview = torch.load(job["ckpt"], map_location="cpu")
        dataset = ckpt_preview["args"]["dataset"]
        if dataset not in cache:
            cache[dataset] = load_series(dataset)
        row = eval_one(job, cache[dataset], device)
        row["ckpt"] = str(job["ckpt"])
        row["rel"] = job["rel"]
        rows.append(row)
        print(
            f"[done] {job['rel']} sec={row['sec']} "
            f"equal={row['equal_test_acc']:.4f} "
            f"raw={row['raw_test_acc']:.4f}({row['raw_delta']:+.4f},"
            f"wstd={row['raw_weight']['sample_std_max']:.4f}) "
            f"leak={row['leak_test_acc']:.4f}({row['leak_delta']:+.4f})",
            flush=True,
        )
    payload = {"n": len(rows), "rows": rows}
    (HERE / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
