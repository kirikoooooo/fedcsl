"""Inference-only raw-stat weighting on finished HMD knapsack checkpoints."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CSL = HERE.parents[2]
LOG = CSL / "log"
sys.path.insert(0, str(CSL))
sys.path.insert(0, str(LOG / "scorer_weight_multi_infer"))
sys.path.insert(0, str(LOG / "raw_scorer_weight_all_knapsack"))

from eval_all import build_scorer, eval_one as eval_knapsack  # noqa: E402
from eval_multi_infer import (  # noqa: E402
    build_encoder,
    encode_all,
    l2,
    leak_raw,
    load_series,
    probe,
)


def knapsack_jobs():
    jobs = []
    for budget in ("budget25_200r", "budget50_200r", "budget75_200r"):
        ckpt = HERE / "HandMovementDirection" / budget / "moe_knapsack" / "fedavg_model.pt"
        jobs.append(
            {
                "ckpt": ckpt,
                "algo_dir": "moe_knapsack",
                "rel": str(ckpt.relative_to(LOG)).replace("\\", "/"),
                "budget": budget,
            }
        )
    return jobs


def eval_random(budget: str, data: dict, device: torch.device) -> dict:
    ckpt_path = HERE / "HandMovementDirection" / budget / "random" / "fedavg_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    encoder = build_encoder(ckpt, device)
    t0 = time.time()
    feat_tr = encode_all(encoder, data["z_train"], device)
    feat_te = encode_all(encoder, data["z_test"], device)
    ytr, yte = data["y_train"], data["y_test"]
    equal_acc = probe(l2(feat_tr), l2(feat_te), ytr, yte, device)[1]
    leak_acc = probe(
        leak_raw(feat_tr, data["raw_train"]),
        leak_raw(feat_te, data["raw_test"]),
        ytr,
        yte,
        device,
    )[1]
    return {
        "budget": budget,
        "algo_dir": "random",
        "equal_test_acc": equal_acc,
        "leak_test_acc": leak_acc,
        "leak_delta": leak_acc - equal_acc,
        "has_scorer": "aggregated_scorer_state" in ckpt,
        "n_test": int(len(yte)),
        "sec": round(time.time() - t0, 2),
        "ckpt": str(ckpt_path),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_series("HandMovementDirection")
    kn_rows = []
    rnd_rows = []
    print(f"HMD INFER START device={device}", flush=True)
    for job in knapsack_jobs():
        if not job["ckpt"].exists():
            raise FileNotFoundError(job["ckpt"])
        preview = torch.load(job["ckpt"], map_location="cpu")
        if "aggregated_scorer_state" not in preview:
            raise RuntimeError(f"missing scorer: {job['ckpt']}")
        # Touch scorer builder so noisy/non-noisy loading stays consistent.
        build_scorer(preview, device)
        row = eval_knapsack(job, data, device)
        row["ckpt"] = str(job["ckpt"])
        row["rel"] = job["rel"]
        kn_rows.append(row)
        print(
            f"[knapsack] {job['budget']} equal={row['equal_test_acc']:.4f} "
            f"raw={row['raw_test_acc']:.4f}({row['raw_delta']:+.4f},"
            f"wstd={row['raw_weight']['sample_std_max']:.4f}) "
            f"leak={row['leak_test_acc']:.4f}({row['leak_delta']:+.4f})",
            flush=True,
        )
        rnd = eval_random(job["budget"], data, device)
        rnd_rows.append(rnd)
        print(
            f"[random] {job['budget']} equal={rnd['equal_test_acc']:.4f} "
            f"leak={rnd['leak_test_acc']:.4f}({rnd['leak_delta']:+.4f})",
            flush=True,
        )
    payload = {"knapsack": kn_rows, "random": rnd_rows}
    (HERE / "infer_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("HMD INFER DONE", flush=True)


if __name__ == "__main__":
    main()
