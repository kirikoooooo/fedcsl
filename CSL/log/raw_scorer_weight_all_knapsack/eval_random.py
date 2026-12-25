"""Inference probe on random checkpoints paired with knapsack-MoE arms.

Random training never saves a MoE scorer, so this run only reports the
official equal-concat linear probe, plus a leak control that concatenates
raw channel mean/std. Acc is frozen-encoder linear probe.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CSL = HERE.parents[1]
LOG = CSL / "log"
sys.path.insert(0, str(CSL))
sys.path.insert(0, str(LOG / "scorer_weight_multi_infer"))

from eval_all import parse_meta  # noqa: E402
from eval_multi_infer import (  # noqa: E402
    build_encoder,
    encode_all,
    l2,
    leak_raw,
    load_series,
    probe,
)


def random_ckpt_for(knapsack_rel: str) -> Path | None:
    rel = Path(knapsack_rel)
    sibling = LOG / rel.parent.parent / "random" / "fedavg_model.pt"
    if sibling.exists():
        return sibling
    # Noise runs live under noisy/; pair them with the same seed/budget random.
    parts = list(rel.parts)
    if "noisy" in parts:
        seed = next(p for p in parts if p.startswith("seed"))
        dataset = parts[parts.index(seed) + 1]
        budget = next(p for p in parts if p.startswith("budget"))
        paired = (
            LOG
            / "moe_knapsack_cosine_200r"
            / "seeds"
            / seed
            / dataset
            / budget
            / "random"
            / "fedavg_model.pt"
        )
        if paired.exists():
            return paired
    return None


def discover_jobs():
    kn_rows = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["rows"]
    jobs = []
    seen = set()
    missing = []
    for row in kn_rows:
        ckpt = random_ckpt_for(row["rel"])
        if ckpt is None:
            missing.append(row["rel"])
            continue
        key = str(ckpt)
        if key in seen:
            continue
        seen.add(key)
        rel = str(ckpt.relative_to(LOG)).replace("\\", "/")
        jobs.append({"ckpt": ckpt, "rel": rel, "paired_knapsack": row["rel"]})
    if missing:
        raise FileNotFoundError("no paired random for:\n" + "\n".join(missing[:12]))
    return jobs


def eval_one(job: dict, data: dict, device: torch.device) -> dict:
    ckpt = torch.load(job["ckpt"], map_location="cpu")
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
    meta_job = {"rel": job["rel"], "algo_dir": "random"}
    meta = parse_meta(meta_job, ckpt)
    meta["algo_dir"] = "random"
    return {
        **meta,
        "equal_test_acc": equal_acc,
        "leak_test_acc": leak_acc,
        "leak_delta": leak_acc - equal_acc,
        "n_test": int(len(yte)),
        "sec": round(time.time() - t0, 2),
        "has_scorer": "aggregated_scorer_state" in ckpt,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = discover_jobs()
    cache = {}
    rows = []
    print(f"RANDOM START arms={len(jobs)} device={device}", flush=True)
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
            f"leak={row['leak_test_acc']:.4f}({row['leak_delta']:+.4f})",
            flush=True,
        )
    payload = {"n": len(rows), "rows": rows}
    (HERE / "results_random.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("RANDOM DONE", flush=True)


if __name__ == "__main__":
    main()
