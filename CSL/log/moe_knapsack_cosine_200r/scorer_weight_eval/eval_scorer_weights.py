"""Post-hoc linear probe: equal concat vs aggregated-scorer softmax weighting."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSL = HERE.parents[2]
sys.path.insert(0, str(CSL))

from fedavg_train import linear_probe_eval  # noqa: E402
from moe_scorer import MoELinearModuleScorer  # noqa: E402
from train import LearningShapeletsCL  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402

DATASETS = ("Epilepsy", "Handwriting")
BUDGETS = ("budget25_200r", "budget50_200r", "budget75_200r")
SEEDS = (42, 43, 44)
ARMS = (
    ("moe_knapsack", ROOT / "seeds"),
    ("moe_topk", ROOT / "moe_topk"),
)


def ckpt_path(algo: str, root: Path, seed: int, dataset: str, budget: str) -> Path:
    return root / f"seed{seed}" / dataset / budget / algo / "fedavg_model.pt"


def load_series(dataset: str):
    x_train, y_train, x_test, y_test = TSC_multivariate_data_loader(
        str(CSL.parent / "Multivariate_ts"), dataset
    )
    x_train = z_normalize(x_train).astype(np.float32)
    x_test = z_normalize(x_test).astype(np.float32)
    return x_train, y_train, x_test, y_test


def build_encoder(ckpt: dict, device: torch.device):
    args = ckpt["args"]
    model = LearningShapeletsCL(
        shapelets_size_and_len={int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()},
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        loss_func=torch.nn.CrossEntropyLoss(),
        to_cuda=device.type == "cuda",
        verbose=0,
        dist_measure=args["dist_measure"],
        l3=args.get("lmd", 0.01),
        l4=args.get("lmd_s", 1.0),
        T=args.get("temperature", 0.1),
        alpha=args.get("cov_alpha", 0.5),
        is_ddp=False,
        checkpoint=False,
        seed=args.get("seed", 42),
        base_loss_weight=args.get("loss_base_weight", 1.0),
        scale_loss_weight=args.get("loss_scale_weight", 1.0),
    )
    model.model.load_state_dict(ckpt["state_dict"])
    model.model.eval()
    return model


def build_scorer(ckpt: dict, device: torch.device) -> MoELinearModuleScorer:
    n_modules = len(ckpt["shapelets_size_and_len"])
    if ckpt["args"].get("dist_measure") == "mix":
        n_modules *= 3
    scorer = MoELinearModuleScorer(
        in_channels=int(ckpt["in_channels"]),
        n_modules=n_modules,
        noisy_gating=False,
    )
    scorer.load_state_dict(ckpt["aggregated_scorer_state"])
    scorer.to(device)
    scorer.eval()
    return scorer


@torch.no_grad()
def extract_features(encoder, scorer, X, device, batch_size=512):
    encoder.model.eval()
    scorer.eval()
    equal_parts = []
    weighted_parts = []
    weight_parts = []
    n_modules = scorer.n_modules
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    for (xb,) in loader:
        xb = xb.to(device)
        feat = encoder.model(xb, optimize=None)
        logits = scorer(xb, apply_noise=False)
        weights = torch.softmax(logits, dim=-1)
        n_shapelets = feat.shape[1] // n_modules
        if n_shapelets * n_modules != feat.shape[1]:
            raise RuntimeError(
                f"feature dim {feat.shape[1]} not divisible by n_modules={n_modules}"
            )
        weighted = (
            feat.view(feat.shape[0], n_modules, n_shapelets) * weights.unsqueeze(-1)
        ).reshape(feat.shape[0], -1)
        equal_parts.append(torch.nn.functional.normalize(feat, dim=1).cpu())
        weighted_parts.append(torch.nn.functional.normalize(weighted, dim=1).cpu())
        weight_parts.append(weights.cpu())
    equal = torch.cat(equal_parts, 0).numpy()
    weighted = torch.cat(weighted_parts, 0).numpy()
    weights = torch.cat(weight_parts, 0).numpy()
    return equal, weighted, weights


def probe(train_x, test_x, y_train, y_test, device: torch.device):
    scaler = RobustScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)
    train_acc, test_acc, *_ = linear_probe_eval(
        train_x,
        test_x,
        y_train,
        y_test,
        lr=1e-3,
        wd=1e-4,
        batch_size=256,
        max_epoch=200,
        seed=42,
        device=str(device),
    )
    return float(train_acc), float(test_acc)


def eval_one(path: Path, data, device: torch.device) -> dict:
    x_train, y_train, x_test, y_test = data
    ckpt = torch.load(path, map_location="cpu")
    if "aggregated_scorer_state" not in ckpt:
        raise RuntimeError(f"missing aggregated_scorer_state: {path}")
    encoder = build_encoder(ckpt, device)
    scorer = build_scorer(ckpt, device)
    t0 = time.time()
    eq_tr, w_tr, wt_tr = extract_features(encoder, scorer, x_train, device)
    eq_te, w_te, wt_te = extract_features(encoder, scorer, x_test, device)
    eq_train_acc, eq_test_acc = probe(eq_tr, eq_te, y_train, y_test, device)
    w_train_acc, w_test_acc = probe(w_tr, w_te, y_train, y_test, device)
    return {
        "equal_train_acc": eq_train_acc,
        "equal_test_acc": eq_test_acc,
        "softmax_train_acc": w_train_acc,
        "softmax_test_acc": w_test_acc,
        "delta_test": w_test_acc - eq_test_acc,
        "mean_train_weights": wt_tr.mean(axis=0).tolist(),
        "mean_test_weights": wt_te.mean(axis=0).tolist(),
        "sec": round(time.time() - t0, 2),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N arms")
    parser.add_argument("--algo", default="all", choices=["all", "moe_knapsack", "moe_topk"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = []
    for algo, root in ARMS:
        if args.algo != "all" and algo != args.algo:
            continue
        for seed in SEEDS:
            for dataset in DATASETS:
                for budget in BUDGETS:
                    jobs.append((algo, root, seed, dataset, budget))
    if args.limit > 0:
        jobs = jobs[: args.limit]

    cache = {}
    rows = []
    print(f"EVAL START arms={len(jobs)} device={device}", flush=True)
    for algo, root, seed, dataset, budget in jobs:
        path = ckpt_path(algo, root, seed, dataset, budget)
        key = f"seed{seed}/{dataset}/{budget}/{algo}"
        if dataset not in cache:
            cache[dataset] = load_series(dataset)
        print(f"[start] {key}", flush=True)
        row = eval_one(path, cache[dataset], device)
        row.update(
            {
                "algo": algo,
                "seed": seed,
                "dataset": dataset,
                "budget": budget,
                "ckpt": str(path),
            }
        )
        rows.append(row)
        print(
            f"[done] {key} equal={row['equal_test_acc']:.4f} "
            f"softmax={row['softmax_test_acc']:.4f} "
            f"delta={row['delta_test']:+.4f} sec={row['sec']}",
            flush=True,
        )

    out = {
        "n": len(rows),
        "rows": rows,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
