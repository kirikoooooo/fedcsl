"""Does feeding raw mean/std into the existing MoE scorer change Epilepsy / Handwriting?

Inference only. Loads existing cosine 200r checkpoints.
Acc = frozen encoder + linear probe.
"""
from __future__ import annotations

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
METHODS = ("equal", "z_meanstd", "raw_meanstd", "leak_raw_stats")


def load_series(dataset: str):
    x_train, y_train, x_test, y_test = TSC_multivariate_data_loader(
        str(CSL.parent / "Multivariate_ts"), dataset
    )
    return {
        "raw_train": np.asarray(x_train, dtype=np.float32),
        "raw_test": np.asarray(x_test, dtype=np.float32),
        "z_train": z_normalize(x_train).astype(np.float32),
        "z_test": z_normalize(x_test).astype(np.float32),
        "y_train": y_train,
        "y_test": y_test,
    }


def pool_mean_std(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x.mean(axis=-1), x.std(axis=-1)], axis=-1)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def l2(feat: np.ndarray) -> np.ndarray:
    return feat / np.linalg.norm(feat, axis=1, keepdims=True).clip(min=1e-12)


def apply_weights(feat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_modules = weights.shape[1]
    width = feat.shape[1] // n_modules
    sliced = feat.reshape(feat.shape[0], n_modules, width)
    return l2((sliced * weights[:, :, None]).reshape(feat.shape[0], -1))


def build_encoder(ckpt, device):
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


def build_scorer(ckpt, device):
    scorer = MoELinearModuleScorer(
        in_channels=int(ckpt["in_channels"]),
        n_modules=len(ckpt["shapelets_size_and_len"]),
        noisy_gating=False,
    )
    scorer.load_state_dict(ckpt["aggregated_scorer_state"])
    scorer.to(device)
    scorer.eval()
    return scorer


@torch.no_grad()
def encode_all(encoder, X, device):
    parts = []
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=512,
        shuffle=False,
    )
    for (xb,) in loader:
        parts.append(encoder.model(xb.to(device), optimize=None).cpu().numpy())
    return np.concatenate(parts, axis=0)


@torch.no_grad()
def scorer_logits(scorer, pooled, device):
    feat = torch.as_tensor(pooled, dtype=torch.float32, device=device)
    return scorer.linear(feat).cpu().numpy()


def probe(train_x, test_x, y_train, y_test, device):
    scaler = RobustScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)
    _, test_acc, *_ = linear_probe_eval(
        train_x, test_x, y_train, y_test,
        lr=1e-3, wd=1e-4, batch_size=256, max_epoch=200, seed=42, device=str(device),
    )
    return float(test_acc)


def feat_variation(pooled: np.ndarray) -> dict:
    return {
        "sample_std_mean": float(pooled.std(axis=0).mean()),
        "sample_std_max": float(pooled.std(axis=0).max()),
        "abs_mean": float(np.abs(pooled.mean(axis=0)).mean()),
    }


def eval_one(path: Path, data, device):
    ckpt = torch.load(path, map_location="cpu")
    encoder = build_encoder(ckpt, device)
    scorer = build_scorer(ckpt, device)
    t0 = time.time()
    feat_tr = encode_all(encoder, data["z_train"], device)
    feat_te = encode_all(encoder, data["z_test"], device)
    z_pool_te = pool_mean_std(data["z_test"])
    raw_pool_te = pool_mean_std(data["raw_test"])
    z_w_tr = softmax_np(scorer_logits(scorer, pool_mean_std(data["z_train"]), device))
    z_w_te = softmax_np(scorer_logits(scorer, z_pool_te, device))
    raw_w_tr = softmax_np(scorer_logits(scorer, pool_mean_std(data["raw_train"]), device))
    raw_w_te = softmax_np(scorer_logits(scorer, raw_pool_te, device))
    feats = {
        "equal": (l2(feat_tr), l2(feat_te), None),
        "z_meanstd": (apply_weights(feat_tr, z_w_tr), apply_weights(feat_te, z_w_te), z_w_te),
        "raw_meanstd": (apply_weights(feat_tr, raw_w_tr), apply_weights(feat_te, raw_w_te), raw_w_te),
        "leak_raw_stats": (
            l2(np.concatenate([l2(feat_tr), pool_mean_std(data["raw_train"])], axis=1)),
            l2(np.concatenate([l2(feat_te), pool_mean_std(data["raw_test"])], axis=1)),
            None,
        ),
    }
    methods = {}
    equal_acc = None
    for name in METHODS:
        tr_x, te_x, weights = feats[name]
        acc = probe(tr_x, te_x, data["y_train"], data["y_test"], device)
        if name == "equal":
            equal_acc = acc
        rec = {"test_acc": acc, "delta_test": acc - equal_acc}
        if weights is not None:
            rec["weight_sample_std_max"] = float(weights.std(axis=0).max())
            rec["first3_weights"] = weights[:3].tolist()
        methods[name] = rec
    return {
        "methods": methods,
        "z_pool_test": feat_variation(z_pool_te),
        "raw_pool_test": feat_variation(raw_pool_te),
        "sec": round(time.time() - t0, 2),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = {}
    rows = []
    jobs = []
    for algo, root in ARMS:
        for seed in SEEDS:
            for dataset in DATASETS:
                for budget in BUDGETS:
                    jobs.append((algo, root, seed, dataset, budget))
    print(f"RAW START arms={len(jobs)} device={device}", flush=True)
    for algo, root, seed, dataset, budget in jobs:
        path = root / f"seed{seed}" / dataset / budget / algo / "fedavg_model.pt"
        if dataset not in cache:
            cache[dataset] = load_series(dataset)
        print(f"[start] seed{seed}/{dataset}/{budget}/{algo}", flush=True)
        result = eval_one(path, cache[dataset], device)
        row = {
            "algo": algo,
            "seed": seed,
            "dataset": dataset,
            "budget": budget,
            "ckpt": str(path),
            **result,
        }
        rows.append(row)
        eq = result["methods"]["equal"]["test_acc"]
        raw = result["methods"]["raw_meanstd"]
        z = result["methods"]["z_meanstd"]
        print(
            f"[done] seed{seed}/{dataset}/{budget}/{algo} sec={result['sec']} "
            f"equal={eq:.4f} z={z['test_acc']:.4f}({z['delta_test']:+.4f},wstd={z['weight_sample_std_max']:.4g}) "
            f"raw={raw['test_acc']:.4f}({raw['delta_test']:+.4f},wstd={raw['weight_sample_std_max']:.4g}) "
            f"raw_pool_std={result['raw_pool_test']['sample_std_mean']:.4g} "
            f"z_pool_std={result['z_pool_test']['sample_std_mean']:.4g}",
            flush=True,
        )
    out = {"n": len(rows), "rows": rows}
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("RAW DONE", flush=True)


if __name__ == "__main__":
    main()
