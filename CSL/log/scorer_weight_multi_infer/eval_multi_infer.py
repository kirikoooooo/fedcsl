"""Multi-dataset inference check of the previously promising gates.

Loads existing MoE checkpoints only. Does not retrain encoder or scorer.
Acc is frozen-encoder linear probe.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
CSL = HERE.parents[1]
LOG = CSL / "log"
sys.path.insert(0, str(CSL))

from fedavg_train import linear_probe_eval  # noqa: E402
from moe_scorer import MoELinearModuleScorer  # noqa: E402
from train import LearningShapeletsCL  # noqa: E402
from utils import TSC_multivariate_data_loader, z_normalize  # noqa: E402

METHODS = (
    "equal",
    "z_meanstd",
    "raw_meanstd",
    "leak_raw_stats",
    "ridge_stats_z",
)
BUDGETS = ("budget25_200r", "budget50_200r", "budget75_200r")
RISING = (
    "BasicMotions",
    "ERing",
    "Libras",
    "RacketSports",
    "JapaneseVowels",
    "NATOPS",
    "FingerMovements",
)


def jobs():
    out = []
    cosine = LOG / "moe_knapsack_cosine_200r"
    for seed in (42, 43, 44):
        for dataset in ("Epilepsy", "Handwriting"):
            for budget in BUDGETS:
                out.append(
                    {
                        "group": "cosine_a1",
                        "dataset": dataset,
                        "seed": seed,
                        "budget": budget,
                        "alpha": 1.0,
                        "ckpt": cosine / "seeds" / f"seed{seed}" / dataset / budget / "moe_knapsack" / "fedavg_model.pt",
                    }
                )
                out.append(
                    {
                        "group": "cosine_a0p1",
                        "dataset": dataset,
                        "seed": seed,
                        "budget": budget,
                        "alpha": 0.1,
                        "ckpt": cosine / "alpha0p1" / f"seed{seed}" / dataset / budget / "moe_knapsack" / "fedavg_model.pt",
                    }
                )
    rising = LOG / "moe_vs_random_rising"
    for dataset in RISING:
        for budget in BUDGETS:
            out.append(
                {
                    "group": "rising_a1",
                    "dataset": dataset,
                    "seed": 42,
                    "budget": budget,
                    "alpha": 1.0,
                    "ckpt": rising / dataset / budget / "moe_knapsack" / "fedavg_model.pt",
                }
            )
            out.append(
                {
                    "group": "rising_a0p1",
                    "dataset": dataset,
                    "seed": 42,
                    "budget": budget,
                    "alpha": 0.1,
                    "ckpt": rising / "alpha0p1" / dataset / budget / "moe_knapsack" / "fedavg_model.pt",
                }
            )
    return out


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


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def zscore_rows(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True).clip(min=1e-6)
    return (x - mean) / std


def pool_mean_std(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x.mean(axis=-1), x.std(axis=-1)], axis=-1)


def pool_stats(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    centered = x - mean
    skew = (centered ** 3).mean(axis=-1) / (std[..., 0] ** 3 + 1e-8)
    kurt = (centered ** 4).mean(axis=-1) / (std[..., 0] ** 4 + 1e-8)
    dx = np.diff(x, axis=-1)
    rough = np.sqrt((dx ** 2).mean(axis=-1))
    ac1 = (x[..., :-1] * x[..., 1:]).mean(axis=-1)
    return np.concatenate(
        [x.min(axis=-1), x.max(axis=-1), skew, kurt, rough, ac1],
        axis=-1,
    )


def module_slices(feat: np.ndarray, dist: str, shapelets_size_and_len: dict) -> list[np.ndarray]:
    lengths = sorted(int(k) for k in shapelets_size_and_len)
    if dist != "mix":
        n_modules = len(lengths)
        width = feat.shape[1] // n_modules
        if width * n_modules != feat.shape[1]:
            raise RuntimeError(f"cosine feature dim {feat.shape[1]} not divisible by {n_modules}")
        return [feat[:, i * width : (i + 1) * width] for i in range(n_modules)]

    n_lengths = len(lengths)
    per_length = feat.shape[1] // n_lengths
    if per_length * n_lengths != feat.shape[1]:
        raise RuntimeError(f"mix feature dim {feat.shape[1]} not divisible by {n_lengths}")
    counts = [int(shapelets_size_and_len[k] if k in shapelets_size_and_len else shapelets_size_and_len[str(k)]) for k in lengths]
    eu_slices, cos_slices, cc_slices = [], [], []
    view = feat.reshape(feat.shape[0], n_lengths, per_length)
    for i, total in enumerate(counts):
        eu_n = total // 3
        cos_n = total // 3
        cc_n = total - 2 * (total // 3)
        if eu_n + cos_n + cc_n != per_length:
            raise RuntimeError(
                f"mix length slice {per_length} != eu/cos/cc {eu_n}+{cos_n}+{cc_n}"
            )
        eu_slices.append(view[:, i, :eu_n])
        cos_slices.append(view[:, i, eu_n : eu_n + cos_n])
        cc_slices.append(view[:, i, eu_n + cos_n :])
    return eu_slices + cos_slices + cc_slices


def apply_module_weights(
    feat: np.ndarray,
    weights: np.ndarray,
    dist: str,
    shapelets_size_and_len: dict,
) -> np.ndarray:
    slices = module_slices(feat, dist, shapelets_size_and_len)
    if len(slices) != weights.shape[1]:
        raise RuntimeError(f"n_slices={len(slices)} != n_weights={weights.shape[1]}")
    weighted = np.concatenate(
        [sl * weights[:, i : i + 1] for i, sl in enumerate(slices)],
        axis=1,
    )
    # Mix concat order after weighting must follow original feature layout,
    # not scorer slot order. Rebuild from per-length pieces.
    if dist == "mix":
        lengths = sorted(int(k) for k in shapelets_size_and_len)
        n_lengths = len(lengths)
        eu = slices[:n_lengths]
        cos = slices[n_lengths : 2 * n_lengths]
        cc = slices[2 * n_lengths :]
        pieces = []
        for i in range(n_lengths):
            pieces.append(eu[i] * weights[:, i : i + 1])
            pieces.append(cos[i] * weights[:, n_lengths + i : n_lengths + i + 1])
            pieces.append(cc[i] * weights[:, 2 * n_lengths + i : 2 * n_lengths + i + 1])
        weighted = np.concatenate(pieces, axis=1)
    norms = np.linalg.norm(weighted, axis=1, keepdims=True).clip(min=1e-12)
    return weighted / norms


def l2(feat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(feat, axis=1, keepdims=True).clip(min=1e-12)
    return feat / norms


def leak_raw(feat: np.ndarray, raw: np.ndarray) -> np.ndarray:
    return l2(np.concatenate([l2(feat), pool_mean_std(raw)], axis=1))


@torch.no_grad()
def encode_all(encoder, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    encoder.model.eval()
    parts = []
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    for (xb,) in loader:
        parts.append(encoder.model(xb.to(device), optimize=None).cpu().numpy())
    return np.concatenate(parts, axis=0)


@torch.no_grad()
def scorer_logits(scorer, pooled: np.ndarray, device: torch.device) -> np.ndarray:
    feat = torch.as_tensor(pooled, dtype=torch.float32, device=device)
    return scorer.linear(feat).cpu().numpy()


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


def weight_stats(weights: np.ndarray) -> dict:
    sample_std = weights.std(axis=0)
    return {
        "sample_std_mean": float(sample_std.mean()),
        "sample_std_max": float(sample_std.max()),
        "mean_weights": weights.mean(axis=0).tolist(),
    }


def eval_one(job: dict, data: dict, device: torch.device) -> dict:
    path = Path(job["ckpt"])
    if not path.exists():
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu")
    encoder = build_encoder(ckpt, device)
    scorer = build_scorer(ckpt, device)
    dist = ckpt["args"]["dist_measure"]
    ssl = {int(k): int(v) for k, v in ckpt["shapelets_size_and_len"].items()}
    t0 = time.time()
    feat_tr = encode_all(encoder, data["z_train"], device)
    feat_te = encode_all(encoder, data["z_test"], device)
    slices_tr = module_slices(feat_tr, dist, ssl)
    slices_te = module_slices(feat_te, dist, ssl)
    mod_mean_tr = np.stack([sl.mean(axis=-1) for sl in slices_tr], axis=1)
    n_modules = scorer.n_modules
    eq_w_tr = np.full((feat_tr.shape[0], n_modules), 1.0 / n_modules, dtype=np.float32)
    eq_w_te = np.full((feat_te.shape[0], n_modules), 1.0 / n_modules, dtype=np.float32)
    z_w_tr = softmax_np(scorer_logits(scorer, pool_mean_std(data["z_train"]), device))
    z_w_te = softmax_np(scorer_logits(scorer, pool_mean_std(data["z_test"]), device))
    raw_w_tr = softmax_np(scorer_logits(scorer, pool_mean_std(data["raw_train"]), device))
    raw_w_te = softmax_np(scorer_logits(scorer, pool_mean_std(data["raw_test"]), device))
    ridge = Ridge(alpha=1.0)
    ridge.fit(pool_stats(data["z_train"]), mod_mean_tr)
    ridge_w_tr = softmax_np(zscore_rows(ridge.predict(pool_stats(data["z_train"]))))
    ridge_w_te = softmax_np(zscore_rows(ridge.predict(pool_stats(data["z_test"]))))

    feats = {
        "equal": (l2(feat_tr), l2(feat_te), eq_w_tr, eq_w_te),
        "z_meanstd": (
            apply_module_weights(feat_tr, z_w_tr, dist, ssl),
            apply_module_weights(feat_te, z_w_te, dist, ssl),
            z_w_tr,
            z_w_te,
        ),
        "raw_meanstd": (
            apply_module_weights(feat_tr, raw_w_tr, dist, ssl),
            apply_module_weights(feat_te, raw_w_te, dist, ssl),
            raw_w_tr,
            raw_w_te,
        ),
        "leak_raw_stats": (
            leak_raw(feat_tr, data["raw_train"]),
            leak_raw(feat_te, data["raw_test"]),
            eq_w_tr,
            eq_w_te,
        ),
        "ridge_stats_z": (
            apply_module_weights(feat_tr, ridge_w_tr, dist, ssl),
            apply_module_weights(feat_te, ridge_w_te, dist, ssl),
            ridge_w_tr,
            ridge_w_te,
        ),
    }
    methods = {}
    equal_test = None
    ytr, yte = data["y_train"], data["y_test"]
    for name in METHODS:
        tr_x, te_x, w_tr, w_te = feats[name]
        train_acc, test_acc = probe(tr_x, te_x, ytr, yte, device)
        if name == "equal":
            equal_test = test_acc
        methods[name] = {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "delta_test": test_acc - equal_test,
            "test_weight": weight_stats(w_te),
        }
    raw_std = float(data["raw_test"].mean(axis=-1).std(axis=0).mean())
    return {
        "methods": methods,
        "raw_mean_sample_std": raw_std,
        "already_z_like": bool(raw_std < 1e-3),
        "sec": round(time.time() - t0, 2),
        "dist_measure": dist,
        "n_modules": n_modules,
        "in_channels": int(ckpt["in_channels"]),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_jobs = jobs()
    missing = [str(j["ckpt"]) for j in all_jobs if not Path(j["ckpt"]).exists()]
    if missing:
        raise FileNotFoundError("missing checkpoints:\n" + "\n".join(missing[:10]))
    if args.limit > 0:
        all_jobs = all_jobs[: args.limit]
    cache = {}
    rows = []
    print(f"MULTI START arms={len(all_jobs)} methods={len(METHODS)} device={device}", flush=True)
    for job in all_jobs:
        key = f"{job['group']}/seed{job['seed']}/{job['dataset']}/{job['budget']}"
        if job["dataset"] not in cache:
            cache[job["dataset"]] = load_series(job["dataset"])
        print(f"[start] {key}", flush=True)
        result = eval_one(job, cache[job["dataset"]], device)
        row = {**job, "ckpt": str(job["ckpt"]), **result}
        rows.append(row)
        eq = result["methods"]["equal"]["test_acc"]
        raw = result["methods"]["raw_meanstd"]
        leak = result["methods"]["leak_raw_stats"]
        ridge = result["methods"]["ridge_stats_z"]
        print(
            f"[done] {key} sec={result['sec']} equal={eq:.4f} "
            f"raw={raw['test_acc']:.4f}({raw['delta_test']:+.4f},wstd={raw['test_weight']['sample_std_max']:.4f}) "
            f"leak={leak['test_acc']:.4f}({leak['delta_test']:+.4f}) "
            f"ridge={ridge['test_acc']:.4f}({ridge['delta_test']:+.4f})",
            flush=True,
        )
    payload = {"n": len(rows), "methods": list(METHODS), "rows": rows}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("MULTI DONE", flush=True)


if __name__ == "__main__":
    main()
