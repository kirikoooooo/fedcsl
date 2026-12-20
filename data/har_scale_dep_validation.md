# HAR scale-dep validation (Experiment C)

- Updated: 2026-12-20T05:23:48+00:00
- Protocol: HAR, FedCSL (`configACF` derived: wd=1e-4, momentum=0.9), JointCL+ScaleCL on, ACF/JointKD/ScaleKD off, w_joint=1.0, w_scale_global=2.0.
- Federation: K=10, alpha=0.1, seed=42, batch=32, 200 rounds; checkpoints at [20, 50, 100, 200].
- Evaluation: frozen encoder linear probe, FT 1%/5%/100%, 3 seeds, val_split=0.2, min_samples=50.
- Experiment C: per-sample cross-scale dependency matrix `G_i(r,s)=cos(z_i^r,z_i^s)`; off-diagonal upper triangle normalized to the unit sphere; weight=0.1.
- Arms: `scale_dep_kernel` (spherical Gaussian-kernel uniformity, t=2.0); `scale_dep_moment` (isotropic spherical Gaussian moment matching); `scale_dep_cos2` (pairwise squared-cosine repulsion).
- Baseline rows are reused from `result/har_scale_idea_validation/status.jsonl` when available.

## baseline

Reference baseline (same-scale SCALA; reused from HAR A/B/C run)

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8220 | — | 0.8938 | — | 0.9382 | — | 124.9 | ok |
| 50 | 0.7776 | — | 0.8915 | — | 0.9347 | — | 141.5 | ok |
| 100 | 0.7610 | — | 0.8856 | — | 0.9328 | — | 127.6 | ok |
| 200 | 0.7986 | — | 0.8836 | — | 0.9341 | — | 126.7 | ok |

## scale_dep_kernel

Experiment C: dependency-matrix spherical uniformity (kernel)

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.7889 | -0.0331 | 0.8924 | -0.0014 | 0.9415 | +0.0033 | 125.3 | ok |
| 50 | 0.8052 | +0.0276 | 0.8921 | +0.0006 | 0.9446 | +0.0099 | 125.1 | ok |
| 100 | 0.8091 | +0.0481 | 0.8931 | +0.0075 | 0.9430 | +0.0102 | 125.9 | ok |
| 200 | 0.7980 | -0.0006 | 0.8930 | +0.0094 | 0.9467 | +0.0126 | 138.1 | ok |

## scale_dep_moment

Experiment C: dependency-matrix spherical Gaussian moments

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8237 | +0.0017 | 0.8954 | +0.0016 | 0.9415 | +0.0033 | 166.7 | ok |
| 50 | 0.8157 | +0.0381 | 0.8933 | +0.0018 | 0.9453 | +0.0106 | 153.8 | ok |
| 100 | 0.8108 | +0.0498 | 0.8920 | +0.0064 | 0.9441 | +0.0113 | 156.8 | ok |
| 200 | 0.8005 | +0.0019 | 0.8910 | +0.0074 | 0.9467 | +0.0126 | 152.8 | ok |

## scale_dep_cos2

Experiment C: dependency-matrix pairwise cosine repulsion

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8252 | +0.0032 | 0.8973 | +0.0035 | 0.9404 | +0.0022 | 170.9 | ok |
| 50 | 0.8189 | +0.0413 | 0.8922 | +0.0007 | 0.9390 | +0.0043 | 166.2 | ok |
| 100 | 0.8186 | +0.0576 | 0.8928 | +0.0072 | 0.9384 | +0.0056 | 169.3 | ok |
| 200 | 0.8196 | +0.0210 | 0.8916 | +0.0080 | 0.9396 | +0.0055 | 166.4 | ok |
