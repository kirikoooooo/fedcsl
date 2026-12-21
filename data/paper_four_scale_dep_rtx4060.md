# Paper four-dataset cross-scale dependency-matrix experiments

- Updated: 2026-12-20T15:36:02+08:00
- Datasets: UWaveGestureLibrary, SelfRegulationSCP1, Epilepsy (K=10), LSST (K=50).
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL (same-scale), ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds, val_split=0.2).
- Per-sample dependency matrix: `G_i(r,s) = cos(z_i^r, z_i^s)`; off-diagonal upper triangle normalized to the unit sphere; weight=0.1.
- New arms: `scale_dep_kernel` (spherical Gaussian-kernel uniformity), `scale_dep_moment` (isotropic spherical Gaussian moment matching), `scale_dep_cos2` (pairwise squared-cosine repulsion).
- Reference rows reuse completed same-protocol runs (`scala_cross_scale_negatives`, `paper_four_scale_idea_ab`).

## UWaveGestureLibrary

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2563 | +0.0000 | 0.5458 | +0.0000 | 0.8635 | +0.0000 | 0.8938 | 94.2 | ok |
| cross_scale_negative | — | — | — | — | — | — | — | — | pending |
| cross_scale_positive | 0.2063 | -0.0500 | 0.5260 | -0.0198 | 0.8635 | +0.0000 | 0.8844 | 115.2 | ok |
| scale_reg | 0.2604 | +0.0041 | 0.5458 | +0.0000 | 0.8625 | -0.0010 | 0.8938 | 119.4 | ok |
| scale_dep_kernel | — | — | — | — | — | — | — | 5.7 | fail |

## SelfRegulationSCP1

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.5779 | +0.0000 | 0.7452 | +0.0000 | 0.7656 | +0.0000 | 0.7372 | 809.9 | ok |
| cross_scale_negative | — | — | — | — | — | — | — | — | pending |
| cross_scale_positive | 0.5347 | -0.0432 | 0.7395 | -0.0057 | 0.7645 | -0.0011 | 0.7440 | 257.7 | ok |
| scale_reg | 0.5722 | -0.0057 | 0.7429 | -0.0023 | 0.7372 | -0.0284 | 0.7338 | 263.0 | ok |
| scale_dep_kernel | — | — | — | — | — | — | — | 7.5 | fail |

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5266 | +0.0000 | 0.8575 | +0.0000 | 0.8406 | 62.6 | ok |
| cross_scale_negative | — | — | — | — | — | — | — | — | pending |
| cross_scale_positive | 0.4420 | -0.0338 | 0.5024 | -0.0242 | 0.8671 | +0.0096 | 0.8261 | 105.5 | ok |
| scale_reg | 0.4734 | -0.0024 | 0.5266 | +0.0000 | 0.8527 | -0.0048 | 0.8406 | 103.4 | ok |
| scale_dep_kernel | 0.4783 | +0.0025 | 0.5290 | +0.0024 | 0.8575 | +0.0000 | 0.8333 | 61.7 | ok |

## LSST

K=50, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2413 | +0.0000 | 0.3448 | +0.0000 | 0.5308 | +0.0000 | 0.5734 | 403.3 | ok |
| cross_scale_negative | — | — | — | — | — | — | — | — | pending |
| cross_scale_positive | 0.2448 | +0.0035 | 0.3778 | +0.0330 | 0.5358 | +0.0050 | 0.5762 | 520.4 | ok |
| scale_reg | 0.2407 | -0.0006 | 0.3437 | -0.0011 | 0.5311 | +0.0003 | 0.5726 | 409.8 | ok |
| scale_dep_kernel | — | — | — | — | — | — | — | — | pending |
