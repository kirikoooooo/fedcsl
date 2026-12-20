# Paper four-dataset cross-scale dependency-matrix experiments

- Updated: 2026-12-19T20:50:48+00:00
- Datasets: UWaveGestureLibrary, SelfRegulationSCP1, Epilepsy (K=10), LSST (K=50).
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL (same-scale), ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds, val_split=0.2).
- Per-sample dependency matrix: `G_i(r,s) = cos(z_i^r, z_i^s)`; off-diagonal upper triangle normalized to the unit sphere; weight=0.1.
- New arms: `scale_dep_kernel` (spherical Gaussian-kernel uniformity), `scale_dep_moment` (isotropic spherical Gaussian moment matching), `scale_dep_cos2` (pairwise squared-cosine repulsion).
- Reference rows reuse completed same-protocol runs (`scala_cross_scale_negatives`, `paper_four_scale_idea_ab`).

## UWaveGestureLibrary

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2552 | +0.0000 | 0.5448 | +0.0000 | 0.8646 | +0.0000 | 0.8906 | 112.9 | ok |
| cross_scale_negative | 0.2344 | -0.0208 | 0.5448 | +0.0000 | 0.8760 | +0.0114 | 0.8938 | 119.0 | ok |
| cross_scale_positive | 0.2063 | -0.0489 | 0.5260 | -0.0188 | 0.8635 | -0.0011 | 0.8844 | 115.2 | ok |
| scale_reg | 0.2604 | +0.0052 | 0.5458 | +0.0010 | 0.8625 | -0.0021 | 0.8938 | 119.4 | ok |
| scale_dep_kernel | 0.2469 | -0.0083 | 0.5510 | +0.0062 | 0.8729 | +0.0083 | 0.8875 | 146.7 | ok |
| scale_dep_moment | 0.2573 | +0.0021 | 0.5500 | +0.0052 | 0.8667 | +0.0021 | 0.8906 | 145.1 | ok |
| scale_dep_cos2 | 0.2510 | -0.0042 | 0.5490 | +0.0042 | 0.8646 | +0.0000 | 0.8875 | 149.3 | ok |

## SelfRegulationSCP1

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.5722 | +0.0000 | 0.7474 | +0.0000 | 0.7463 | +0.0000 | 0.7338 | 258.5 | ok |
| cross_scale_negative | 0.5688 | -0.0034 | 0.7429 | -0.0045 | 0.7622 | +0.0159 | 0.7440 | 259.4 | ok |
| cross_scale_positive | 0.5347 | -0.0375 | 0.7395 | -0.0079 | 0.7645 | +0.0182 | 0.7440 | 257.7 | ok |
| scale_reg | 0.5722 | +0.0000 | 0.7429 | -0.0045 | 0.7372 | -0.0091 | 0.7338 | 263.0 | ok |
| scale_dep_kernel | 0.5711 | -0.0011 | 0.7486 | +0.0012 | 0.7679 | +0.0216 | 0.7474 | 346.8 | ok |
| scale_dep_moment | 0.5711 | -0.0011 | 0.7429 | -0.0045 | 0.7634 | +0.0171 | 0.7440 | 342.7 | ok |
| scale_dep_cos2 | 0.5711 | -0.0011 | 0.7395 | -0.0079 | 0.7588 | +0.0125 | 0.7474 | 347.6 | ok |

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5242 | +0.0000 | 0.8623 | +0.0000 | 0.8478 | 103.0 | ok |
| cross_scale_negative | 0.5048 | +0.0290 | 0.5435 | +0.0193 | 0.8551 | -0.0072 | 0.8551 | 101.1 | ok |
| cross_scale_positive | 0.4420 | -0.0338 | 0.5024 | -0.0218 | 0.8671 | +0.0048 | 0.8261 | 105.5 | ok |
| scale_reg | 0.4734 | -0.0024 | 0.5266 | +0.0024 | 0.8527 | -0.0096 | 0.8406 | 103.4 | ok |
| scale_dep_kernel | 0.4807 | +0.0049 | 0.5314 | +0.0072 | 0.8575 | -0.0048 | 0.8333 | 133.7 | ok |
| scale_dep_moment | 0.4783 | +0.0025 | 0.5242 | +0.0000 | 0.8551 | -0.0072 | 0.8333 | 136.2 | ok |
| scale_dep_cos2 | 0.4734 | -0.0024 | 0.5290 | +0.0048 | 0.8575 | -0.0048 | 0.8406 | 136.1 | ok |

## LSST

K=50, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2413 | +0.0000 | 0.3446 | +0.0000 | 0.5270 | +0.0000 | 0.5738 | 505.7 | ok |
| cross_scale_negative | 0.2455 | +0.0042 | 0.3583 | +0.0137 | 0.5412 | +0.0142 | 0.5693 | 526.0 | ok |
| cross_scale_positive | 0.2448 | +0.0035 | 0.3778 | +0.0332 | 0.5358 | +0.0088 | 0.5762 | 520.4 | ok |
| scale_reg | 0.2407 | -0.0006 | 0.3437 | -0.0009 | 0.5311 | +0.0041 | 0.5726 | 409.8 | ok |
| scale_dep_kernel | 0.2398 | -0.0015 | 0.3473 | +0.0027 | 0.5323 | +0.0053 | 0.5738 | 602.0 | ok |
| scale_dep_moment | 0.2391 | -0.0022 | 0.3467 | +0.0021 | 0.5287 | +0.0017 | 0.5734 | 614.0 | ok |
| scale_dep_cos2 | 0.2387 | -0.0026 | 0.3454 | +0.0008 | 0.5323 | +0.0053 | 0.5722 | 695.3 | ok |
