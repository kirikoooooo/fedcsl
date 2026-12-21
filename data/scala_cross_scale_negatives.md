# SCALA cross-scale negative-pool experiment

- Updated: 2026-12-20T15:54:59+08:00
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL, ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds).
- Arms: `baseline` = original same-scale negatives; `cross_scale` = add all other-scale features; `cross_scale_other` = add other-scale features excluding the anchor's own sample.
- Only SCALA negative-pool composition changes between arms.

## UWaveGestureLibrary

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2552 | +0.0000 | 0.5448 | +0.0000 | 0.8646 | +0.0000 | 0.8906 | 112.9 | ok |
| cross_scale | 0.2344 | -0.0208 | 0.5448 | +0.0000 | 0.8760 | +0.0114 | 0.8938 | 119.0 | ok |

## SelfRegulationSCP1

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.5722 | +0.0000 | 0.7474 | +0.0000 | 0.7463 | +0.0000 | 0.7338 | 258.5 | ok |
| cross_scale | 0.5688 | -0.0034 | 0.7429 | -0.0045 | 0.7622 | +0.0159 | 0.7440 | 259.4 | ok |

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5242 | +0.0000 | 0.8623 | +0.0000 | 0.8478 | 103.0 | ok |
| cross_scale | 0.5048 | +0.0290 | 0.5435 | +0.0193 | 0.8551 | -0.0072 | 0.8551 | 101.1 | ok |

## LSST

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2616 | +0.0000 | 0.3774 | +0.0000 | 0.5488 | +0.0000 | 0.5965 | 426.3 | ok |
| cross_scale | 0.2629 | +0.0013 | 0.3774 | +0.0000 | 0.5465 | -0.0023 | 0.5945 | 369.5 | ok |
