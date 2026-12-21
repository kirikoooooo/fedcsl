# Paper four-dataset SCALA scale-idea experiments (A/B)

- Updated: 2026-12-20T16:05:17+08:00
- Datasets: UWaveGestureLibrary, SelfRegulationSCP1, Epilepsy, LSST (K=10).
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL, ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds, val_split=0.2).
- Arms: `baseline` = same-scale SCALA; `cross_scale_negative` = other-scale negatives; `cross_scale_positive` = Experiment A cross-scale positive pairs; `scale_reg` = Experiment B global direction diversity regularizer (weight=0.1).
- `baseline` and `cross_scale_negative` rows are reused from `result/scala_cross_scale_negatives/` (identical protocol).

## UWaveGestureLibrary

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2552 | +0.0000 | 0.5448 | +0.0000 | 0.8646 | +0.0000 | 0.8906 | 112.9 | ok |
| cross_scale_negative | 0.2344 | -0.0208 | 0.5448 | +0.0000 | 0.8760 | +0.0114 | 0.8938 | 119.0 | ok |
| cross_scale_positive | 0.2063 | -0.0489 | 0.5260 | -0.0188 | 0.8635 | -0.0011 | 0.8844 | 115.2 | ok |
| scale_reg | 0.2604 | +0.0052 | 0.5458 | +0.0010 | 0.8625 | -0.0021 | 0.8938 | 119.4 | ok |

## SelfRegulationSCP1

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.5722 | +0.0000 | 0.7474 | +0.0000 | 0.7463 | +0.0000 | 0.7338 | 258.5 | ok |
| cross_scale_negative | 0.5688 | -0.0034 | 0.7429 | -0.0045 | 0.7622 | +0.0159 | 0.7440 | 259.4 | ok |
| cross_scale_positive | 0.5347 | -0.0375 | 0.7395 | -0.0079 | 0.7645 | +0.0182 | 0.7440 | 257.7 | ok |
| scale_reg | 0.5722 | +0.0000 | 0.7429 | -0.0045 | 0.7372 | -0.0091 | 0.7338 | 263.0 | ok |

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5242 | +0.0000 | 0.8623 | +0.0000 | 0.8478 | 103.0 | ok |
| cross_scale_negative | 0.5048 | +0.0290 | 0.5435 | +0.0193 | 0.8551 | -0.0072 | 0.8551 | 101.1 | ok |
| cross_scale_positive | 0.4420 | -0.0338 | 0.5024 | -0.0218 | 0.8671 | +0.0048 | 0.8261 | 105.5 | ok |
| scale_reg | 0.4734 | -0.0024 | 0.5266 | +0.0024 | 0.8527 | -0.0096 | 0.8406 | 103.4 | ok |

## LSST

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2616 | +0.0000 | 0.3774 | +0.0000 | 0.5488 | +0.0000 | 0.5965 | 426.3 | ok |
| cross_scale_negative | 0.2629 | +0.0013 | 0.3774 | +0.0000 | 0.5465 | -0.0023 | 0.5945 | 369.5 | ok |
| cross_scale_positive | 0.2506 | -0.0110 | 0.3705 | -0.0069 | 0.5383 | -0.0105 | 0.5981 | 337.2 | ok |
| scale_reg | 0.2618 | +0.0002 | 0.3763 | -0.0011 | 0.5497 | +0.0009 | 0.5941 | 280.7 | ok |
