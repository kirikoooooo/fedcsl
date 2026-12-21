# SCALA cross-scale negative-pool experiment

- Updated: 2026-12-20T15:34:47+08:00
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL, ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds).
- Arms: `baseline` = original same-scale negatives; `cross_scale` = add all other-scale features; `cross_scale_other` = add other-scale features excluding the anchor's own sample.
- Only SCALA negative-pool composition changes between arms.

## UWaveGestureLibrary

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2563 | +0.0000 | 0.5458 | +0.0000 | 0.8635 | +0.0000 | 0.8938 | 94.2 | ok |

## SelfRegulationSCP1

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.5779 | +0.0000 | 0.7452 | +0.0000 | 0.7656 | +0.0000 | 0.7372 | 809.9 | ok |

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5266 | +0.0000 | 0.8575 | +0.0000 | 0.8406 | 62.6 | ok |

## LSST

K=50, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.2413 | +0.0000 | 0.3448 | +0.0000 | 0.5308 | +0.0000 | 0.5734 | 403.3 | ok |
