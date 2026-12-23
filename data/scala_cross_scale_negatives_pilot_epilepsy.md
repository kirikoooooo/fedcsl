# SCALA cross-scale negative-pool experiment

- Updated: 2026-12-19T17:47:32+00:00
- Protocol: FedCSL full (`configACF`, wd=1e-4, momentum=0.9), JointCL+ScaleCL, ACF/KD off, 20r, α=0.1, seed=42; FT 1%/5%/100% linear probe (3 seeds).
- Arms: `baseline` = original same-scale negatives; `cross_scale` = add all other-scale features; `cross_scale_other` = add other-scale features excluding the anchor's own sample.
- Only SCALA negative-pool composition changes between arms.

## Epilepsy

K=10, rounds=20, α=0.1, seed=42

| Arm | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | SVM last | wall_s | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.4758 | +0.0000 | 0.5242 | +0.0000 | 0.8623 | +0.0000 | 0.8478 | 104.6 | ok |
| cross_scale | 0.5048 | +0.0290 | 0.5435 | +0.0193 | 0.8551 | -0.0072 | 0.8551 | 106.9 | ok |
| cross_scale_other | 0.5000 | +0.0242 | 0.5386 | +0.0144 | 0.8551 | -0.0072 | 0.8551 | 104.0 | ok |
