# ScaleCL transfer summary (LSST)
Generated: 2026-12-17T22:34:14+08:00
Protocol: K=50, rounds=20, α=0.1, seed=42, batch=32, SVM last-round, FT ratios=0.01,0.05 (3 seeds, val_split=0.2)
ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` (effective ζ·0.1·w), reduction=mean, temperature=T, normalize on embeddings, KD=False
Arms: baseline | scale_only (=ScaleCL replaces Joint) | joint_scale (=JointCL+ScaleCL)

## +ScaleCL only（scale_only vs baseline）

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.5608 | 0.5661 | +0.0053 | 0.2294 ± 0.0292 | 0.2378 ± 0.0280 | +0.0084 | 0.3571 ± 0.0076 | 0.3536 ± 0.0150 | −0.0035 |
| fedprox | 0.5576 | 0.5706 | +0.0130 | 0.2307 ± 0.0309 | 0.2364 ± 0.0270 | +0.0057 | — | — | — |
| fedcsl | 0.5600 | 0.5661 | +0.0061 | 0.2321 ± 0.0336 | 0.2361 ± 0.0302 | +0.0040 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | 0.5738 | — | — | 0.1987 ± 0.0230 | — | — | 0.2763 ± 0.0208 | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |

## +Joint+ScaleCL（joint_scale vs baseline）

| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.5608 | 0.5665 | +0.0057 | 0.2294 ± 0.0292 | 0.2390 ± 0.0290 | +0.0096 | 0.3571 ± 0.0076 | 0.3608 ± 0.0062 | +0.0037 |
| fedprox | 0.5576 | 0.5750 | +0.0174 | 0.2307 ± 0.0309 | 0.2357 ± 0.0276 | +0.0050 | — | — | — |
| fedcsl | 0.5600 | 0.5645 | +0.0045 | 0.2321 ± 0.0336 | 0.2374 ± 0.0279 | +0.0053 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | 0.5738 | — | — | 0.1987 ± 0.0230 | — | — | 0.2763 ± 0.0208 | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |
