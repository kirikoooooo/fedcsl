# ScaleCL transfer summary (ArticularyWordRecognition)
Generated: 2026-12-17T13:20:58+00:00
Protocol: K=10, rounds=20, α=0.1, seed=42, batch=32, SVM last-round, FT ratios=0.01,0.05,1.0 (3 seeds, val_split=0.2)
ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` (effective ζ·0.1·w), reduction=mean, temperature=T, normalize on embeddings, KD=False
Arms: baseline | scale_only (=ScaleCL replaces Joint) | joint_scale (=JointCL+ScaleCL)

## +ScaleCL only（scale_only vs baseline）

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% | Baseline FT 100% | +ScaleCL FT 100% | ΔFT 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.9833 | 0.9833 | +0.0000 | 0.1222 ± 0.0031 | 0.1189 ± 0.0016 | -0.0033 | 0.4800 ± 0.0098 | 0.4800 ± 0.0119 | +0.0000 | 0.9789 ± 0.0016 | 0.9789 ± 0.0016 | +0.0000 |
| fedprox | 0.9767 | 0.9833 | +0.0066 | 0.1211 ± 0.0068 | 0.1222 ± 0.0068 | +0.0011 | 0.4222 ± 0.0063 | 0.4289 ± 0.0057 | +0.0067 | 0.9733 ± 0.0027 | 0.9756 ± 0.0016 | +0.0023 |
| fedcsl | 0.9767 | 0.9800 | +0.0033 | 0.1222 ± 0.0068 | 0.1144 ± 0.0042 | -0.0078 | 0.4233 ± 0.0054 | 0.4378 ± 0.0113 | +0.0145 | 0.9778 ± 0.0016 | 0.9733 ± 0.0047 | -0.0045 |
| fedbyol | — | — | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — | — | — |

## +Joint+ScaleCL（joint_scale vs baseline）

| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% | Baseline FT 100% | +Joint+Scale FT 100% | ΔFT 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.9833 | 0.9833 | +0.0000 | 0.1222 ± 0.0031 | 0.1178 ± 0.0042 | -0.0044 | 0.4800 ± 0.0098 | 0.4778 ± 0.0103 | -0.0022 | 0.9789 ± 0.0016 | 0.9789 ± 0.0016 | +0.0000 |
| fedprox | 0.9767 | 0.9767 | +0.0000 | 0.1211 ± 0.0068 | 0.1267 ± 0.0094 | +0.0056 | 0.4222 ± 0.0063 | 0.4367 ± 0.0216 | +0.0145 | 0.9733 ± 0.0027 | 0.9756 ± 0.0031 | +0.0023 |
| fedcsl | 0.9767 | 0.9800 | +0.0033 | 0.1222 ± 0.0068 | 0.1244 ± 0.0057 | +0.0022 | 0.4233 ± 0.0054 | 0.4367 ± 0.0196 | +0.0134 | 0.9778 ± 0.0016 | 0.9744 ± 0.0016 | -0.0034 |
| fedbyol | — | — | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — | — | — |
