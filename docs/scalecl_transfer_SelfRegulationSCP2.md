# ScaleCL transfer summary (SelfRegulationSCP2)
Generated: 2026-12-17T14:08:47+00:00
Protocol: K=10, rounds=20, α=0.1, seed=42, batch=32, SVM last-round, FT ratios=0.01,0.05,1.0 (3 seeds, val_split=0.2)
ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` (effective ζ·0.1·w), reduction=mean, temperature=T, normalize on embeddings, KD=False
Arms: baseline | scale_only (=ScaleCL replaces Joint) | joint_scale (=JointCL+ScaleCL)

## +ScaleCL only（scale_only vs baseline）

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% | Baseline FT 100% | +ScaleCL FT 100% | ΔFT 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.5056 | 0.4500 | -0.0556 | 0.4926 ± 0.0139 | 0.4741 ± 0.0273 | -0.0185 | 0.4741 ± 0.0436 | 0.4759 ± 0.0340 | +0.0018 | 0.4741 ± 0.0322 | 0.4648 ± 0.0114 | -0.0093 |
| fedprox | 0.4889 | 0.4444 | -0.0445 | 0.4833 ± 0.0283 | 0.4796 ± 0.0266 | -0.0037 | 0.4778 ± 0.0354 | 0.4889 ± 0.0208 | +0.0111 | 0.4778 ± 0.0227 | 0.5000 ± 0.0327 | +0.0222 |
| fedcsl | 0.4833 | 0.4444 | -0.0389 | 0.4833 ± 0.0283 | 0.4815 ± 0.0258 | -0.0018 | 0.4778 ± 0.0354 | 0.4889 ± 0.0208 | +0.0111 | 0.4778 ± 0.0227 | 0.5000 ± 0.0327 | +0.0222 |
| fedbyol | — | — | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — | — | — |

## +Joint+ScaleCL（joint_scale vs baseline）

| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% | Baseline FT 100% | +Joint+Scale FT 100% | ΔFT 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.5056 | 0.4944 | -0.0112 | 0.4926 ± 0.0139 | 0.4722 ± 0.0227 | -0.0204 | 0.4741 ± 0.0436 | 0.4667 ± 0.0181 | -0.0074 | 0.4741 ± 0.0322 | 0.4852 ± 0.0114 | +0.0111 |
| fedprox | 0.4889 | 0.4389 | -0.0500 | 0.4833 ± 0.0283 | 0.4852 ± 0.0250 | +0.0019 | 0.4778 ± 0.0354 | 0.4907 ± 0.0258 | +0.0129 | 0.4778 ± 0.0227 | 0.4944 ± 0.0354 | +0.0166 |
| fedcsl | 0.4833 | 0.4389 | -0.0444 | 0.4833 ± 0.0283 | 0.4852 ± 0.0250 | +0.0019 | 0.4778 ± 0.0354 | 0.4907 ± 0.0258 | +0.0129 | 0.4778 ± 0.0227 | 0.4944 ± 0.0354 | +0.0166 |
| fedbyol | — | — | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — | — | — |
