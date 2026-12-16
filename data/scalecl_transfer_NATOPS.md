# ScaleCL transfer summary (NATOPS)
Generated: 2026-12-16T12:44:19+08:00
Protocol: K=10, rounds=20, α=0.1, seed=42, batch=32, SVM last-round, FT ratios=0.01,0.05 (3 seeds, val_split=0.2)
ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` (effective ζ·0.1·w), reduction=mean, temperature=T, normalize on embeddings, KD=False
Arms: baseline | scale_only (=ScaleCL replaces Joint) | joint_scale (=JointCL+ScaleCL)

## +ScaleCL only（scale_only vs baseline）

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.7889 | 0.7667 | -0.0222 | 0.4407 ± 0.0367 | 0.4630 ± 0.0309 | +0.0223 | — | — | — |
| fedprox | 0.8000 | 0.7778 | -0.0222 | 0.4389 ± 0.0164 | 0.4315 ± 0.0273 | -0.0074 | — | — | — |
| fedcsl | 0.8000 | 0.7611 | -0.0389 | 0.4463 ± 0.0364 | 0.4611 ± 0.0318 | +0.0148 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |

## +Joint+ScaleCL（joint_scale vs baseline）

| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.7889 | 0.7611 | -0.0278 | 0.4407 ± 0.0367 | 0.4444 ± 0.0208 | +0.0037 | — | — | — |
| fedprox | 0.8000 | 0.7778 | -0.0222 | 0.4389 ± 0.0164 | 0.4463 ± 0.0560 | +0.0074 | — | — | — |
| fedcsl | 0.8000 | 0.7722 | -0.0278 | 0.4463 ± 0.0364 | 0.4426 ± 0.0228 | -0.0037 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |

## Best arm（scale_only vs joint_scale by FT 1%）

选型：对每个 Method，在 `scale_only`（ScaleCL 代替 Joint）与 `joint_scale`（Joint+ScaleCL）中按 **FT 1%** 取优；并列看 FT 5%，再看 SVM。

| Method | Best arm | Baseline SVM | Best SVM | ΔSVM | Baseline FT 1% | Best FT 1% | ΔFT 1% | Baseline FT 5% | Best FT 5% | ΔFT 5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | scale_only | 0.7889 | 0.7667 | -0.0222 | 0.4407 | 0.4630 ± 0.0309 | +0.0223 | — | — | — |
| fedprox | joint_scale | 0.8000 | 0.7778 | -0.0222 | 0.4389 | 0.4463 ± 0.0560 | +0.0074 | — | — | — |
| fedcsl | scale_only | 0.8000 | 0.7611 | -0.0389 | 0.4463 | 0.4611 ± 0.0318 | +0.0148 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — |
