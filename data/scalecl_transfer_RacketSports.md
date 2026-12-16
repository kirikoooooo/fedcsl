# ScaleCL transfer summary (RacketSports)
Generated: 2026-12-16T12:44:19+08:00
Protocol: K=10, rounds=20, α=0.1, seed=42, batch=32, SVM last-round, FT ratios=0.01,0.05 (3 seeds, val_split=0.2)
ScaleCL: weight≈0.2 via `--loss-scale-global-weight 2.0` (effective ζ·0.1·w), reduction=mean, temperature=T, normalize on embeddings, KD=False
Arms: baseline | scale_only (=ScaleCL replaces Joint) | joint_scale (=JointCL+ScaleCL)

## +ScaleCL only（scale_only vs baseline）

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.8618 | 0.8750 | +0.0132 | 0.4254 ± 0.0254 | 0.4145 ± 0.0426 | -0.0109 | — | — | — |
| fedprox | 0.8684 | 0.8618 | -0.0066 | 0.4232 ± 0.0296 | 0.4145 ± 0.0376 | -0.0087 | — | — | — |
| fedcsl | 0.8684 | 0.8618 | -0.0066 | 0.4254 ± 0.0254 | 0.4123 ± 0.0358 | -0.0131 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |

## +Joint+ScaleCL（joint_scale vs baseline）

| Method | Baseline SVM | +Joint+Scale SVM | ΔSVM | Baseline FT 1% | +Joint+Scale FT 1% | ΔFT 1% | Baseline FT 5% | +Joint+Scale FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.8618 | 0.8618 | +0.0000 | 0.4254 ± 0.0254 | 0.4079 ± 0.0372 | -0.0175 | — | — | — |
| fedprox | 0.8684 | 0.8684 | +0.0000 | 0.4232 ± 0.0296 | 0.3925 ± 0.0173 | -0.0307 | — | — | — |
| fedcsl | 0.8684 | 0.8618 | -0.0066 | 0.4254 ± 0.0254 | 0.4057 ± 0.0296 | -0.0197 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — |

## Best arm（scale_only vs joint_scale by FT 1%）

选型：对每个 Method，在 `scale_only`（ScaleCL 代替 Joint）与 `joint_scale`（Joint+ScaleCL）中按 **FT 1%** 取优；并列看 FT 5%，再看 SVM。

| Method | Best arm | Baseline SVM | Best SVM | ΔSVM | Baseline FT 1% | Best FT 1% | ΔFT 1% | Baseline FT 5% | Best FT 5% | ΔFT 5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | scale_only | 0.8618 | 0.8750 | +0.0132 | 0.4254 | 0.4145 ± 0.0426 | -0.0109 | — | — | — |
| fedprox | scale_only | 0.8684 | 0.8618 | -0.0066 | 0.4232 | 0.4145 ± 0.0376 | -0.0087 | — | — | — |
| fedcsl | scale_only | 0.8684 | 0.8618 | -0.0066 | 0.4254 | 0.4123 ± 0.0358 | -0.0131 | — | — | — |
| fedbyol | — | — | — | — | — | — | — | — | — | — |
| fedu2 | — | — | — | — | — | — | — | — | — | — |
| orchestra | — | — | — | — | — | — | — | — | — | — |
