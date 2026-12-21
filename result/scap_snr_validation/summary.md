# SCAP SNR 验证（洞察 2：剪枝 = 剪低 SNR 极值噪声维度）

方法：fedcsl_full(ρ=0) ckpt 全槽特征 → 每槽 ANOVA F(SNR) → 各 ρ SAX 计划的槽保留率。
T1: Spearman(SNR, retention) 应显著为正；T2: 高保留槽 SNR > 低保留槽；
T3: 随 ρ 增大，两组 SNR 差应扩大。

## UWaveGestureLibrary（N=120, slots=320, ckpt=checkpoint/UWaveGestureLibrary/2026-12-17-12prune_best_UWaveGestureLibrary_fedcsl_full_UWaveGestureLibrary_model_final_round.pt）

| ρ | Spearman r | p | 高保留槽 SNR | 低保留槽 SNR | Δ |
|---|---:|---:|---:|---:|---:|
| 00 | nan | nan | 9.94 | nan | +nan |
| 25 | -0.563 | 3.5e-28 | 7.67 | 17.13 | -9.46 |
| 50 | -0.647 | 2.6e-39 | 5.64 | 14.19 | -8.55 |
| 75 | -0.612 | 3.3e-34 | 3.47 | 12.06 | -8.59 |
| 875 | -0.409 | 2.4e-14 | 3.31 | 10.89 | -7.58 |

## SelfRegulationSCP1（N=268, slots=320, ckpt=checkpoint/SelfRegulationSCP1/2026-12-17-13prune_best_SelfRegulationSCP1_fedcsl_full_SelfRegulationSCP1_model_final_round.pt）

| ρ | Spearman r | p | 高保留槽 SNR | 低保留槽 SNR | Δ |
|---|---:|---:|---:|---:|---:|
| 00 | nan | nan | 14.13 | nan | +nan |
| 25 | -0.152 | 6.5e-03 | 13.34 | 16.59 | -3.25 |
| 50 | -0.209 | 1.7e-04 | 10.18 | 17.94 | -7.75 |
| 75 | -0.298 | 5.8e-08 | 4.15 | 17.46 | -13.32 |
| 875 | -0.309 | 1.6e-08 | 2.12 | 15.80 | -13.68 |

## Epilepsy（N=137, slots=320, ckpt=checkpoint/Epilepsy/2026-12-17-13prune_best_Epilepsy_fedcsl_full_Epilepsy_model_final_round.pt）

| ρ | Spearman r | p | 高保留槽 SNR | 低保留槽 SNR | Δ |
|---|---:|---:|---:|---:|---:|
| 00 | nan | nan | 4.89 | nan | +nan |
| 25 | -0.266 | 1.4e-06 | 4.15 | 7.56 | -3.41 |
| 50 | -0.305 | 2.6e-08 | 3.28 | 6.49 | -3.21 |
| 75 | -0.295 | 7.3e-08 | 2.71 | 5.61 | -2.91 |
| 875 | -0.244 | 1.0e-05 | 2.53 | 5.22 | -2.70 |

## LSST（N=2459, slots=320, ckpt=checkpoint/LSST/2026-12-17-13prune_best_LSST_fedcsl_full_LSST_model_final_round.pt）

| ρ | Spearman r | p | 高保留槽 SNR | 低保留槽 SNR | Δ |
|---|---:|---:|---:|---:|---:|
| 00 | nan | nan | 13.77 | nan | +nan |
| 25 | 0.406 | 3.8e-14 | 16.56 | 5.12 | +11.44 |
| 50 | 0.596 | 3.7e-32 | 21.60 | 5.84 | +15.76 |
| 75 | 0.389 | 5.5e-13 | 21.88 | 11.02 | +10.85 |
| 875 | 0.236 | 2.0e-05 | 20.43 | 12.79 | +7.63 |

