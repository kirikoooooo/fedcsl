# 1%-probe signal-to-noise analysis

Updated: 2026-12-08T08:54:08+00:00

Source: `task_logs/uea30_ft1pct/summary_fedavg.json` (30 datasets, 3 probe seeds per cell).
Delta is `alpha=0.1 - alpha=10`; negative means the low-alpha group is lower.

## Aggregate

| Quantity | Value |
|---|---:|
| Datasets | 30 |
| Mean within-cell std | 0.0434 |
| Median within-cell std | 0.0362 |
| Mean paired delta | -0.0092 |
| Mean absolute paired delta | 0.0322 |
| Paired-delta std | 0.0426 |
| Absolute gap below unpaired noise | 26/30 |
| Absolute gap below paired-seed std | 21/30 |
| Rough absolute t > 2 | 8/30 |

## Per-dataset paired contrast

| Dataset | Mean delta | Paired seed std | Rough abs t |
|---|---:|---:|---:|
| HandMovementDirection | -0.0450 | 0.0156 | 4.99 |
| UWaveGestureLibrary | -0.0260 | 0.0110 | 4.10 |
| ERing | +0.0222 | 0.0098 | 3.93 |
| Handwriting | -0.0110 | 0.0048 | 3.92 |
| SpokenArabicDigits | -0.0132 | 0.0061 | 3.74 |
| Heartbeat | -0.0358 | 0.0226 | 2.74 |
| FingerMovements | +0.0167 | 0.0115 | 2.50 |
| Epilepsy | -0.0579 | 0.0441 | 2.28 |
| StandWalkJump | +0.0444 | 0.0385 | 2.00 |
| RacketSports | -0.0417 | 0.0502 | 1.44 |
| PenDigits | -0.0505 | 0.0625 | 1.40 |
| PhonemeSpectra | -0.0013 | 0.0016 | 1.37 |
| FaceDetection | -0.0059 | 0.0079 | 1.28 |
| CharacterTrajectories | -0.0111 | 0.0165 | 1.17 |
| PEMS-SF | -0.0231 | 0.0452 | 0.89 |
| InsectWingbeat | -0.0013 | 0.0027 | 0.83 |
| JapaneseVowels | +0.0126 | 0.0267 | 0.82 |
| Cricket | -0.0093 | 0.0212 | 0.76 |
| BasicMotions | +0.0250 | 0.0661 | 0.65 |
| EigenWorms | +0.0280 | 0.0765 | 0.63 |
| NATOPS | -0.0111 | 0.0309 | 0.62 |
| LSST | -0.0051 | 0.0144 | 0.62 |
| SelfRegulationSCP2 | -0.0204 | 0.0612 | 0.58 |
| MotorImagery | -0.0167 | 0.0503 | 0.57 |
| ArticularyWordRecognition | -0.0055 | 0.0171 | 0.56 |
| EthanolConcentration | -0.0051 | 0.0188 | 0.47 |
| SelfRegulationSCP1 | -0.0170 | 0.0768 | 0.38 |
| DuckDuckGeese | -0.0133 | 0.0643 | 0.36 |
| Libras | +0.0037 | 0.0231 | 0.28 |
| AtrialFibrillation | +0.0000 | 0.1155 | 0.00 |

A near-zero average does not prove a null effect: individual datasets move
in both directions, while the 1% probe has a large within-cell standard error.
Use this table only as a warning that the 1% protocol cannot resolve small
heterogeneity effects; use full-label probes or more labeled samples for claims.
