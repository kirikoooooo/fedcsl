# Prune Acc under best FedCSL setting (joint_scale)

Protocol: configACF + JointCL+ScaleCL (w_j=1, w_sg=2), KD/ACF off, K=10, 20r, α=0.1, seed=42; Acc 1%/5%/100% = linear probe × 3 seeds.
Acc100% is FT ratio 1.0 linear probe — not last-round SVM; SVM last-round is auxiliary.
2026-12-19: demo $\rho$ rows reloaded the same final-round checkpoints and added 100% LP.
Each reload reproduced the original 1%/5% means. Arms still marked — were not in that backfill.
HandMovementDirection was run with `--ft-ratios 0.01,0.05,1.0`, so its Acc100% comes from the training log.
Output only — paper tables NOT updated.

Compare vs old setting_master (tuned yaml + ACF/KD, tiny scale weights).

## UWaveGestureLibrary

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---:|---:|---:|---:|---:|
| fedcsl_full | 0.6698 | 0.6698 | — | 0.8719 | 62.1 |
| sax_spread_r00 | 0.6521 | 0.6521 | — | 0.8719 | 64.0 |
| sax_spread_r25 | 0.7010 | 0.7010 | 0.8563 | 0.8812 | 97.6 |
| sax_spread_r50 | 0.6937 | 0.6937 | 0.8688 | 0.8812 | 87.3 |
| sax_spread_r75 | 0.6823 | 0.6823 | 0.8510 | 0.8875 | 82.3 |
| sax_spread_r875 | 0.5625 | 0.5625 | 0.7885 | 0.8250 | 71.2 |

## SelfRegulationSCP1

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---:|---:|---:|---:|---:|
| fedcsl_full | 0.5825 | 0.7395 | — | 0.8020 | 234.3 |
| sax_spread_r00 | 0.5643 | 0.7235 | — | 0.7918 | 218.1 |
| sax_spread_r25 | 0.6485 | 0.7065 | 0.7861 | 0.8089 | 286.4 |
| sax_spread_r50 | 0.6507 | 0.7133 | 0.7770 | 0.8123 | 146.0 |
| sax_spread_r75 | 0.6633 | 0.7099 | 0.7964 | 0.8294 | 111.8 |
| sax_spread_r875 | 0.6064 | 0.7019 | 0.7691 | 0.7645 | 93.6 |

## Epilepsy

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---:|---:|---:|---:|---:|
| fedcsl_full | 0.5024 | 0.5266 | — | 0.8551 | 65.4 |
| sax_spread_r00 | 0.5024 | 0.5290 | — | 0.8551 | 70.6 |
| sax_spread_r25 | 0.4903 | 0.5435 | 0.8382 | 0.8333 | 62.3 |
| sax_spread_r50 | 0.4614 | 0.5362 | 0.8647 | 0.8841 | 56.5 |
| sax_spread_r75 | 0.4686 | 0.5169 | 0.7729 | 0.8478 | 48.7 |
| sax_spread_r875 | 0.5338 | 0.5072 | 0.8068 | 0.8333 | 44.3 |

## LSST

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---:|---:|---:|---:|---:|
| fedcsl_full | 0.2618 | 0.3778 | — | 0.5872 | 281.3 |
| sax_spread_r00 | 0.2651 | 0.3602 | — | 0.5876 | 309.2 |
| sax_spread_r25 | 0.2666 | 0.3825 | 0.5569 | 0.5912 | 280.1 |
| sax_spread_r50 | 0.2666 | 0.3871 | 0.5492 | 0.6062 | 242.3 |
| sax_spread_r75 | 0.2882 | 0.3709 | 0.5434 | 0.5969 | 278.4 |
| sax_spread_r875 | 0.2559 | 0.3574 | 0.5178 | 0.5616 | 152.6 |

## HandMovementDirection

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---:|---:|---:|---:|---:|
| fedcsl_full | 0.3108 | 0.2613 | 0.3378 | — | 87.2 |
| sax_spread_r00 | 0.3153 | 0.2613 | 0.4009 | — | 91.3 |
| sax_spread_r25 | 0.2928 | 0.2838 | 0.3649 | — | 78.6 |
| sax_spread_r50 | 0.2613 | 0.2523 | 0.3243 | — | 66.8 |
| sax_spread_r75 | 0.2973 | 0.2658 | 0.3649 | — | 58.1 |
| sax_spread_r875 | 0.2883 | 0.2658 | 0.3378 | — | 52.5 |
