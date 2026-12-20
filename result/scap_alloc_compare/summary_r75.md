# SCAP allocator compare (ρ=0.75)

Protocol: joint_scale (configACF, w_j=1, w_sg=2), K=10, 20r, α=0.1, seed=42.
Budgets: random / magnitude match SAX-spread per-client totals.
Magnitude score: mean L1 of mix shapelet templates (EU/CO/CC),
same criterion family as `torch.nn.utils.prune.L1Unstructured`.
Random seeds: UWave=67, SCP1=1042, Epilepsy=100, LSST=216.
HMD random seed 5101 is farthest-from-SAX
(`discovery_plans/HandMovementDirection_K10_alpha0.1/baseline/random_r75.meta.json`).
SAX rows are Table 1 ρ=0.75 (`prune_acc_best_setting`, 100% LP on the same checkpoint).

## UWaveGestureLibrary

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6823 | 0.6823 | 0.8510 | 82.3 |
| random | 0.6896 | 0.6896 | 0.8802 | 50.5 |
| magnitude | 0.5917 | 0.5917 | 0.8354 | 52.1 |

## SelfRegulationSCP1

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6633 | 0.7099 | 0.7964 | 111.8 |
| random | 0.6633 | 0.7042 | 0.7747 | 130.6 |
| magnitude | 0.7156 | 0.6792 | 0.8089 | 141.8 |

## Epilepsy

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.4686 | 0.5169 | 0.7729 | 48.7 |
| random | 0.5990 | 0.6546 | 0.9275 | 71.2 |
| magnitude | 0.4614 | 0.4565 | 0.7053 | 48.6 |

## LSST

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.2882 | 0.3709 | 0.5434 | 278.4 |
| random | 0.2518 | 0.3558 | 0.5322 | 351.8 |
| magnitude | 0.2028 | 0.2808 | 0.4680 | 359.7 |

## HandMovementDirection

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.2973 | 0.2658 | 0.3649 | 58.1 |
| random | 0.3243 | 0.2928 | 0.3649 | 91.3 |
| magnitude | 0.3018 | 0.2928 | 0.3874 | 68.2 |
