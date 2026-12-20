# SCAP allocator compare (ρ=0.50)

Protocol: joint_scale (configACF, w_j=1, w_sg=2), K=10, 20r, α=0.1, seed=42.
Budgets: random / magnitude match SAX-spread per-client totals.
Magnitude score: mean L1 of mix shapelet templates (EU/CO/CC),
same criterion family as `torch.nn.utils.prune.L1Unstructured`.
Random seeds: UWave=67, SCP1=1042, Epilepsy=100, LSST=216.
HMD random seed 5101 is farthest-from-SAX
(`discovery_plans/HandMovementDirection_K10_alpha0.1/baseline/random_r50.meta.json`).
SAX rows are Table 1 ρ=0.50 (`prune_acc_best_setting`, 100% LP on the same checkpoint).
The 2026-12-17 allocator-compare SAX reruns are kept in logs only.

## UWaveGestureLibrary

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6937 | 0.6937 | 0.8688 | 87.3 |
| random | 0.6896 | 0.6896 | 0.8781 | 52.3 |
| magnitude | 0.6448 | 0.6448 | 0.8458 | 92.2 |

## SelfRegulationSCP1

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6507 | 0.7133 | 0.7770 | 146.0 |
| random | 0.5939 | 0.6780 | 0.7713 | 149.7 |
| magnitude | 0.6451 | 0.6962 | 0.7918 | 181.0 |

## Epilepsy

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.4614 | 0.5362 | 0.8647 | 56.5 |
| random | 0.4589 | 0.5338 | 0.8357 | 56.5 |
| magnitude | 0.4300 | 0.4614 | 0.7391 | 87.8 |

## LSST

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.2666 | 0.3871 | 0.5492 | 242.3 |
| random | 0.2599 | 0.3866 | 0.5397 | 248.1 |
| magnitude | 0.2241 | 0.3182 | 0.5065 | 484.9 |

## HandMovementDirection

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.2613 | 0.2523 | 0.3243 | 66.8 |
| random | 0.3559 | 0.2973 | 0.3198 | 72.2 |
| magnitude | 0.3604 | 0.2748 | 0.4279 | 72.1 |
