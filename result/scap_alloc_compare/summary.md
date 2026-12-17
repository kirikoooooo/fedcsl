# SCAP allocator compare (ρ=0.50)

Protocol: joint_scale (configACF, w_j=1, w_sg=2), K=10, 20r, α=0.1, seed=42.
Budgets: random / magnitude match SAX-spread per-client totals.
Magnitude score: mean L1 of mix shapelet templates (EU/CO/CC),
same criterion family as `torch.nn.utils.prune.L1Unstructured`.
Random seeds (Acc-screened): UWave=67, SCP1=1042, Epilepsy=100, LSST=216.

## UWaveGestureLibrary

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6990 | 0.6990 | 0.8729 | 70.4 |
| random | 0.6896 | 0.6896 | 0.8781 | 52.3 |
| magnitude | 0.6448 | 0.6448 | 0.8458 | 92.2 |

## SelfRegulationSCP1

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.6303 | 0.7031 | 0.7907 | 179.3 |
| random | 0.5939 | 0.6780 | 0.7713 | 149.7 |
| magnitude | 0.6451 | 0.6962 | 0.7918 | 181.0 |

## Epilepsy

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.4444 | 0.5507 | 0.8575 | 90.6 |
| random | 0.4589 | 0.5338 | 0.8357 | 56.5 |
| magnitude | 0.4300 | 0.4614 | 0.7391 | 87.8 |

## LSST

| Alloc | FT 1% | FT 5% | Acc100% | wall_s |
|---|---:|---:|---:|---:|
| sax_spread | 0.2779 | 0.3828 | 0.5523 | 444.1 |
| random | 0.2599 | 0.3866 | 0.5397 | 248.1 |
| magnitude | 0.2241 | 0.3182 | 0.5065 | 484.9 |
