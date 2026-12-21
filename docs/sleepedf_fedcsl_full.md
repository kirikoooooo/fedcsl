# SleepEDF FedCSL full SCALA/SCAP

- Updated: 2026-12-20T09:33:50+00:00
- Dataset: `SleepEDF` full data (train=25,612; val=7,786; test=8,910; 5 classes).
- Protocol: K=50, rounds=20, alpha=0.1, seed=42, batch=32, local_epoch=1, client_workers=1.
- Fixed config: `config/configACF.yml`, `wd=1e-4`, `momentum=0.9`; JointKD/ScaleKD/ACF off; `loss_scale_local_weight=0`.
- FT: frozen encoder + linear head, ratios=0.01,0.05,1.0, seeds=3, val_split=0.2, max_epoch=200.
- Acc100% is `ft100p_mean` linear probe only; SVM is auxiliary (final round).
- Scope: FedCSL-only SCALA/SCAP optimization; no cross-baseline SCALA transfer.
- SCAP plan: `result/discovery_plans/SleepEDF_K50_alpha0.1/sax/spread_r50.csv` (50 clients, 8 scales, 160.0 slots/client, sha1=69d5524ee1f9).
- Isolated output: `result/sleepedf_fedcsl_full/`.

| Arm | Group | Algo | JointCL | ScaleCL | w_j | w_sg | Capacity | FT 1% | FT 5% | Acc100% (LP) | SVM (aux) | wall_h | status |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| scala_baseline | SCALA | fedcsl | off | off | 0 | 0 | — | 0.5149 ± 0.0086 | 0.6348 ± 0.0040 | 0.7031 ± 0.0001 | 0.7202 | 2.68 | ok |
| scala_scale_only | SCALA | fedcsl | off | on | 0 | 2 | — | 0.5057 ± 0.0096 | 0.6229 ± 0.0017 | 0.6958 ± 0.0011 | 0.7075 | 4.88 | ok |
| fedcsl_full | SCALA/SCAP | fedcsl | on | on | 1 | 2 | — | 0.5039 ± 0.0086 | 0.6195 ± 0.0061 | 0.6977 ± 0.0007 | 0.7103 | 5.85 | ok |
| fedcsl_spread_r50 | SCAP | spilter | on | on | 1 | 2 | SAX spread r50 (160/320) | 0.5163 ± 0.0105 | 0.6253 ± 0.0072 | 0.7202 ± 0.0015 | 0.7349 | 3.09 | ok |

## Deltas vs scala_baseline

- `scala_scale_only`: FT 1% -0.0092, FT 5% -0.0119, Acc100% -0.0073
- `fedcsl_full`: FT 1% -0.0110, FT 5% -0.0153, Acc100% -0.0054
- `fedcsl_spread_r50`: FT 1% +0.0014, FT 5% -0.0095, Acc100% +0.0171

## SCAP delta vs fedcsl_full

- `fedcsl_spread_r50`: FT 1% +0.0124, FT 5% +0.0058, Acc100% +0.0225

## Isolation note

- `result/scale_loss_transfer_all` and `result/prune_baseline_ablation` SleepEDF rows are the earlier K=10 / train 10% / test 20% diagnostic-subset runs; they are not used as the FedCSL full-result conclusion.
