# SAX decode comparison under the demo joint_scale setting

Protocol: `config/configACF.yml` + JointCL + ScaleCL (`w_j=1`, `w_sg=2`), KD/ACF off, K=10, 20r, α=0.1, seed=42.
Acc 1%/5%/100% = frozen-encoder linear probe, 3 seeds, `ft-val-split=0.2`.
Acc100% is the 1.0 linear probe. Last-round SVM is logged only and is not an Acc column.

ρ=0.50 keeps about half of the 320 learned slots.
- **Full**: unpruned FedCSL (`fedcsl_full`), no capacity CSV.
- **Spread**: budget split by the SAX scale marginal `p(s)`.
- **Joint**: weight `p(s) × cumthr_m(s; τ=0.8)`, then the same budget.
- **Mass75**: keep scales until cumulative mass 0.75, then split the budget on that set.

Full and Spread are reused from `result/prune_acc_best_setting/summary.md`.
UWave / SCP1 / Epilepsy / LSST Full Acc100% reuse the demo Table 1 linear-probe numbers in `result/demo_fed_ms_scl/summary.md` (0.8427 / 0.7861 / 0.7923 / 0.5424). HMD Full Acc100% was measured in the prune run (0.3378).
Joint and Mass75 were trained by `scripts/tools/run_sax_decode_compare_best.py` into `status.jsonl`.
Old `data/discover_prune_rank_20r1p.md` used tuned yaml and 1% only; those numbers are not this table.

HandMovementDirection Full is the unpruned encoder. Demo Table 1's HMD FedCSL row is SAX `spread_r00`, which is a different arm.

## Acc

| Dataset | Method | FT 1% | FT 5% | Acc100% | wall_s | source |
|---|---|---:|---:|---:|---:|---|
| UWaveGestureLibrary | full | 0.6698 | 0.6698 | 0.8427 | 62.1 | prune_acc_best_setting + demo full LP |
| UWaveGestureLibrary | spread_r50 | 0.6937 | 0.6937 | 0.8688 | 87.3 | prune_acc_best_setting |
| UWaveGestureLibrary | joint_r50 | 0.6875 | 0.6875 | 0.8594 | 94.4 | sax_decode_compare_best |
| UWaveGestureLibrary | mass75_r50 | 0.6771 | 0.6771 | 0.8594 | 91.7 | sax_decode_compare_best |
| SelfRegulationSCP1 | full | 0.5825 | 0.7395 | 0.7861 | 234.3 | prune_acc_best_setting + demo full LP |
| SelfRegulationSCP1 | spread_r50 | 0.6507 | 0.7133 | 0.7770 | 146.0 | prune_acc_best_setting |
| SelfRegulationSCP1 | joint_r50 | 0.6496 | 0.7076 | 0.7850 | 256.5 | sax_decode_compare_best |
| SelfRegulationSCP1 | mass75_r50 | 0.7099 | 0.6792 | 0.7634 | 247.7 | sax_decode_compare_best |
| Epilepsy | full | 0.5024 | 0.5266 | 0.7923 | 65.4 | prune_acc_best_setting + demo full LP |
| Epilepsy | spread_r50 | 0.4614 | 0.5362 | 0.8647 | 56.5 | prune_acc_best_setting |
| Epilepsy | joint_r50 | 0.5193 | 0.5894 | 0.8696 | 89.2 | sax_decode_compare_best |
| Epilepsy | mass75_r50 | 0.4879 | 0.5531 | 0.8164 | 86.2 | sax_decode_compare_best |
| LSST | full | 0.2618 | 0.3778 | 0.5424 | 281.3 | prune_acc_best_setting + demo full LP |
| LSST | spread_r50 | 0.2666 | 0.3871 | 0.5492 | 242.3 | prune_acc_best_setting |
| LSST | joint_r50 | 0.2472 | 0.3650 | 0.5377 | 413.0 | sax_decode_compare_best |
| LSST | mass75_r50 | 0.2775 | 0.3696 | 0.5473 | 380.1 | sax_decode_compare_best |
| HandMovementDirection | full | 0.3108 | 0.2613 | 0.3378 | 87.2 | prune_acc_best_setting |
| HandMovementDirection | spread_r50 | 0.2613 | 0.2523 | 0.3243 | 66.8 | prune_acc_best_setting |
| HandMovementDirection | joint_r50 | 0.3153 | 0.2523 | 0.3423 | 83.2 | sax_decode_compare_best |
| HandMovementDirection | mass75_r50 | 0.3514 | 0.2703 | 0.3378 | 67.2 | sax_decode_compare_best |

SCP1 Joint/Mass75 used workers=1, batch=16 after a workers=2 hang on round 0.
HMD Train seconds in the demo remain the Exp3 serial remeasure in `result/exp3_align_timing/summary.json`, not these 20-round wall times.
