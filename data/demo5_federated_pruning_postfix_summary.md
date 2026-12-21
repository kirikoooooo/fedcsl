# Demo5 联邦无前向 Shapelet 剪枝：Post-fix 汇总

- 更新：2026-12-21T15:36:24+00:00
- 协议：`p=0.5`，`K=10`，`α=0.1`，`seed=42`；FT 1%/5%/100%（3 seeds，`val_split=0.2`）；`load_balanced` 分配。
- SAX cosine 修复：descriptor 与 motif prototype 均先 z-score 再 L2 归一化后计算 cosine；pre-fix 结果不再用于结论。
- `param_magnitude` 不依赖 SAX cosine，因此 `main` 中的该基线仍视为有效。
- 已发现 tag：`channel_ig_extra`, `cig_v1_ep`, `cig_v1_har`, `cig_v1_lsst`, `cig_v1_scp1`, `cig_v1_uw`, `cosfix_v1_ep`, `cosfix_v1_har`, `cosfix_v1_lsst`, `cosfix_v1_scp1`, `cosfix_v1_uw`, `ens_v1_ep`, `epilepsy_alpha3`, `epilepsy_channelwise`, `epilepsy_fedavg_alloc_sweep`, `epilepsy_fedavg_seg3`, `epilepsy_fedavg_seg6`, `epilepsy_hybrid_extra`, `epilepsy_sharp_ig`, `fuse_v1_ep`, `fuse_v1_lsst`, `fuse_v1_scp1`, `fuse_v1_uw`, `ln_v1_ep`, `ln_v1_har`, `ln_v1_lsst`, `ln_v1_scp1`, `ln_v1_uw`, `main`, `mig_v1_ep`, `mig_v1_har`, `mig_v1_lsst`, `mig_v1_scp1`, `mig_v1_uw`, `scp1_seg6_16k`, `std_v1_har`, `std_v1_lsst`, `uwave_channel_ig`
- Post-fix tags：`cig_v1_ep`, `cig_v1_har`, `cig_v1_lsst`, `cig_v1_scp1`, `cig_v1_uw`, `cosfix_v1_ep`, `cosfix_v1_har`, `cosfix_v1_lsst`, `cosfix_v1_scp1`, `cosfix_v1_uw`, `ens_v1_ep`, `fuse_v1_ep`, `fuse_v1_lsst`, `fuse_v1_scp1`, `fuse_v1_uw`, `ln_v1_ep`, `ln_v1_har`, `ln_v1_lsst`, `ln_v1_scp1`, `ln_v1_uw`, `mig_v1_ep`, `mig_v1_har`, `mig_v1_lsst`, `mig_v1_scp1`, `mig_v1_uw`, `main(param_magnitude)`
- Pre-fix/excluded tags：`channel_ig_extra`, `epilepsy_alpha3`, `epilepsy_channelwise`, `epilepsy_fedavg_alloc_sweep`, `epilepsy_fedavg_seg3`, `epilepsy_fedavg_seg6`, `epilepsy_hybrid_extra`, `epilepsy_sharp_ig`, `main`, `scp1_seg6_16k`, `uwave_channel_ig`

## 1. 最佳结果（按 FT 100% 排序）

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`。

| Dataset | Backbone | Rank | Tag | Variant | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---:|---|---|---|---|---|
| Epilepsy | fedavg | 1 | `cosfix_v1_ep` | `fed_sax_channel_ig` | 0.5411/0.6184/0.8406 | 0.5507/0.6063/0.8575 | +0.96pp/-1.21pp/+1.69pp |
| Epilepsy | fedavg | 2 | `fuse_v1_ep` | `fed_sax_channel_ig_peak` | 0.5411/0.6184/0.8406 | 0.5411/0.6159/0.8551 | +0.00pp/-0.25pp/+1.45pp |
| Epilepsy | fedavg | 3 | `ens_v1_ep` | `fed_hybrid_channel_ig_mag_eq` | 0.5411/0.6184/0.8406 | 0.5242/0.5942/0.8527 | -1.69pp/-2.42pp/+1.21pp |
| Epilepsy | fedavg | 4 | `cosfix_v1_ep` | `fed_sax_ig` | 0.5411/0.6184/0.8406 | 0.5338/0.5870/0.8478 | -0.73pp/-3.14pp/+0.72pp |
| Epilepsy | fedavg | 5 | `fuse_v1_ep` | `fed_hybrid_ig_mag07` | 0.5411/0.6184/0.8406 | 0.5338/0.5918/0.8406 | -0.73pp/-2.66pp/+0.00pp |
| Epilepsy | fedu2 | 1 | `ens_v1_ep` | `fed_hybrid_channel_ig_mag_eq` | 0.5435/0.6353/0.8527 | 0.5362/0.5700/0.8599 | -0.73pp/-6.53pp/+0.72pp |
| Epilepsy | fedu2 | 2 | `fuse_v1_ep` | `fed_sax_channel_ig_peak` | 0.5435/0.6353/0.8527 | 0.5580/0.6304/0.8527 | +1.45pp/-0.49pp/+0.00pp |
| Epilepsy | fedu2 | 3 | `ens_v1_ep` | `fed_fuse_channel_ig_cig` | 0.5435/0.6353/0.8527 | 0.4879/0.6014/0.8478 | -5.56pp/-3.39pp/-0.49pp |
| Epilepsy | fedu2 | 4 | `cosfix_v1_ep` | `fed_sax_ig` | 0.5435/0.6353/0.8527 | 0.5362/0.5966/0.8478 | -0.73pp/-3.87pp/-0.49pp |
| Epilepsy | fedu2 | 5 | `cosfix_v1_ep` | `fed_sax_channel_ig` | 0.5435/0.6353/0.8527 | 0.5773/0.6208/0.8430 | +3.38pp/-1.45pp/-0.97pp |
| UWaveGestureLibrary | fedavg | 1 | `fuse_v1_uw` | `fed_hybrid_channel_cig_mag` | 0.2375/0.5854/0.8792 | 0.1885/0.5104/0.8917 | -4.90pp/-7.50pp/+1.25pp |
| UWaveGestureLibrary | fedavg | 2 | `cig_v1_uw` | `fed_sax_channel_cig` | 0.2375/0.5854/0.8792 | 0.2125/0.5083/0.8865 | -2.50pp/-7.71pp/+0.73pp |
| UWaveGestureLibrary | fedavg | 3 | `mig_v1_uw` | `fed_sax_mig` | 0.2375/0.5854/0.8792 | 0.1958/0.4990/0.8833 | -4.17pp/-8.64pp/+0.41pp |
| UWaveGestureLibrary | fedavg | 4 | `cig_v1_uw` | `fed_sax_cig_local` | 0.2375/0.5854/0.8792 | 0.1729/0.5208/0.8812 | -6.46pp/-6.46pp/+0.20pp |
| UWaveGestureLibrary | fedavg | 5 | `fuse_v1_uw` | `fed_sax_channel_cig_peak` | 0.2375/0.5854/0.8792 | 0.2156/0.5052/0.8812 | -2.19pp/-8.02pp/+0.20pp |
| UWaveGestureLibrary | fedu2 | 1 | `fuse_v1_uw` | `fed_hybrid_channel_mig_mag` | 0.2344/0.5938/0.8719 | 0.1604/0.4813/0.8812 | -7.40pp/-11.25pp/+0.93pp |
| UWaveGestureLibrary | fedu2 | 2 | `cig_v1_uw` | `fed_sax_channel_cig` | 0.2344/0.5938/0.8719 | 0.2302/0.5167/0.8792 | -0.42pp/-7.71pp/+0.73pp |
| UWaveGestureLibrary | fedu2 | 3 | `cosfix_v1_uw` | `fed_sax_ig` | 0.2344/0.5938/0.8719 | 0.1635/0.4927/0.8792 | -7.09pp/-10.11pp/+0.73pp |
| UWaveGestureLibrary | fedu2 | 4 | `fuse_v1_uw` | `fed_hybrid_cig_mag07` | 0.2344/0.5938/0.8719 | 0.2229/0.5260/0.8781 | -1.15pp/-6.78pp/+0.62pp |
| UWaveGestureLibrary | fedu2 | 5 | `mig_v1_uw` | `fed_sax_channel_mig` | 0.2344/0.5938/0.8719 | 0.1688/0.4729/0.8781 | -6.56pp/-12.09pp/+0.62pp |
| SelfRegulationSCP1 | fedavg | 1 | `ln_v1_scp1` | `fed_hybrid_mig_ln` | 0.5631/0.7418/0.7850 | 0.4721/0.6894/0.7850 | -9.10pp/-5.24pp/+0.00pp |
| SelfRegulationSCP1 | fedavg | 2 | `mig_v1_scp1` | `fed_sax_channel_mig` | 0.5631/0.7418/0.7850 | 0.5176/0.6792/0.7804 | -4.55pp/-6.26pp/-0.46pp |
| SelfRegulationSCP1 | fedavg | 3 | `mig_v1_scp1` | `fed_sax_mig_local` | 0.5631/0.7418/0.7850 | 0.5472/0.6917/0.7782 | -1.59pp/-5.01pp/-0.68pp |
| SelfRegulationSCP1 | fedavg | 4 | `ln_v1_scp1` | `fed_hybrid_channel_mig_ln` | 0.5631/0.7418/0.7850 | 0.4892/0.6735/0.7747 | -7.39pp/-6.83pp/-1.03pp |
| SelfRegulationSCP1 | fedavg | 5 | `main` | `param_magnitude` | 0.5631/0.7418/0.7850 | 0.5757/0.7349/0.7736 | +1.26pp/-0.69pp/-1.14pp |
| SelfRegulationSCP1 | fedu2 | 1 | `fuse_v1_scp1` | `fed_hybrid_channel_cig_mag` | 0.6462/0.7804/0.8282 | 0.6325/0.7327/0.8203 | -1.37pp/-4.77pp/-0.79pp |
| SelfRegulationSCP1 | fedu2 | 2 | `mig_v1_scp1` | `fed_sax_channel_mig` | 0.6462/0.7804/0.8282 | 0.5893/0.7133/0.8157 | -5.69pp/-6.71pp/-1.25pp |
| SelfRegulationSCP1 | fedu2 | 3 | `fuse_v1_scp1` | `fed_sax_channel_mig_peak` | 0.6462/0.7804/0.8282 | 0.5939/0.7292/0.8134 | -5.23pp/-5.12pp/-1.48pp |
| SelfRegulationSCP1 | fedu2 | 4 | `ln_v1_scp1` | `fed_hybrid_channel_mig_ln` | 0.6462/0.7804/0.8282 | 0.5745/0.7270/0.8134 | -7.17pp/-5.34pp/-1.48pp |
| SelfRegulationSCP1 | fedu2 | 5 | `fuse_v1_scp1` | `fed_hybrid_channel_mig_mag` | 0.6462/0.7804/0.8282 | 0.5836/0.7315/0.8100 | -6.26pp/-4.89pp/-1.82pp |
| LSST | fedavg | 1 | `fuse_v1_lsst` | `fed_sax_mig_peak` | 0.2424/0.3443/0.5400 | 0.2443/0.3491/0.5373 | +0.19pp/+0.48pp/-0.27pp |
| LSST | fedavg | 2 | `mig_v1_lsst` | `fed_sax_mig` | 0.2424/0.3443/0.5400 | 0.2425/0.3482/0.5373 | +0.01pp/+0.39pp/-0.27pp |
| LSST | fedavg | 3 | `ln_v1_lsst` | `ln_affine` | 0.2424/0.3443/0.5400 | 0.2537/0.3428/0.5372 | +1.13pp/-0.15pp/-0.28pp |
| LSST | fedavg | 4 | `mig_v1_lsst` | `fed_sax_mig_local` | 0.2424/0.3443/0.5400 | 0.2432/0.3451/0.5360 | +0.08pp/+0.08pp/-0.40pp |
| LSST | fedavg | 5 | `cig_v1_lsst` | `fed_sax_cig` | 0.2424/0.3443/0.5400 | 0.2594/0.3406/0.5358 | +1.70pp/-0.37pp/-0.42pp |
| LSST | fedu2 | 1 | `cig_v1_lsst` | `fed_sax_cig` | 0.2486/0.3501/0.5342 | 0.2617/0.3589/0.5337 | +1.31pp/+0.88pp/-0.05pp |
| LSST | fedu2 | 2 | `cosfix_v1_lsst` | `fed_sax_ig_local` | 0.2486/0.3501/0.5342 | 0.2501/0.3459/0.5322 | +0.15pp/-0.42pp/-0.20pp |
| LSST | fedu2 | 3 | `cosfix_v1_lsst` | `fed_sax_freq_local` | 0.2486/0.3501/0.5342 | 0.2564/0.3520/0.5310 | +0.78pp/+0.19pp/-0.32pp |
| LSST | fedu2 | 4 | `fuse_v1_lsst` | `fed_sax_mig_peak` | 0.2486/0.3501/0.5342 | 0.2590/0.3570/0.5292 | +1.04pp/+0.69pp/-0.50pp |
| LSST | fedu2 | 5 | `mig_v1_lsst` | `fed_sax_mig_local` | 0.2486/0.3501/0.5342 | 0.2618/0.3473/0.5281 | +1.32pp/-0.28pp/-0.61pp |
| HAR | fedavg | 1 | `cosfix_v1_har` | `fed_sax_channel_ig` | 0.8066/0.8878/0.9382 | 0.7569/0.8730/0.9369 | -4.97pp/-1.48pp/-0.13pp |
| HAR | fedavg | 2 | `mig_v1_har` | `fed_sax_channel_mig` | 0.8066/0.8878/0.9382 | 0.7969/0.8793/0.9351 | -0.97pp/-0.85pp/-0.31pp |
| HAR | fedavg | 3 | `ln_v1_har` | `fed_hybrid_channel_mig_ln` | 0.8066/0.8878/0.9382 | 0.7542/0.8784/0.9343 | -5.24pp/-0.94pp/-0.39pp |
| HAR | fedavg | 4 | `cosfix_v1_har` | `fed_sax_freq` | 0.8066/0.8878/0.9382 | 0.8048/0.8751/0.9334 | -0.18pp/-1.27pp/-0.48pp |
| HAR | fedavg | 5 | `mig_v1_har` | `fed_sax_mig` | 0.8066/0.8878/0.9382 | 0.7903/0.8715/0.9308 | -1.63pp/-1.63pp/-0.74pp |
| HAR | fedu2 | 1 | `cosfix_v1_har` | `fed_sax_freq` | 0.8118/0.8864/0.9345 | 0.8056/0.8728/0.9325 | -0.62pp/-1.36pp/-0.20pp |
| HAR | fedu2 | 2 | `mig_v1_har` | `fed_sax_mig_local` | 0.8118/0.8864/0.9345 | 0.7851/0.8573/0.9308 | -2.67pp/-2.91pp/-0.37pp |
| HAR | fedu2 | 3 | `mig_v1_har` | `fed_sax_channel_mig` | 0.8118/0.8864/0.9345 | 0.7996/0.8702/0.9289 | -1.22pp/-1.62pp/-0.56pp |
| HAR | fedu2 | 4 | `cosfix_v1_har` | `fed_sax_freq_local` | 0.8118/0.8864/0.9345 | 0.7806/0.8681/0.9284 | -3.12pp/-1.83pp/-0.61pp |
| HAR | fedu2 | 5 | `mig_v1_har` | `fed_sax_mig` | 0.8118/0.8864/0.9345 | 0.7863/0.8744/0.9282 | -2.55pp/-1.20pp/-0.63pp |

## 2. 方法族最佳对比

每格为该 dataset/backbone 下该评分族中 FT 100% 最好的 post-fix 臂；括号内为相对 Full@20 的 Δ100。

| Dataset | Backbone | Full@20 | param_magnitude | sax_freq | sax_ig | sax_cig | sax_mig | fusion | peak |
|---|---|---|---|---|---|---|---|---|---|
| Epilepsy | fedavg | 0.8406 | `param_magnitude` 0.8237 (-1.69pp) | `fed_sax_freq_local` 0.8164 (-2.42pp) | `fed_sax_channel_ig` 0.8575 (+1.69pp) | `fed_sax_channel_cig` 0.8285 (-1.21pp) | `fed_sax_mig` 0.8285 (-1.21pp) | `fed_hybrid_channel_ig_mag_eq` 0.8527 (+1.21pp) | `fed_sax_channel_ig_peak` 0.8551 (+1.45pp) |
| Epilepsy | fedu2 | 0.8527 | `param_magnitude` 0.8213 (-3.14pp) | `fed_sax_freq_local` 0.7971 (-5.56pp) | `fed_sax_ig` 0.8478 (-0.49pp) | `fed_sax_cig` 0.8213 (-3.14pp) | `fed_sax_channel_mig` 0.8285 (-2.42pp) | `fed_hybrid_channel_ig_mag_eq` 0.8599 (+0.72pp) | `fed_sax_channel_ig_peak` 0.8527 (+0.00pp) |
| UWaveGestureLibrary | fedavg | 0.8792 | `param_magnitude` 0.8656 (-1.36pp) | `fed_sax_freq_local` 0.8750 (-0.42pp) | `fed_sax_ig` 0.8760 (-0.32pp) | `fed_sax_channel_cig` 0.8865 (+0.73pp) | `fed_sax_mig` 0.8833 (+0.41pp) | `fed_hybrid_channel_cig_mag` 0.8917 (+1.25pp) | `fed_sax_channel_cig_peak` 0.8812 (+0.20pp) |
| UWaveGestureLibrary | fedu2 | 0.8719 | `param_magnitude` 0.8698 (-0.21pp) | `fed_sax_freq_local` 0.8656 (-0.63pp) | `fed_sax_ig` 0.8792 (+0.73pp) | `fed_sax_channel_cig` 0.8792 (+0.73pp) | `fed_sax_channel_mig` 0.8781 (+0.62pp) | `fed_hybrid_channel_mig_mag` 0.8812 (+0.93pp) | `fed_sax_channel_cig_peak` 0.8708 (-0.11pp) |
| SelfRegulationSCP1 | fedavg | 0.7850 | `param_magnitude` 0.7736 (-1.14pp) | `fed_sax_freq_local` 0.7383 (-4.67pp) | `fed_sax_ig_local` 0.7474 (-3.76pp) | `fed_sax_channel_cig` 0.7679 (-1.71pp) | `fed_sax_channel_mig` 0.7804 (-0.46pp) | `fed_hybrid_mig_ln` 0.7850 (+0.00pp) | `fed_sax_channel_mig_peak` 0.7702 (-1.48pp) |
| SelfRegulationSCP1 | fedu2 | 0.8282 | `param_magnitude` 0.7861 (-4.21pp) | `fed_sax_freq_local` 0.7759 (-5.23pp) | `fed_sax_ig_local` 0.7929 (-3.53pp) | `fed_sax_channel_cig` 0.8032 (-2.50pp) | `fed_sax_channel_mig` 0.8157 (-1.25pp) | `fed_hybrid_channel_cig_mag` 0.8203 (-0.79pp) | `fed_sax_channel_mig_peak` 0.8134 (-1.48pp) |
| LSST | fedavg | 0.5400 | `param_magnitude` 0.5310 (-0.90pp) | `fed_sax_freq_local` 0.5335 (-0.65pp) | `fed_sax_ig_local` 0.5354 (-0.46pp) | `fed_sax_cig` 0.5358 (-0.42pp) | `fed_sax_mig` 0.5373 (-0.27pp) | `fed_hybrid_mig_ln` 0.5319 (-0.81pp) | `fed_sax_mig_peak` 0.5373 (-0.27pp) |
| LSST | fedu2 | 0.5342 | `param_magnitude` 0.5265 (-0.77pp) | `fed_sax_freq_local` 0.5310 (-0.32pp) | `fed_sax_ig_local` 0.5322 (-0.20pp) | `fed_sax_cig` 0.5337 (-0.05pp) | `fed_sax_mig_local` 0.5281 (-0.61pp) | `fed_hybrid_mig_mag` 0.5253 (-0.89pp) | `fed_sax_mig_peak` 0.5292 (-0.50pp) |
| HAR | fedavg | 0.9382 | `param_magnitude` 0.9246 (-1.36pp) | `fed_sax_freq` 0.9334 (-0.48pp) | `fed_sax_channel_ig` 0.9369 (-0.13pp) | `fed_sax_cig_local` 0.9290 (-0.92pp) | `fed_sax_channel_mig` 0.9351 (-0.31pp) | `fed_hybrid_channel_mig_ln` 0.9343 (-0.39pp) | - |
| HAR | fedu2 | 0.9345 | `param_magnitude` 0.9172 (-1.73pp) | `fed_sax_freq` 0.9325 (-0.20pp) | `fed_sax_channel_ig` 0.9247 (-0.98pp) | `fed_sax_cig_local` 0.9261 (-0.84pp) | `fed_sax_mig_local` 0.9308 (-0.37pp) | - | - |

## 3. 全部 Post-fix 结果

| Dataset | Backbone | Tag | Variant | Allocation | FT 1%/5%/100% | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| Epilepsy | fedavg | `cosfix_v1_ep` | `fed_sax_channel_ig` | `load_balanced` | 0.5507/0.6063/0.8575 | +0.96pp/-1.21pp/+1.69pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_sax_channel_ig_peak` | `load_balanced` | 0.5411/0.6159/0.8551 | +0.00pp/-0.25pp/+1.45pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_hybrid_channel_ig_mag_eq` | `load_balanced` | 0.5242/0.5942/0.8527 | -1.69pp/-2.42pp/+1.21pp |
| Epilepsy | fedavg | `cosfix_v1_ep` | `fed_sax_ig` | `load_balanced` | 0.5338/0.5870/0.8478 | -0.73pp/-3.14pp/+0.72pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_hybrid_ig_mag07` | `load_balanced` | 0.5338/0.5918/0.8406 | -0.73pp/-2.66pp/+0.00pp |
| Epilepsy | fedavg | `ln_v1_ep` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.5507/0.6304/0.8382 | +0.96pp/+1.20pp/-0.24pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_fuse_channel_ig_cig` | `load_balanced` | 0.5000/0.6014/0.8357 | -4.11pp/-1.70pp/-0.49pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_hybrid_channel_ig_mag` | `load_balanced` | 0.5628/0.5894/0.8333 | +2.17pp/-2.90pp/-0.73pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_fuse_channel_ig_mig` | `load_balanced` | 0.4952/0.6159/0.8309 | -4.59pp/-0.25pp/-0.97pp |
| Epilepsy | fedavg | `mig_v1_ep` | `fed_sax_mig` | `load_balanced` | 0.6063/0.6449/0.8285 | +6.52pp/+2.65pp/-1.21pp |
| Epilepsy | fedavg | `cig_v1_ep` | `fed_sax_channel_cig` | `load_balanced` | 0.5121/0.5797/0.8285 | -2.90pp/-3.87pp/-1.21pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_hybrid_channel_mig_mag_eq` | `load_balanced` | 0.5266/0.5556/0.8285 | -1.45pp/-6.28pp/-1.21pp |
| Epilepsy | fedavg | `mig_v1_ep` | `fed_sax_channel_mig` | `load_balanced` | 0.5145/0.6232/0.8261 | -2.66pp/+0.48pp/-1.45pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_fuse_channel_cig_mig` | `load_balanced` | 0.4783/0.5990/0.8237 | -6.28pp/-1.94pp/-1.69pp |
| Epilepsy | fedavg | `main` | `param_magnitude` | `load_balanced` | 0.4903/0.5797/0.8237 | -5.08pp/-3.87pp/-1.69pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.5072/0.5531/0.8237 | -3.39pp/-6.53pp/-1.69pp |
| Epilepsy | fedavg | `ln_v1_ep` | `fed_hybrid_mig_ln` | `load_balanced` | 0.5797/0.6304/0.8213 | +3.86pp/+1.20pp/-1.93pp |
| Epilepsy | fedavg | `ens_v1_ep` | `fed_hybrid_channel_cig_mag_eq` | `load_balanced` | 0.5266/0.5845/0.8188 | -1.45pp/-3.39pp/-2.18pp |
| Epilepsy | fedavg | `ln_v1_ep` | `ln_affine` | `load_balanced` | 0.5314/0.5700/0.8188 | -0.97pp/-4.84pp/-2.18pp |
| Epilepsy | fedavg | `cosfix_v1_ep` | `fed_sax_freq_local` | `load_balanced` | 0.5966/0.5797/0.8164 | +5.55pp/-3.87pp/-2.42pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_fuse_freq_ig` | `load_balanced` | 0.5652/0.5797/0.8164 | +2.41pp/-3.87pp/-2.42pp |
| Epilepsy | fedavg | `cig_v1_ep` | `fed_sax_cig_local` | `load_balanced` | 0.5435/0.5918/0.8116 | +0.24pp/-2.66pp/-2.90pp |
| Epilepsy | fedavg | `cig_v1_ep` | `fed_sax_cig` | `load_balanced` | 0.5242/0.5845/0.8116 | -1.69pp/-3.39pp/-2.90pp |
| Epilepsy | fedavg | `cosfix_v1_ep` | `fed_sax_ig_local` | `load_balanced` | 0.5338/0.6135/0.7995 | -0.73pp/-0.49pp/-4.11pp |
| Epilepsy | fedavg | `mig_v1_ep` | `fed_sax_mig_local` | `load_balanced` | 0.4855/0.5966/0.7874 | -5.56pp/-2.18pp/-5.32pp |
| Epilepsy | fedavg | `cosfix_v1_ep` | `fed_sax_freq` | `load_balanced` | 0.5386/0.5435/0.7850 | -0.25pp/-7.49pp/-5.56pp |
| Epilepsy | fedavg | `fuse_v1_ep` | `fed_fuse_freq_cig` | `load_balanced` | 0.5121/0.5435/0.7826 | -2.90pp/-7.49pp/-5.80pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_hybrid_channel_ig_mag_eq` | `load_balanced` | 0.5362/0.5700/0.8599 | -0.73pp/-6.53pp/+0.72pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_sax_channel_ig_peak` | `load_balanced` | 0.5580/0.6304/0.8527 | +1.45pp/-0.49pp/+0.00pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_fuse_channel_ig_cig` | `load_balanced` | 0.4879/0.6014/0.8478 | -5.56pp/-3.39pp/-0.49pp |
| Epilepsy | fedu2 | `cosfix_v1_ep` | `fed_sax_ig` | `load_balanced` | 0.5362/0.5966/0.8478 | -0.73pp/-3.87pp/-0.49pp |
| Epilepsy | fedu2 | `cosfix_v1_ep` | `fed_sax_channel_ig` | `load_balanced` | 0.5773/0.6208/0.8430 | +3.38pp/-1.45pp/-0.97pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_hybrid_ig_mag07` | `load_balanced` | 0.5773/0.5966/0.8382 | +3.38pp/-3.87pp/-1.45pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_fuse_freq_ig` | `load_balanced` | 0.5531/0.5773/0.8382 | +0.96pp/-5.80pp/-1.45pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_fuse_channel_cig_mig` | `load_balanced` | 0.4831/0.5918/0.8357 | -6.04pp/-4.35pp/-1.70pp |
| Epilepsy | fedu2 | `ln_v1_ep` | `ln_affine` | `load_balanced` | 0.5628/0.5652/0.8333 | +1.93pp/-7.01pp/-1.94pp |
| Epilepsy | fedu2 | `mig_v1_ep` | `fed_sax_channel_mig` | `load_balanced` | 0.5338/0.6353/0.8285 | -0.97pp/+0.00pp/-2.42pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_fuse_channel_ig_mig` | `load_balanced` | 0.5000/0.6232/0.8261 | -4.35pp/-1.21pp/-2.66pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_hybrid_channel_mig_mag_eq` | `load_balanced` | 0.5386/0.5845/0.8237 | -0.49pp/-5.08pp/-2.90pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.5097/0.5507/0.8237 | -3.38pp/-8.46pp/-2.90pp |
| Epilepsy | fedu2 | `cig_v1_ep` | `fed_sax_cig` | `load_balanced` | 0.5242/0.5942/0.8213 | -1.93pp/-4.11pp/-3.14pp |
| Epilepsy | fedu2 | `main` | `param_magnitude` | `load_balanced` | 0.4783/0.5845/0.8213 | -6.52pp/-5.08pp/-3.14pp |
| Epilepsy | fedu2 | `ln_v1_ep` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.5121/0.6353/0.8188 | -3.14pp/+0.00pp/-3.39pp |
| Epilepsy | fedu2 | `mig_v1_ep` | `fed_sax_mig` | `load_balanced` | 0.6014/0.6401/0.8140 | +5.79pp/+0.48pp/-3.87pp |
| Epilepsy | fedu2 | `cig_v1_ep` | `fed_sax_channel_cig` | `load_balanced` | 0.5217/0.5845/0.8140 | -2.18pp/-5.08pp/-3.87pp |
| Epilepsy | fedu2 | `ln_v1_ep` | `fed_hybrid_mig_ln` | `load_balanced` | 0.5990/0.6643/0.8116 | +5.55pp/+2.90pp/-4.11pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_hybrid_channel_ig_mag` | `load_balanced` | 0.5290/0.5942/0.8116 | -1.45pp/-4.11pp/-4.11pp |
| Epilepsy | fedu2 | `ens_v1_ep` | `fed_hybrid_channel_cig_mag_eq` | `load_balanced` | 0.5024/0.5749/0.8019 | -4.11pp/-6.04pp/-5.08pp |
| Epilepsy | fedu2 | `cosfix_v1_ep` | `fed_sax_freq_local` | `load_balanced` | 0.6063/0.5797/0.7971 | +6.28pp/-5.56pp/-5.56pp |
| Epilepsy | fedu2 | `fuse_v1_ep` | `fed_fuse_freq_cig` | `load_balanced` | 0.5024/0.5652/0.7923 | -4.11pp/-7.01pp/-6.04pp |
| Epilepsy | fedu2 | `cosfix_v1_ep` | `fed_sax_ig_local` | `load_balanced` | 0.5169/0.5990/0.7850 | -2.66pp/-3.63pp/-6.77pp |
| Epilepsy | fedu2 | `mig_v1_ep` | `fed_sax_mig_local` | `load_balanced` | 0.5048/0.5942/0.7826 | -3.87pp/-4.11pp/-7.01pp |
| Epilepsy | fedu2 | `cig_v1_ep` | `fed_sax_cig_local` | `load_balanced` | 0.5314/0.5749/0.7802 | -1.21pp/-6.04pp/-7.25pp |
| Epilepsy | fedu2 | `cosfix_v1_ep` | `fed_sax_freq` | `load_balanced` | 0.5435/0.5483/0.7802 | +0.00pp/-8.70pp/-7.25pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.1885/0.5104/0.8917 | -4.90pp/-7.50pp/+1.25pp |
| UWaveGestureLibrary | fedavg | `cig_v1_uw` | `fed_sax_channel_cig` | `load_balanced` | 0.2125/0.5083/0.8865 | -2.50pp/-7.71pp/+0.73pp |
| UWaveGestureLibrary | fedavg | `mig_v1_uw` | `fed_sax_mig` | `load_balanced` | 0.1958/0.4990/0.8833 | -4.17pp/-8.64pp/+0.41pp |
| UWaveGestureLibrary | fedavg | `cig_v1_uw` | `fed_sax_cig_local` | `load_balanced` | 0.1729/0.5208/0.8812 | -6.46pp/-6.46pp/+0.20pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_sax_channel_cig_peak` | `load_balanced` | 0.2156/0.5052/0.8812 | -2.19pp/-8.02pp/+0.20pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_fuse_freq_cig` | `load_balanced` | 0.1885/0.4990/0.8802 | -4.90pp/-8.64pp/+0.10pp |
| UWaveGestureLibrary | fedavg | `mig_v1_uw` | `fed_sax_channel_mig` | `load_balanced` | 0.1552/0.4635/0.8802 | -8.23pp/-12.19pp/+0.10pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_hybrid_channel_mig_mag` | `load_balanced` | 0.1375/0.4615/0.8802 | -10.00pp/-12.39pp/+0.10pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_hybrid_cig_mag07` | `load_balanced` | 0.2302/0.5146/0.8792 | -0.73pp/-7.08pp/+0.00pp |
| UWaveGestureLibrary | fedavg | `ln_v1_uw` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.1479/0.4938/0.8771 | -8.96pp/-9.16pp/-0.21pp |
| UWaveGestureLibrary | fedavg | `cosfix_v1_uw` | `fed_sax_ig` | `load_balanced` | 0.1812/0.4656/0.8760 | -5.63pp/-11.98pp/-0.32pp |
| UWaveGestureLibrary | fedavg | `cosfix_v1_uw` | `fed_sax_freq_local` | `load_balanced` | 0.1865/0.5010/0.8750 | -5.10pp/-8.44pp/-0.42pp |
| UWaveGestureLibrary | fedavg | `cosfix_v1_uw` | `fed_sax_channel_ig` | `load_balanced` | 0.1417/0.4646/0.8729 | -9.58pp/-12.08pp/-0.63pp |
| UWaveGestureLibrary | fedavg | `fuse_v1_uw` | `fed_fuse_freq_mig` | `load_balanced` | 0.2104/0.4875/0.8708 | -2.71pp/-9.79pp/-0.84pp |
| UWaveGestureLibrary | fedavg | `ln_v1_uw` | `fed_hybrid_mig_ln` | `load_balanced` | 0.2094/0.4771/0.8698 | -2.81pp/-10.83pp/-0.94pp |
| UWaveGestureLibrary | fedavg | `cosfix_v1_uw` | `fed_sax_freq` | `load_balanced` | 0.1885/0.5125/0.8677 | -4.90pp/-7.29pp/-1.15pp |
| UWaveGestureLibrary | fedavg | `ln_v1_uw` | `ln_affine` | `load_balanced` | 0.1677/0.5042/0.8667 | -6.98pp/-8.12pp/-1.25pp |
| UWaveGestureLibrary | fedavg | `mig_v1_uw` | `fed_sax_mig_local` | `load_balanced` | 0.2094/0.5073/0.8656 | -2.81pp/-7.81pp/-1.36pp |
| UWaveGestureLibrary | fedavg | `main` | `param_magnitude` | `load_balanced` | 0.2052/0.4854/0.8656 | -3.23pp/-10.00pp/-1.36pp |
| UWaveGestureLibrary | fedavg | `cosfix_v1_uw` | `fed_sax_ig_local` | `load_balanced` | 0.1885/0.4896/0.8646 | -4.90pp/-9.58pp/-1.46pp |
| UWaveGestureLibrary | fedavg | `cig_v1_uw` | `fed_sax_cig` | `load_balanced` | 0.1521/0.4813/0.8615 | -8.54pp/-10.41pp/-1.77pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_hybrid_channel_mig_mag` | `load_balanced` | 0.1604/0.4813/0.8812 | -7.40pp/-11.25pp/+0.93pp |
| UWaveGestureLibrary | fedu2 | `cig_v1_uw` | `fed_sax_channel_cig` | `load_balanced` | 0.2302/0.5167/0.8792 | -0.42pp/-7.71pp/+0.73pp |
| UWaveGestureLibrary | fedu2 | `cosfix_v1_uw` | `fed_sax_ig` | `load_balanced` | 0.1635/0.4927/0.8792 | -7.09pp/-10.11pp/+0.73pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_hybrid_cig_mag07` | `load_balanced` | 0.2229/0.5260/0.8781 | -1.15pp/-6.78pp/+0.62pp |
| UWaveGestureLibrary | fedu2 | `mig_v1_uw` | `fed_sax_channel_mig` | `load_balanced` | 0.1688/0.4729/0.8781 | -6.56pp/-12.09pp/+0.62pp |
| UWaveGestureLibrary | fedu2 | `ln_v1_uw` | `fed_hybrid_mig_ln` | `load_balanced` | 0.1531/0.4740/0.8719 | -8.13pp/-11.98pp/+0.00pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_sax_channel_cig_peak` | `load_balanced` | 0.2344/0.5146/0.8708 | +0.00pp/-7.92pp/-0.11pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.1729/0.5010/0.8708 | -6.15pp/-9.28pp/-0.11pp |
| UWaveGestureLibrary | fedu2 | `mig_v1_uw` | `fed_sax_mig` | `load_balanced` | 0.1729/0.4938/0.8708 | -6.15pp/-10.00pp/-0.11pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_fuse_freq_mig` | `load_balanced` | 0.1760/0.5010/0.8698 | -5.84pp/-9.28pp/-0.21pp |
| UWaveGestureLibrary | fedu2 | `main` | `param_magnitude` | `load_balanced` | 0.2021/0.4865/0.8698 | -3.23pp/-10.73pp/-0.21pp |
| UWaveGestureLibrary | fedu2 | `cig_v1_uw` | `fed_sax_cig_local` | `load_balanced` | 0.2062/0.5385/0.8688 | -2.82pp/-5.53pp/-0.31pp |
| UWaveGestureLibrary | fedu2 | `cig_v1_uw` | `fed_sax_cig` | `load_balanced` | 0.1490/0.4969/0.8688 | -8.54pp/-9.69pp/-0.31pp |
| UWaveGestureLibrary | fedu2 | `cosfix_v1_uw` | `fed_sax_ig_local` | `load_balanced` | 0.2063/0.5094/0.8677 | -2.81pp/-8.44pp/-0.42pp |
| UWaveGestureLibrary | fedu2 | `cosfix_v1_uw` | `fed_sax_channel_ig` | `load_balanced` | 0.1448/0.4625/0.8677 | -8.96pp/-13.13pp/-0.42pp |
| UWaveGestureLibrary | fedu2 | `cosfix_v1_uw` | `fed_sax_freq_local` | `load_balanced` | 0.2000/0.5385/0.8656 | -3.44pp/-5.53pp/-0.63pp |
| UWaveGestureLibrary | fedu2 | `cosfix_v1_uw` | `fed_sax_freq` | `load_balanced` | 0.1927/0.5302/0.8656 | -4.17pp/-6.36pp/-0.63pp |
| UWaveGestureLibrary | fedu2 | `fuse_v1_uw` | `fed_fuse_freq_cig` | `load_balanced` | 0.2208/0.5292/0.8635 | -1.36pp/-6.46pp/-0.84pp |
| UWaveGestureLibrary | fedu2 | `mig_v1_uw` | `fed_sax_mig_local` | `load_balanced` | 0.2135/0.5115/0.8625 | -2.09pp/-8.23pp/-0.94pp |
| UWaveGestureLibrary | fedu2 | `ln_v1_uw` | `ln_affine` | `load_balanced` | 0.2042/0.5240/0.8615 | -3.02pp/-6.98pp/-1.04pp |
| UWaveGestureLibrary | fedu2 | `ln_v1_uw` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.1865/0.4823/0.8490 | -4.79pp/-11.15pp/-2.29pp |
| SelfRegulationSCP1 | fedavg | `ln_v1_scp1` | `fed_hybrid_mig_ln` | `load_balanced` | 0.4721/0.6894/0.7850 | -9.10pp/-5.24pp/+0.00pp |
| SelfRegulationSCP1 | fedavg | `mig_v1_scp1` | `fed_sax_channel_mig` | `load_balanced` | 0.5176/0.6792/0.7804 | -4.55pp/-6.26pp/-0.46pp |
| SelfRegulationSCP1 | fedavg | `mig_v1_scp1` | `fed_sax_mig_local` | `load_balanced` | 0.5472/0.6917/0.7782 | -1.59pp/-5.01pp/-0.68pp |
| SelfRegulationSCP1 | fedavg | `ln_v1_scp1` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.4892/0.6735/0.7747 | -7.39pp/-6.83pp/-1.03pp |
| SelfRegulationSCP1 | fedavg | `main` | `param_magnitude` | `load_balanced` | 0.5757/0.7349/0.7736 | +1.26pp/-0.69pp/-1.14pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_sax_channel_mig_peak` | `load_balanced` | 0.5165/0.6837/0.7702 | -4.66pp/-5.81pp/-1.48pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.5119/0.7076/0.7691 | -5.12pp/-3.42pp/-1.59pp |
| SelfRegulationSCP1 | fedavg | `cig_v1_scp1` | `fed_sax_channel_cig` | `load_balanced` | 0.5063/0.6951/0.7679 | -5.68pp/-4.67pp/-1.71pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_hybrid_channel_mig_mag` | `load_balanced` | 0.5438/0.6803/0.7668 | -1.93pp/-6.15pp/-1.82pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_hybrid_mig_mag07` | `load_balanced` | 0.5165/0.7053/0.7634 | -4.66pp/-3.65pp/-2.16pp |
| SelfRegulationSCP1 | fedavg | `cig_v1_scp1` | `fed_sax_cig` | `load_balanced` | 0.5006/0.6530/0.7622 | -6.25pp/-8.88pp/-2.28pp |
| SelfRegulationSCP1 | fedavg | `ln_v1_scp1` | `ln_affine` | `load_balanced` | 0.5210/0.7076/0.7577 | -4.21pp/-3.42pp/-2.73pp |
| SelfRegulationSCP1 | fedavg | `cig_v1_scp1` | `fed_sax_cig_local` | `load_balanced` | 0.5119/0.6803/0.7565 | -5.12pp/-6.15pp/-2.85pp |
| SelfRegulationSCP1 | fedavg | `cosfix_v1_scp1` | `fed_sax_ig_local` | `load_balanced` | 0.5188/0.7099/0.7474 | -4.43pp/-3.19pp/-3.76pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_fuse_freq_mig` | `load_balanced` | 0.5210/0.7224/0.7429 | -4.21pp/-1.94pp/-4.21pp |
| SelfRegulationSCP1 | fedavg | `mig_v1_scp1` | `fed_sax_mig` | `load_balanced` | 0.4915/0.6826/0.7406 | -7.16pp/-5.92pp/-4.44pp |
| SelfRegulationSCP1 | fedavg | `cosfix_v1_scp1` | `fed_sax_freq_local` | `load_balanced` | 0.5176/0.7031/0.7383 | -4.55pp/-3.87pp/-4.67pp |
| SelfRegulationSCP1 | fedavg | `fuse_v1_scp1` | `fed_hybrid_mig_mag` | `load_balanced` | 0.4744/0.6610/0.7372 | -8.87pp/-8.08pp/-4.78pp |
| SelfRegulationSCP1 | fedavg | `cosfix_v1_scp1` | `fed_sax_ig` | `load_balanced` | 0.4915/0.7008/0.7327 | -7.16pp/-4.10pp/-5.23pp |
| SelfRegulationSCP1 | fedavg | `cosfix_v1_scp1` | `fed_sax_freq` | `load_balanced` | 0.5301/0.7292/0.7315 | -3.30pp/-1.26pp/-5.35pp |
| SelfRegulationSCP1 | fedavg | `cosfix_v1_scp1` | `fed_sax_channel_ig` | `load_balanced` | 0.4699/0.6940/0.7088 | -9.32pp/-4.78pp/-7.62pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_hybrid_channel_cig_mag` | `load_balanced` | 0.6325/0.7327/0.8203 | -1.37pp/-4.77pp/-0.79pp |
| SelfRegulationSCP1 | fedu2 | `mig_v1_scp1` | `fed_sax_channel_mig` | `load_balanced` | 0.5893/0.7133/0.8157 | -5.69pp/-6.71pp/-1.25pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_sax_channel_mig_peak` | `load_balanced` | 0.5939/0.7292/0.8134 | -5.23pp/-5.12pp/-1.48pp |
| SelfRegulationSCP1 | fedu2 | `ln_v1_scp1` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.5745/0.7270/0.8134 | -7.17pp/-5.34pp/-1.48pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_hybrid_channel_mig_mag` | `load_balanced` | 0.5836/0.7315/0.8100 | -6.26pp/-4.89pp/-1.82pp |
| SelfRegulationSCP1 | fedu2 | `ln_v1_scp1` | `fed_hybrid_mig_ln` | `load_balanced` | 0.5336/0.7190/0.8089 | -11.26pp/-6.14pp/-1.93pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_fuse_freq_mig` | `load_balanced` | 0.5506/0.7338/0.8077 | -9.56pp/-4.66pp/-2.05pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_hybrid_mig_mag` | `load_balanced` | 0.5324/0.7167/0.8043 | -11.38pp/-6.37pp/-2.39pp |
| SelfRegulationSCP1 | fedu2 | `cig_v1_scp1` | `fed_sax_channel_cig` | `load_balanced` | 0.6200/0.7361/0.8032 | -2.62pp/-4.43pp/-2.50pp |
| SelfRegulationSCP1 | fedu2 | `mig_v1_scp1` | `fed_sax_mig_local` | `load_balanced` | 0.6132/0.7258/0.8032 | -3.30pp/-5.46pp/-2.50pp |
| SelfRegulationSCP1 | fedu2 | `cig_v1_scp1` | `fed_sax_cig_local` | `load_balanced` | 0.5984/0.7190/0.8020 | -4.78pp/-6.14pp/-2.62pp |
| SelfRegulationSCP1 | fedu2 | `mig_v1_scp1` | `fed_sax_mig` | `load_balanced` | 0.5734/0.7281/0.7964 | -7.28pp/-5.23pp/-3.18pp |
| SelfRegulationSCP1 | fedu2 | `fuse_v1_scp1` | `fed_hybrid_mig_mag07` | `load_balanced` | 0.5927/0.7520/0.7929 | -5.35pp/-2.84pp/-3.53pp |
| SelfRegulationSCP1 | fedu2 | `cosfix_v1_scp1` | `fed_sax_ig_local` | `load_balanced` | 0.5802/0.7361/0.7929 | -6.60pp/-4.43pp/-3.53pp |
| SelfRegulationSCP1 | fedu2 | `main` | `param_magnitude` | `load_balanced` | 0.6064/0.7634/0.7861 | -3.98pp/-1.70pp/-4.21pp |
| SelfRegulationSCP1 | fedu2 | `cig_v1_scp1` | `fed_sax_cig` | `load_balanced` | 0.5563/0.7201/0.7827 | -8.99pp/-6.03pp/-4.55pp |
| SelfRegulationSCP1 | fedu2 | `cosfix_v1_scp1` | `fed_sax_freq_local` | `load_balanced` | 0.5233/0.7156/0.7759 | -12.29pp/-6.48pp/-5.23pp |
| SelfRegulationSCP1 | fedu2 | `cosfix_v1_scp1` | `fed_sax_freq` | `load_balanced` | 0.5586/0.7190/0.7713 | -8.76pp/-6.14pp/-5.69pp |
| SelfRegulationSCP1 | fedu2 | `cosfix_v1_scp1` | `fed_sax_ig` | `load_balanced` | 0.4790/0.6906/0.7656 | -16.72pp/-8.98pp/-6.26pp |
| SelfRegulationSCP1 | fedu2 | `cosfix_v1_scp1` | `fed_sax_channel_ig` | `load_balanced` | 0.5290/0.7224/0.7543 | -11.72pp/-5.80pp/-7.39pp |
| SelfRegulationSCP1 | fedu2 | `ln_v1_scp1` | `ln_affine` | `load_balanced` | 0.5449/0.7463/0.7235 | -10.13pp/-3.41pp/-10.47pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_sax_mig_peak` | `load_balanced` | 0.2443/0.3491/0.5373 | +0.19pp/+0.48pp/-0.27pp |
| LSST | fedavg | `mig_v1_lsst` | `fed_sax_mig` | `load_balanced` | 0.2425/0.3482/0.5373 | +0.01pp/+0.39pp/-0.27pp |
| LSST | fedavg | `ln_v1_lsst` | `ln_affine` | `load_balanced` | 0.2537/0.3428/0.5372 | +1.13pp/-0.15pp/-0.28pp |
| LSST | fedavg | `mig_v1_lsst` | `fed_sax_mig_local` | `load_balanced` | 0.2432/0.3451/0.5360 | +0.08pp/+0.08pp/-0.40pp |
| LSST | fedavg | `cig_v1_lsst` | `fed_sax_cig` | `load_balanced` | 0.2594/0.3406/0.5358 | +1.70pp/-0.37pp/-0.42pp |
| LSST | fedavg | `cosfix_v1_lsst` | `fed_sax_ig_local` | `load_balanced` | 0.2475/0.3364/0.5354 | +0.51pp/-0.79pp/-0.46pp |
| LSST | fedavg | `cosfix_v1_lsst` | `fed_sax_freq_local` | `load_balanced` | 0.2503/0.3389/0.5335 | +0.79pp/-0.54pp/-0.65pp |
| LSST | fedavg | `ln_v1_lsst` | `fed_hybrid_mig_ln` | `load_balanced` | 0.2539/0.3505/0.5319 | +1.15pp/+0.62pp/-0.81pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_hybrid_channel_ig_mag` | `load_balanced` | 0.2580/0.3525/0.5315 | +1.56pp/+0.82pp/-0.85pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_fuse_channel_ig_cig` | `load_balanced` | 0.2568/0.3383/0.5311 | +1.44pp/-0.60pp/-0.89pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_fuse_freq_ig` | `load_balanced` | 0.2633/0.3455/0.5310 | +2.09pp/+0.12pp/-0.90pp |
| LSST | fedavg | `mig_v1_lsst` | `fed_sax_channel_mig` | `load_balanced` | 0.2525/0.3439/0.5310 | +1.01pp/-0.04pp/-0.90pp |
| LSST | fedavg | `main` | `param_magnitude` | `load_balanced` | 0.2420/0.3398/0.5310 | -0.04pp/-0.45pp/-0.90pp |
| LSST | fedavg | `ln_v1_lsst` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.2503/0.3410/0.5303 | +0.79pp/-0.33pp/-0.97pp |
| LSST | fedavg | `cosfix_v1_lsst` | `fed_sax_ig` | `load_balanced` | 0.2479/0.3440/0.5297 | +0.55pp/-0.03pp/-1.03pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_hybrid_mig_mag` | `load_balanced` | 0.2476/0.3536/0.5295 | +0.52pp/+0.93pp/-1.05pp |
| LSST | fedavg | `cosfix_v1_lsst` | `fed_sax_channel_ig` | `load_balanced` | 0.2603/0.3432/0.5288 | +1.79pp/-0.11pp/-1.12pp |
| LSST | fedavg | `cig_v1_lsst` | `fed_sax_channel_cig` | `load_balanced` | 0.2453/0.3400/0.5284 | +0.29pp/-0.43pp/-1.16pp |
| LSST | fedavg | `fuse_v1_lsst` | `fed_hybrid_ig_mag07` | `load_balanced` | 0.2517/0.3458/0.5283 | +0.93pp/+0.15pp/-1.17pp |
| LSST | fedavg | `cosfix_v1_lsst` | `fed_sax_freq` | `load_balanced` | 0.2553/0.3425/0.5283 | +1.29pp/-0.18pp/-1.17pp |
| LSST | fedavg | `cig_v1_lsst` | `fed_sax_cig_local` | `load_balanced` | 0.2411/0.3458/0.5269 | -0.13pp/+0.15pp/-1.31pp |
| LSST | fedu2 | `cig_v1_lsst` | `fed_sax_cig` | `load_balanced` | 0.2617/0.3589/0.5337 | +1.31pp/+0.88pp/-0.05pp |
| LSST | fedu2 | `cosfix_v1_lsst` | `fed_sax_ig_local` | `load_balanced` | 0.2501/0.3459/0.5322 | +0.15pp/-0.42pp/-0.20pp |
| LSST | fedu2 | `cosfix_v1_lsst` | `fed_sax_freq_local` | `load_balanced` | 0.2564/0.3520/0.5310 | +0.78pp/+0.19pp/-0.32pp |
| LSST | fedu2 | `fuse_v1_lsst` | `fed_sax_mig_peak` | `load_balanced` | 0.2590/0.3570/0.5292 | +1.04pp/+0.69pp/-0.50pp |
| LSST | fedu2 | `mig_v1_lsst` | `fed_sax_mig_local` | `load_balanced` | 0.2618/0.3473/0.5281 | +1.32pp/-0.28pp/-0.61pp |
| LSST | fedu2 | `cosfix_v1_lsst` | `fed_sax_freq` | `load_balanced` | 0.2582/0.3537/0.5270 | +0.96pp/+0.36pp/-0.72pp |
| LSST | fedu2 | `main` | `param_magnitude` | `load_balanced` | 0.2513/0.3477/0.5265 | +0.27pp/-0.24pp/-0.77pp |
| LSST | fedu2 | `cig_v1_lsst` | `fed_sax_channel_cig` | `load_balanced` | 0.2518/0.3409/0.5258 | +0.32pp/-0.92pp/-0.84pp |
| LSST | fedu2 | `fuse_v1_lsst` | `fed_hybrid_mig_mag` | `load_balanced` | 0.2597/0.3589/0.5253 | +1.11pp/+0.88pp/-0.89pp |
| LSST | fedu2 | `cig_v1_lsst` | `fed_sax_cig_local` | `load_balanced` | 0.2551/0.3460/0.5250 | +0.65pp/-0.41pp/-0.92pp |
| LSST | fedu2 | `mig_v1_lsst` | `fed_sax_mig` | `load_balanced` | 0.2622/0.3539/0.5249 | +1.36pp/+0.38pp/-0.93pp |
| LSST | fedu2 | `cosfix_v1_lsst` | `fed_sax_ig` | `load_balanced` | 0.2617/0.3491/0.5246 | +1.31pp/-0.10pp/-0.96pp |
| LSST | fedu2 | `mig_v1_lsst` | `fed_sax_channel_mig` | `load_balanced` | 0.2659/0.3510/0.5243 | +1.73pp/+0.09pp/-0.99pp |
| LSST | fedu2 | `cosfix_v1_lsst` | `fed_sax_channel_ig` | `load_balanced` | 0.2664/0.3440/0.5235 | +1.78pp/-0.61pp/-1.07pp |
| LSST | fedu2 | `fuse_v1_lsst` | `fed_hybrid_channel_ig_mag` | `load_balanced` | 0.2683/0.3452/0.5232 | +1.97pp/-0.49pp/-1.10pp |
| LSST | fedu2 | `fuse_v1_lsst` | `fed_hybrid_ig_mag07` | `load_balanced` | 0.2529/0.3548/0.5220 | +0.43pp/+0.47pp/-1.22pp |
| HAR | fedavg | `cosfix_v1_har` | `fed_sax_channel_ig` | `load_balanced` | 0.7569/0.8730/0.9369 | -4.97pp/-1.48pp/-0.13pp |
| HAR | fedavg | `mig_v1_har` | `fed_sax_channel_mig` | `load_balanced` | 0.7969/0.8793/0.9351 | -0.97pp/-0.85pp/-0.31pp |
| HAR | fedavg | `ln_v1_har` | `fed_hybrid_channel_mig_ln` | `load_balanced` | 0.7542/0.8784/0.9343 | -5.24pp/-0.94pp/-0.39pp |
| HAR | fedavg | `cosfix_v1_har` | `fed_sax_freq` | `load_balanced` | 0.8048/0.8751/0.9334 | -0.18pp/-1.27pp/-0.48pp |
| HAR | fedavg | `mig_v1_har` | `fed_sax_mig` | `load_balanced` | 0.7903/0.8715/0.9308 | -1.63pp/-1.63pp/-0.74pp |
| HAR | fedavg | `mig_v1_har` | `fed_sax_mig_local` | `load_balanced` | 0.7372/0.8671/0.9306 | -6.94pp/-2.07pp/-0.76pp |
| HAR | fedavg | `cosfix_v1_har` | `fed_sax_ig` | `load_balanced` | 0.7842/0.8638/0.9304 | -2.24pp/-2.40pp/-0.78pp |
| HAR | fedavg | `cig_v1_har` | `fed_sax_cig_local` | `load_balanced` | 0.7582/0.8692/0.9290 | -4.84pp/-1.86pp/-0.92pp |
| HAR | fedavg | `cosfix_v1_har` | `fed_sax_freq_local` | `load_balanced` | 0.7809/0.8721/0.9276 | -2.57pp/-1.57pp/-1.06pp |
| HAR | fedavg | `ln_v1_har` | `ln_affine` | `load_balanced` | 0.7671/0.8749/0.9275 | -3.95pp/-1.29pp/-1.07pp |
| HAR | fedavg | `cig_v1_har` | `fed_sax_channel_cig` | `load_balanced` | 0.7557/0.8724/0.9274 | -5.09pp/-1.54pp/-1.08pp |
| HAR | fedavg | `cig_v1_har` | `fed_sax_cig` | `load_balanced` | 0.7758/0.8741/0.9266 | -3.08pp/-1.37pp/-1.16pp |
| HAR | fedavg | `ln_v1_har` | `fed_hybrid_mig_ln` | `load_balanced` | 0.7833/0.8720/0.9265 | -2.33pp/-1.58pp/-1.17pp |
| HAR | fedavg | `cosfix_v1_har` | `fed_sax_ig_local` | `load_balanced` | 0.7872/0.8732/0.9260 | -1.94pp/-1.46pp/-1.22pp |
| HAR | fedavg | `main` | `param_magnitude` | `load_balanced` | 0.7854/0.8654/0.9246 | -2.12pp/-2.24pp/-1.36pp |
| HAR | fedu2 | `cosfix_v1_har` | `fed_sax_freq` | `load_balanced` | 0.8056/0.8728/0.9325 | -0.62pp/-1.36pp/-0.20pp |
| HAR | fedu2 | `mig_v1_har` | `fed_sax_mig_local` | `load_balanced` | 0.7851/0.8573/0.9308 | -2.67pp/-2.91pp/-0.37pp |
| HAR | fedu2 | `mig_v1_har` | `fed_sax_channel_mig` | `load_balanced` | 0.7996/0.8702/0.9289 | -1.22pp/-1.62pp/-0.56pp |
| HAR | fedu2 | `cosfix_v1_har` | `fed_sax_freq_local` | `load_balanced` | 0.7806/0.8681/0.9284 | -3.12pp/-1.83pp/-0.61pp |
| HAR | fedu2 | `mig_v1_har` | `fed_sax_mig` | `load_balanced` | 0.7863/0.8744/0.9282 | -2.55pp/-1.20pp/-0.63pp |
| HAR | fedu2 | `cig_v1_har` | `fed_sax_cig_local` | `load_balanced` | 0.7831/0.8681/0.9261 | -2.87pp/-1.83pp/-0.84pp |
| HAR | fedu2 | `cosfix_v1_har` | `fed_sax_channel_ig` | `load_balanced` | 0.7871/0.8718/0.9247 | -2.47pp/-1.46pp/-0.98pp |
| HAR | fedu2 | `cosfix_v1_har` | `fed_sax_ig` | `load_balanced` | 0.7791/0.8597/0.9247 | -3.27pp/-2.67pp/-0.98pp |
| HAR | fedu2 | `ln_v1_har` | `ln_affine` | `load_balanced` | 0.7927/0.8765/0.9241 | -1.91pp/-0.99pp/-1.04pp |
| HAR | fedu2 | `cig_v1_har` | `fed_sax_cig` | `load_balanced` | 0.7863/0.8699/0.9210 | -2.55pp/-1.65pp/-1.35pp |
| HAR | fedu2 | `cosfix_v1_har` | `fed_sax_ig_local` | `load_balanced` | 0.7835/0.8692/0.9210 | -2.83pp/-1.72pp/-1.35pp |
| HAR | fedu2 | `cig_v1_har` | `fed_sax_channel_cig` | `load_balanced` | 0.7911/0.8728/0.9205 | -2.07pp/-1.36pp/-1.40pp |
| HAR | fedu2 | `main` | `param_magnitude` | `load_balanced` | 0.7652/0.8692/0.9172 | -4.66pp/-1.72pp/-1.73pp |

## 4. Pre-fix 归档说明

- 共 82 条 pre-fix FT 记录，涉及 tags：`channel_ig_extra`, `epilepsy_alpha3`, `epilepsy_channelwise`, `epilepsy_fedavg_alloc_sweep`, `epilepsy_fedavg_seg3`, `epilepsy_fedavg_seg6`, `epilepsy_hybrid_extra`, `epilepsy_sharp_ig`, `main`, `scp1_seg6_16k`, `uwave_channel_ig`。
- 其中 SAX/hybrid 记录均受修复前 cosine 饱和问题影响，不参与最佳结果排序；仅 `param_magnitude` 作为有效基线保留。

## 5. 产物

- 汇总 JSON：`result/demo5_federated_pruning/postfix_summary.json`
- 状态流水：`result/demo5_federated_pruning/status.jsonl` 及各 tag 子目录。
