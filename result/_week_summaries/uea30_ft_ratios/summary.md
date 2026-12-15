# UEA30 downstream label-ratio evaluation

Updated: 2026-12-07T15:29:53+00:00

Protocol: reuse 20-round `alpha=0.1` FedCSL checkpoints; freeze the encoder, extract features once, then train a linear head on each label ratio; evaluate on the full test set with 3 class-stratified subset seeds.

- Completed cells: 180/180
- Completed datasets: 30/30
- Raw per-seed results: `task_logs/uea30_ft_ratios/runs/<dataset>.json`
- Full logs: `task_logs/uea30_ft_ratios/logs/<dataset>.log`

## Tables by ratio

- [1%](tables/ratio_1pct.md)
- [5%](tables/ratio_5pct.md)
- [10%](tables/ratio_10pct.md)
- [20%](tables/ratio_20pct.md)
- [50%](tables/ratio_50pct.md)
- [100%](tables/ratio_100pct.md)

## Label-efficiency matrix (mean accuracy)

| Dataset | 1% | 5% | 10% | 20% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| ArticularyWordRecognition | 0.6867 | 0.6867 | 0.6867 | 0.6700 | 0.8978 | 0.9344 |
| AtrialFibrillation | 0.2889 | 0.2889 | 0.2889 | 0.2889 | 0.3778 | 0.4667 |
| BasicMotions | 0.6167 | 0.6167 | 0.6167 | 0.7750 | 0.8667 | 0.9000 |
| CharacterTrajectories | 0.6623 | 0.7697 | 0.8266 | 0.8442 | 0.9222 | 0.9580 |
| Cricket | 0.8009 | 0.8009 | 0.8009 | 0.8565 | 0.8935 | 0.9167 |
| DuckDuckGeese | 0.2400 | 0.2400 | 0.2400 | 0.2067 | 0.1733 | 0.1467 |
| EigenWorms | 0.2748 | 0.3511 | 0.3079 | 0.3868 | 0.3766 | 0.4758 |
| Epilepsy | 0.4082 | 0.4710 | 0.5773 | 0.6860 | 0.7126 | 0.7874 |
| EthanolConcentration | 0.2586 | 0.2611 | 0.2345 | 0.2395 | 0.2598 | 0.2281 |
| ERing | 0.7247 | 0.7247 | 0.7247 | 0.7247 | 0.8210 | 0.9259 |
| FaceDetection | 0.5087 | 0.5262 | 0.5227 | 0.5314 | 0.5625 | 0.5727 |
| FingerMovements | 0.5533 | 0.4833 | 0.4733 | 0.4367 | 0.5067 | 0.4733 |
| HandMovementDirection | 0.3288 | 0.3018 | 0.2748 | 0.3153 | 0.3378 | 0.3649 |
| Handwriting | 0.2055 | 0.2055 | 0.2055 | 0.2020 | 0.1604 | 0.3082 |
| Heartbeat | 0.4878 | 0.5691 | 0.5203 | 0.5821 | 0.5772 | 0.5772 |
| InsectWingbeat | 0.1368 | 0.1779 | 0.1896 | 0.2100 | 0.2368 | 0.2518 |
| JapaneseVowels | 0.3189 | 0.4982 | 0.5793 | 0.6243 | 0.7252 | 0.7423 |
| Libras | 0.4444 | 0.4444 | 0.4444 | 0.5519 | 0.6407 | 0.6611 |
| LSST | 0.1933 | 0.3013 | 0.3418 | 0.4231 | 0.5074 | 0.5415 |
| MotorImagery | 0.4767 | 0.4600 | 0.5533 | 0.4467 | 0.4567 | 0.5367 |
| NATOPS | 0.4130 | 0.5111 | 0.5889 | 0.6259 | 0.6926 | 0.6907 |
| PEMS-SF | 0.4624 | 0.5318 | 0.5742 | 0.5684 | 0.5877 | 0.6435 |
| PenDigits | 0.7338 | 0.8156 | 0.8654 | 0.9122 | 0.9568 | 0.9680 |
| PhonemeSpectra | 0.0599 | 0.0717 | 0.0806 | 0.1145 | 0.1506 | 0.1931 |
| RacketSports | 0.3947 | 0.5197 | 0.6316 | 0.6864 | 0.7325 | 0.7522 |
| SelfRegulationSCP1 | 0.5575 | 0.7543 | 0.6189 | 0.7486 | 0.7702 | 0.7964 |
| SelfRegulationSCP2 | 0.4944 | 0.4722 | 0.4593 | 0.5074 | 0.4463 | 0.5037 |
| SpokenArabicDigits | 0.4834 | 0.5530 | 0.7700 | 0.8977 | 0.9447 | 0.9624 |
| StandWalkJump | 0.4000 | 0.4000 | 0.4000 | 0.4000 | 0.4667 | 0.6000 |
| UWaveGestureLibrary | 0.6229 | 0.6229 | 0.6823 | 0.6802 | 0.7875 | 0.8427 |
