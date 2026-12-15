# UEA30 downstream label ratio: 50%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.8978 ± 0.0068 | 0.9067, 0.8967, 0.8900 | 24.6 | complete |
| AtrialFibrillation | 0.3778 ± 0.1663 | 0.2000, 0.3333, 0.6000 | 19.1 | complete |
| BasicMotions | 0.8667 ± 0.0118 | 0.8750, 0.8750, 0.8500 | 20.1 | complete |
| CharacterTrajectories | 0.9222 ± 0.0018 | 0.9213, 0.9248, 0.9206 | 31.7 | complete |
| Cricket | 0.8935 ± 0.0131 | 0.8750, 0.9028, 0.9028 | 23.5 | complete |
| DuckDuckGeese | 0.1733 ± 0.0499 | 0.2400, 0.1600, 0.1200 | 113.1 | complete |
| EigenWorms | 0.3766 ± 0.0307 | 0.4198, 0.3511, 0.3588 | 441.3 | complete |
| Epilepsy | 0.7126 ± 0.0503 | 0.6522, 0.7754, 0.7101 | 23.0 | complete |
| EthanolConcentration | 0.2598 ± 0.0109 | 0.2586, 0.2471, 0.2738 | 27.4 | complete |
| ERing | 0.8210 ± 0.0315 | 0.8333, 0.8519, 0.7778 | 20.8 | complete |
| FaceDetection | 0.5625 ± 0.0059 | 0.5675, 0.5542, 0.5658 | 459.7 | complete |
| FingerMovements | 0.5067 ± 0.0478 | 0.4400, 0.5500, 0.5300 | 24.6 | complete |
| HandMovementDirection | 0.3378 ± 0.0506 | 0.3919, 0.2703, 0.3514 | 23.7 | complete |
| Handwriting | 0.1604 ± 0.0536 | 0.0988, 0.1529, 0.2294 | 23.3 | complete |
| Heartbeat | 0.5772 ± 0.0230 | 0.5610, 0.6098, 0.5610 | 43.4 | complete |
| InsectWingbeat | 0.2368 ± 0.0010 | 0.2378, 0.2371, 0.2354 | 2508.9 | complete |
| JapaneseVowels | 0.7252 ± 0.0109 | 0.7162, 0.7405, 0.7189 | 18.7 | complete |
| Libras | 0.6407 ± 0.0205 | 0.6667, 0.6167, 0.6389 | 15.5 | complete |
| LSST | 0.5074 ± 0.0015 | 0.5093, 0.5073, 0.5057 | 38.2 | complete |
| MotorImagery | 0.4567 ± 0.0531 | 0.5200, 0.4600, 0.3900 | 201.2 | complete |
| NATOPS | 0.6926 ± 0.0094 | 0.7056, 0.6889, 0.6833 | 23.2 | complete |
| PEMS-SF | 0.5877 ± 0.0191 | 0.5838, 0.6127, 0.5665 | 182.6 | complete |
| PenDigits | 0.9568 ± 0.0012 | 0.9574, 0.9580, 0.9551 | 57.0 | complete |
| PhonemeSpectra | 0.1506 ± 0.0045 | 0.1467, 0.1482, 0.1569 | 70.9 | complete |
| RacketSports | 0.7325 ± 0.0358 | 0.7105, 0.7039, 0.7829 | 16.1 | complete |
| SelfRegulationSCP1 | 0.7702 ± 0.0487 | 0.7201, 0.8362, 0.7543 | 21.8 | complete |
| SelfRegulationSCP2 | 0.4463 ± 0.0233 | 0.4222, 0.4389, 0.4778 | 22.0 | complete |
| SpokenArabicDigits | 0.9447 ± 0.0092 | 0.9541, 0.9322, 0.9477 | 82.4 | complete |
| StandWalkJump | 0.4667 ± 0.0000 | 0.4667, 0.4667, 0.4667 | 15.2 | complete |
| UWaveGestureLibrary | 0.7875 ± 0.0309 | 0.7656, 0.7656, 0.8313 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
