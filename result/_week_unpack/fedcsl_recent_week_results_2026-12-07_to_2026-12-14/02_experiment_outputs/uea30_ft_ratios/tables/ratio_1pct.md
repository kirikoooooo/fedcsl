# UEA30 downstream label ratio: 1%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.6867 ± 0.0191 | 0.6967, 0.7033, 0.6600 | 24.6 | complete |
| AtrialFibrillation | 0.2889 ± 0.0314 | 0.2667, 0.2667, 0.3333 | 19.1 | complete |
| BasicMotions | 0.6167 ± 0.0312 | 0.5750, 0.6500, 0.6250 | 20.1 | complete |
| CharacterTrajectories | 0.6623 ± 0.0270 | 0.6755, 0.6247, 0.6866 | 31.7 | complete |
| Cricket | 0.8009 ± 0.0664 | 0.7083, 0.8333, 0.8611 | 23.5 | complete |
| DuckDuckGeese | 0.2400 ± 0.0327 | 0.2000, 0.2800, 0.2400 | 113.1 | complete |
| EigenWorms | 0.2748 ± 0.0225 | 0.2672, 0.2519, 0.3053 | 441.3 | complete |
| Epilepsy | 0.4082 ± 0.0171 | 0.3841, 0.4203, 0.4203 | 23.0 | complete |
| EthanolConcentration | 0.2586 ± 0.0265 | 0.2281, 0.2928, 0.2548 | 27.4 | complete |
| ERing | 0.7247 ± 0.0766 | 0.8259, 0.6407, 0.7074 | 20.8 | complete |
| FaceDetection | 0.5087 ± 0.0028 | 0.5122, 0.5085, 0.5054 | 459.7 | complete |
| FingerMovements | 0.5533 ± 0.0450 | 0.5000, 0.6100, 0.5500 | 24.6 | complete |
| HandMovementDirection | 0.3288 ± 0.0387 | 0.3243, 0.2838, 0.3784 | 23.7 | complete |
| Handwriting | 0.2055 ± 0.0163 | 0.2047, 0.2259, 0.1859 | 23.3 | complete |
| Heartbeat | 0.4878 ± 0.0489 | 0.5317, 0.5122, 0.4195 | 43.4 | complete |
| InsectWingbeat | 0.1368 ± 0.0053 | 0.1418, 0.1391, 0.1296 | 2508.9 | complete |
| JapaneseVowels | 0.3189 ± 0.0763 | 0.2459, 0.2865, 0.4243 | 18.7 | complete |
| Libras | 0.4444 ± 0.0892 | 0.3444, 0.4278, 0.5611 | 15.5 | complete |
| LSST | 0.1933 ± 0.0137 | 0.1857, 0.1817, 0.2125 | 38.2 | complete |
| MotorImagery | 0.4767 ± 0.0330 | 0.5200, 0.4400, 0.4700 | 201.2 | complete |
| NATOPS | 0.4130 ± 0.0407 | 0.3556, 0.4444, 0.4389 | 23.2 | complete |
| PEMS-SF | 0.4624 ± 0.1186 | 0.2948, 0.5491, 0.5434 | 182.6 | complete |
| PenDigits | 0.7338 ± 0.0345 | 0.7804, 0.7230, 0.6981 | 57.0 | complete |
| PhonemeSpectra | 0.0599 ± 0.0057 | 0.0677, 0.0582, 0.0540 | 70.9 | complete |
| RacketSports | 0.3947 ± 0.0420 | 0.3684, 0.4539, 0.3618 | 16.1 | complete |
| SelfRegulationSCP1 | 0.5575 ± 0.0614 | 0.5939, 0.4710, 0.6075 | 21.8 | complete |
| SelfRegulationSCP2 | 0.4944 ± 0.0511 | 0.5667, 0.4556, 0.4611 | 22.0 | complete |
| SpokenArabicDigits | 0.4834 ± 0.0472 | 0.4939, 0.4211, 0.5352 | 82.4 | complete |
| StandWalkJump | 0.4000 ± 0.0544 | 0.4667, 0.3333, 0.4000 | 15.2 | complete |
| UWaveGestureLibrary | 0.6229 ± 0.0323 | 0.5781, 0.6375, 0.6531 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
