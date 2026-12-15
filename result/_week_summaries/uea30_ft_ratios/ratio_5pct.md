# UEA30 downstream label ratio: 5%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.6867 ± 0.0191 | 0.6967, 0.7033, 0.6600 | 24.6 | complete |
| AtrialFibrillation | 0.2889 ± 0.0314 | 0.2667, 0.2667, 0.3333 | 19.1 | complete |
| BasicMotions | 0.6167 ± 0.0312 | 0.5750, 0.6500, 0.6250 | 20.1 | complete |
| CharacterTrajectories | 0.7697 ± 0.0100 | 0.7584, 0.7681, 0.7827 | 31.7 | complete |
| Cricket | 0.8009 ± 0.0664 | 0.7083, 0.8333, 0.8611 | 23.5 | complete |
| DuckDuckGeese | 0.2400 ± 0.0327 | 0.2000, 0.2800, 0.2400 | 113.1 | complete |
| EigenWorms | 0.3511 ± 0.0125 | 0.3664, 0.3511, 0.3359 | 441.3 | complete |
| Epilepsy | 0.4710 ± 0.0414 | 0.5290, 0.4348, 0.4493 | 23.0 | complete |
| EthanolConcentration | 0.2611 ± 0.0109 | 0.2471, 0.2624, 0.2738 | 27.4 | complete |
| ERing | 0.7247 ± 0.0766 | 0.8259, 0.6407, 0.7074 | 20.8 | complete |
| FaceDetection | 0.5262 ± 0.0092 | 0.5133, 0.5306, 0.5346 | 459.7 | complete |
| FingerMovements | 0.4833 ± 0.0450 | 0.4300, 0.4800, 0.5400 | 24.6 | complete |
| HandMovementDirection | 0.3018 ± 0.0459 | 0.3649, 0.2568, 0.2838 | 23.7 | complete |
| Handwriting | 0.2055 ± 0.0163 | 0.2047, 0.2259, 0.1859 | 23.3 | complete |
| Heartbeat | 0.5691 ± 0.0166 | 0.5854, 0.5463, 0.5756 | 43.4 | complete |
| InsectWingbeat | 0.1779 ± 0.0077 | 0.1671, 0.1836, 0.1831 | 2508.9 | complete |
| JapaneseVowels | 0.4982 ± 0.0377 | 0.4757, 0.4676, 0.5514 | 18.7 | complete |
| Libras | 0.4444 ± 0.0892 | 0.3444, 0.4278, 0.5611 | 15.5 | complete |
| LSST | 0.3013 ± 0.0259 | 0.3285, 0.2664, 0.3090 | 38.2 | complete |
| MotorImagery | 0.4600 ± 0.0294 | 0.4500, 0.4300, 0.5000 | 201.2 | complete |
| NATOPS | 0.5111 ± 0.0091 | 0.5222, 0.5000, 0.5111 | 23.2 | complete |
| PEMS-SF | 0.5318 ± 0.0419 | 0.5896, 0.4913, 0.5145 | 182.6 | complete |
| PenDigits | 0.8156 ± 0.0046 | 0.8216, 0.8148, 0.8105 | 57.0 | complete |
| PhonemeSpectra | 0.0717 ± 0.0062 | 0.0755, 0.0766, 0.0629 | 70.9 | complete |
| RacketSports | 0.5197 ± 0.0651 | 0.4276, 0.5658, 0.5658 | 16.1 | complete |
| SelfRegulationSCP1 | 0.7543 ± 0.1001 | 0.8430, 0.8055, 0.6143 | 21.8 | complete |
| SelfRegulationSCP2 | 0.4722 ± 0.0157 | 0.4611, 0.4944, 0.4611 | 22.0 | complete |
| SpokenArabicDigits | 0.5530 ± 0.0353 | 0.6021, 0.5362, 0.5207 | 82.4 | complete |
| StandWalkJump | 0.4000 ± 0.0544 | 0.4667, 0.3333, 0.4000 | 15.2 | complete |
| UWaveGestureLibrary | 0.6229 ± 0.0323 | 0.5781, 0.6375, 0.6531 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
