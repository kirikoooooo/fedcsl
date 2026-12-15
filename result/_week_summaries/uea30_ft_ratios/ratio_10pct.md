# UEA30 downstream label ratio: 10%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.6867 ± 0.0191 | 0.6967, 0.7033, 0.6600 | 24.6 | complete |
| AtrialFibrillation | 0.2889 ± 0.0314 | 0.2667, 0.2667, 0.3333 | 19.1 | complete |
| BasicMotions | 0.6167 ± 0.0312 | 0.5750, 0.6500, 0.6250 | 20.1 | complete |
| CharacterTrajectories | 0.8266 ± 0.0071 | 0.8357, 0.8259, 0.8182 | 31.7 | complete |
| Cricket | 0.8009 ± 0.0664 | 0.7083, 0.8333, 0.8611 | 23.5 | complete |
| DuckDuckGeese | 0.2400 ± 0.0327 | 0.2000, 0.2800, 0.2400 | 113.1 | complete |
| EigenWorms | 0.3079 ± 0.0687 | 0.2672, 0.4046, 0.2519 | 441.3 | complete |
| Epilepsy | 0.5773 ± 0.0292 | 0.5942, 0.6014, 0.5362 | 23.0 | complete |
| EthanolConcentration | 0.2345 ± 0.0109 | 0.2205, 0.2471, 0.2357 | 27.4 | complete |
| ERing | 0.7247 ± 0.0766 | 0.8259, 0.6407, 0.7074 | 20.8 | complete |
| FaceDetection | 0.5227 ± 0.0088 | 0.5114, 0.5329, 0.5238 | 459.7 | complete |
| FingerMovements | 0.4733 ± 0.0047 | 0.4800, 0.4700, 0.4700 | 24.6 | complete |
| HandMovementDirection | 0.2748 ± 0.0337 | 0.2297, 0.2838, 0.3108 | 23.7 | complete |
| Handwriting | 0.2055 ± 0.0163 | 0.2047, 0.2259, 0.1859 | 23.3 | complete |
| Heartbeat | 0.5203 ± 0.0240 | 0.5171, 0.5512, 0.4927 | 43.4 | complete |
| InsectWingbeat | 0.1896 ± 0.0010 | 0.1908, 0.1884, 0.1896 | 2508.9 | complete |
| JapaneseVowels | 0.5793 ± 0.0338 | 0.5946, 0.6108, 0.5324 | 18.7 | complete |
| Libras | 0.4444 ± 0.0892 | 0.3444, 0.4278, 0.5611 | 15.5 | complete |
| LSST | 0.3418 ± 0.0015 | 0.3439, 0.3402, 0.3414 | 38.2 | complete |
| MotorImagery | 0.5533 ± 0.0411 | 0.5600, 0.6000, 0.5000 | 201.2 | complete |
| NATOPS | 0.5889 ± 0.0388 | 0.6389, 0.5833, 0.5444 | 23.2 | complete |
| PEMS-SF | 0.5742 ± 0.0191 | 0.5607, 0.5607, 0.6012 | 182.6 | complete |
| PenDigits | 0.8654 ± 0.0024 | 0.8631, 0.8645, 0.8688 | 57.0 | complete |
| PhonemeSpectra | 0.0806 ± 0.0140 | 0.0629, 0.0972, 0.0817 | 70.9 | complete |
| RacketSports | 0.6316 ± 0.0426 | 0.6908, 0.5921, 0.6118 | 16.1 | complete |
| SelfRegulationSCP1 | 0.6189 ± 0.0901 | 0.5904, 0.5256, 0.7406 | 21.8 | complete |
| SelfRegulationSCP2 | 0.4593 ± 0.0146 | 0.4722, 0.4667, 0.4389 | 22.0 | complete |
| SpokenArabicDigits | 0.7700 ± 0.0124 | 0.7699, 0.7854, 0.7549 | 82.4 | complete |
| StandWalkJump | 0.4000 ± 0.0544 | 0.4667, 0.3333, 0.4000 | 15.2 | complete |
| UWaveGestureLibrary | 0.6823 ± 0.0103 | 0.6844, 0.6937, 0.6687 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
