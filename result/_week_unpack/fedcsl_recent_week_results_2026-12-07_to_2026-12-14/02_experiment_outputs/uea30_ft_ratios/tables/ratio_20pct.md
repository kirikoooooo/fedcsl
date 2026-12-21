# UEA30 downstream label ratio: 20%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.6700 ± 0.0189 | 0.6967, 0.6567, 0.6567 | 24.6 | complete |
| AtrialFibrillation | 0.2889 ± 0.0314 | 0.2667, 0.2667, 0.3333 | 19.1 | complete |
| BasicMotions | 0.7750 ± 0.0612 | 0.7750, 0.8500, 0.7000 | 20.1 | complete |
| CharacterTrajectories | 0.8442 ± 0.0261 | 0.8677, 0.8572, 0.8078 | 31.7 | complete |
| Cricket | 0.8565 ± 0.0236 | 0.8889, 0.8472, 0.8333 | 23.5 | complete |
| DuckDuckGeese | 0.2067 ± 0.0340 | 0.1600, 0.2200, 0.2400 | 113.1 | complete |
| EigenWorms | 0.3868 ± 0.0190 | 0.3664, 0.3817, 0.4122 | 441.3 | complete |
| Epilepsy | 0.6860 ± 0.0581 | 0.6449, 0.7681, 0.6449 | 23.0 | complete |
| EthanolConcentration | 0.2395 ± 0.0194 | 0.2662, 0.2205, 0.2319 | 27.4 | complete |
| ERing | 0.7247 ± 0.0766 | 0.8259, 0.6407, 0.7074 | 20.8 | complete |
| FaceDetection | 0.5314 ± 0.0216 | 0.5011, 0.5426, 0.5505 | 459.7 | complete |
| FingerMovements | 0.4367 ± 0.0094 | 0.4500, 0.4300, 0.4300 | 24.6 | complete |
| HandMovementDirection | 0.3153 ± 0.0064 | 0.3108, 0.3108, 0.3243 | 23.7 | complete |
| Handwriting | 0.2020 ± 0.0116 | 0.2035, 0.1871, 0.2153 | 23.3 | complete |
| Heartbeat | 0.5821 ± 0.0061 | 0.5805, 0.5756, 0.5902 | 43.4 | complete |
| InsectWingbeat | 0.2100 ± 0.0033 | 0.2071, 0.2083, 0.2146 | 2508.9 | complete |
| JapaneseVowels | 0.6243 ± 0.0268 | 0.6541, 0.6297, 0.5892 | 18.7 | complete |
| Libras | 0.5519 ± 0.0159 | 0.5500, 0.5333, 0.5722 | 15.5 | complete |
| LSST | 0.4231 ± 0.0059 | 0.4148, 0.4262, 0.4282 | 38.2 | complete |
| MotorImagery | 0.4467 ± 0.0287 | 0.4800, 0.4500, 0.4100 | 201.2 | complete |
| NATOPS | 0.6259 ± 0.0146 | 0.6389, 0.6333, 0.6056 | 23.2 | complete |
| PEMS-SF | 0.5684 ± 0.0277 | 0.5434, 0.5549, 0.6069 | 182.6 | complete |
| PenDigits | 0.9122 ± 0.0061 | 0.9037, 0.9177, 0.9154 | 57.0 | complete |
| PhonemeSpectra | 0.1145 ± 0.0063 | 0.1196, 0.1184, 0.1056 | 70.9 | complete |
| RacketSports | 0.6864 ± 0.0248 | 0.7039, 0.6513, 0.7039 | 16.1 | complete |
| SelfRegulationSCP1 | 0.7486 ± 0.0396 | 0.7713, 0.6928, 0.7816 | 21.8 | complete |
| SelfRegulationSCP2 | 0.5074 ± 0.0500 | 0.5778, 0.4778, 0.4667 | 22.0 | complete |
| SpokenArabicDigits | 0.8977 ± 0.0063 | 0.8890, 0.9000, 0.9040 | 82.4 | complete |
| StandWalkJump | 0.4000 ± 0.0544 | 0.4667, 0.3333, 0.4000 | 15.2 | complete |
| UWaveGestureLibrary | 0.6802 ± 0.0372 | 0.7281, 0.6375, 0.6750 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
