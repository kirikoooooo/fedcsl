# UEA30 downstream label ratio: 100%

Protocol: frozen FedCSL encoder + linear head; full test set; 20-round `alpha=0.1` checkpoint.

| Dataset | Accuracy (mean ± std) | Seed accuracies | Runtime (s) | Status |
|---|---:|---|---:|---|
| ArticularyWordRecognition | 0.9344 ± 0.0063 | 0.9300, 0.9300, 0.9433 | 24.6 | complete |
| AtrialFibrillation | 0.4667 ± 0.0000 | 0.4667, 0.4667, 0.4667 | 19.1 | complete |
| BasicMotions | 0.9000 ± 0.0000 | 0.9000, 0.9000, 0.9000 | 20.1 | complete |
| CharacterTrajectories | 0.9580 ± 0.0018 | 0.9596, 0.9554, 0.9589 | 31.7 | complete |
| Cricket | 0.9167 ± 0.0113 | 0.9306, 0.9167, 0.9028 | 23.5 | complete |
| DuckDuckGeese | 0.1467 ± 0.0249 | 0.1800, 0.1400, 0.1200 | 113.1 | complete |
| EigenWorms | 0.4758 ± 0.0320 | 0.4427, 0.5191, 0.4656 | 441.3 | complete |
| Epilepsy | 0.7874 ± 0.0385 | 0.7391, 0.8333, 0.7899 | 23.0 | complete |
| EthanolConcentration | 0.2281 ± 0.0062 | 0.2205, 0.2281, 0.2357 | 27.4 | complete |
| ERing | 0.9259 ± 0.0000 | 0.9259, 0.9259, 0.9259 | 20.8 | complete |
| FaceDetection | 0.5727 ± 0.0066 | 0.5678, 0.5820, 0.5684 | 459.7 | complete |
| FingerMovements | 0.4733 ± 0.0047 | 0.4700, 0.4700, 0.4800 | 24.6 | complete |
| HandMovementDirection | 0.3649 ± 0.0398 | 0.4054, 0.3784, 0.3108 | 23.7 | complete |
| Handwriting | 0.3082 ± 0.0208 | 0.3247, 0.2788, 0.3212 | 23.3 | complete |
| Heartbeat | 0.5772 ± 0.0161 | 0.5561, 0.5805, 0.5951 | 43.4 | complete |
| InsectWingbeat | 0.2518 ± 0.0005 | 0.2525, 0.2512, 0.2519 | 2508.9 | complete |
| JapaneseVowels | 0.7423 ± 0.0261 | 0.7622, 0.7054, 0.7595 | 18.7 | complete |
| Libras | 0.6611 ± 0.0283 | 0.6333, 0.6500, 0.7000 | 15.5 | complete |
| LSST | 0.5415 ± 0.0046 | 0.5479, 0.5369, 0.5397 | 38.2 | complete |
| MotorImagery | 0.5367 ± 0.0125 | 0.5200, 0.5400, 0.5500 | 201.2 | complete |
| NATOPS | 0.6907 ± 0.0159 | 0.6722, 0.7111, 0.6889 | 23.2 | complete |
| PEMS-SF | 0.6435 ± 0.0152 | 0.6647, 0.6358, 0.6301 | 182.6 | complete |
| PenDigits | 0.9680 ± 0.0002 | 0.9683, 0.9677, 0.9680 | 57.0 | complete |
| PhonemeSpectra | 0.1931 ± 0.0029 | 0.1968, 0.1927, 0.1897 | 70.9 | complete |
| RacketSports | 0.7522 ± 0.0082 | 0.7500, 0.7434, 0.7632 | 16.1 | complete |
| SelfRegulationSCP1 | 0.7964 ± 0.0132 | 0.8089, 0.7782, 0.8020 | 21.8 | complete |
| SelfRegulationSCP2 | 0.5037 ± 0.0139 | 0.5222, 0.5000, 0.4889 | 22.0 | complete |
| SpokenArabicDigits | 0.9624 ± 0.0006 | 0.9618, 0.9623, 0.9632 | 82.4 | complete |
| StandWalkJump | 0.6000 ± 0.0000 | 0.6000, 0.6000, 0.6000 | 15.2 | complete |
| UWaveGestureLibrary | 0.8427 ± 0.0097 | 0.8375, 0.8344, 0.8562 | 16.2 | complete |

- Seeds: 3 class-stratified subset draws per ratio.
- Validation split: 0.2 when the labeled subset has at least 50 samples; otherwise best-on-train.
