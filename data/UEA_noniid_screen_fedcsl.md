# UEA non-IID 筛选（正式 FedCSL）

configACF，K=10，seed=42，本地 1 epoch，10 轮，只评最后一轮测试 SVM。
gap = acc(α=10) − acc(α=0.05)。这是筛选，不是 200 轮主表。

| dataset | acc α=0.05 | acc α=10 | gap | minutes |
|---|---:|---:|---:|---:|
| FingerMovements | 0.5200 | 0.5700 | +0.0500 | 1.4 |
| RacketSports | 0.8355 | 0.8750 | +0.0395 | 0.9 |
| UWaveGestureLibrary | 0.8812 | 0.8875 | +0.0062 | 1.6 |
| PenDigits | 0.9777 | 0.9828 | +0.0051 | 11.1 |
| ArticularyWordRecognition | 0.9767 | 0.9800 | +0.0033 | 1.2 |
| Libras | 0.8500 | 0.8389 | -0.0111 | 0.9 |
| JapaneseVowels | 0.8270 | 0.8000 | -0.0270 | 1.0 |
| AtrialFibrillation | | | error | 0.9 |
| BasicMotions | | | error | 0.9 |
| ERing | | | error | 1.6 |
| Epilepsy | | | error | 1.0 |
| Handwriting | | | error | 1.0 |
| NATOPS | | | error | 1.4 |
| StandWalkJump | | | error | 2.0 |
