# FedAvg + 官方 PatchTST 自监督

掩码 patch 重建，标签不进入本地损失。下游是 patch 均值池化后的 SVM。
K=10，seed=42，5 轮，本地 1 epoch。表中是这 5 轮测试 SVM 的均值。
序列长度不够放下两个长度为 12 的 patch 时，patch 和 stride 会缩短。

| dataset | patch | stride | α=0.05 | α=10 |
|---|---:|---:|---:|---:|
| RacketSports | 12 | 12 | 0.7658 | 0.7671 |
| ArticularyWordRecognition | 12 | 12 | 0.6407 | 0.6413 |
| UWaveGestureLibrary | 12 | 12 | 0.6906 | 0.6931 |
| FingerMovements | 12 | 12 | 0.5960 | 0.5740 |
| JapaneseVowels | 12 | 12 | 0.7259 | 0.7286 |
| Libras | 12 | 12 | 0.7300 | 0.7278 |
| LSST | 12 | 12 | 0.4238 | 0.4216 |
| PenDigits | 4 | 2 | 0.9701 | 0.9699 |
