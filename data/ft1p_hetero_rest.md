# 1% 标签线性头（其余成对权重）

冻结 encoder，全训练集按类别抽 1%，3 个种子，完整测试集。
表中是 3 个种子的均值 ± 标准差。
SpokenArabicDigits 和 LSST K=10 已另报，这里不重复。
Epilepsy、Handwriting、NATOPS 只有 α=10 的权重，没有放入。

| dataset | protocol | method | α=0.05 | α=10 |
|---|---|---|---:|---:|
| PenDigits | 20-round K=10 | fedcsl | 0.8309 ± 0.0382 | 0.8326 ± 0.0454 |
| PenDigits | 20-round K=10 | fedavg | 0.8467 ± 0.0275 | 0.8544 ± 0.0221 |
| ArticularyWordRecognition | 10-round K=10 | fedcsl | 0.7122 ± 0.0251 | 0.7544 ± 0.0351 |
| FingerMovements | 10-round K=10 | fedcsl | 0.5267 ± 0.0189 | 0.5067 ± 0.0330 |
| JapaneseVowels | 10-round K=10 | fedcsl | 0.3631 ± 0.0438 | 0.3414 ± 0.0640 |
| Libras | 10-round K=10 | fedcsl | 0.4370 ± 0.0941 | 0.4259 ± 0.0733 |
| RacketSports | 10-round K=10 | fedcsl | 0.3794 ± 0.0764 | 0.4452 ± 0.0381 |
| UWaveGestureLibrary | 10-round K=10 | fedcsl | 0.6448 ± 0.0128 | 0.6729 ± 0.0237 |
| LSST | 10-round K=50 | fedcsl | 0.2618 ± 0.0325 | 0.2414 ± 0.0342 |
