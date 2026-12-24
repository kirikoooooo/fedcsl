# Cosine vs Mix：UEA 数据集 FedAvg 筛选记录

- 配置：full FedAvg（无剪枝），3 clients，Dirichlet α=1，200 rounds，bs=8，local_epochs=3，lr=0.05，wd=0，momentum=0.9，seed=42，每 10 轮 linear+SVM 评估（probe epochs=200）。
- 唯一区别：`--dist-measure cosine`（8 个模块） vs `--dist-measure mix`（24 个模块 = Euclidean + Cosine + Cross-correlation）。
- 数据来源：`CSL/log/uea_setting_queue/`（cosine，9 个数据集）与 `CSL/log/mix_uea_queue/`（mix，12 个数据集）。
- 指标格式：`r0 → final / best@round`；Loss 为 `初始 → 末尾`，slope 为最后 20 轮线性斜率。

## 1. 共同数据集对比

| 数据集 | 方法 | Linear r0→final/best | SVM r0→final/best | Loss 初→末 (末20斜率) | 末10轮 Linear std |
|---|---|---|---|---|---:|
| BasicMotions | cosine | 95.00 → 97.50 / 97.50@160 | 92.50 → 95.00 / 95.00@80 | 7.05→4.88 (-0.0048) | 1.25 |
| BasicMotions | mix | 87.50 → 97.50 / 97.50@20 | 95.00 → 97.50 / 97.50@30 | 6.05→1.31 (-0.0121) | 0.00 |
| ERing | cosine | 91.48 → 94.07 / 94.07@200 | 92.96 → 92.59 / 92.96@0 | 1.37→0.76 (-0.0096) | 0.42 |
| ERing | mix | 94.07 → 95.19 / 95.56@10 | 94.44 → 94.81 / 95.93@40 | 2.04→0.41 (+0.0017) | 0.25 |
| Libras | cosine | 85.56 → 87.22 / 88.33@160 | 86.11 → 85.56 / 87.78@10 | 1.54→1.09 (+0.0029) | 1.06 |
| Libras | mix | 85.00 → 84.44 / 85.00@0 | 82.78 → 84.44 / 86.67@10 | 1.42→0.70 (+0.0019) | 0.50 |
| RacketSports | cosine | 81.58 → 86.84 / 87.50@90 | 86.84 → 88.16 / 88.16@160 | 3.99→1.16 (-0.0125) | 0.39 |
| RacketSports | mix | 85.53 → 86.84 / 87.50@120 | 88.16 → 87.50 / 89.47@40 | 4.55→0.65 (-0.0050) | 0.42 |
| JapaneseVowels | cosine | 88.65 → 92.70 / 92.70@160 | 91.08 → 95.14 / 95.14@200 | 1.01→0.40 (-0.0010) | 0.92 |
| JapaneseVowels | mix | 92.97 → 91.62 / 92.97@0 | 90.00 → 91.08 / 92.70@30 | 1.39→0.21 (-0.0003) | 0.70 |
| NATOPS | cosine | 85.00 → 83.89 / 85.00@0 | 85.00 → 83.33 / 85.00@0 | 1.15→0.43 (-0.0044) | 0.57 |
| NATOPS | mix | 79.44 → 83.89 / 86.67@160 | 79.44 → 83.33 / 85.00@50 | 2.07→0.24 (-0.0031) | 0.94 |
| ArticularyWordRecognition | cosine | 98.00 → 98.33 / 98.67@100 | 98.33 → 98.67 / 98.67@10 | 0.66→0.39 (-0.0016) | 0.23 |
| ArticularyWordRecognition | mix | 99.00 → 98.33 / 99.00@0 | 98.00 → 97.33 / 98.33@10 | 1.00→0.22 (-0.0009) | 0.37 |
| FingerMovements | cosine | 54.00 → 52.00 / 56.00@20 | 51.00 → 49.00 / 56.00@180 | 2.16→0.48 (-0.0007) | 0.87 |
| FingerMovements | mix | 42.00 → 55.00 / 57.00@190 | 55.00 → 50.00 / 56.00@40 | 2.47→0.16 (-0.0003) | 2.48 |
| HandMovementDirection | cosine | 33.78 → 32.43 / 36.49@170 | 32.43 → 33.78 / 36.49@60 | 5.86→1.53 (+0.0008) | 1.82 |
| HandMovementDirection | mix | 40.54 → 33.78 / 43.24@130 | 35.14 → 36.49 / 39.19@60 | 6.54→0.82 (+0.0022) | 3.47 |

## 2. Mix 额外数据集（另附 cosine 参考）

| 数据集 | 方法 | Linear r0→final/best | SVM r0→final/best | Loss 初→末 (末20斜率) |
|---|---|---|---|---|
| Epilepsy | mix | 85.51 → 92.03 / 97.10@40 | 90.58 → 92.75 / 97.83@20 | 6.28→0.71 (+0.0022) |
| UWaveGestureLibrary | mix | 90.62 → 87.81 / 90.62@0 | 89.69 → 90.31 / 91.56@130 | 2.55→0.46 (-0.0032) |
| Handwriting | mix | 46.47 → 46.82 / 49.29@10 | 46.12 → 46.12 / 49.88@10 | 7.03→0.97 (-0.0063) |
| Epilepsy | cosine (100r, demo5) | 89.86 → 94.93 / 96.38@30 | 92.03 → 97.10 / 97.10@60 | 7.51→2.97 (-0.0157) |
| UWaveGestureLibrary | cosine (100r, demo5) | 91.56 → 91.25 / 91.56@0 | 93.12 → 91.88 / 93.12@0 | 1.76→0.82 (+0.0036) |
| Handwriting | cosine (100r full) | 46.24 → 52.59 / 52.59@100 | 39.41 → 52.94 / 53.18@90 | 8.00→2.37 (-0.0013) |

> 注：Epilepsy/UWaveGestureLibrary/Handwriting 的 cosine 参考来自之前 100 轮 full 实验（非本轮 200 轮队列），轮数不同，仅作趋势参考。

## 3. 结论摘要

- **mix 稳定收敛且有提升：BasicMotions、NATOPS、RacketSports、ERing**。其中 BasicMotions/NATOPS/RacketSports 的 loss 继续下降且后段 accuracy 波动小；ERing 为小幅稳定提升。
- **mix 有条件提升但后段波动：Epilepsy（前 20–40 轮冲到 best 97.10/97.83，随后回落）、FingerMovements（linear 提升 42→55、loss 收敛到 0.16，但 SVM 末段回落）。**
- **mix 不适合/无稳定提升：HandMovementDirection（高波动）、JapaneseVowels（mix 无提升且劣于 cosine）、Libras、ArticularyWordRecognition（已饱和）、UWaveGestureLibrary、Handwriting（loss 收敛但 acc 不涨，仅 round10 冲高）。**
- 在共同数据集上，cosine 在 JapaneseVowels 上明显优于 mix；mix 在 BasicMotions/NATOPS/ERing 上更占优或相当；其余数据集两者趋势接近或都偏弱。