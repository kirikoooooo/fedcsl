# 背包 MoE 原始均值/标准差加权 vs random

- 日期：2026-12-25
- 纯推理；Acc 为冻结 encoder + 线性探针
- 背包数字：`results.json`；random 数字：`results_random.json`

random 训练没有保存 MoE 打分器，因此 random 走官方等权拼接。背包 MoE 在同一冻结 encoder 上，把打分器改看原始均值/标准差后加权。

## `moe_knapsack` 与同组 random

| 数据集 | n | random | knapsack 等权 | knapsack raw 加权 | raw − random | 加权后升/降/平 | knapsack leak | random leak |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Epilepsy | 18 | 0.9465 | 0.9469 | 0.9710 | +0.0246 | 15/0/3 | 0.9614 | 0.9650 |
| BasicMotions | 12 | 0.9646 | 0.9375 | 0.9812 | +0.0167 | 6/2/4 | 0.9542 | 0.9937 |
| NATOPS | 9 | 0.8481 | 0.8284 | 0.8549 | +0.0068 | 3/5/1 | 0.8364 | 0.8556 |
| JapaneseVowels | 10 | 0.7892 | 0.8027 | 0.8338 | +0.0446 | 8/2/0 | 0.8984 | 0.8922 |
| Handwriting | 18 | 0.5348 | 0.5361 | 0.5378 | +0.0030 | 10/7/1 | 0.5301 | 0.5306 |
| ERing | 12 | 0.9222 | 0.9265 | 0.9275 | +0.0052 | 8/2/2 | 0.9315 | 0.9256 |
| Libras | 12 | 0.8593 | 0.8713 | 0.8708 | +0.0116 | 8/3/1 | 0.8616 | 0.8537 |
| RacketSports | 12 | 0.8377 | 0.8394 | 0.8174 | -0.0203 | 2/8/2 | 0.8514 | 0.8531 |
| FingerMovements | 9 | 0.5100 | 0.5244 | 0.4956 | -0.0144 | 4/5/0 | 0.5456 | 0.5278 |

112 臂平均：random `0.8016`，knapsack 等权 `0.8017`，knapsack raw 加权 `0.8108`。加权相对 random 平均 `+0.0092`，升/降/平 `64/34/14`。未加权时 knapsack 相对 random `+0.0001`，升/降/平 `51/52/9`。

## `moe_knapsack` 按预算：raw 加权 − random

| 数据集 | 25% | 50% | 75% |
| --- | ---: | ---: | ---: |
| Epilepsy | +0.0338 | +0.0266 | +0.0133 |
| BasicMotions | +0.0375 | +0.0125 | -0.0000 |
| NATOPS | +0.0259 | -0.0148 | +0.0093 |
| JapaneseVowels | -0.0207 | +0.1203 | +0.0090 |
| Handwriting | +0.0000 | +0.0069 | +0.0022 |
| ERing | +0.0028 | +0.0056 | +0.0074 |
| Libras | +0.0167 | +0.0097 | +0.0083 |
| RacketSports | -0.0148 | -0.0099 | -0.0362 |
| FingerMovements | +0.0633 | -0.0433 | -0.0633 |

## 加噪声背包

加噪声臂对照同 seed 的 cosine `seeds/` random。

| 算法 | 数据集 | n | random | knapsack 等权 | knapsack raw 加权 | raw − random |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| moe_knapsack_noise | Epilepsy | 9 | 0.9477 | 0.9517 | 0.9734 | +0.0258 |
| moe_knapsack_noise | Handwriting | 9 | 0.5327 | 0.5293 | 0.5318 | -0.0009 |
| moe_knapsack_noise_s0p25 | Epilepsy | 9 | 0.9477 | 0.9533 | 0.9750 | +0.0274 |
| moe_knapsack_noise_s0p25 | Handwriting | 9 | 0.5327 | 0.5375 | 0.5367 | +0.0041 |

## leak 对照

leak 是把原始通道均值/标准差直接拼进线性探针，不经过打分器。

| 数据集 | random leak − random | knapsack leak − knapsack 等权 | knapsack raw − knapsack 等权 |
| --- | ---: | ---: | ---: |
| Epilepsy | +0.0185 | +0.0145 | +0.0242 |
| BasicMotions | +0.0292 | +0.0167 | +0.0437 |
| NATOPS | +0.0074 | +0.0080 | +0.0265 |
| JapaneseVowels | +0.1030 | +0.0957 | +0.0311 |
| Handwriting | -0.0042 | -0.0059 | +0.0017 |
| ERing | +0.0034 | +0.0049 | +0.0009 |
| Libras | -0.0056 | -0.0097 | -0.0005 |
| RacketSports | +0.0154 | +0.0121 | -0.0219 |
| FingerMovements | +0.0178 | +0.0211 | -0.0289 |

## 结论

未加权时，112 臂上 knapsack 与 random 平均几乎持平。加权后 knapsack 平均高出 random `+0.0092`。

Epilepsy 上加权后的背包 Acc `0.9710` 高于 random `0.9465`，也高于把原始统计拼进 random 探针的 `0.9650`。
BasicMotions 上加权后背包 `0.9812` 高于 random `0.9646`，但 random leak 到 `0.9937`。
JapaneseVowels 上加权后背包高于 random，直接拼接原始统计的 Acc 更高。
Libras 上背包本来就高于 random，加权几乎没有再抬 Acc。
RacketSports、FingerMovements 加权后低于 random。

rising 三 seed 队列此前暂停，只对照已经落盘的 random。
