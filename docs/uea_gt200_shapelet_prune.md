# UEA n_train>200 完整 Shapelet Knapsack 剪枝实验

- 更新时间：2026-12-20T20:20:02+00:00
- 状态：RUNNING
- 当前阶段：MotorImagery / fedu2 / full_train
- 进度：arms 11/26；stages 88/208
- 预计运行：21.22h（1273.2 min；不含 Demo5 等待与冒烟）
- 协议：K=10，α=0.1，seed=42，batch=32（显存受限数据集使用既有安全批大小与梯度检查点）；20r 全量后直接剪枝评估，不做 5r 恢复或 25r 续训。
- 对照训练侧：`wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；JointCL/JointKD/ScaleCL/ScaleKD/ACF 及其权重全部关闭/清零。
- 剪枝：完整 Shapelet 全局 Knapsack，目标成本剪枝率 p=0.5，`cost=D*L`，`min_slots_per_scale=3`，预算模式 `closest`，重要性 `std`；标量对照删除数严格等于 Knapsack 计划 `actual_deleted_cost`，槽位保持不变。
- 下游：冻结 encoder + 线性头，FT 1%/5%/100%，3 seeds，val_split=0.2，max_epoch=200。
- 数据集规则：从 UEA 规格表选择 `n_train > 200` 且未纳入当前 Demo5 剪枝协议的数据集；按 `n_train` 升序串行执行。`SelfRegulationSCP1`、`LSST` 已在 Demo5 中完成，故排除。
- 实时进度：`tail -f result/uea_gt200_shapelet_prune/status.jsonl`；队列日志见 `task_logs/uea_gt200_shapelet_prune_20261220/queue.log`。

## 数据集顺序

| # | Dataset | Train | Test | C | T | Classes |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Heartbeat | 204 | 205 | 61 | 405 | 2 |
| 2 | EthanolConcentration | 261 | 263 | 3 | 1751 | 4 |
| 3 | PEMS-SF | 267 | 173 | 963 | 144 | 7 |
| 4 | JapaneseVowels | 270 | 370 | 12 | var | 9 |
| 5 | ArticularyWordRecognition | 275 | 300 | 9 | 144 | 25 |
| 6 | MotorImagery | 278 | 100 | 64 | 3000 | 2 |
| 7 | FingerMovements | 316 | 100 | 28 | 50 | 2 |
| 8 | CharacterTrajectories | 1422 | 1436 | 3 | var | 20 |
| 9 | PhonemeSpectra | 3315 | 3353 | 11 | 217 | 39 |
| 10 | FaceDetection | 5890 | 3524 | 144 | 62 | 2 |
| 11 | SpokenArabicDigits | 6599 | 2199 | 13 | var | 10 |
| 12 | PenDigits | 7494 | 3498 | 2 | 8 | 10 |
| 13 | InsectWingbeat | 25000 | 25000 | 200 | var | 10 |

## 1. 精度对比

每格顺序均为 `FT 1% /5% /100%`。`Full@20` 为剪枝源模型；`Knapsack@20` 为完整 Shapelet 剪枝后的直接结果；`Magnitude`、`Random` 为与 Knapsack 同删除标量数、但保留全部槽位的标量参数剪枝对照。

| Dataset | Backbone | Full@20 | Knapsack@20 | Magnitude@20 | Random@20 | ΔKnapsack | ΔMagnitude | ΔRandom |
|---|---|---|---|---|---|---|---|---|
| Heartbeat | fedavg | 0.4797/0.5707/0.7008 | 0.5171/0.5431/0.6341 | 0.4862/0.5480/0.6520 | 0.5024/0.5610/0.6358 | +3.74pp/-2.76pp/-6.67pp | +0.65pp/-2.27pp/-4.88pp | +2.27pp/-0.97pp/-6.50pp |
| Heartbeat | fedu2 | 0.4602/0.5577/0.6569 | 0.5154/0.5545/0.6130 | 0.4846/0.5577/0.6520 | 0.5073/0.5707/0.6114 | +5.52pp/-0.32pp/-4.39pp | +2.44pp/+0.00pp/-0.49pp | +4.71pp/+1.30pp/-4.55pp |
| EthanolConcentration | fedavg | 0.2484/0.2788/0.2586 | 0.2471/0.2573/0.2700 | 0.2497/0.2649/0.2662 | 0.2484/0.2586/0.3270 | -0.13pp/-2.15pp/+1.14pp | +0.13pp/-1.39pp/+0.76pp | +0.00pp/-2.02pp/+6.84pp |
| EthanolConcentration | fedu2 | 0.2471/0.2636/0.2738 | 0.2446/0.2636/0.2459 | 0.2269/0.2662/0.2662 | 0.2446/0.2611/0.2991 | -0.25pp/+0.00pp/-2.79pp | -2.02pp/+0.26pp/-0.76pp | -0.25pp/-0.25pp/+2.53pp |
| PEMS-SF | fedavg | 0.4220/0.4721/0.7514 | 0.4239/0.5202/0.6358 | 0.4663/0.5241/0.7129 | 0.4412/0.4913/0.7823 | +0.19pp/+4.81pp/-11.56pp | +4.43pp/+5.20pp/-3.85pp | +1.92pp/+1.92pp/+3.09pp |
| PEMS-SF | fedu2 | 0.3988/0.4855/0.7611 | 0.4297/0.4971/0.6416 | 0.4682/0.5241/0.7129 | 0.4355/0.5029/0.7881 | +3.09pp/+1.16pp/-11.95pp | +6.94pp/+3.86pp/-4.82pp | +3.67pp/+1.74pp/+2.70pp |
| JapaneseVowels | fedavg | 0.3685/0.6559/0.8694 | 0.3495/0.5703/0.8252 | 0.2784/0.4937/0.8144 | 0.3703/0.5982/0.8739 | -1.90pp/-8.56pp/-4.42pp | -9.01pp/-16.22pp/-5.50pp | +0.18pp/-5.77pp/+0.45pp |
| JapaneseVowels | fedu2 | 0.3577/0.6432/0.8748 | 0.3171/0.5405/0.8072 | 0.3216/0.4874/0.8018 | 0.3694/0.5991/0.8748 | -4.06pp/-10.27pp/-6.76pp | -3.61pp/-15.58pp/-7.30pp | +1.17pp/-4.41pp/+0.00pp |
| ArticularyWordRecognition | fedavg | 0.1211/0.4756/0.9789 | 0.1078/0.4211/0.9633 | 0.0933/0.3378/0.9400 | 0.1211/0.4544/0.9778 | -1.33pp/-5.45pp/-1.56pp | -2.78pp/-13.78pp/-3.89pp | +0.00pp/-2.12pp/-0.11pp |
| ArticularyWordRecognition | fedu2 | 0.1111/0.4811/0.9744 | 0.1300/0.4222/0.9589 | 0.0900/0.3589/0.9622 | 0.1178/0.4567/0.9778 | +1.89pp/-5.89pp/-1.55pp | -2.11pp/-12.22pp/-1.22pp | +0.67pp/-2.44pp/+0.34pp |
| MotorImagery | fedavg | 0.5300/0.4967/0.5767 | 0.5267/0.4500/0.5300 | 0.5100/0.4667/0.5600 | 0.5367/0.5067/0.5633 | -0.33pp/-4.67pp/-4.67pp | -2.00pp/-3.00pp/-1.67pp | +0.67pp/+1.00pp/-1.34pp |
| MotorImagery | fedu2 | — | — | — | — | — | — | — |
| FingerMovements | fedavg | — | — | — | — | — | — | — |
| FingerMovements | fedu2 | — | — | — | — | — | — | — |
| CharacterTrajectories | fedavg | — | — | — | — | — | — | — |
| CharacterTrajectories | fedu2 | — | — | — | — | — | — | — |
| PhonemeSpectra | fedavg | — | — | — | — | — | — | — |
| PhonemeSpectra | fedu2 | — | — | — | — | — | — | — |
| FaceDetection | fedavg | — | — | — | — | — | — | — |
| FaceDetection | fedu2 | — | — | — | — | — | — | — |
| SpokenArabicDigits | fedavg | — | — | — | — | — | — | — |
| SpokenArabicDigits | fedu2 | — | — | — | — | — | — | — |
| PenDigits | fedavg | — | — | — | — | — | — | — |
| PenDigits | fedu2 | — | — | — | — | — | — | — |
| InsectWingbeat | fedavg | — | — | — | — | — | — | — |
| InsectWingbeat | fedu2 | — | — | — | — | — | — | — |

## 2. 结构预算

| Dataset | Backbone | Original slots | Knapsack slots | Target cost prune | Actual cost prune | Budget error | Deleted scalars | Scalar retained slots |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Heartbeat | fedavg | 320 | 169 | 0.50 | 0.5000 | 0.0000 | 1772660 | 320/320 |
| Heartbeat | fedu2 | 320 | 170 | 0.50 | 0.5000 | 0.0000 | 1772660 | 320/320 |
| EthanolConcentration | fedavg | 320 | 170 | 0.50 | 0.5000 | 0.0000 | 366540 | 320/320 |
| EthanolConcentration | fedu2 | 320 | 170 | 0.50 | 0.5000 | 0.0000 | 366540 | 320/320 |
| PEMS-SF | fedavg | 320 | 165 | 0.50 | 0.5000 | 0.0000 | 9880380 | 320/320 |
| PEMS-SF | fedu2 | 320 | 163 | 0.50 | 0.5000 | 0.0000 | 9880380 | 320/320 |
| JapaneseVowels | fedavg | 320 | 183 | 0.50 | 0.5000 | 0.0000 | 21360 | 320/320 |
| JapaneseVowels | fedu2 | 320 | 182 | 0.50 | 0.5000 | 0.0000 | 21360 | 320/320 |
| ArticularyWordRecognition | fedavg | 320 | 176 | 0.50 | 0.5000 | 0.0000 | 92340 | 320/320 |
| ArticularyWordRecognition | fedu2 | 320 | 177 | 0.50 | 0.5000 | 0.0000 | 92340 | 320/320 |
| MotorImagery | fedavg | 320 | 193 | 0.50 | 0.5000 | 0.0000 | 12939520 | 320/320 |
| MotorImagery | fedu2 | — | — | 0.50 | — | — | — | — |
| FingerMovements | fedavg | — | — | 0.50 | — | — | — | — |
| FingerMovements | fedu2 | — | — | 0.50 | — | — | — | — |
| CharacterTrajectories | fedavg | — | — | 0.50 | — | — | — | — |
| CharacterTrajectories | fedu2 | — | — | 0.50 | — | — | — | — |
| PhonemeSpectra | fedavg | — | — | 0.50 | — | — | — | — |
| PhonemeSpectra | fedu2 | — | — | 0.50 | — | — | — | — |
| FaceDetection | fedavg | — | — | 0.50 | — | — | — | — |
| FaceDetection | fedu2 | — | — | 0.50 | — | — | — | — |
| SpokenArabicDigits | fedavg | — | — | 0.50 | — | — | — | — |
| SpokenArabicDigits | fedu2 | — | — | 0.50 | — | — | — | — |
| PenDigits | fedavg | — | — | 0.50 | — | — | — | — |
| PenDigits | fedu2 | — | — | 0.50 | — | — | — | — |
| InsectWingbeat | fedavg | — | — | 0.50 | — | — | — | — |
| InsectWingbeat | fedu2 | — | — | 0.50 | — | — | — | — |
