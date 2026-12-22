# CSL 数据集实验报告索引

由 `CSL/run_dataset_reports.py` 生成，每个数据集一份独立报告：

| 数据集 | 报告 | 状态 |
| --- | --- | --- |
| BasicMotions | [BasicMotions.md](BasicMotions.md) | 完成 |
| Epilepsy | [Epilepsy.md](Epilepsy.md) | 完成 |
| UWaveGestureLibrary | [UWaveGestureLibrary.md](UWaveGestureLibrary.md) | 完成 |
| HandMovementDirection | [HandMovementDirection.md](HandMovementDirection.md) | 完成 |
| LSST | [LSST.md](LSST.md) | 完成 |
| Cricket | [Cricket.md](Cricket.md) | 完成 |
| SelfRegulationSCP1 | [SelfRegulationSCP1.md](SelfRegulationSCP1.md) | 完成 |

## 统一协议

- 客户端数 `K=3`，Dirichlet `α=0.1`，`local_epochs=1`，`rounds=20`，`seed=42`
- 优化器 `SGD(lr=0.01, wd=0, momentum=0)`（纯 FedAvg 协议）
- 评估：冻结 encoder + 线性探针（200 epochs）；表中精度为最终轮测试 Acc
- 算法：`large_scale_first`、`small_scale_first`、`knapsack_loss_dynamic`（τ=0.0）
- 预算：MAST 预估 full 峰值的 0.75 / 0.5 / 0.25（即 75% / 50% / 25%，按 MB 取整）
- 数据集 batch size：

| 数据集 | batch_size |
| --- | ---: |
| BasicMotions | 8 |
| Epilepsy | 32 |
| UWaveGestureLibrary | 32 |
| HandMovementDirection | 32 |
| Cricket | 8 |
| SelfRegulationSCP1 | 16 |
| LSST | 256 |

- 显存：实际=8 样本参考 batch 固定增广单步峰值；预估=MAST 双视图生命周期公式
- 时间：实际时间=每轮所有客户端 `local_train` wall time 和（s/轮）；完整时间=一次 `fedavg_train` 主流程 wall time（s，含 profiling/初始化/评估）
