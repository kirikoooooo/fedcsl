# Demo 5 数据集：幅度 / 随机参数量剪枝对比完整 Shapelet Knapsack

- 更新：2026-12-20T16:42:17+00:00
- 状态：RUNNING
- 进度：arms 20/20；stages 40/40
- 协议：K=10，α=0.1，seed=42，batch=32；剪枝后直接评估，不做恢复训练；训练侧 `wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。
- 标量剪枝口径：**不选择槽位、不删除完整 Shapelet**。幅度/随机均直接作用在完整 Shapelet 模板权重张量的标量参数点上（每个槽 `D × L` 个标量；不含 cross-correlation bias），总槽位始终保留 `320/320`。
- 预算对齐：每个数据集的标量删除数严格设为参考 Knapsack 计划的 `actual_deleted_cost`，因而标量剪枝率与参考计划的成本剪枝率完全一致；报告的是实际删除标量数而非槽位数。
- 幅度：全局绝对值最小的 Shapelet 标量点；随机：固定 `seed=42` 均匀随机抽取同数量标量点。
- 参考结果：`Full@20` 和完整 Shapelet Knapsack 的 `Pruned@20` 直接复用 `result/demo5_shapelet_knapsack`，不重跑 20 轮全量训练。
- 下游探针：冻结 encoder + 线性头，FT `0.01,0.05,1.0`，`ft_seeds=3`，`val_split=0.2`，`max_epoch=200`。
- 实时查看：`tail -f result/demo5_scalar_prune_compare/status.jsonl`；本文件每阶段完成后自动更新。

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 是剪枝源模型；三列 `Pruned@20` 都是剪枝后直接评估，不做恢复训练。

| Dataset | Backbone | Full@20 | Knapsack Pruned@20 | Magnitude Pruned@20 | Random Pruned@20 |
|---|---|---|---|---|---|
| Epilepsy | fedavg | 0.5411/0.6184/0.8406 | 0.4734/0.5652/0.7802 | 0.4275/0.5072/0.8164 | 0.5314/0.5942/0.8116 |
| Epilepsy | fedu2 | 0.5435/0.6353/0.8527 | 0.4855/0.5652/0.7729 | 0.4928/0.5435/0.8309 | 0.5338/0.5918/0.8116 |
| UWaveGestureLibrary | fedavg | 0.2375/0.5854/0.8792 | 0.2104/0.3958/0.7729 | 0.1719/0.3906/0.8521 | 0.2146/0.5531/0.8656 |
| UWaveGestureLibrary | fedu2 | 0.2344/0.5938/0.8719 | 0.1604/0.4333/0.7865 | 0.1417/0.4115/0.8417 | 0.2094/0.5563/0.8677 |
| SelfRegulationSCP1 | fedavg | 0.5631/0.7418/0.7850 | 0.4983/0.6633/0.7998 | 0.4869/0.7372/0.8168 | 0.5882/0.7053/0.7827 |
| SelfRegulationSCP1 | fedu2 | 0.6462/0.7804/0.8282 | 0.5757/0.7053/0.8498 | 0.5290/0.7304/0.8043 | 0.6155/0.7304/0.7952 |
| LSST | fedavg | 0.2424/0.3443/0.5400 | 0.2499/0.3539/0.5311 | 0.2115/0.3275/0.5045 | 0.2429/0.3305/0.5257 |
| LSST | fedu2 | 0.2486/0.3501/0.5342 | 0.2572/0.3575/0.5465 | 0.2486/0.3240/0.5024 | 0.2403/0.3633/0.5299 |
| HAR | fedavg | 0.8066/0.8878/0.9382 | 0.7931/0.8800/0.9332 | 0.7693/0.8639/0.9161 | 0.8266/0.9006/0.9403 |
| HAR | fedu2 | 0.8118/0.8864/0.9345 | 0.7711/0.8763/0.9294 | 0.7808/0.8725/0.9182 | 0.8096/0.8893/0.9376 |

## 2. 结构预算对照

| Dataset | Backbone | Shapelet scalar total | Ref Knapsack deleted cost | Magnitude deleted | Random deleted | Scalar prune rate | Ref retained slots | Scalar retained slots | Scalar slot prune |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy | fedavg | 87960 | 43980 | 43980 | 43980 | 0.5000 | 184/320 | 320/320 | 0.0000 |
| Epilepsy | fedu2 | 87960 | 43980 | 43980 | 43980 | 0.5000 | 184/320 | 320/320 | 0.0000 |
| UWaveGestureLibrary | fedavg | 135480 | 67740 | 67740 | 67740 | 0.5000 | 169/320 | 320/320 | 0.0000 |
| UWaveGestureLibrary | fedu2 | 135480 | 67740 | 67740 | 67740 | 0.5000 | 168/320 | 320/320 | 0.0000 |
| SelfRegulationSCP1 | fedavg | 772080 | 386040 | 386040 | 386040 | 0.5000 | 169/320 | 320/320 | 0.0000 |
| SelfRegulationSCP1 | fedu2 | 772080 | 386040 | 386040 | 386040 | 0.5000 | 168/320 | 320/320 | 0.0000 |
| LSST | fedavg | 29040 | 14520 | 14520 | 14520 | 0.5000 | 190/320 | 320/320 | 0.0000 |
| LSST | fedu2 | 29040 | 14520 | 14520 | 14520 | 0.5000 | 190/320 | 320/320 | 0.0000 |
| HAR | fedavg | 163080 | 81540 | 81540 | 81540 | 0.5000 | 187/320 | 320/320 | 0.0000 |
| HAR | fedu2 | 163080 | 81540 | 81540 | 81540 | 0.5000 | 189/320 | 320/320 | 0.0000 |

## 3. 待完成阶段

- 无，全部阶段已完成。

## 4. 产物与实时进度

- 状态流水：`result/demo5_scalar_prune_compare/status.jsonl`
- 汇总 JSON：`result/demo5_scalar_prune_compare/summary.json`
- 标量掩码与元数据：`result/demo5_scalar_prune_compare/masks`（含每尺度/每分支标量统计）
- 日志：`result/demo5_scalar_prune_compare/logs`
- Checkpoints：`result/demo5_scalar_prune_compare/checkpoints`
- 参考队列：`result/demo5_shapelet_knapsack`
