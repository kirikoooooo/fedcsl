# Demo 5 数据集完整 Shapelet Knapsack 剪枝实验

- 更新：2026-12-20T16:29:39+00:00
- 状态：RUNNING
- 进度：arms 10/10；stages 40/40
- 协议：K=10，α=0.1，seed=42，batch=32；初始 20r 后剪枝并直接评估，不做剪枝恢复或 25r 续训；控制训练侧 `wd=0`、`momentum=0`；FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。
- 剪枝：目标成本剪枝率 `p=0.50`，`c_i=D*L_i`，完整 Shapelet 不可截断；`min_slots_per_scale=3`，预算模式 `closest`，重要性 `std`。
- 口径提示：**成本剪枝率 ≠ 槽位剪枝率**；下表同时报告实际成本剪枝率、预算误差和保留槽位数。
- 下游探针：冻结 encoder + 线性头，FT `0.01,0.05,1.0`，`ft_seeds=3`，`val_split=0.2`，`max_epoch=200`。
- 实时查看：`tail -f result/demo5_shapelet_knapsack/status.jsonl`；本文件每阶段完成后自动更新。

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 是剪枝源模型；`Pruned@20` 是完整 Shapelet 剪枝后、未做任何恢复训练的直接结果。

| Dataset | Backbone | Full@20 | Pruned@20 | ΔPruned−Full@20 |
|---|---|---|---|---|
| Epilepsy | fedavg | 0.5411/0.6184/0.8406 | 0.4734/0.5652/0.7802 | -6.77pp/-5.32pp/-6.04pp |
| Epilepsy | fedu2 | 0.5435/0.6353/0.8527 | 0.4855/0.5652/0.7729 | -5.80pp/-7.01pp/-7.98pp |
| UWaveGestureLibrary | fedavg | 0.2375/0.5854/0.8792 | 0.2104/0.3958/0.7729 | -2.71pp/-18.96pp/-10.63pp |
| UWaveGestureLibrary | fedu2 | 0.2344/0.5938/0.8719 | 0.1604/0.4333/0.7865 | -7.40pp/-16.05pp/-8.54pp |
| SelfRegulationSCP1 | fedavg | 0.5631/0.7418/0.7850 | 0.4983/0.6633/0.7998 | -6.48pp/-7.85pp/+1.48pp |
| SelfRegulationSCP1 | fedu2 | 0.6462/0.7804/0.8282 | 0.5757/0.7053/0.8498 | -7.05pp/-7.51pp/+2.16pp |
| LSST | fedavg | 0.2424/0.3443/0.5400 | 0.2499/0.3539/0.5311 | +0.75pp/+0.96pp/-0.89pp |
| LSST | fedu2 | 0.2486/0.3501/0.5342 | 0.2572/0.3575/0.5465 | +0.86pp/+0.74pp/+1.23pp |
| HAR | fedavg | 0.8066/0.8878/0.9382 | 0.7931/0.8800/0.9332 | -1.35pp/-0.78pp/-0.50pp |
| HAR | fedu2 | 0.8118/0.8864/0.9345 | 0.7711/0.8763/0.9294 | -4.07pp/-1.01pp/-0.51pp |

## 2. 结构预算

| Dataset | Backbone | Target cost prune | Actual cost prune | Budget error | Retained slots | Slot prune | Feature dim |
|---|---|---:|---:|---:|---:|---:|---:|
| Epilepsy | fedavg | 0.5000 | 0.5000 | 0 | 184/320 | 0.4250 | 184 |
| Epilepsy | fedu2 | 0.5000 | 0.5000 | 0 | 184/320 | 0.4250 | 184 |
| UWaveGestureLibrary | fedavg | 0.5000 | 0.5000 | 0 | 169/320 | 0.4719 | 169 |
| UWaveGestureLibrary | fedu2 | 0.5000 | 0.5000 | 0 | 168/320 | 0.4750 | 168 |
| SelfRegulationSCP1 | fedavg | 0.5000 | 0.5000 | 0 | 169/320 | 0.4719 | 169 |
| SelfRegulationSCP1 | fedu2 | 0.5000 | 0.5000 | 0 | 168/320 | 0.4750 | 168 |
| LSST | fedavg | 0.5000 | 0.5000 | 0 | 190/320 | 0.4062 | 190 |
| LSST | fedu2 | 0.5000 | 0.5000 | 0 | 190/320 | 0.4062 | 190 |
| HAR | fedavg | 0.5000 | 0.5000 | 0 | 187/320 | 0.4156 | 187 |
| HAR | fedu2 | 0.5000 | 0.5000 | 0 | 189/320 | 0.4094 | 189 |

## 3. 待完成阶段

- 无，全部阶段已完成。

## 4. 产物

- 状态流水：`result/demo5_shapelet_knapsack/status.jsonl`
- 汇总 JSON：`result/demo5_shapelet_knapsack/summary.json`
- 剪枝计划与每尺度明细：`result/demo5_shapelet_knapsack/plans`
- 日志：`result/demo5_shapelet_knapsack/logs`
- Checkpoints：`result/demo5_shapelet_knapsack/checkpoints`
