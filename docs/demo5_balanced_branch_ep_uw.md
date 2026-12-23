# Demo5 Epilepsy / UWaveGestureLibrary 均衡 Shapelet 剪枝复测

- 更新：2026-12-21T00:27:58+00:00
- 状态：DONE
- 进度：12/12 stages
- 协议：K=10，α=0.1，seed=42，batch=32；复用原 Demo5 20r full checkpoint，重跑 Full@20 FT、`balanced_branch` 剪枝和剪枝后直接 FT，不做恢复或 25r 续训；训练侧 `wd=0`、`momentum=0`；纯 FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。
- 剪枝：完整 Shapelet Knapsack，目标成本剪枝率 `p=0.50`，`allocation_mode=balanced_branch`，`min_slots_per_scale=3`，`budget_mode=closest`，重要性 `std`。
- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。
- 隔离说明：full 权重读取自 `result/demo5_shapelet_knapsack/checkpoints`，本次均衡剪枝产物写入独立结果目录，不覆盖原 Demo5 输出。
- 实时查看：`tail -f result/demo5_balanced_branch_ep_uw/knapsack/status.jsonl`

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 为复用 full 权重的重新评估；`Balanced Pruned@20` 为均衡剪枝后直接评估，不做恢复训练。

| Dataset | Backbone | Full@20 | Balanced Pruned@20 | ΔPruned−Full |
|---|---|---|---|---|
| Epilepsy | fedavg | 0.5411/0.6184/0.8406 | 0.5097/0.5749/0.7923 | -3.14pp/-4.35pp/-4.83pp |
| Epilepsy | fedu2 | 0.5435/0.6353/0.8527 | 0.5193/0.5942/0.7874 | -2.42pp/-4.11pp/-6.53pp |
| UWaveGestureLibrary | fedavg | 0.2375/0.5854/0.8792 | 0.2917/0.5875/0.8781 | +5.42pp/+0.21pp/-0.11pp |
| UWaveGestureLibrary | fedu2 | 0.2344/0.5938/0.8719 | 0.2573/0.5698/0.8708 | +2.29pp/-2.40pp/-0.11pp |

## 2. 结构预算

| Dataset | Backbone | Actual cost prune | Budget error | Retained slots | Slot prune | Branch deleted EU/CO/CC |
|---|---|---:|---:|---:|---:|---|
| Epilepsy | fedavg | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |
| Epilepsy | fedu2 | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |
| UWaveGestureLibrary | fedavg | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |
| UWaveGestureLibrary | fedu2 | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |

## 3. 阶段状态

- `Epilepsy/fedavg`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `Epilepsy/fedu2`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `UWaveGestureLibrary/fedavg`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `UWaveGestureLibrary/fedu2`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok

## 4. 产物

- 状态流水：`result/demo5_balanced_branch_ep_uw/knapsack/status.jsonl`
- 汇总：`result/demo5_balanced_branch_ep_uw/knapsack/summary.md`
- 剪枝计划：`result/demo5_balanced_branch_ep_uw/knapsack/plans`
- 权重与日志：`result/demo5_balanced_branch_ep_uw/knapsack/checkpoints`、`result/demo5_balanced_branch_ep_uw/knapsack/logs`
