# Demo5 Epilepsy / UWaveGestureLibrary 参数限制剪枝复测

- 更新：2026-12-21T00:38:09+00:00
- 状态：DONE
- 进度：12/12 stages
- 协议：K=10，α=0.1，seed=42，batch=32；复用原 Demo5 20r full checkpoint，重跑 Full@20 FT、`parameter_constrained` 剪枝和剪枝后直接 FT，不做恢复或 25r 续训；训练侧 `wd=0`、`momentum=0`；纯 FedAvg 开启 `--sync-global-each-round`；FedU2 保持标准 SSL 聚合。
- 剪枝：参数限制剪枝（完整 Shapelet Knapsack），目标实际参数剪枝率 `p=0.50`，`c_i=D*L_i`，`allocation_mode=parameter_constrained`，`min_slots_per_scale=3`，`budget_mode=closest`，重要性 `std`。
- 预算口径：第一目标最小化 `|actual_deleted_parameters - target_deleted_parameters|`；无法精确达到目标时如实报告误差；每个尺度内 EU/CO/CC 同时均衡删除数与保留数。
- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。
- 隔离说明：full 权重读取自 `result/demo5_shapelet_knapsack/checkpoints`，本次参数限制剪枝产物写入独立结果目录，不覆盖原 Demo5 输出。
- 实时查看：`tail -f result/demo5_parameter_constrained_ep_uw/knapsack/status.jsonl`

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 为复用 full 权重的重新评估；`参数限制剪枝 Pruned@20` 为剪枝后直接评估，不做恢复训练。

| Dataset | Backbone | Full@20 | 参数限制剪枝 Pruned@20 | ΔPruned−Full |
|---|---|---|---|---|
| Epilepsy | fedavg | 0.5411/0.6184/0.8406 | 0.6208/0.6449/0.8720 | +7.97pp/+2.65pp/+3.14pp |
| Epilepsy | fedu2 | 0.5435/0.6353/0.8527 | 0.6208/0.6522/0.8623 | +7.73pp/+1.69pp/+0.96pp |
| UWaveGestureLibrary | fedavg | 0.2375/0.5854/0.8792 | 0.1958/0.5344/0.8740 | -4.17pp/-5.10pp/-0.52pp |
| UWaveGestureLibrary | fedu2 | 0.2344/0.5938/0.8719 | 0.1833/0.5292/0.8708 | -5.11pp/-6.46pp/-0.11pp |

## 2. 结构预算

| Dataset | Backbone | Total params | Target deleted | Actual deleted | Budget error | Error rate | Exact | Retained slots | Param prune | Slot prune | Branch deleted EU/CO/CC |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| Epilepsy | fedavg | 87960 | 43980.0000 | 43980 | 0.0000 | 0.0000 | yes | 212/320 | 0.5000 | 0.3375 | 32/38/38 |
| Epilepsy | fedu2 | 87960 | 43980.0000 | 43980 | 0.0000 | 0.0000 | yes | 212/320 | 0.5000 | 0.3375 | 32/38/38 |
| UWaveGestureLibrary | fedavg | 135480 | 67740.0000 | 67740 | 0.0000 | 0.0000 | yes | 212/320 | 0.5000 | 0.3375 | 33/36/39 |
| UWaveGestureLibrary | fedu2 | 135480 | 67740.0000 | 67740 | 0.0000 | 0.0000 | yes | 212/320 | 0.5000 | 0.3375 | 33/36/39 |

## 3. 每尺度三分支均衡

括号内顺序均为 `EU/CO/CC`；`del_imb`/`ret_imb` 为该尺度删除数与保留数的三分支极差。

| Dataset | Backbone | Scale L | Original EU/CO/CC | Deleted EU/CO/CC | Retained EU/CO/CC | del_imb | ret_imb |
|---|---|---:|---|---|---|---:|---:|
| Epilepsy | fedavg | 20 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| Epilepsy | fedavg | 40 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| Epilepsy | fedavg | 61 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| Epilepsy | fedavg | 81 | 13/13/14 | 2/3/3 | 11/10/11 | 1 | 1 |
| Epilepsy | fedavg | 102 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| Epilepsy | fedavg | 122 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| Epilepsy | fedavg | 143 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| Epilepsy | fedavg | 164 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| Epilepsy | fedu2 | 20 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| Epilepsy | fedu2 | 40 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| Epilepsy | fedu2 | 61 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| Epilepsy | fedu2 | 81 | 13/13/14 | 2/3/3 | 11/10/11 | 1 | 1 |
| Epilepsy | fedu2 | 102 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| Epilepsy | fedu2 | 122 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| Epilepsy | fedu2 | 143 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| Epilepsy | fedu2 | 164 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| UWaveGestureLibrary | fedavg | 31 | 13/13/14 | 0/0/1 | 13/13/13 | 1 | 0 |
| UWaveGestureLibrary | fedavg | 62 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| UWaveGestureLibrary | fedavg | 94 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| UWaveGestureLibrary | fedavg | 125 | 13/13/14 | 0/0/1 | 13/13/13 | 1 | 0 |
| UWaveGestureLibrary | fedavg | 157 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| UWaveGestureLibrary | fedavg | 188 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| UWaveGestureLibrary | fedavg | 220 | 13/13/14 | 11/12/12 | 2/1/2 | 1 | 1 |
| UWaveGestureLibrary | fedavg | 252 | 13/13/14 | 12/12/13 | 1/1/1 | 1 | 0 |
| UWaveGestureLibrary | fedu2 | 31 | 13/13/14 | 0/0/1 | 13/13/13 | 1 | 0 |
| UWaveGestureLibrary | fedu2 | 62 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| UWaveGestureLibrary | fedu2 | 94 | 13/13/14 | 0/0/0 | 13/13/14 | 0 | 1 |
| UWaveGestureLibrary | fedu2 | 125 | 13/13/14 | 0/0/1 | 13/13/13 | 1 | 0 |
| UWaveGestureLibrary | fedu2 | 157 | 13/13/14 | 10/11/11 | 3/2/3 | 1 | 1 |
| UWaveGestureLibrary | fedu2 | 188 | 13/13/14 | 0/1/1 | 13/12/13 | 1 | 1 |
| UWaveGestureLibrary | fedu2 | 220 | 13/13/14 | 11/12/12 | 2/1/2 | 1 | 1 |
| UWaveGestureLibrary | fedu2 | 252 | 13/13/14 | 12/12/13 | 1/1/1 | 1 | 0 |

## 4. 阶段状态

- `Epilepsy/fedavg`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `Epilepsy/fedu2`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `UWaveGestureLibrary/fedavg`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `UWaveGestureLibrary/fedu2`：full_train=reused, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok

## 5. 产物

- 状态流水：`result/demo5_parameter_constrained_ep_uw/knapsack/status.jsonl`
- 汇总：`result/demo5_parameter_constrained_ep_uw/knapsack/summary.md`
- 剪枝计划：`result/demo5_parameter_constrained_ep_uw/knapsack/plans`
- 权重与日志：`result/demo5_parameter_constrained_ep_uw/knapsack/checkpoints`、`result/demo5_parameter_constrained_ep_uw/knapsack/logs`
