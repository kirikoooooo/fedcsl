# PEMS-SF 均衡 Shapelet 剪枝精度复测

- 更新：2026-12-20T22:13:25+00:00
- 状态：DONE
- 进度：8/8 stages
- 协议：K=10，α=0.1，seed=42，batch=16，初始 20r；训练侧 `wd=0`、`momentum=0`，JointCL/JointKD/ScaleCL/ScaleKD/ACF 全部关闭；纯 FedAvg 开启 `--sync-global-each-round`。
- 剪枝：完整 Shapelet Knapsack，目标成本剪枝率 `p=0.50`，`allocation_mode=balanced_branch`，`min_slots_per_scale=3`，重要性 `std`。
- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。
- 说明：原 PEMS-SF/FedAvg 20r 权重受 reentrant checkpoint 缺陷影响，本次用修复后的 checkpointing 重训；FedU2 预修复阶段未启用 checkpointing，复用其有效 full 权重。
- 实时查看：`tail -f result/uea_gt200_shapelet_prune_balanced/knapsack/status.jsonl`

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`Full@20` 为剪枝源模型；`Pruned@20` 为均衡剪枝后直接评估，不做恢复训练。

| Backbone | Full@20 | Balanced Pruned@20 | ΔPruned−Full |
|---|---|---|---|
| fedu2 | 0.3988/0.4855/0.7611 | 0.3642/0.4798/0.7225 | -3.46pp/-0.57pp/-3.86pp |
| fedavg | 0.4143/0.4759/0.7726 | 0.3796/0.4701/0.7033 | -3.47pp/-0.58pp/-6.93pp |

## 2. 结构预算

| Backbone | Actual cost prune | Budget error | Retained slots | Slot prune | Branch deleted EU/CO/CC |
|---|---:|---:|---:|---:|---|
| fedu2 | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |
| fedavg | 0.5000 | 0 | 160/320 | 0.5000 | 53/54/53 |

## 3. 阶段状态

- `fedu2`：full_train=ok, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok
- `fedavg`：full_train=ok, full_r20_ft=ok, prune=ok, pruned_pre_ft=ok

## 4. 产物

- 状态流水：`result/uea_gt200_shapelet_prune_balanced/knapsack/status.jsonl`
- 汇总：`result/uea_gt200_shapelet_prune_balanced/knapsack/summary.md`
- 剪枝计划：`result/uea_gt200_shapelet_prune_balanced/knapsack/plans/PEMS-SF`
- 权重与日志：`result/uea_gt200_shapelet_prune_balanced/knapsack/checkpoints/PEMS-SF`、`result/uea_gt200_shapelet_prune_balanced/knapsack/logs/PEMS-SF`
