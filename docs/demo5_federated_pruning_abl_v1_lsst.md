# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:41:17+00:00
- 状态：RUNNING
- 进度：arms 0/0；stages 0（fail=0）
- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。
- 剪枝：目标实际参数剪枝率 `p=0.5`，`c_i=D*L_i`，`min_slots_per_scale=3`，预算模式 `closest`。
- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。
- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。
- 实时状态：`result/demo5_federated_pruning/status.jsonl`。

## 1. 精度对比

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。

| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| - | - | - | - | - | - | - |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| - | - | - | - | - | - | - | - | - | - | - |

## 3. 每尺度负载明细（最新完成臂）

- 尚无完成的 prune 阶段。

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/abl_v1_lsst/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/abl_v1_lsst/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/abl_v1_lsst/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/abl_v1_lsst/scores`
- 剪枝计划：`result/demo5_federated_pruning/abl_v1_lsst/plans`
- 日志与权重：`result/demo5_federated_pruning/abl_v1_lsst/logs`、`result/demo5_federated_pruning/abl_v1_lsst/checkpoints`
