# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T14:31:40+00:00
- 状态：DONE
- 进度：arms 6/6；stages 14（fail=0）
- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。
- 剪枝：目标实际参数剪枝率 `p=0.5`，`c_i=D*L_i`，`min_slots_per_scale=3`，预算模式 `closest`。
- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。
- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。
- 实时状态：`result/demo5_federated_pruning/status.jsonl`。

## 1. 精度对比

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。

| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| Epilepsy | fedavg | fed_sax_ig | load_balanced | 0.5411/0.6184/0.8406 | 0.5676/0.6111/0.8575 | +2.65pp/-0.73pp/+1.69pp |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_branch08 | 0.5411/0.6184/0.8406 | 0.5676/0.6111/0.8575 | +2.65pp/-0.73pp/+1.69pp |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_demand | 0.5411/0.6184/0.8406 | 0.5483/0.6039/0.8382 | +0.72pp/-1.45pp/-0.24pp |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_rate05 | 0.5411/0.6184/0.8406 | 0.4952/0.6039/0.8285 | -4.59pp/-1.45pp/-1.21pp |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_scalehalf | 0.5411/0.6184/0.8406 | 0.4952/0.6039/0.8285 | -4.59pp/-1.45pp/-1.21pp |
| Epilepsy | fedavg | fed_sax_ig | parameter_constrained | 0.5411/0.6184/0.8406 | 0.5386/0.6304/0.8382 | -0.25pp/+1.20pp/-0.24pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| Epilepsy | fedavg | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_branch08 | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_demand | 173/320 | 0.5000 | 0.0 | 48/49/50 | 0.108–0.142 | 0.0355 | 0.0027 |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_rate05 | 160/320 | 0.5000 | 0.0 | 53/51/56 | 0.055–0.158 | 0.0697 | 0.0089 |
| Epilepsy | fedavg | fed_sax_ig | load_balanced_scalehalf | 160/320 | 0.5000 | 0.0 | 53/51/56 | 0.055–0.158 | 0.0697 | 0.0089 |
| Epilepsy | fedavg | fed_sax_ig | parameter_constrained | 215/320 | 0.5000 | 0.0 | 35/34/36 | - | - | - |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`Epilepsy/fedavg/fed_sax_ig/parameter_constrained`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 20 | 40 | 0/0/0 | - | - | - |
| 40 | 40 | 0/0/0 | - | - | - |
| 61 | 40 | 0/0/0 | - | - | - |
| 81 | 40 | 0/0/0 | - | - | - |
| 102 | 17 | 8/7/8 | - | - | - |
| 122 | 31 | 3/3/3 | - | - | - |
| 143 | 4 | 12/12/12 | - | - | - |
| 164 | 3 | 12/12/13 | - | - | - |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/scores`
- 剪枝计划：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/plans`
- 日志与权重：`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/logs`、`result/demo5_federated_pruning/epilepsy_fedavg_alloc_sweep/checkpoints`
