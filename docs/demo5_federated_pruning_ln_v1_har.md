# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:39:12+00:00
- 状态：DONE
- 进度：arms 6/6；stages 19（fail=0）
- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。
- 剪枝：目标实际参数剪枝率 `p=0.5`，`c_i=D*L_i`，`min_slots_per_scale=3`，预算模式 `closest`。
- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。
- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。
- 实时状态：`result/demo5_federated_pruning/status.jsonl`。

## 1. 精度对比

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。

| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| HAR | fedavg | fed_hybrid_channel_mig_ln | load_balanced | 0.8066/0.8878/0.9382 | 0.7542/0.8784/0.9343 | -5.24pp/-0.94pp/-0.39pp |
| HAR | fedavg | fed_hybrid_mig_ln | load_balanced | 0.8066/0.8878/0.9382 | 0.7833/0.8720/0.9265 | -2.33pp/-1.58pp/-1.17pp |
| HAR | fedavg | ln_affine | load_balanced | 0.8066/0.8878/0.9382 | 0.7671/0.8749/0.9275 | -3.95pp/-1.29pp/-1.07pp |
| HAR | fedu2 | fed_hybrid_channel_mig_ln | load_balanced | 0.8118/0.8864/0.9345 | 0.7964/0.8696/0.9285 | -1.54pp/-1.68pp/-0.60pp |
| HAR | fedu2 | fed_hybrid_mig_ln | load_balanced | 0.8118/0.8864/0.9345 | 0.7760/0.8761/0.9268 | -3.58pp/-1.03pp/-0.77pp |
| HAR | fedu2 | ln_affine | load_balanced | 0.8118/0.8864/0.9345 | 0.7927/0.8765/0.9241 | -1.91pp/-0.99pp/-1.04pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| HAR | fedavg | fed_hybrid_channel_mig_ln | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_hybrid_mig_ln | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | ln_affine | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_hybrid_channel_mig_ln | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_hybrid_mig_ln | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | ln_affine | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`HAR/fedu2/ln_affine/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 12 | 39 | 1/0/0 | 0.1250 | 0.1050 | 338644.8000 |
| 24 | 25 | 4/5/6 | 0.1250 | 0.1252 | 403704.0000 |
| 37 | 19 | 7/7/7 | 0.1250 | 0.1245 | 401331.6000 |
| 50 | 17 | 8/7/8 | 0.1250 | 0.1279 | 412380.0000 |
| 63 | 16 | 8/8/8 | 0.1250 | 0.1277 | 411642.0000 |
| 76 | 17 | 8/7/8 | 0.1250 | 0.1304 | 420523.2000 |
| 89 | 19 | 7/7/7 | 0.1250 | 0.1302 | 419724.0000 |
| 102 | 24 | 5/5/6 | 0.1250 | 0.1291 | 416404.8000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/ln_v1_har/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/ln_v1_har/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/ln_v1_har/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/ln_v1_har/scores`
- 剪枝计划：`result/demo5_federated_pruning/ln_v1_har/plans`
- 日志与权重：`result/demo5_federated_pruning/ln_v1_har/logs`、`result/demo5_federated_pruning/ln_v1_har/checkpoints`
