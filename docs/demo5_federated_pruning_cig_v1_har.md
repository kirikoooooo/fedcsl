# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:34:58+00:00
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
| HAR | fedavg | fed_sax_channel_cig | load_balanced | 0.8066/0.8878/0.9382 | 0.7557/0.8724/0.9274 | -5.09pp/-1.54pp/-1.08pp |
| HAR | fedavg | fed_sax_cig | load_balanced | 0.8066/0.8878/0.9382 | 0.7758/0.8741/0.9266 | -3.08pp/-1.37pp/-1.16pp |
| HAR | fedavg | fed_sax_cig_local | load_balanced | 0.8066/0.8878/0.9382 | 0.7582/0.8692/0.9290 | -4.84pp/-1.86pp/-0.92pp |
| HAR | fedu2 | fed_sax_channel_cig | load_balanced | 0.8118/0.8864/0.9345 | 0.7911/0.8728/0.9205 | -2.07pp/-1.36pp/-1.40pp |
| HAR | fedu2 | fed_sax_cig | load_balanced | 0.8118/0.8864/0.9345 | 0.7863/0.8699/0.9210 | -2.55pp/-1.65pp/-1.35pp |
| HAR | fedu2 | fed_sax_cig_local | load_balanced | 0.8118/0.8864/0.9345 | 0.7831/0.8681/0.9261 | -2.87pp/-1.83pp/-0.84pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| HAR | fedavg | fed_sax_channel_cig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_sax_cig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_sax_cig_local | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_channel_cig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_cig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_cig_local | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`HAR/fedu2/fed_sax_cig_local/load_balanced`。括号顺序为 `EU/CO/CC`。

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

- 状态流水：`result/demo5_federated_pruning/cig_v1_har/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/cig_v1_har/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/cig_v1_har/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/cig_v1_har/scores`
- 剪枝计划：`result/demo5_federated_pruning/cig_v1_har/plans`
- 日志与权重：`result/demo5_federated_pruning/cig_v1_har/logs`、`result/demo5_federated_pruning/cig_v1_har/checkpoints`
