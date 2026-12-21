# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:24:05+00:00
- 状态：DONE
- 进度：arms 12/12；stages 37（fail=0）
- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。
- 剪枝：目标实际参数剪枝率 `p=0.5`，`c_i=D*L_i`，`min_slots_per_scale=3`，预算模式 `closest`。
- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。
- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。
- 实时状态：`result/demo5_federated_pruning/status.jsonl`。

## 1. 精度对比

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。

| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| UWaveGestureLibrary | fedavg | fed_fuse_freq_cig | load_balanced | 0.2375/0.5854/0.8792 | 0.1885/0.4990/0.8802 | -4.90pp/-8.64pp/+0.10pp |
| UWaveGestureLibrary | fedavg | fed_fuse_freq_mig | load_balanced | 0.2375/0.5854/0.8792 | 0.2104/0.4875/0.8708 | -2.71pp/-9.79pp/-0.84pp |
| UWaveGestureLibrary | fedavg | fed_hybrid_channel_cig_mag | load_balanced | 0.2375/0.5854/0.8792 | 0.1885/0.5104/0.8917 | -4.90pp/-7.50pp/+1.25pp |
| UWaveGestureLibrary | fedavg | fed_hybrid_channel_mig_mag | load_balanced | 0.2375/0.5854/0.8792 | 0.1375/0.4615/0.8802 | -10.00pp/-12.39pp/+0.10pp |
| UWaveGestureLibrary | fedavg | fed_hybrid_cig_mag07 | load_balanced | 0.2375/0.5854/0.8792 | 0.2302/0.5146/0.8792 | -0.73pp/-7.08pp/+0.00pp |
| UWaveGestureLibrary | fedavg | fed_sax_channel_cig_peak | load_balanced | 0.2375/0.5854/0.8792 | 0.2156/0.5052/0.8812 | -2.19pp/-8.02pp/+0.20pp |
| UWaveGestureLibrary | fedu2 | fed_fuse_freq_cig | load_balanced | 0.2344/0.5938/0.8719 | 0.2208/0.5292/0.8635 | -1.36pp/-6.46pp/-0.84pp |
| UWaveGestureLibrary | fedu2 | fed_fuse_freq_mig | load_balanced | 0.2344/0.5938/0.8719 | 0.1760/0.5010/0.8698 | -5.84pp/-9.28pp/-0.21pp |
| UWaveGestureLibrary | fedu2 | fed_hybrid_channel_cig_mag | load_balanced | 0.2344/0.5938/0.8719 | 0.1729/0.5010/0.8708 | -6.15pp/-9.28pp/-0.11pp |
| UWaveGestureLibrary | fedu2 | fed_hybrid_channel_mig_mag | load_balanced | 0.2344/0.5938/0.8719 | 0.1604/0.4813/0.8812 | -7.40pp/-11.25pp/+0.93pp |
| UWaveGestureLibrary | fedu2 | fed_hybrid_cig_mag07 | load_balanced | 0.2344/0.5938/0.8719 | 0.2229/0.5260/0.8781 | -1.15pp/-6.78pp/+0.62pp |
| UWaveGestureLibrary | fedu2 | fed_sax_channel_cig_peak | load_balanced | 0.2344/0.5938/0.8719 | 0.2344/0.5146/0.8708 | +0.00pp/-7.92pp/-0.11pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| UWaveGestureLibrary | fedavg | fed_fuse_freq_cig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_fuse_freq_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_hybrid_channel_cig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_hybrid_channel_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_hybrid_cig_mag07 | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_sax_channel_cig_peak | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_fuse_freq_cig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_fuse_freq_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_hybrid_channel_cig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_hybrid_channel_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_hybrid_cig_mag07 | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_sax_channel_cig_peak | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`UWaveGestureLibrary/fedu2/fed_sax_channel_cig_peak/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 31 | 38 | 0/1/1 | 0.1250 | 0.1109 | 707683.5000 |
| 62 | 23 | 5/6/6 | 0.1250 | 0.1200 | 765352.8000 |
| 94 | 18 | 7/7/8 | 0.1250 | 0.1236 | 788810.4000 |
| 125 | 16 | 8/8/8 | 0.1250 | 0.1235 | 787875.0000 |
| 157 | 16 | 8/8/8 | 0.1250 | 0.1291 | 823779.0000 |
| 188 | 16 | 8/8/8 | 0.1250 | 0.1245 | 794112.0000 |
| 220 | 18 | 7/7/8 | 0.1250 | 0.1251 | 798336.0000 |
| 252 | 27 | 4/4/5 | 0.1250 | 0.1433 | 914457.6000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/fuse_v1_uw/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/fuse_v1_uw/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/fuse_v1_uw/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/fuse_v1_uw/scores`
- 剪枝计划：`result/demo5_federated_pruning/fuse_v1_uw/plans`
- 日志与权重：`result/demo5_federated_pruning/fuse_v1_uw/logs`、`result/demo5_federated_pruning/fuse_v1_uw/checkpoints`
