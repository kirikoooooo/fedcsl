# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:25:07+00:00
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
| SelfRegulationSCP1 | fedavg | fed_fuse_freq_mig | load_balanced | 0.5631/0.7418/0.7850 | 0.5210/0.7224/0.7429 | -4.21pp/-1.94pp/-4.21pp |
| SelfRegulationSCP1 | fedavg | fed_hybrid_channel_cig_mag | load_balanced | 0.5631/0.7418/0.7850 | 0.5119/0.7076/0.7691 | -5.12pp/-3.42pp/-1.59pp |
| SelfRegulationSCP1 | fedavg | fed_hybrid_channel_mig_mag | load_balanced | 0.5631/0.7418/0.7850 | 0.5438/0.6803/0.7668 | -1.93pp/-6.15pp/-1.82pp |
| SelfRegulationSCP1 | fedavg | fed_hybrid_mig_mag | load_balanced | 0.5631/0.7418/0.7850 | 0.4744/0.6610/0.7372 | -8.87pp/-8.08pp/-4.78pp |
| SelfRegulationSCP1 | fedavg | fed_hybrid_mig_mag07 | load_balanced | 0.5631/0.7418/0.7850 | 0.5165/0.7053/0.7634 | -4.66pp/-3.65pp/-2.16pp |
| SelfRegulationSCP1 | fedavg | fed_sax_channel_mig_peak | load_balanced | 0.5631/0.7418/0.7850 | 0.5165/0.6837/0.7702 | -4.66pp/-5.81pp/-1.48pp |
| SelfRegulationSCP1 | fedu2 | fed_fuse_freq_mig | load_balanced | 0.6462/0.7804/0.8282 | 0.5506/0.7338/0.8077 | -9.56pp/-4.66pp/-2.05pp |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_channel_cig_mag | load_balanced | 0.6462/0.7804/0.8282 | 0.6325/0.7327/0.8203 | -1.37pp/-4.77pp/-0.79pp |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_channel_mig_mag | load_balanced | 0.6462/0.7804/0.8282 | 0.5836/0.7315/0.8100 | -6.26pp/-4.89pp/-1.82pp |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_mig_mag | load_balanced | 0.6462/0.7804/0.8282 | 0.5324/0.7167/0.8043 | -11.38pp/-6.37pp/-2.39pp |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_mig_mag07 | load_balanced | 0.6462/0.7804/0.8282 | 0.5927/0.7520/0.7929 | -5.35pp/-2.84pp/-3.53pp |
| SelfRegulationSCP1 | fedu2 | fed_sax_channel_mig_peak | load_balanced | 0.6462/0.7804/0.8282 | 0.5939/0.7292/0.8134 | -5.23pp/-5.12pp/-1.48pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| SelfRegulationSCP1 | fedavg | fed_fuse_freq_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_hybrid_channel_cig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_hybrid_channel_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_hybrid_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_hybrid_mig_mag07 | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_sax_channel_mig_peak | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_fuse_freq_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_channel_cig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_channel_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_mig_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_mig_mag07 | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_sax_channel_mig_peak | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`SelfRegulationSCP1/fedu2/fed_sax_channel_mig_peak/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 89 | 38 | 0/1/1 | 0.1250 | 0.1119 | 11520302.4000 |
| 178 | 23 | 5/6/6 | 0.1250 | 0.1208 | 12439850.4000 |
| 268 | 18 | 7/7/8 | 0.1250 | 0.1237 | 12744043.2000 |
| 357 | 16 | 8/8/8 | 0.1250 | 0.1235 | 12723480.0000 |
| 447 | 16 | 8/8/8 | 0.1250 | 0.1289 | 13275900.0000 |
| 536 | 16 | 8/8/8 | 0.1250 | 0.1240 | 12770736.0000 |
| 626 | 18 | 7/7/8 | 0.1250 | 0.1245 | 12825237.6000 |
| 716 | 27 | 4/4/5 | 0.1250 | 0.1427 | 14696186.4000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/fuse_v1_scp1/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/fuse_v1_scp1/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/fuse_v1_scp1/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/fuse_v1_scp1/scores`
- 剪枝计划：`result/demo5_federated_pruning/fuse_v1_scp1/plans`
- 日志与权重：`result/demo5_federated_pruning/fuse_v1_scp1/logs`、`result/demo5_federated_pruning/fuse_v1_scp1/checkpoints`
