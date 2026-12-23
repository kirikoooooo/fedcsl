# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:31:19+00:00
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
| Epilepsy | fedavg | fed_fuse_channel_cig_mig | load_balanced | 0.5411/0.6184/0.8406 | 0.4783/0.5990/0.8237 | -6.28pp/-1.94pp/-1.69pp |
| Epilepsy | fedavg | fed_fuse_channel_ig_cig | load_balanced | 0.5411/0.6184/0.8406 | 0.5000/0.6014/0.8357 | -4.11pp/-1.70pp/-0.49pp |
| Epilepsy | fedavg | fed_fuse_channel_ig_mig | load_balanced | 0.5411/0.6184/0.8406 | 0.4952/0.6159/0.8309 | -4.59pp/-0.25pp/-0.97pp |
| Epilepsy | fedavg | fed_hybrid_channel_cig_mag_eq | load_balanced | 0.5411/0.6184/0.8406 | 0.5266/0.5845/0.8188 | -1.45pp/-3.39pp/-2.18pp |
| Epilepsy | fedavg | fed_hybrid_channel_ig_mag_eq | load_balanced | 0.5411/0.6184/0.8406 | 0.5242/0.5942/0.8527 | -1.69pp/-2.42pp/+1.21pp |
| Epilepsy | fedavg | fed_hybrid_channel_mig_mag_eq | load_balanced | 0.5411/0.6184/0.8406 | 0.5266/0.5556/0.8285 | -1.45pp/-6.28pp/-1.21pp |
| Epilepsy | fedu2 | fed_fuse_channel_cig_mig | load_balanced | 0.5435/0.6353/0.8527 | 0.4831/0.5918/0.8357 | -6.04pp/-4.35pp/-1.70pp |
| Epilepsy | fedu2 | fed_fuse_channel_ig_cig | load_balanced | 0.5435/0.6353/0.8527 | 0.4879/0.6014/0.8478 | -5.56pp/-3.39pp/-0.49pp |
| Epilepsy | fedu2 | fed_fuse_channel_ig_mig | load_balanced | 0.5435/0.6353/0.8527 | 0.5000/0.6232/0.8261 | -4.35pp/-1.21pp/-2.66pp |
| Epilepsy | fedu2 | fed_hybrid_channel_cig_mag_eq | load_balanced | 0.5435/0.6353/0.8527 | 0.5024/0.5749/0.8019 | -4.11pp/-6.04pp/-5.08pp |
| Epilepsy | fedu2 | fed_hybrid_channel_ig_mag_eq | load_balanced | 0.5435/0.6353/0.8527 | 0.5362/0.5700/0.8599 | -0.73pp/-6.53pp/+0.72pp |
| Epilepsy | fedu2 | fed_hybrid_channel_mig_mag_eq | load_balanced | 0.5435/0.6353/0.8527 | 0.5386/0.5845/0.8237 | -0.49pp/-5.08pp/-2.90pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| Epilepsy | fedavg | fed_fuse_channel_cig_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_fuse_channel_ig_cig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_fuse_channel_ig_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_hybrid_channel_cig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_hybrid_channel_ig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_hybrid_channel_mig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_fuse_channel_cig_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_fuse_channel_ig_cig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_fuse_channel_ig_mig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_hybrid_channel_cig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_hybrid_channel_ig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_hybrid_channel_mig_mag_eq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`Epilepsy/fedu2/fed_hybrid_channel_mig_mag_eq/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 20 | 38 | 0/1/1 | 0.1250 | 0.1094 | 299574.0000 |
| 40 | 23 | 5/6/6 | 0.1250 | 0.1185 | 324648.0000 |
| 61 | 18 | 7/7/8 | 0.1250 | 0.1229 | 336646.8000 |
| 81 | 16 | 8/8/8 | 0.1250 | 0.1230 | 336798.0000 |
| 102 | 16 | 8/8/8 | 0.1250 | 0.1290 | 353430.0000 |
| 122 | 16 | 8/8/8 | 0.1250 | 0.1249 | 342210.0000 |
| 143 | 18 | 7/7/8 | 0.1250 | 0.1263 | 345945.6000 |
| 164 | 27 | 4/4/5 | 0.1250 | 0.1460 | 399848.4000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/ens_v1_ep/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/ens_v1_ep/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/ens_v1_ep/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/ens_v1_ep/scores`
- 剪枝计划：`result/demo5_federated_pruning/ens_v1_ep/plans`
- 日志与权重：`result/demo5_federated_pruning/ens_v1_ep/logs`、`result/demo5_federated_pruning/ens_v1_ep/checkpoints`
