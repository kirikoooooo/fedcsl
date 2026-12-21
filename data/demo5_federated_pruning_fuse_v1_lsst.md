# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:38:27+00:00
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
| LSST | fedavg | fed_fuse_channel_ig_cig | load_balanced | 0.2424/0.3443/0.5400 | 0.2568/0.3383/0.5311 | +1.44pp/-0.60pp/-0.89pp |
| LSST | fedavg | fed_fuse_freq_ig | load_balanced | 0.2424/0.3443/0.5400 | 0.2633/0.3455/0.5310 | +2.09pp/+0.12pp/-0.90pp |
| LSST | fedavg | fed_hybrid_channel_ig_mag | load_balanced | 0.2424/0.3443/0.5400 | 0.2580/0.3525/0.5315 | +1.56pp/+0.82pp/-0.85pp |
| LSST | fedavg | fed_hybrid_ig_mag07 | load_balanced | 0.2424/0.3443/0.5400 | 0.2517/0.3458/0.5283 | +0.93pp/+0.15pp/-1.17pp |
| LSST | fedavg | fed_hybrid_mig_mag | load_balanced | 0.2424/0.3443/0.5400 | 0.2476/0.3536/0.5295 | +0.52pp/+0.93pp/-1.05pp |
| LSST | fedavg | fed_sax_mig_peak | load_balanced | 0.2424/0.3443/0.5400 | 0.2443/0.3491/0.5373 | +0.19pp/+0.48pp/-0.27pp |
| LSST | fedu2 | fed_fuse_channel_ig_cig | load_balanced | 0.2486/0.3501/0.5342 | 0.2620/0.3440/0.5220 | +1.34pp/-0.61pp/-1.22pp |
| LSST | fedu2 | fed_fuse_freq_ig | load_balanced | 0.2486/0.3501/0.5342 | 0.2644/0.3264/0.5269 | +1.58pp/-2.37pp/-0.73pp |
| LSST | fedu2 | fed_hybrid_channel_ig_mag | load_balanced | 0.2486/0.3501/0.5342 | 0.2683/0.3452/0.5232 | +1.97pp/-0.49pp/-1.10pp |
| LSST | fedu2 | fed_hybrid_ig_mag07 | load_balanced | 0.2486/0.3501/0.5342 | 0.2529/0.3548/0.5220 | +0.43pp/+0.47pp/-1.22pp |
| LSST | fedu2 | fed_hybrid_mig_mag | load_balanced | 0.2486/0.3501/0.5342 | 0.2597/0.3589/0.5253 | +1.11pp/+0.88pp/-0.89pp |
| LSST | fedu2 | fed_sax_mig_peak | load_balanced | 0.2486/0.3501/0.5342 | 0.2590/0.3570/0.5292 | +1.04pp/+0.69pp/-0.50pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| LSST | fedavg | fed_fuse_channel_ig_cig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_fuse_freq_ig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_hybrid_channel_ig_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_hybrid_ig_mag07 | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_hybrid_mig_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_sax_mig_peak | load_balanced | 181/320 | 0.5000 | 0.0 | 45/45/49 | 0.095–0.136 | 0.0303 | 0.0012 |
| LSST | fedu2 | fed_fuse_channel_ig_cig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_fuse_freq_ig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_channel_ig_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_ig_mag07 | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_mig_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_sax_mig_peak | load_balanced | 181/320 | 0.5000 | 0.0 | 45/45/49 | 0.095–0.136 | 0.0303 | 0.0012 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`LSST/fedu2/fed_sax_mig_peak/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 3 | 40 | 0/0/0 | 0.1250 | 0.0947 | 17013.6000 |
| 6 | 29 | 3/4/4 | 0.1250 | 0.1267 | 22766.4000 |
| 10 | 20 | 6/7/7 | 0.1250 | 0.1271 | 22842.0000 |
| 13 | 17 | 8/7/8 | 0.1250 | 0.1208 | 21715.2000 |
| 17 | 17 | 8/7/8 | 0.1250 | 0.1317 | 23664.0000 |
| 20 | 17 | 8/7/8 | 0.1250 | 0.1317 | 23664.0000 |
| 24 | 18 | 7/7/8 | 0.1250 | 0.1312 | 23587.2000 |
| 28 | 23 | 5/6/6 | 0.1250 | 0.1363 | 24494.4000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/fuse_v1_lsst/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/fuse_v1_lsst/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/fuse_v1_lsst/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/fuse_v1_lsst/scores`
- 剪枝计划：`result/demo5_federated_pruning/fuse_v1_lsst/plans`
- 日志与权重：`result/demo5_federated_pruning/fuse_v1_lsst/logs`、`result/demo5_federated_pruning/fuse_v1_lsst/checkpoints`
