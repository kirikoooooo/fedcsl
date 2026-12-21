# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:39:33+00:00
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
| LSST | fedavg | fed_hybrid_channel_mig_ln | load_balanced | 0.2424/0.3443/0.5400 | 0.2503/0.3410/0.5303 | +0.79pp/-0.33pp/-0.97pp |
| LSST | fedavg | fed_hybrid_mig_ln | load_balanced | 0.2424/0.3443/0.5400 | 0.2539/0.3505/0.5319 | +1.15pp/+0.62pp/-0.81pp |
| LSST | fedavg | ln_affine | load_balanced | 0.2424/0.3443/0.5400 | 0.2537/0.3428/0.5372 | +1.13pp/-0.15pp/-0.28pp |
| LSST | fedu2 | fed_hybrid_channel_mig_ln | load_balanced | 0.2486/0.3501/0.5342 | 0.2620/0.3539/0.5281 | +1.34pp/+0.38pp/-0.61pp |
| LSST | fedu2 | fed_hybrid_mig_ln | load_balanced | 0.2486/0.3501/0.5342 | 0.2714/0.3678/0.5327 | +2.28pp/+1.77pp/-0.15pp |
| LSST | fedu2 | ln_affine | load_balanced | 0.2486/0.3501/0.5342 | 0.2621/0.3437/0.5307 | +1.35pp/-0.64pp/-0.35pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| LSST | fedavg | fed_hybrid_channel_mig_ln | load_balanced | 181/320 | 0.5000 | 0.0 | 45/45/49 | 0.095–0.136 | 0.0303 | 0.0012 |
| LSST | fedavg | fed_hybrid_mig_ln | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | ln_affine | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_channel_mig_ln | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_mig_ln | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | ln_affine | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`LSST/fedu2/ln_affine/load_balanced`。括号顺序为 `EU/CO/CC`。

| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |
|---:|---:|---|---:|---:|---:|
| 3 | 40 | 0/0/0 | 0.1250 | 0.0950 | 17013.6000 |
| 6 | 29 | 3/4/4 | 0.1250 | 0.1271 | 22766.4000 |
| 10 | 20 | 7/6/7 | 0.1250 | 0.1239 | 22194.0000 |
| 13 | 17 | 8/7/8 | 0.1250 | 0.1212 | 21715.2000 |
| 17 | 17 | 8/7/8 | 0.1250 | 0.1321 | 23664.0000 |
| 20 | 17 | 8/7/8 | 0.1250 | 0.1321 | 23664.0000 |
| 24 | 18 | 7/7/8 | 0.1250 | 0.1317 | 23587.2000 |
| 28 | 23 | 5/6/6 | 0.1250 | 0.1368 | 24494.4000 |

## 4. 产物

- 状态流水：`result/demo5_federated_pruning/ln_v1_lsst/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/ln_v1_lsst/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/ln_v1_lsst/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/ln_v1_lsst/scores`
- 剪枝计划：`result/demo5_federated_pruning/ln_v1_lsst/plans`
- 日志与权重：`result/demo5_federated_pruning/ln_v1_lsst/logs`、`result/demo5_federated_pruning/ln_v1_lsst/checkpoints`
