# Demo5 联邦无前向 Shapelet 剪枝实验

- 更新：2026-12-21T15:08:02+00:00
- 状态：DONE
- 进度：arms 50/50；stages 155（fail=0）
- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。
- 剪枝：目标实际参数剪枝率 `p=0.5`，`c_i=D*L_i`，`min_slots_per_scale=3`，预算模式 `closest`。
- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。
- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。
- 实时状态：`result/demo5_federated_pruning/status.jsonl`。

## 1. 精度对比

数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。

| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |
|---|---|---|---|---|---|---|
| Epilepsy | fedavg | fed_hybrid_sax_mag | load_balanced | 0.5411/0.6184/0.8406 | 0.5290/0.5700/0.7923 | -1.21pp/-4.84pp/-4.83pp |
| Epilepsy | fedavg | fed_sax_freq | load_balanced | 0.5411/0.6184/0.8406 | 0.5121/0.5604/0.8213 | -2.90pp/-5.80pp/-1.93pp |
| Epilepsy | fedavg | fed_sax_freq_local | load_balanced | 0.5411/0.6184/0.8406 | 0.5773/0.6184/0.8406 | +3.62pp/+0.00pp/+0.00pp |
| Epilepsy | fedavg | fed_sax_ig | load_balanced | 0.5411/0.6184/0.8406 | 0.5676/0.6111/0.8575 | +2.65pp/-0.73pp/+1.69pp |
| Epilepsy | fedavg | param_magnitude | load_balanced | 0.5411/0.6184/0.8406 | 0.4903/0.5797/0.8237 | -5.08pp/-3.87pp/-1.69pp |
| Epilepsy | fedu2 | fed_hybrid_sax_mag | load_balanced | 0.5435/0.6353/0.8527 | 0.5338/0.5700/0.7826 | -0.97pp/-6.53pp/-7.01pp |
| Epilepsy | fedu2 | fed_sax_freq | load_balanced | 0.5435/0.6353/0.8527 | 0.5314/0.5773/0.8309 | -1.21pp/-5.80pp/-2.18pp |
| Epilepsy | fedu2 | fed_sax_freq_local | load_balanced | 0.5435/0.6353/0.8527 | 0.5966/0.6063/0.8502 | +5.31pp/-2.90pp/-0.25pp |
| Epilepsy | fedu2 | fed_sax_ig | load_balanced | 0.5435/0.6353/0.8527 | 0.5700/0.6159/0.8575 | +2.65pp/-1.94pp/+0.48pp |
| Epilepsy | fedu2 | param_magnitude | load_balanced | 0.5435/0.6353/0.8527 | 0.4783/0.5845/0.8213 | -6.52pp/-5.08pp/-3.14pp |
| UWaveGestureLibrary | fedavg | fed_hybrid_sax_mag | load_balanced | 0.2375/0.5854/0.8792 | 0.1750/0.4688/0.8698 | -6.25pp/-11.66pp/-0.94pp |
| UWaveGestureLibrary | fedavg | fed_sax_freq | load_balanced | 0.2375/0.5854/0.8792 | 0.1500/0.4562/0.8583 | -8.75pp/-12.92pp/-2.09pp |
| UWaveGestureLibrary | fedavg | fed_sax_freq_local | load_balanced | 0.2375/0.5854/0.8792 | 0.1490/0.4500/0.8719 | -8.85pp/-13.54pp/-0.73pp |
| UWaveGestureLibrary | fedavg | fed_sax_ig | load_balanced | 0.2375/0.5854/0.8792 | 0.1792/0.4875/0.8771 | -5.83pp/-9.79pp/-0.21pp |
| UWaveGestureLibrary | fedavg | param_magnitude | load_balanced | 0.2375/0.5854/0.8792 | 0.2052/0.4854/0.8656 | -3.23pp/-10.00pp/-1.36pp |
| UWaveGestureLibrary | fedu2 | fed_hybrid_sax_mag | load_balanced | 0.2344/0.5938/0.8719 | 0.1542/0.4740/0.8510 | -8.02pp/-11.98pp/-2.09pp |
| UWaveGestureLibrary | fedu2 | fed_sax_freq | load_balanced | 0.2344/0.5938/0.8719 | 0.1573/0.4740/0.8562 | -7.71pp/-11.98pp/-1.57pp |
| UWaveGestureLibrary | fedu2 | fed_sax_freq_local | load_balanced | 0.2344/0.5938/0.8719 | 0.1500/0.4719/0.8760 | -8.44pp/-12.19pp/+0.41pp |
| UWaveGestureLibrary | fedu2 | fed_sax_ig | load_balanced | 0.2344/0.5938/0.8719 | 0.1667/0.4865/0.8750 | -6.77pp/-10.73pp/+0.31pp |
| UWaveGestureLibrary | fedu2 | param_magnitude | load_balanced | 0.2344/0.5938/0.8719 | 0.2021/0.4865/0.8698 | -3.23pp/-10.73pp/-0.21pp |
| SelfRegulationSCP1 | fedavg | fed_hybrid_sax_mag | load_balanced | 0.5631/0.7418/0.7850 | 0.4903/0.6780/0.6883 | -7.28pp/-6.38pp/-9.67pp |
| SelfRegulationSCP1 | fedavg | fed_sax_freq | load_balanced | 0.5631/0.7418/0.7850 | 0.4812/0.6940/0.7008 | -8.19pp/-4.78pp/-8.42pp |
| SelfRegulationSCP1 | fedavg | fed_sax_freq_local | load_balanced | 0.5631/0.7418/0.7850 | 0.4983/0.7235/0.7463 | -6.48pp/-1.83pp/-3.87pp |
| SelfRegulationSCP1 | fedavg | fed_sax_ig | load_balanced | 0.5631/0.7418/0.7850 | 0.4767/0.7088/0.7019 | -8.64pp/-3.30pp/-8.31pp |
| SelfRegulationSCP1 | fedavg | param_magnitude | load_balanced | 0.5631/0.7418/0.7850 | 0.5757/0.7349/0.7736 | +1.26pp/-0.69pp/-1.14pp |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_sax_mag | load_balanced | 0.6462/0.7804/0.8282 | 0.5142/0.7179/0.7486 | -13.20pp/-6.25pp/-7.96pp |
| SelfRegulationSCP1 | fedu2 | fed_sax_freq | load_balanced | 0.6462/0.7804/0.8282 | 0.4824/0.7167/0.7497 | -16.38pp/-6.37pp/-7.85pp |
| SelfRegulationSCP1 | fedu2 | fed_sax_freq_local | load_balanced | 0.6462/0.7804/0.8282 | 0.5176/0.7270/0.7793 | -12.86pp/-5.34pp/-4.89pp |
| SelfRegulationSCP1 | fedu2 | fed_sax_ig | load_balanced | 0.6462/0.7804/0.8282 | 0.4801/0.6974/0.7383 | -16.61pp/-8.30pp/-8.99pp |
| SelfRegulationSCP1 | fedu2 | param_magnitude | load_balanced | 0.6462/0.7804/0.8282 | 0.6064/0.7634/0.7861 | -3.98pp/-1.70pp/-4.21pp |
| LSST | fedavg | fed_hybrid_sax_mag | load_balanced | 0.2424/0.3443/0.5400 | 0.2432/0.3364/0.5173 | +0.08pp/-0.79pp/-2.27pp |
| LSST | fedavg | fed_sax_freq | load_balanced | 0.2424/0.3443/0.5400 | 0.2499/0.3404/0.5311 | +0.75pp/-0.39pp/-0.89pp |
| LSST | fedavg | fed_sax_freq_local | load_balanced | 0.2424/0.3443/0.5400 | 0.2453/0.3433/0.5280 | +0.29pp/-0.10pp/-1.20pp |
| LSST | fedavg | fed_sax_ig | load_balanced | 0.2424/0.3443/0.5400 | 0.2549/0.3485/0.5342 | +1.25pp/+0.42pp/-0.58pp |
| LSST | fedavg | param_magnitude | load_balanced | 0.2424/0.3443/0.5400 | 0.2420/0.3398/0.5310 | -0.04pp/-0.45pp/-0.90pp |
| LSST | fedu2 | fed_hybrid_sax_mag | load_balanced | 0.2486/0.3501/0.5342 | 0.2517/0.3497/0.5270 | +0.31pp/-0.04pp/-0.72pp |
| LSST | fedu2 | fed_sax_freq | load_balanced | 0.2486/0.3501/0.5342 | 0.2660/0.3390/0.5258 | +1.74pp/-1.11pp/-0.84pp |
| LSST | fedu2 | fed_sax_freq_local | load_balanced | 0.2486/0.3501/0.5342 | 0.2471/0.3355/0.5272 | -0.15pp/-1.46pp/-0.70pp |
| LSST | fedu2 | fed_sax_ig | load_balanced | 0.2486/0.3501/0.5342 | 0.2641/0.3621/0.5345 | +1.55pp/+1.20pp/+0.03pp |
| LSST | fedu2 | param_magnitude | load_balanced | 0.2486/0.3501/0.5342 | 0.2513/0.3477/0.5265 | +0.27pp/-0.24pp/-0.77pp |
| HAR | fedavg | fed_hybrid_sax_mag | load_balanced | 0.8066/0.8878/0.9382 | 0.7512/0.8714/0.9279 | -5.54pp/-1.64pp/-1.03pp |
| HAR | fedavg | fed_sax_freq | load_balanced | 0.8066/0.8878/0.9382 | 0.7400/0.8657/0.9268 | -6.66pp/-2.21pp/-1.14pp |
| HAR | fedavg | fed_sax_freq_local | load_balanced | 0.8066/0.8878/0.9382 | 0.7613/0.8730/0.9240 | -4.53pp/-1.48pp/-1.42pp |
| HAR | fedavg | fed_sax_ig | load_balanced | 0.8066/0.8878/0.9382 | 0.7792/0.8735/0.9294 | -2.74pp/-1.43pp/-0.88pp |
| HAR | fedavg | param_magnitude | load_balanced | 0.8066/0.8878/0.9382 | 0.7854/0.8654/0.9246 | -2.12pp/-2.24pp/-1.36pp |
| HAR | fedu2 | fed_hybrid_sax_mag | load_balanced | 0.8118/0.8864/0.9345 | 0.7980/0.8715/0.9218 | -1.38pp/-1.49pp/-1.27pp |
| HAR | fedu2 | fed_sax_freq | load_balanced | 0.8118/0.8864/0.9345 | 0.7798/0.8677/0.9201 | -3.20pp/-1.87pp/-1.44pp |
| HAR | fedu2 | fed_sax_freq_local | load_balanced | 0.8118/0.8864/0.9345 | 0.7802/0.8682/0.9189 | -3.16pp/-1.82pp/-1.56pp |
| HAR | fedu2 | fed_sax_ig | load_balanced | 0.8118/0.8864/0.9345 | 0.7785/0.8747/0.9216 | -3.33pp/-1.17pp/-1.29pp |
| HAR | fedu2 | param_magnitude | load_balanced | 0.8118/0.8864/0.9345 | 0.7652/0.8692/0.9172 | -4.66pp/-1.72pp/-1.73pp |

## 2. 结构预算与全局负载

| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| Epilepsy | fedavg | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedavg | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| Epilepsy | fedu2 | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.109–0.146 | 0.0210 | 0.0008 |
| UWaveGestureLibrary | fedavg | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedavg | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| UWaveGestureLibrary | fedu2 | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.111–0.143 | 0.0183 | 0.0006 |
| SelfRegulationSCP1 | fedavg | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedavg | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_hybrid_sax_mag | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_sax_freq | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_sax_freq_local | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | fed_sax_ig | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| SelfRegulationSCP1 | fedu2 | param_magnitude | load_balanced | 172/320 | 0.5000 | 0.0 | 47/49/52 | 0.112–0.143 | 0.0177 | 0.0005 |
| LSST | fedavg | fed_hybrid_sax_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 45/45/49 | 0.095–0.136 | 0.0303 | 0.0012 |
| LSST | fedavg | fed_sax_freq | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_sax_freq_local | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | fed_sax_ig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedavg | param_magnitude | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_hybrid_sax_mag | load_balanced | 181/320 | 0.5000 | 0.0 | 45/45/49 | 0.095–0.136 | 0.0303 | 0.0012 |
| LSST | fedu2 | fed_sax_freq | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_sax_freq_local | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | fed_sax_ig | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| LSST | fedu2 | param_magnitude | load_balanced | 181/320 | 0.5000 | 0.0 | 46/44/49 | 0.095–0.137 | 0.0300 | 0.0012 |
| HAR | fedavg | fed_hybrid_sax_mag | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_sax_freq | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_sax_freq_local | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | fed_sax_ig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedavg | param_magnitude | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_hybrid_sax_mag | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_freq | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_freq_local | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | fed_sax_ig | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |
| HAR | fedu2 | param_magnitude | load_balanced | 176/320 | 0.5000 | 0.0 | 48/46/50 | 0.105–0.130 | 0.0200 | 0.0005 |

## 3. 每尺度负载明细（最新完成臂）

当前展示：`HAR/fedu2/param_magnitude/load_balanced`。括号顺序为 `EU/CO/CC`。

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

- 状态流水：`result/demo5_federated_pruning/status.jsonl`
- 汇总 JSON：`result/demo5_federated_pruning/summary.json`
- 联邦 bank：`result/demo5_federated_pruning/federated_banks`
- 评分 JSON：`result/demo5_federated_pruning/scores`
- 剪枝计划：`result/demo5_federated_pruning/plans`
- 日志与权重：`result/demo5_federated_pruning/logs`、`result/demo5_federated_pruning/checkpoints`
