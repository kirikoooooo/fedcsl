# Shapelet 冗余度分析（已保存权重 + 数据特征，离线）

指标 1（权重级）：槽模板通道展平两两 cosine。
指标 2（功能级）：槽 min-distance 特征在训练样本上的两两相关（>0.9 视为功能重复）。

| Dataset | Method | 权重cos平均 | 权重>0.9% | 特征\|r\|平均 | 特征r>0.9% | 特征r>0.8% | 特征novelty | novelty<0.1% | ckpt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| UWaveGestureLibrary | fedavg | 0.003 | 0.0% | 0.163 | 0.5% | 1.0% | 0.300 | 30.3% | 2026-12-20-23velo_step_UWave_fedavg_r20_UWav |
| UWaveGestureLibrary | fedu2 | 0.002 | 0.0% | 0.176 | 0.5% | 1.1% | 0.253 | 30.3% | 2026-12-20-18aggbal_UWaveGestureLibrary_fedu |

| SelfRegulationSCP1 | fedavg | 0.005 | 0.0% | 0.156 | 0.9% | 1.3% | 0.294 | 35.0% | 2026-12-20-18aggbal_SelfRegulationSCP1_fedav |
| SelfRegulationSCP1 | fedu2 | 0.005 | 0.0% | 0.158 | 0.9% | 1.3% | 0.298 | 33.8% | 2026-12-20-18aggbal_SelfRegulationSCP1_fedu2 |

| Epilepsy | fedavg | -0.000 | 0.0% | 0.113 | 0.0% | 0.0% | 0.529 | 0.0% | 2026-12-20-18aggbal_Epilepsy_fedavg_Epilepsy |
| Epilepsy | fedu2 | -0.000 | 0.0% | 0.112 | 0.0% | 0.0% | 0.531 | 0.0% | 2026-12-20-18aggbal_Epilepsy_fedu2_eua_Epile |

| LSST | fedavg | -0.001 | 0.0% | 0.153 | 0.0% | 0.5% | 0.431 | 5.6% | 2026-12-20-18aggbal_LSST_fedavg_LSST_model_f |
| LSST | fedu2 | -0.000 | 0.0% | 0.153 | 0.0% | 0.5% | 0.432 | 5.6% | 2026-12-20-18aggbal_LSST_fedu2_eua_LSST_mode |

| HandMovementDirection | fedavg | 0.001 | 0.0% | 0.104 | 0.5% | 1.2% | 0.479 | 23.4% | 2026-12-18-19cmp20x_HandMovementDirection_fe |
| HandMovementDirection | fedu2 | 0.000 | 0.0% | 0.093 | 0.0% | 0.0% | 0.570 | 0.0% | 2026-12-19-20align6_time_HandMovementDirecti |

