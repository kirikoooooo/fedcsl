# FedCSL 聚合方式对比：样本数加权 vs 变化率均衡 vs FedU2-EUA

Updated: 2026-12-20T18:52:06+08:00
协议：configACF (wd=1e-4, mom=0.9) + JointCL+ScaleCL (w_j=1, w_sg=2)，KD/ACF 关，
K=10, 20r, α=0.1, seed=42；FT 1%/5%/100% 线性探针（原分层采样, min-samples 50）。
balance_relative: w_k ∝ 1/‖Δ_k‖（各客户端加权更新范数均衡）。
fedu2_eua: sharpen(样本权重 0.1) + MinNorm 分歧方向求解 + 服务器梯度步 (server_lr=0.1)。
硬件：NVIDIA GeForce RTX 4060 Laptop 8GB。

| Dataset | Arm | FT 1% | FT 5% | Acc100% | Δ FT1 | Δ FT5 | Δ FT100 | wall_s | 来源 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| UWaveGestureLibrary | FedCSL (样本数加权) | 0.6594 | 0.6594 | 0.8677 | — | — | — | 95.4 | [log](result/agg_balance_compare/logs/aggbal_UWaveGestureLibrary_fedavg.log) |
| UWaveGestureLibrary | FedCSL (变化率均衡加权) | 0.6583 | 0.6583 | 0.8708 | -0.0011 | -0.0011 | +0.0031 | 90.0 | [log](result/agg_balance_compare/logs/aggbal_UWaveGestureLibrary_balance_relative.log) |
| UWaveGestureLibrary | FedCSL (FedU2-EUA 聚合) | 0.6594 | 0.6594 | 0.8656 | -0.0011 | -0.0011 | +0.0031 | 73.2 | [log](result/agg_balance_compare/logs/aggbal_UWaveGestureLibrary_fedu2_eua.log) |

| SelfRegulationSCP1 | FedCSL (样本数加权) | 0.5449 | 0.7463 | 0.8009 | — | — | — | 264.9 | [log](result/agg_balance_compare/logs/aggbal_SelfRegulationSCP1_fedavg.log) |
| SelfRegulationSCP1 | FedCSL (变化率均衡加权) | 0.5893 | 0.7406 | 0.7907 | +0.0444 | -0.0057 | -0.0102 | 334.4 | [log](result/agg_balance_compare/logs/aggbal_SelfRegulationSCP1_balance_relative.log) |
| SelfRegulationSCP1 | FedCSL (FedU2-EUA 聚合) | 0.5859 | 0.7520 | 0.7816 | +0.0444 | -0.0057 | -0.0102 | 223.6 | [log](result/agg_balance_compare/logs/aggbal_SelfRegulationSCP1_fedu2_eua.log) |

| Epilepsy | FedCSL (样本数加权) | 0.4952 | 0.5507 | 0.8792 | — | — | — | 90.9 | [log](result/agg_balance_compare/logs/aggbal_Epilepsy_fedavg.log) |
| Epilepsy | FedCSL (变化率均衡加权) | 0.4928 | 0.5386 | 0.8720 | -0.0024 | -0.0121 | -0.0072 | 90.3 | [log](result/agg_balance_compare/logs/aggbal_Epilepsy_balance_relative.log) |
| Epilepsy | FedCSL (FedU2-EUA 聚合) | 0.4783 | 0.5314 | 0.8647 | -0.0024 | -0.0121 | -0.0072 | 72.8 | [log](result/agg_balance_compare/logs/aggbal_Epilepsy_fedu2_eua.log) |

| LSST | FedCSL (样本数加权) | 0.2605 | 0.3756 | 0.5449 | — | — | — | 268.6 | [log](result/agg_balance_compare/logs/aggbal_LSST_fedavg.log) |
| LSST | FedCSL (变化率均衡加权) | 0.2634 | 0.3742 | 0.5496 | +0.0029 | -0.0014 | +0.0047 | 309.2 | [log](result/agg_balance_compare/logs/aggbal_LSST_balance_relative.log) |
| LSST | FedCSL (FedU2-EUA 聚合) | 0.2618 | 0.3647 | 0.5479 | +0.0029 | -0.0014 | +0.0047 | 262.1 | [log](result/agg_balance_compare/logs/aggbal_LSST_fedu2_eua.log) |

