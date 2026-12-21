# Fed-CSL-FedX 验证（demo 5 数据集）

Updated: 2026-12-21T22:04:01+08:00
协议：官方 CSL 本地损失，K=10，20r×1ep，α=0.1，seed 42，--sync-global-each-round；
FT 1%/5%/100% 线性探针。FedX 臂：β=1.0, γ=1.0, λ_r=0.1（docs/fedx和csl加损失优化.md）。

| Dataset | Arm | FT 1% | FT 5% | FT 100% | Δ FT1 | Δ FT5 | Δ FT100 | wall_s | 来源 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| UWaveGestureLibrary | CSL (官方本地损失) | 0.5948 | 0.5948 | 0.8594 | — | — | — | 49.3 | [log](result/fedx_csl_demo5/logs/fedxcsl_UWaveGestureLibrary_csl_base.log) |
| UWaveGestureLibrary | CSL + FedX 全局蒸馏 | 0.6073 | 0.6073 | 0.8563 | +0.0125 | +0.0125 | -0.0031 | 64.4 | [log](result/fedx_csl_demo5/logs/fedxcsl_UWaveGestureLibrary_csl_fedx.log) |

| SelfRegulationSCP1 | CSL (官方本地损失) | 0.5279 | 0.7474 | 0.7884 | — | — | — | 166.8 | [log](result/fedx_csl_demo5/logs/fedxcsl_SelfRegulationSCP1_csl_base.log) |
| SelfRegulationSCP1 | CSL + FedX 全局蒸馏 | 0.5973 | 0.7747 | 0.8225 | +0.0694 | +0.0273 | +0.0341 | 249.9 | [log](result/fedx_csl_demo5/logs/fedxcsl_SelfRegulationSCP1_csl_fedx.log) |

| Epilepsy | CSL (官方本地损失) | 0.5242 | 0.5725 | 0.7802 | — | — | — | 48.3 | [log](result/fedx_csl_demo5/logs/fedxcsl_Epilepsy_csl_base.log) |
| Epilepsy | CSL + FedX 全局蒸馏 | 0.5411 | 0.5797 | 0.8140 | +0.0169 | +0.0072 | +0.0338 | 60.1 | [log](result/fedx_csl_demo5/logs/fedxcsl_Epilepsy_csl_fedx.log) |

| LSST | CSL (官方本地损失) | 0.1910 | 0.2843 | 0.5372 | — | — | — | 215.2 | [log](result/fedx_csl_demo5/logs/fedxcsl_LSST_csl_base.log) |
| LSST | CSL + FedX 全局蒸馏 | 0.1967 | 0.2886 | 0.5414 | +0.0057 | +0.0043 | +0.0042 | 288.7 | [log](result/fedx_csl_demo5/logs/fedxcsl_LSST_csl_fedx.log) |

| HandMovementDirection | CSL (官方本地损失) | 0.2703 | 0.2883 | 0.2432 | — | — | — | 71.5 | [log](result/fedx_csl_demo5/logs/fedxcsl_HandMovementDirection_csl_base.log) |
| HandMovementDirection | CSL + FedX 全局蒸馏 | 0.2703 | 0.2838 | 0.2477 | +0.0000 | -0.0045 | +0.0045 | 104.5 | [log](result/fedx_csl_demo5/logs/fedxcsl_HandMovementDirection_csl_fedx.log) |

