# ScaleCL transfer overview（FT 1%）

- 更新：2026-12-16 21:07:54 +0800
- Δ = plug − baseline；臂：`scale_only` / `joint_scale`
- 分表：`data/scalecl_transfer_<DS>.md`（同步 `docs/`）

## 进度

| Dataset | done (ok) | note |
|---|---:|---|
| RacketSports | 9 | 完整 9/9 |
| Epilepsy | 18 | 完整 9/9 |
| NATOPS | 9 | 完整 9/9 |
| UWaveGestureLibrary | 18 | 完整 9/9 |
| LSST | 9 | 完整 9/9 |
| SelfRegulationSCP1 | 18 | 完整 9/9 |
| HAR | 0 | 未跑 |
| FaceDetection | 0 | 未跑 |

## Δ FT 1%（scale_only / joint_scale）

| Dataset | Method | base FT1% | Δ scale_only | Δ joint_scale |
|---|---|---:|---:|---:|
| RacketSports | fedavg | 0.4254 | -0.0109 | -0.0175 |
| RacketSports | fedprox | 0.4232 | -0.0087 | -0.0307 |
| RacketSports | fedcsl | 0.4254 | -0.0131 | -0.0197 |
| Epilepsy | fedavg | 0.4324 | +0.0483 | +0.0531 |
| Epilepsy | fedprox | 0.4300 | +0.0628 | +0.0748 |
| Epilepsy | fedcsl | 0.4251 | +0.0580 | +0.0821 |
| NATOPS | fedavg | 0.4407 | +0.0223 | +0.0037 |
| NATOPS | fedprox | 0.4389 | -0.0074 | +0.0074 |
| NATOPS | fedcsl | 0.4463 | +0.0148 | -0.0037 |
| UWaveGestureLibrary | fedavg | 0.6250 | +0.0375 | +0.0344 |
| UWaveGestureLibrary | fedprox | 0.6188 | +0.0281 | +0.0343 |
| UWaveGestureLibrary | fedcsl | 0.6375 | +0.0198 | +0.0250 |
| LSST | fedavg | 0.2294 | +0.0084 | +0.0096 |
| LSST | fedprox | 0.2307 | +0.0057 | +0.0050 |
| LSST | fedcsl | 0.2321 | +0.0040 | +0.0053 |
| SelfRegulationSCP1 | fedavg | 0.5324 | +0.0319 | +0.0251 |
| SelfRegulationSCP1 | fedprox | 0.5392 | +0.0228 | -0.0261 |
| SelfRegulationSCP1 | fedcsl | 0.5631 | -0.0102 | +0.0126 |

## Δ SVM（scale_only / joint_scale）

| Dataset | Method | base SVM | Δ scale_only | Δ joint_scale |
|---|---|---:|---:|---:|
| RacketSports | fedavg | 0.8618 | +0.0132 | +0.0000 |
| RacketSports | fedprox | 0.8684 | -0.0066 | +0.0000 |
| RacketSports | fedcsl | 0.8684 | -0.0066 | -0.0066 |
| Epilepsy | fedavg | 0.8406 | +0.0217 | +0.0072 |
| Epilepsy | fedprox | 0.8478 | -0.0072 | -0.0145 |
| Epilepsy | fedcsl | 0.8478 | +0.0000 | +0.0145 |
| NATOPS | fedavg | 0.7889 | -0.0222 | -0.0278 |
| NATOPS | fedprox | 0.8000 | -0.0222 | -0.0222 |
| NATOPS | fedcsl | 0.8000 | -0.0389 | -0.0278 |
| UWaveGestureLibrary | fedavg | 0.8719 | +0.0093 | +0.0031 |
| UWaveGestureLibrary | fedprox | 0.8719 | +0.0000 | +0.0031 |
| UWaveGestureLibrary | fedcsl | 0.8719 | +0.0062 | +0.0093 |
| LSST | fedavg | 0.5608 | +0.0053 | +0.0057 |
| LSST | fedprox | 0.5576 | +0.0130 | +0.0174 |
| LSST | fedcsl | 0.5600 | +0.0061 | +0.0045 |
| SelfRegulationSCP1 | fedavg | 0.7884 | +0.0068 | +0.0171 |
| SelfRegulationSCP1 | fedprox | 0.7952 | -0.0136 | +0.0000 |
| SelfRegulationSCP1 | fedcsl | 0.7884 | +0.0068 | +0.0171 |

## Best arm（按 FT 1% 选型）

每个数据集 × Method：在 `scale_only` 与 `joint_scale` 中按 FT 1% 取优（并列看 FT 5% → SVM）。分表见 `data/scalecl_transfer_<DS>.md` 末节。

| Dataset | Method | Best arm | base FT1% | Best FT1% | ΔFT 1% | Best SVM | ΔSVM |
|---|---|---|---:|---:|---:|---:|---:|
| Epilepsy | fedavg | joint_scale | 0.4324 | 0.4855 | +0.0531 | 0.8478 | +0.0072 |
| Epilepsy | fedprox | joint_scale | 0.4300 | 0.5048 | +0.0748 | 0.8333 | -0.0145 |
| Epilepsy | fedcsl | joint_scale | 0.4251 | 0.5072 | +0.0821 | 0.8623 | +0.0145 |
| Epilepsy | fedbyol | joint_scale | 0.5097 | 0.5145 | +0.0048 | 0.8623 | +0.0072 |
| Epilepsy | fedu2 | scale_only | 0.5097 | 0.5121 | +0.0024 | 0.8623 | +0.0000 |
| Epilepsy | orchestra | scale_only | 0.5121 | 0.5072 | -0.0049 | 0.8623 | +0.0072 |
| LSST | fedavg | joint_scale | 0.2294 | 0.2390 | +0.0096 | 0.5665 | +0.0057 |
| LSST | fedprox | scale_only | 0.2307 | 0.2364 | +0.0057 | 0.5706 | +0.0130 |
| LSST | fedcsl | joint_scale | 0.2321 | 0.2374 | +0.0053 | 0.5645 | +0.0045 |
| NATOPS | fedavg | scale_only | 0.4407 | 0.4630 | +0.0223 | 0.7667 | -0.0222 |
| NATOPS | fedprox | joint_scale | 0.4389 | 0.4463 | +0.0074 | 0.7778 | -0.0222 |
| NATOPS | fedcsl | scale_only | 0.4463 | 0.4611 | +0.0148 | 0.7611 | -0.0389 |
| RacketSports | fedavg | scale_only | 0.4254 | 0.4145 | -0.0109 | 0.8750 | +0.0132 |
| RacketSports | fedprox | scale_only | 0.4232 | 0.4145 | -0.0087 | 0.8618 | -0.0066 |
| RacketSports | fedcsl | scale_only | 0.4254 | 0.4123 | -0.0131 | 0.8618 | -0.0066 |
| SelfRegulationSCP1 | fedavg | joint_scale | 0.5199 | 0.5449 | +0.0250 | 0.8055 | +0.0171 |
| SelfRegulationSCP1 | fedprox | scale_only | 0.5199 | 0.5484 | +0.0285 | 0.7816 | -0.0136 |
| SelfRegulationSCP1 | fedcsl | joint_scale | 0.5449 | 0.5575 | +0.0126 | 0.8055 | +0.0171 |
| SelfRegulationSCP1 | fedbyol | joint_scale | 0.5472 | 0.6052 | +0.0580 | 0.7986 | -0.0137 |
| SelfRegulationSCP1 | fedu2 | joint_scale | 0.6166 | 0.6280 | +0.0114 | 0.8020 | -0.0239 |
| SelfRegulationSCP1 | orchestra | scale_only | 0.6052 | 0.5768 | -0.0284 | 0.8089 | +0.0000 |
| UWaveGestureLibrary | fedavg | scale_only | 0.6250 | 0.6646 | +0.0396 | 0.8688 | -0.0031 |
| UWaveGestureLibrary | fedprox | joint_scale | 0.6083 | 0.6531 | +0.0448 | 0.8750 | -0.0031 |
| UWaveGestureLibrary | fedcsl | joint_scale | 0.6375 | 0.6625 | +0.0250 | 0.8812 | +0.0093 |
| UWaveGestureLibrary | fedbyol | scale_only | 0.6542 | 0.6615 | +0.0073 | 0.9000 | +0.0000 |
| UWaveGestureLibrary | fedu2 | scale_only | 0.6562 | 0.6562 | +0.0000 | 0.9000 | +0.0000 |
| UWaveGestureLibrary | orchestra | joint_scale | 0.6552 | 0.6552 | +0.0000 | 0.8969 | +0.0000 |
