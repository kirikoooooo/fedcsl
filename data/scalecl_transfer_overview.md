# ScaleCL transfer overview（FT 1%）

- 更新：2026-12-18 12:59:06 +0800
- Δ = plug − baseline；臂：`scale_only` / `joint_scale`
- 分表：`data/scalecl_transfer_<DS>.md`（同步 `docs/`）

## 进度

| Dataset | done (ok) | note |
|---|---:|---|
| RacketSports | 9 | 完整 9/9 |
| Epilepsy | 18 | 完整 9/9 |
| NATOPS | 9 | 完整 9/9 |
| UWaveGestureLibrary | 18 | 完整 9/9 |
| LSST | 10 | 完整 9/9 |
| SelfRegulationSCP1 | 18 | 完整 9/9 |
| HAR | 0 | 未跑 |
| FaceDetection | 0 | 未跑 |
| FingerMovements | 14 | 部分 14/18 |
| ArticularyWordRecognition | 9 | 部分 9/18 |
| SelfRegulationSCP2 | 9 | 部分 9/18 |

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
| FingerMovements | fedavg | 0.5267 | +0.0133 | -0.0100 |
| FingerMovements | fedprox | 0.5433 | +0.0000 | -0.0066 |
| FingerMovements | fedcsl | 0.5500 | -0.0133 | -0.0133 |
| FingerMovements | fedbyol | 0.5167 | +0.0100 | +0.0166 |
| FingerMovements | fedu2 | 0.5100 | +0.0167 | — |
| ArticularyWordRecognition | fedavg | 0.1222 | -0.0033 | -0.0044 |
| ArticularyWordRecognition | fedprox | 0.1211 | +0.0011 | +0.0056 |
| ArticularyWordRecognition | fedcsl | 0.1222 | -0.0078 | +0.0022 |
| SelfRegulationSCP2 | fedavg | 0.4926 | -0.0185 | -0.0204 |
| SelfRegulationSCP2 | fedprox | 0.4833 | -0.0037 | +0.0019 |
| SelfRegulationSCP2 | fedcsl | 0.4833 | -0.0018 | +0.0019 |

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
| FingerMovements | fedavg | 0.4900 | +0.0400 | +0.0200 |
| FingerMovements | fedprox | 0.5500 | -0.0300 | -0.0500 |
| FingerMovements | fedcsl | 0.5100 | -0.0100 | +0.0100 |
| FingerMovements | fedbyol | 0.5200 | -0.0300 | -0.0400 |
| FingerMovements | fedu2 | 0.5400 | -0.0300 | — |
| ArticularyWordRecognition | fedavg | 0.9833 | +0.0000 | +0.0000 |
| ArticularyWordRecognition | fedprox | 0.9767 | +0.0066 | +0.0000 |
| ArticularyWordRecognition | fedcsl | 0.9767 | +0.0033 | +0.0033 |
| SelfRegulationSCP2 | fedavg | 0.5056 | -0.0556 | -0.0112 |
| SelfRegulationSCP2 | fedprox | 0.4889 | -0.0445 | -0.0500 |
| SelfRegulationSCP2 | fedcsl | 0.4833 | -0.0389 | -0.0444 |
