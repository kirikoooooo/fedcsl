# 全数据集稳定轮训练时间（优化后代码 + baseline）

- 更新：2026-12-14 12:30:53 +0800
- 方法：`fedavg` / `spilter_m4` / `fedprox` / `fedcsl` / `fedbyol` / `fedu2` / `orchestra`
- 协议：K=10 / α=0.1 / seed=42 / workers=1 / 6 轮 / 跳过中途 SVM / `FEDCSL_CAPACITY_SLOT_COMPUTE=active`
- 统计：round≥1 的 `timing train=` 均值（秒）；数据集按 proxy 升序，方法按预计速度
- 进度：ok 143 / fail 0 / pending 74（共 217 格）

## 稳定轮 train_mean（s）

| # | dataset | proxy | fedavg | spilter_m4 | fedprox | fedcsl | fedbyol | fedu2 | orchestra |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ERing | 507000 | 1.13 | 1.23 | 2.82 | 2.11 | 1.23 | 1.31 | 2.41 |
| 2 | Libras | 729000 | 1.30 | 1.31 | 3.19 | 2.62 | 1.92 | 2.01 | 2.99 |
| 3 | RacketSports | 815400 | 1.31 | 1.35 | 3.18 | 2.39 | 1.95 | 2.05 | 2.94 |
| 4 | JapaneseVowels | 829440 | 1.44 | 1.38 | 3.67 | 2.61 | 2.46 | 2.73 | 3.65 |
| 5 | PenDigits | 959232 | 18.59 | 33.61 | 62.56 | 37.88 | 28.66 | 30.58 | 32.79 |
| 6 | BasicMotions | 2400000 | 1.22 | 1.24 | 2.97 | 2.12 | 1.56 | 1.71 | 2.53 |
| 7 | Handwriting | 10396800 | 1.34 | 1.38 | 3.40 | 2.29 | 2.04 | 2.17 | 2.95 |
| 8 | NATOPS | 11236320 | 1.44 | 1.51 | 4.07 | 2.43 | 2.49 | 2.67 | 3.55 |
| 9 | AtrialFibrillation | 12288000 | 1.13 | 1.26 | 2.93 | 1.82 | 1.00 | 1.11 | 2.21 |
| 10 | Epilepsy | 17441196 | 1.34 | 1.33 | 3.43 | 2.09 | 1.77 | 1.93 | 2.69 |
| 11 | LSST | 19121184 | 6.18 | 5.84 | 19.53 | 10.26 | 10.09 | 11.13 | 12.50 |
| 12 | FingerMovements | 22120000 | 1.82 | 1.94 | 5.39 | 3.02 | 3.06 | 3.23 | 4.30 |
| 13 | UWaveGestureLibrary | 35721000 | 1.36 | 1.33 | 3.46 | 2.10 | 1.77 | 1.91 | 2.83 |
| 14 | ArticularyWordRecognition | 51321600 | 1.45 | 1.38 | 3.86 | 2.27 | 2.63 | 2.78 | 3.71 |
| 15 | CharacterTrajectories | 76600296 | 4.00 | 3.79 | 12.77 | 6.17 | 7.39 | 7.67 | 9.25 |
| 16 | SpokenArabicDigits | 117442403 | 24.73 | 23.05 | 83.11 | 36.88 | 34.53 | 35.84 | 38.48 |
| 17 | InsectWingbeat | 245000000 | 307.57 | 298.28 | 1051.02 | 518.93 | 518.36 | 534.18 | 551.87 |
| 18 | HandMovementDirection | 256000000 | 1.98 | 1.81 | 5.78 | 3.13 | 3.29 | 3.38 | 4.18 |
| 19 | StandWalkJump | 300000000 | 1.72 | 1.63 | 4.64 | 2.37 | 1.20 | 1.11 | 2.52 |
| 20 | HAR | 867188736 | 19.64 | 20.29 | 22.52 | 34.28 | 30.39 | 31.95 | 34.78 |
| 21 | Cricket | 928460232 | 114.39 | 3.68 | 306.69 | - | - | - | - |
| 22 | SelfRegulationSCP1 | 1290928128 | - | - | - | - | - | - | - |
| 23 | PhonemeSpectra | 1717100385 | - | - | - | - | - | - | - |
| 24 | SelfRegulationSCP2 | 1857945600 | - | - | - | - | - | - | - |
| 25 | Heartbeat | 2041127100 | - | - | - | - | - | - | - |
| 26 | EthanolConcentration | 2400678783 | - | - | - | - | - | - | - |
| 27 | FaceDetection | 3260327040 | - | - | - | - | - | - | - |
| 28 | DuckDuckGeese | 4902525000 | - | - | - | - | - | - | - |
| 29 | PEMS-SF | 5331661056 | - | - | - | - | - | - | - |
| 30 | MotorImagery | 160128000000 | - | - | - | - | - | - | - |
| 31 | EigenWorms | 248389828608 | - | - | - | - | - | - | - |

## 明细（最近完成）

| dataset | method | batch | train_mean±std | client_max | wall | status | source |
|---|---|---:|---:|---:|---:|---|---|
| ERing | fedavg | 32 | 1.13±0.02 | 0.14 | 21.3 | ok | run |
| ERing | spilter_m4 | 32 | 1.23±0.04 | 0.15 | 19.5 | ok | run |
| ERing | fedprox | 32 | 2.82±0.03 | 0.35 | 29.2 | ok | run |
| ERing | fedcsl | 32 | 2.11±0.07 | 0.27 | 32.7 | ok | resume_fedcsl |
| ERing | fedbyol | 32 | 1.23±0.05 | - | 20.5 | ok | run |
| ERing | fedu2 | 32 | 1.31±0.05 | - | 20.9 | ok | run |
| ERing | orchestra | 32 | 2.41±0.34 | - | 26.0 | ok | run |
| Libras | fedavg | 32 | 1.30±0.03 | 0.14 | 20.4 | ok | run |
| Libras | spilter_m4 | 32 | 1.31±0.03 | 0.15 | 20.4 | ok | run |
| Libras | fedprox | 32 | 3.19±0.07 | 0.34 | 31.5 | ok | run |
| Libras | fedcsl | 32 | 2.62±0.12 | 0.30 | 35.1 | ok | resume_fedcsl |
| Libras | fedbyol | 32 | 1.92±0.07 | - | 24.3 | ok | run |
| Libras | fedu2 | 32 | 2.01±0.06 | - | 25.4 | ok | run |
| Libras | orchestra | 32 | 2.99±0.18 | - | 29.1 | ok | run |
| RacketSports | fedavg | 32 | 1.31±0.07 | 0.16 | 20.6 | ok | run |
| RacketSports | spilter_m4 | 32 | 1.35±0.11 | 0.14 | 20.9 | ok | run |
| RacketSports | fedprox | 32 | 3.18±0.10 | 0.36 | 31.3 | ok | run |
| RacketSports | fedcsl | 32 | 2.39±0.03 | 0.27 | 32.8 | ok | resume_fedcsl |
| RacketSports | fedbyol | 32 | 1.95±0.19 | - | 24.3 | ok | run |
| RacketSports | fedu2 | 32 | 2.05±0.14 | - | 26.9 | ok | run |
| RacketSports | orchestra | 32 | 2.94±0.37 | - | 28.9 | ok | run |
| JapaneseVowels | fedavg | 32 | 1.44±0.13 | 0.21 | 22.7 | ok | run |
| JapaneseVowels | spilter_m4 | 32 | 1.38±0.02 | 0.20 | 22.3 | ok | run |
| JapaneseVowels | fedprox | 32 | 3.67±0.16 | 0.61 | 35.3 | ok | run |
| JapaneseVowels | fedcsl | 32 | 2.61±0.10 | 0.41 | 35.0 | ok | resume_fedcsl |
| JapaneseVowels | fedbyol | 32 | 2.46±0.15 | - | 29.0 | ok | run |
| JapaneseVowels | fedu2 | 32 | 2.73±0.17 | - | 30.4 | ok | run |
| JapaneseVowels | orchestra | 32 | 3.65±0.46 | - | 33.9 | ok | run |
| PenDigits | fedavg | 16 | 18.59±0.14 | 4.88 | 150.5 | ok | run |
| PenDigits | spilter_m4 | 16 | 33.61±0.28 | 8.90 | 226.2 | ok | run |
| PenDigits | fedprox | 16 | 62.56±0.35 | 16.64 | 405.6 | ok | run |
| PenDigits | fedcsl | 16 | 37.88±2.30 | 9.98 | 266.3 | ok | resume_fedcsl |
| PenDigits | fedbyol | 16 | 28.66±0.10 | - | 210.9 | ok | run |
| PenDigits | fedu2 | 16 | 30.58±0.11 | - | 222.6 | ok | run |
| PenDigits | orchestra | 16 | 32.79±0.19 | - | 204.7 | ok | run |
| BasicMotions | fedavg | 32 | 1.22±0.02 | 0.14 | 19.5 | ok | run |
| BasicMotions | spilter_m4 | 32 | 1.24±0.04 | 0.13 | 19.4 | ok | run |
| BasicMotions | fedprox | 32 | 2.97±0.02 | 0.34 | 29.8 | ok | run |
| BasicMotions | fedcsl | 32 | 2.12±0.06 | 0.24 | 28.2 | ok | resume_fedcsl |
| BasicMotions | fedbyol | 32 | 1.56±0.06 | - | 21.8 | ok | run |
| BasicMotions | fedu2 | 32 | 1.71±0.11 | - | 23.1 | ok | run |
| BasicMotions | orchestra | 32 | 2.53±0.33 | - | 26.2 | ok | run |
| Handwriting | fedavg | 32 | 1.34±0.10 | 0.15 | 22.9 | ok | run |
| Handwriting | spilter_m4 | 32 | 1.38±0.07 | 0.14 | 22.5 | ok | run |
| Handwriting | fedprox | 32 | 3.40±0.21 | 0.37 | 34.4 | ok | run |
| Handwriting | fedcsl | 32 | 2.29±0.07 | 0.25 | 31.6 | ok | resume_fedcsl |
| Handwriting | fedbyol | 32 | 2.04±0.14 | - | 26.4 | ok | run |
| Handwriting | fedu2 | 32 | 2.17±0.19 | - | 27.5 | ok | run |
| Handwriting | orchestra | 32 | 2.95±0.38 | - | 30.3 | ok | run |
| NATOPS | fedavg | 32 | 1.44±0.03 | 0.26 | 23.1 | ok | run |
| NATOPS | spilter_m4 | 32 | 1.51±0.15 | 0.24 | 23.2 | ok | run |
| NATOPS | fedprox | 32 | 4.07±0.22 | 0.81 | 38.2 | ok | run |
| NATOPS | fedcsl | 32 | 2.43±0.05 | 0.44 | 30.9 | ok | resume_fedcsl |
| NATOPS | fedbyol | 32 | 2.49±0.14 | - | 29.2 | ok | run |
| NATOPS | fedu2 | 32 | 2.67±0.19 | - | 30.1 | ok | run |
| NATOPS | orchestra | 32 | 3.55±0.37 | - | 33.3 | ok | run |
| AtrialFibrillation | fedavg | 32 | 1.13±0.04 | 0.15 | 19.6 | ok | run |
| AtrialFibrillation | spilter_m4 | 32 | 1.26±0.09 | 0.14 | 19.5 | ok | run |
| AtrialFibrillation | fedprox | 32 | 2.93±0.13 | 0.36 | 29.5 | ok | run |
| AtrialFibrillation | fedcsl | 32 | 1.82±0.04 | 0.24 | 25.5 | ok | resume_fedcsl |
| AtrialFibrillation | fedbyol | 32 | 1.00±0.06 | - | 18.6 | ok | run |
| AtrialFibrillation | fedu2 | 32 | 1.11±0.09 | - | 19.2 | ok | run |
| AtrialFibrillation | orchestra | 32 | 2.21±0.41 | - | 24.7 | ok | run |
| Epilepsy | fedavg | 32 | 1.34±0.07 | 0.15 | 21.3 | ok | run |
| Epilepsy | spilter_m4 | 32 | 1.33±0.08 | 0.14 | 21.4 | ok | run |
| Epilepsy | fedprox | 32 | 3.43±0.13 | 0.38 | 33.0 | ok | run |
| Epilepsy | fedcsl | 32 | 2.09±0.03 | 0.23 | 27.7 | ok | resume_fedcsl |
| Epilepsy | fedbyol | 32 | 1.77±0.11 | - | 24.2 | ok | run |
| Epilepsy | fedu2 | 32 | 1.93±0.18 | - | 24.8 | ok | run |
| Epilepsy | orchestra | 32 | 2.69±0.28 | - | 28.3 | ok | run |
| LSST | fedavg | 32 | 6.18±0.25 | 2.24 | 64.1 | ok | run |
| LSST | spilter_m4 | 32 | 5.84±0.09 | 2.12 | 59.2 | ok | run |
| LSST | fedprox | 32 | 19.53±0.12 | 7.36 | 142.1 | ok | run |
| LSST | fedcsl | 32 | 10.26±0.14 | 3.79 | 90.2 | ok | resume_fedcsl |
| LSST | fedbyol | 32 | 10.09±0.33 | - | 91.2 | ok | run |
| LSST | fedu2 | 32 | 11.13±0.55 | - | 93.2 | ok | run |
| LSST | orchestra | 32 | 12.50±0.61 | - | 91.3 | ok | run |
| FingerMovements | fedavg | 32 | 1.82±0.05 | 0.41 | 25.4 | ok | run |
| FingerMovements | spilter_m4 | 32 | 1.94±0.09 | 0.40 | 26.1 | ok | run |
| FingerMovements | fedprox | 32 | 5.39±0.19 | 1.22 | 46.3 | ok | run |
| FingerMovements | fedcsl | 32 | 3.02±0.05 | 0.67 | 34.3 | ok | resume_fedcsl |
| FingerMovements | fedbyol | 32 | 3.06±0.20 | - | 33.3 | ok | run |
| FingerMovements | fedu2 | 32 | 3.23±0.23 | - | 34.3 | ok | run |
| FingerMovements | orchestra | 32 | 4.30±0.38 | - | 37.7 | ok | run |
| UWaveGestureLibrary | fedavg | 32 | 1.36±0.11 | 0.16 | 21.8 | ok | run |
| UWaveGestureLibrary | spilter_m4 | 32 | 1.33±0.09 | 0.14 | 21.6 | ok | run |
| UWaveGestureLibrary | fedprox | 32 | 3.46±0.18 | 0.38 | 34.6 | ok | run |
| UWaveGestureLibrary | fedcsl | 32 | 2.10±0.07 | 0.24 | 28.2 | ok | resume_fedcsl |
| UWaveGestureLibrary | fedbyol | 32 | 1.77±0.11 | - | 25.0 | ok | run |
| UWaveGestureLibrary | fedu2 | 32 | 1.91±0.13 | - | 25.8 | ok | run |
| UWaveGestureLibrary | orchestra | 32 | 2.83±0.40 | - | 29.6 | ok | run |
| ArticularyWordRecognition | fedavg | 32 | 1.45±0.10 | 0.16 | 23.8 | ok | run |
| ArticularyWordRecognition | spilter_m4 | 32 | 1.38±0.05 | 0.14 | 23.5 | ok | run |
| ArticularyWordRecognition | fedprox | 32 | 3.86±0.12 | 0.44 | 37.9 | ok | run |
| ArticularyWordRecognition | fedcsl | 32 | 2.27±0.04 | 0.24 | 30.3 | ok | resume_fedcsl |
| ArticularyWordRecognition | fedbyol | 32 | 2.63±0.10 | - | 30.7 | ok | run |
| ArticularyWordRecognition | fedu2 | 32 | 2.78±0.15 | - | 31.4 | ok | run |
| ArticularyWordRecognition | orchestra | 32 | 3.71±0.35 | - | 34.7 | ok | run |
| CharacterTrajectories | fedavg | 32 | 4.00±0.19 | 0.90 | 42.4 | ok | run |
| CharacterTrajectories | spilter_m4 | 32 | 3.79±0.15 | 0.86 | 40.1 | ok | run |
| CharacterTrajectories | fedprox | 32 | 12.77±0.49 | 3.09 | 92.1 | ok | run |
| CharacterTrajectories | fedcsl | 32 | 6.17±0.24 | 1.41 | 53.8 | ok | resume_fedcsl |
| CharacterTrajectories | fedbyol | 32 | 7.39±0.44 | - | 62.3 | ok | run |
| CharacterTrajectories | fedu2 | 32 | 7.67±0.43 | - | 64.1 | ok | run |
| CharacterTrajectories | orchestra | 32 | 9.25±0.58 | - | 66.5 | ok | run |
| SpokenArabicDigits | fedavg | 32 | 24.73±0.85 | 6.45 | 214.5 | ok | run |
| SpokenArabicDigits | spilter_m4 | 32 | 23.05±1.35 | 6.10 | 196.8 | ok | run |
| SpokenArabicDigits | fedprox | 32 | 83.11±0.96 | 21.67 | 552.2 | ok | run |
| SpokenArabicDigits | fedcsl | 32 | 36.88±1.34 | 9.66 | 273.3 | ok | resume_fedcsl |
| SpokenArabicDigits | fedbyol | 32 | 34.53±0.50 | - | 274.1 | ok | run |
| SpokenArabicDigits | fedu2 | 32 | 35.84±0.59 | - | 282.5 | ok | run |
| SpokenArabicDigits | orchestra | 32 | 38.48±0.67 | - | 269.1 | ok | run |
| InsectWingbeat | fedavg | 8 | 307.57±0.84 | 80.17 | 4071.1 | ok | run |
| InsectWingbeat | spilter_m4 | 8 | 298.28±0.99 | 77.33 | 3720.3 | ok | run |
| InsectWingbeat | fedprox | 8 | 1051.02±5.70 | 273.99 | 8300.7 | ok | run |
| InsectWingbeat | fedcsl | 8 | 518.93±1.31 | 135.13 | 4942.1 | ok | run |
| InsectWingbeat | fedbyol | 8 | 518.36±2.68 | - | 5219.1 | ok | run |
| InsectWingbeat | fedu2 | 8 | 534.18±2.72 | - | 5335.8 | ok | run |
| InsectWingbeat | orchestra | 8 | 551.87±6.77 | - | 4906.0 | ok | run |
| HandMovementDirection | fedavg | 32 | 1.98±0.02 | 0.30 | 25.9 | ok | run |
| HandMovementDirection | spilter_m4 | 32 | 1.81±0.04 | 0.20 | 24.9 | ok | run |
| HandMovementDirection | fedprox | 32 | 5.78±0.07 | 0.91 | 49.4 | ok | run |
| HandMovementDirection | fedcsl | 32 | 3.13±0.03 | 0.47 | 35.3 | ok | run |
| HandMovementDirection | fedbyol | 32 | 3.29±0.04 | - | 37.4 | ok | run |
| HandMovementDirection | fedu2 | 32 | 3.38±0.01 | - | 37.4 | ok | run |
| HandMovementDirection | orchestra | 32 | 4.18±0.18 | - | 38.2 | ok | run |
| StandWalkJump | fedavg | 32 | 1.72±0.05 | 0.27 | 26.0 | ok | run |
| StandWalkJump | spilter_m4 | 32 | 1.63±0.04 | 0.19 | 25.0 | ok | run |
| StandWalkJump | fedprox | 32 | 4.64±0.11 | 0.72 | 42.4 | ok | run |
| StandWalkJump | fedcsl | 32 | 2.37±0.04 | 0.38 | 29.2 | ok | run |
| StandWalkJump | fedbyol | 32 | 1.20±0.02 | - | 23.1 | ok | run |
| StandWalkJump | fedu2 | 32 | 1.11±0.03 | - | 21.3 | ok | run |
| StandWalkJump | orchestra | 32 | 2.52±0.42 | - | 29.1 | ok | run |
| HAR | fedavg | 32 | 19.64±0.48 | 8.02 | 0.0 | ok | har_loss_timing_ablation |
| HAR | spilter_m4 | 32 | 20.29±1.22 | 8.14 | 0.0 | ok | har_loss_timing_ablation |
| HAR | fedprox | 32 | 22.52±0.69 | 9.14 | 0.0 | ok | har_loss_timing_ablation |
| HAR | fedcsl | 32 | 34.28±0.58 | 14.04 | 0.0 | ok | har_loss_timing_ablation |
| HAR | fedbyol | 32 | 30.39±0.54 | - | 0.0 | ok | har_loss_timing_ablation |
| HAR | fedu2 | 32 | 31.95±0.73 | - | 0.0 | ok | har_loss_timing_ablation |
| HAR | orchestra | 32 | 34.78±1.00 | - | 0.0 | ok | har_loss_timing_ablation |
| Cricket | fedavg | 32 | 114.39±20.06 | 46.77 | 695.0 | ok | run |
| Cricket | spilter_m4 | 32 | 3.68±0.44 | 0.27 | 38.9 | ok | run |
| Cricket | fedprox | 32 | 306.69±4.88 | 88.50 | 1819.5 | ok | run |
