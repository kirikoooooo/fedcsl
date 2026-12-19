# FedCSL vs FedU2 @ 200 rounds

Updated: 2026-12-18T16:35:21+08:00
Protocol: 200r, α=0.1, seed=42; Acc=linear probe 1%/5%/100%.
FedU2: `configFedU2` wd=0 momentum=0；FedCSL: `configACF` JointCL+ScaleCL (KD/ACF off), wd=1e-4 momentum=0.9。LSST K=50，其余 K=10。

| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---|---:|---:|---:|---:|---:|
| Epilepsy | fedu2 | 0.5145 | 0.5749 | 0.7754 | 0.8623 | 463.0 |
| Epilepsy | fedcsl | 0.5000 | 0.5604 | 0.8792 | 0.8623 | 481.3 |
| | | | | | | |
| UWaveGestureLibrary | fedu2 | 0.6625 | 0.6625 | 0.8500 | 0.9000 | 536.5 |
| UWaveGestureLibrary | fedcsl | 0.6271 | 0.6271 | 0.8792 | 0.8781 | 620.6 |
| | | | | | | |
| SelfRegulationSCP1 | fedu2 | 0.5950 | 0.7873 | 0.8248 | 0.8123 | 2250.0 |
| SelfRegulationSCP1 | fedcsl | 0.5119 | 0.7144 | 0.7611 | 0.7918 | 2045.0 |
| | | | | | | |
| LSST | fedu2 | 0.1955 | 0.2801 | 0.5400 | 0.5835 | 6178.2 |
| LSST | fedcsl | — | — | — | — | — |
| | | | | | | |

Acc100% = linear probe only；SVM 另列，不得混用。
