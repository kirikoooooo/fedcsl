# FedCSL vs FedU2 @ 20 rounds (extra datasets)

Updated: 2026-12-18T17:08:57+08:00
Protocol: 20r, α=0.1, seed=42, K=10; Acc=linear probe 1%/5%/100%.
FedU2: `configFedU2` wd=0 momentum=0；FedCSL: `configACF` JointCL+ScaleCL (KD/ACF off), wd=1e-4 momentum=0.9。
Datasets: HandMovementDirection / Heartbeat / SelfRegulationSCP2。

| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | SVM | wall_s |
|---|---|---:|---:|---:|---:|---:|
| HandMovementDirection | fedu2 | 0.2793 | 0.2838 | 0.2928 | 0.3514 | 102.0 |
| HandMovementDirection | fedcsl | 0.3198 | 0.2793 | 0.3649 | 0.3649 | 97.6 |
| | | | | | | |
| Heartbeat | fedu2 | — | — | — | — | — |
| Heartbeat | fedcsl | — | — | — | — | — |
| | | | | | | |
| SelfRegulationSCP2 | fedu2 | — | — | — | — | — |
| SelfRegulationSCP2 | fedcsl | — | — | — | — | — |
| | | | | | | |

Acc100% = linear probe only；SVM 另列，不得混用。
