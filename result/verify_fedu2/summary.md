# FedU2 baseline verify (rerun 2026-12-17)

Protocol: `configFedU2`, 20r, α=0.1, seed=42; FT 1%/5%/100% = linear probe.
LSST uses K=50 (scalecl default). UWave/SCP1/Epilepsy K=10.

| Dataset | FT 1% | FT 5% | Acc100% (LP) | SVM (not Acc100) | vs prior FT1 |
|---|---:|---:|---:|---:|---|
| Epilepsy | 0.5097 | 0.5749 | 0.7729 | 0.8623 | match |
| LSST | 0.1987 | 0.2763 | 0.5330 | 0.5738 | n/a (new/K=50) |
| SelfRegulationSCP1 | 0.6166 | 0.7907 | 0.8316 | 0.8259 | match |
| UWaveGestureLibrary | 0.6562 | 0.6562 | 0.8510 | 0.9000 | match |

UWave / SCP1 / Epilepsy FT1% fully reproduced.
Acc100% linear probe is below SVM where both exist — do not mix columns.
