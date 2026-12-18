# FedU2 baseline verify (rerun 2026-12-18, no mom/wd)

Protocol: `configFedU2` **wd=0, momentum=0**, 20r, α=0.1, seed=42; FT 1%/5%/100% = linear probe.
LSST uses K=50 (scalecl default). UWave/SCP1/Epilepsy K=10.

| Dataset | FT 1% | FT 5% | Acc100% (LP) | SVM (not Acc100) | vs prior FT1 |
|---|---:|---:|---:|---:|---|
| Epilepsy | 0.5097 | 0.5749 | 0.7729 | 0.8623 | match |
| LSST | 0.1987 | 0.2763 | 0.5330 | 0.5738 | n/a (new/K=50) |
| SelfRegulationSCP1 | 0.6177 | 0.7827 | 0.8373 | 0.8328 | was 0.6166 |
| UWaveGestureLibrary | 0.6562 | 0.6562 | 0.8510 | 0.9000 | match |

对照协议：训练侧禁止 momentum/wd（仅本文 FedCSL 可用）。
vs prior：对比的是 2026-12-17 带 momentum=0.9/wd=1e-4 的旧 FedU2。
Acc100% linear probe is below SVM where both exist — do not mix columns.
