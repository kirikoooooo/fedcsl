# FedBYOL / FedU2 SSL baselines (paper four-dataset dep comparison sets)

Updated: 2026-12-20T16:42:55+08:00
Protocol: 20r, α=0.1, seed=42; SSL baselines wd=0 momentum=0, CL/KD/ACF off; FT 1%/5%/100% linear probe (3 seeds, val_split=0.2, min-samples 50) — same downstream protocol as the dep-kernel experiments.
Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8GB).
Datasets: UWaveGestureLibrary / SelfRegulationSCP1 / Epilepsy / LSST (K=10).

| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | wall_s | status |
|---|---|---:|---:|---:|---:|---|
| UWaveGestureLibrary | fedbyol | 0.2427 | 0.5865 | 0.8542 | 100.5 | ok |
| UWaveGestureLibrary | fedu2 | 0.2354 | 0.5823 | 0.8510 | 102.8 | ok |

| SelfRegulationSCP1 | fedbyol | 0.6121 | 0.7656 | 0.8134 | 229.9 | ok |
| SelfRegulationSCP1 | fedu2 | 0.6621 | 0.7964 | 0.8089 | 243.2 | ok |

| Epilepsy | fedbyol | 0.5097 | 0.5749 | 0.7705 | 69.3 | ok |
| Epilepsy | fedu2 | 0.5097 | 0.5749 | 0.7729 | 64.9 | ok |

| LSST | fedbyol | 0.2032 | 0.2745 | 0.5303 | 512.7 | ok |
| LSST | fedu2 | 0.2048 | 0.2759 | 0.5333 | 542.8 | ok |

