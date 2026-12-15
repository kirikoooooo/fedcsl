# Controllable covariate shift for FedAvg + SSL

Updated: 2026-12-08T10:31:22+00:00

Labels are IID in pure covariate-shift cells. The client-level transform
is never applied to the test set. Downstream evaluation is a fixed linear
probe on the transformed training clients, so clean training data are not
leaked into the probe.

| Dataset | Cell | Scheme | Label | Cov alpha | Participation | Seed | R | E | Acc | Label NMI | Bin NMI |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy-TSTCC | clean_iid | none | iid | 10 | 0.3 | 42 | 5 | 5 | 0.9726 | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | clean_iid | none | iid | 10 | 1 | 42 | 1 | 1 | 0.9691 | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | clean_iid | none | iid | 10 | 1 | 42 | 5 | 5 | 0.9722 | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | cov_time_a0.1 | time | iid | 0.1 | 0.3 | 42 | 5 | 5 | 0.9661 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | cov_time_a10 | time | iid | 10 | 0.3 | 42 | 5 | 5 | 0.9678 | 0.0004 | 0.0031 |
| Epilepsy-TSTCC | label_a0.1 | none | keep | 10 | 1 | 42 | 5 | 5 | 0.9704 | 0.4326 | 0.0029 |
