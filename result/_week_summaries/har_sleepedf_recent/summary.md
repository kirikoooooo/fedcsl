# HAR / SleepEDF recent 1%-label non-IID experiments

Updated: 2026-12-07T08:58:10+00:00

Protocol: K=10, 20 federated rounds, seed=42, final-round encoder, frozen class-stratified 1% training labels, linear head with 3 sampling seeds, and the full selected test split. HAR uses all data. SleepEDF uses the fixed diagnostic subset: train=10%, test=20%, subset seed=42.

## HAR

Data protocol: full HAR training/test data.

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| FedAvg | 0.6971 | 0.7756 | 0.7444 | 0.7798 | 0.7587 | 0.7624 |
| Tuned FedCSL | 0.7532 | 0.7758 | 0.6867 | 0.7676 | 0.7598 | 0.7595 |

### Delta (FedCSL - FedAvg)

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| Delta | +0.0561 | +0.0002 | -0.0577 | -0.0122 | +0.0011 | -0.0029 |

## SleepEDF

Data protocol: fixed class-stratified SleepEDF subset: train=10%, test=20%, seed=42.

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| FedAvg | 0.3229 | 0.3333 | 0.3178 | 0.3399 | 0.2946 | 0.3412 |
| Tuned FedCSL | 0.3090 | 0.3388 | 0.3285 | 0.3520 | 0.3116 | 0.3328 |

### Delta (FedCSL - FedAvg)

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| Delta | -0.0139 | +0.0055 | +0.0107 | +0.0121 | +0.0170 | -0.0084 |

## FedCSL tuning

| Dataset | FedAvg .1 | FedAvg 10 | Tuned .1 | Tuned 10 | Mean margin | Candidate | Status |
|---|---:|---:|---:|---:|---:|---|---|
| HAR | 0.7756 | 0.7624 | 0.7758 | 0.7595 | -0.0013 | base_high5 | not_beating_fedavg |
| SleepEDF | 0.3333 | 0.3412 | 0.3388 | 0.3328 | -0.0015 | gamma_low | not_beating_fedavg |

Persisted configs are under `config/har_sleepedf_tuned/`. Intermediate candidate configs and cell logs are under `task_logs/har_sleepedf_recent/`.
