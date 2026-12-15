# HAR / SleepEDF first-tier baseline completion

Updated: 2026-12-07T20:43:21+00:00

Protocol: 20 federated rounds, K=10, seed=42, final-round frozen encoder, class-stratified 1% labeled training subset, linear head with 3 sampling seeds. HAR uses all data. SleepEDF uses the fixed diagnostic subset (train=10%, test=20%, subset seed=42). SSL baselines use pretrain -> strip encoder -> frozen linear-head evaluation.

## HAR

Data protocol: full HAR training/test data.

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| FedAvg | 0.6971 | 0.7756 | 0.7444 | 0.7798 | 0.7587 | 0.7624 |
| FedProx | 0.7547 | 0.7635 | 0.7368 | 0.7812 | 0.7822 | 0.7598 |
| FedBYOL | 0.7406 | 0.7863 | 0.7377 | 0.7615 | 0.7337 | 0.7522 |
| FedU2 | 0.7309 | 0.7475 | 0.7698 | 0.7647 | 0.7668 | 0.7693 |
| Orchestra | 0.7562 | 0.7609 | 0.7664 | 0.7558 | 0.7625 | 0.7625 |
| FedCSL (tuned) | 0.7532 | 0.7758 | 0.6867 | 0.7676 | 0.7598 | 0.7595 |

## SleepEDF

Data protocol: fixed class-stratified subset: train=10%, test=20%, seed=42.

| Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|---:|---:|---:|---:|---:|---:|
| FedAvg | 0.3229 | 0.3333 | 0.3178 | 0.3399 | 0.2946 | 0.3412 |
| FedProx | 0.3236 | 0.3171 | 0.3361 | 0.3550 | 0.3068 | 0.3201 |
| FedBYOL | 0.3062 | 0.2999 | 0.3126 | 0.3189 | 0.3083 | 0.3036 |
| FedU2 | 0.3008 | 0.3032 | 0.3105 | 0.3071 | 0.3109 | 0.3068 |
| Orchestra | 0.2969 | 0.2823 | 0.3049 | 0.2920 | 0.2965 | 0.2982 |
| FedCSL (tuned) | 0.3090 | 0.3388 | 0.3285 | 0.3520 | 0.3116 | 0.3328 |

## Cell status

| Dataset | Method | 0.05 | 0.1 | 0.3 | 0.5 | 1.0 | 10.0 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| HAR | FedProx | ok | ok | ok | ok | ok | ok |
| HAR | FedBYOL | ok | ok | ok | ok | ok | ok |
| HAR | FedU2 | ok | ok | ok | ok | ok | ok |
| HAR | Orchestra | ok | ok | ok | ok | ok | ok |
| SleepEDF | FedProx | ok | ok | ok | ok | ok | ok |
| SleepEDF | FedBYOL | ok | ok | ok | ok | ok | ok |
| SleepEDF | FedU2 | ok | ok | ok | ok | ok | ok |
| SleepEDF | Orchestra | ok | ok | ok | ok | ok | ok |

Raw logs are under `task_logs/har_sleepedf_baselines/runs/`.
