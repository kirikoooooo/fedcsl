# HAR round baselines (FedAvg / FedBYOL / FedU2)

- Updated: 2026-12-20T10:13:59+00:00
- Dataset: HAR; K=10, alpha=0.1, seed=42, batch=32, 200 rounds.
- Training controls: wd=0, momentum=0; JointCL / ScaleCL / JointKD / ScaleKD / ACF all off.
- FedAvg: `--sync-global-each-round`; FedBYOL: BYOL over FedAvg; FedU2: EUA aggregation.
- Checkpoints: 20 / 50 / 100 / 200 rounds; evaluation: frozen-encoder linear probe at FT 1% / 5% / 100%, 3 seeds, val_split=0.2, max_epoch=200.

## Overview (FT 1% / FT 5% / Acc100% LP)

| Round | FedAvg (pure baseline; --sync-global-each-round) | FedBYOL (BYOL over FedAvg) | FedU2 (EUA aggregation) | FedCSL ref |
|---:|---:|---:|---:|---:|
| 20 | 0.8066 / 0.8878 / 0.9382 | 0.8034 / 0.8880 / 0.9334 | 0.8118 / 0.8864 / 0.9345 | 0.8220 / 0.8938 / 0.9382 |
| 50 | 0.7900 / 0.8798 / 0.9379 | 0.8086 / 0.8884 / 0.9360 | 0.8212 / 0.8893 / 0.9346 | 0.7776 / 0.8915 / 0.9347 |
| 100 | 0.7741 / 0.8754 / 0.9372 | 0.8318 / 0.8895 / 0.9375 | 0.7774 / 0.8942 / 0.9335 | 0.7610 / 0.8856 / 0.9328 |
| 200 | 0.7624 / 0.8772 / 0.9333 | 0.7469 / 0.8901 / 0.9393 | 0.8406 / 0.8968 / 0.9326 | 0.7986 / 0.8836 / 0.9341 |

## fedavg

FedAvg (pure baseline; --sync-global-each-round)

| Round | FT 1% | FT 5% | Acc100% (LP) | probe_s | status |
|---:|---:|---:|---:|---:|---|
| 20 | 0.8066 ± 0.0121 | 0.8878 ± 0.0170 | 0.9382 ± 0.0015 | 203.0 | ok |
| 50 | 0.7900 ± 0.0120 | 0.8798 ± 0.0145 | 0.9379 ± 0.0019 | 204.1 | ok |
| 100 | 0.7741 ± 0.0047 | 0.8754 ± 0.0110 | 0.9372 ± 0.0019 | 173.5 | ok |
| 200 | 0.7624 ± 0.0135 | 0.8772 ± 0.0116 | 0.9333 ± 0.0018 | 162.6 | ok |

## fedbyol

FedBYOL (BYOL over FedAvg)

| Round | FT 1% | FT 5% | Acc100% (LP) | probe_s | status |
|---:|---:|---:|---:|---:|---|
| 20 | 0.8034 ± 0.0404 | 0.8880 ± 0.0079 | 0.9334 ± 0.0018 | 216.9 | ok |
| 50 | 0.8086 ± 0.0498 | 0.8884 ± 0.0069 | 0.9360 ± 0.0014 | 202.8 | ok |
| 100 | 0.8318 ± 0.0182 | 0.8895 ± 0.0065 | 0.9375 ± 0.0028 | 170.5 | ok |
| 200 | 0.7469 ± 0.1391 | 0.8901 ± 0.0065 | 0.9393 ± 0.0022 | 105.8 | ok |

## fedu2

FedU2 (EUA aggregation)

| Round | FT 1% | FT 5% | Acc100% (LP) | probe_s | status |
|---:|---:|---:|---:|---:|---|
| 20 | 0.8118 ± 0.0101 | 0.8864 ± 0.0043 | 0.9345 ± 0.0019 | 127.0 | ok |
| 50 | 0.8212 ± 0.0159 | 0.8893 ± 0.0057 | 0.9346 ± 0.0016 | 134.7 | ok |
| 100 | 0.7774 ± 0.0875 | 0.8942 ± 0.0029 | 0.9335 ± 0.0018 | 123.9 | ok |
| 200 | 0.8406 ± 0.0169 | 0.8968 ± 0.0043 | 0.9326 ± 0.0010 | 71.7 | ok |

## FedCSL reference (existing HAR run)

Source: `result/har_scale_idea_validation/status.jsonl` arm=`baseline` (FedCSL same-scale SCALA; wd=1e-4, momentum=0.9).

| Round | FT 1% | FT 5% | Acc100% (LP) | status |
|---:|---:|---:|---:|---|
| 20 | 0.8220 | 0.8938 | 0.9382 | ok |
| 50 | 0.7776 | 0.8915 | 0.9347 | ok |
| 100 | 0.7610 | 0.8856 | 0.9328 | ok |
| 200 | 0.7986 | 0.8836 | 0.9341 | ok |

Acc100% is the FT100% linear probe only; training-time SVM is not used in this table.
