# HAR scale-idea validation (A/B/C)

- Updated: 2026-12-20T06:51:46+00:00
- Protocol: HAR, FedCSL (`configACF` derived: wd=1e-4, momentum=0.9), JointCL+ScaleCL on, ACF/JointKD/ScaleKD off, w_joint=1.0, w_scale_global=2.0.
- Federation: K=10, alpha=0.1, seed=42, batch=32, 200 rounds; checkpoints at [20, 50, 100, 200].
- Evaluation: frozen encoder linear probe, FT 1%/5%/100%, 3 seeds, val_split=0.2, min_samples=50.
- Arms: `baseline` = same-scale SCALA; `cross_scale_negative` = other-scale negatives; `cross_scale_positive` = experiment A cross-scale positives; `scale_reg` = experiment B global direction diversity regularizer (weight=0.1).

## baseline

FedCSL baseline (same-scale SCALA)

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8220 | +0.0000 | 0.8938 | +0.0000 | 0.9382 | +0.0000 | 124.9 | ok |
| 50 | 0.7776 | +0.0000 | 0.8915 | +0.0000 | 0.9347 | +0.0000 | 141.5 | ok |
| 100 | 0.7610 | +0.0000 | 0.8856 | +0.0000 | 0.9328 | +0.0000 | 127.6 | ok |
| 200 | 0.7986 | +0.0000 | 0.8836 | +0.0000 | 0.9341 | +0.0000 | 126.7 | ok |

## cross_scale_negative

SCALA cross-scale negative pool

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8157 | -0.0063 | 0.8925 | -0.0013 | 0.9356 | -0.0026 | 124.0 | ok |
| 50 | 0.8060 | +0.0284 | 0.8879 | -0.0036 | 0.9355 | +0.0008 | 125.3 | ok |
| 100 | 0.8043 | +0.0433 | 0.8892 | +0.0036 | 0.9358 | +0.0030 | 125.6 | ok |
| 200 | 0.7993 | +0.0007 | 0.8899 | +0.0063 | 0.9352 | +0.0011 | 125.5 | ok |

## cross_scale_positive

Experiment A: cross-scale positive pairs

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8129 | -0.0091 | 0.8888 | -0.0050 | 0.9319 | -0.0063 | 159.8 | ok |
| 50 | 0.7724 | -0.0052 | 0.8933 | +0.0018 | 0.9391 | +0.0044 | 159.7 | ok |
| 100 | 0.7694 | +0.0084 | 0.8922 | +0.0066 | 0.9368 | +0.0040 | 166.2 | ok |
| 200 | 0.7972 | -0.0014 | 0.8864 | +0.0028 | 0.9345 | +0.0004 | 160.9 | ok |

## scale_reg

Experiment B: global direction diversity regularizer

| Round | FT 1% | Δ FT1 | FT 5% | Δ FT5 | Acc100% (LP) | Δ FT100 | probe_s | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.8056 | -0.0164 | 0.8956 | +0.0018 | 0.9390 | +0.0008 | 143.3 | ok |
| 50 | 0.8090 | +0.0314 | 0.8931 | +0.0016 | 0.9371 | +0.0024 | 128.3 | ok |
| 100 | 0.8077 | +0.0467 | 0.8901 | +0.0045 | 0.9355 | +0.0027 | 128.7 | ok |
| 200 | 0.8052 | +0.0066 | 0.8873 | +0.0037 | 0.9363 | +0.0022 | 126.3 | ok |
