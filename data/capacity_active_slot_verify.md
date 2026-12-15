# Capacity 活跃槽前缀计算验证

## 数值等价（encode_mix_forward_selected_scales, r50/c0）

- fwd abs max/mean: `0.000e+00` / `0.000e+00`
- fwd rel max: `0.000e+00`
- loss |mask-active|: `0.000e+00`
- grad rel mean avg/max: `1.3763723494264468e-10` / `4.40439151816463e-09`

## 多步 SGD 对齐（同初值/同 batch，r50/c0，20 step）

- last loss |mask-active|: `0.000e+00`
- feat abs max/mean: `0.000e+00` / `0.000e+00`
- param abs max: `0.000e+00`

## 微基准（r50/c7, fwd+bwd）

- mask: 55.72±3.45 ms
- active: 35.90±2.49 ms
- **speedup: 1.55×**

## 短训对照（HAR, workers=1, 末轮 SVM）

| decode | mode | train_mean (s) | test_acc | best_acc | wall (s) |
|---|---|---:|---:|---:|---:|
| spread_r50 | mask | 35.430 | 0.937200 | 0.937224 | 132.6 |
| spread_r50 | active | 27.256 | 0.937600 | 0.937564 | 107.5 |
| spread_r75 | mask | 37.823 | 0.927700 | 0.927723 | 140.4 |
| spread_r75 | active | 22.860 | 0.927700 | 0.927723 | 94.3 |

- `spread_r50`: time speedup `1.300×`; best_acc Δ `0.000340`
- `spread_r75`: time speedup `1.655×`; best_acc Δ `0.000000`

默认开启：`FEDCSL_CAPACITY_SLOT_COMPUTE=active`（`blocks.py`）。回退旧路径设 `mask`。
