# SSL × capacity-prune plug（LSST 试点）

- 更新：2026-12-15 15:28:00 +0800
- 协议：K=10 / α=0.1 / seed=42 / 20r / batch=32；SSL Acc=last-round SVM + strip + FT 1%/5%
- FedCSL：同计划下的 **原生 capacity slot-mask**（`setting_master_table_a0.1_20r`），非 arch-shrink
- SSL Prune：`--capacity-csv` → 共享 encoder **均匀槽宽**（mean max_m，对齐×3）收窄
- 计划：`result/discovery_plans/LSST_K10_alpha0.1/sax/spread_r50.csv`（spread ρ=0.50；SSL→168 slots）

| Method | Arm | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | wall (s) | slots |
|---|---|---:|---:|---:|---:|---:|
| fedcsl | full | 0.5736 | 0.2330 | 0.3343 | --- | 320 |
| fedcsl | spread_r50 | 0.5989 | 0.1983 | 0.3026 | --- | 320mask |
| byol | full | 0.5787 | 0.2040 | 0.2695 | 239 | 320 |
| byol | spread_r50 | 0.5689 | 0.1730 | 0.2356 | 391 | 168 |
| fedu2 | full | 0.5750 | 0.2034 | 0.2740 | 250 | 320 |
| fedu2 | spread_r50 | 0.5661 | 0.1679 | 0.2315 | 238 | 168 |
| orchestra | full | 0.5823 | 0.2056 | 0.2808 | 270 | 320 |
| orchestra | spread_r50 | 0.5714 | 0.1718 | 0.2290 | 406 | 168 |

## Δ (spread_r50 − full)

| Method | ΔSVM | Δ1% | Δ5% |
|---|---:|---:|---:|
| fedcsl | +0.0253 | -0.0347 | -0.0317 |
| byol | -0.0098 | -0.0310 | -0.0339 |
| fedu2 | -0.0089 | -0.0355 | -0.0425 |
| orchestra | -0.0109 | -0.0338 | -0.0518 |
