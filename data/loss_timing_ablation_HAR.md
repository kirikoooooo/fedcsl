# HAR 训练时间消融（FedCSL 损失 + 外部基线）

- 协议：HAR / K=10 / α=0.1 / seed=42 / batch=32 / client-workers=1 / 跳过中途 SVM
- 统计：round≥1 的 `timing train=` 均值；倍数相对 `fedavg`
- FedCSL 门控：教师前向仅在 Joint/Scale 全局损失开启时执行；scale-local 权重为 0 时跳过
- SSL 基线（BYOL/FedU2/Orchestra）：`ssl_runner` 的 train 段含顺序本地训练+聚合（Orchestra 还含 server clustering）

## 外部基线

| arm | train_mean ± std (s) | × vs fedavg | client_max_mean (s) | n | note |
|---|---:|---:|---:|---:|---|
| fedavg | 19.64 ± 0.48 | 1.00× | 8.02 | 5 | FedAvg baseline (local InfoNCE + structure, no teacher) |
| fedprox | 22.52 ± 0.69 | 1.15× | 9.14 | 5 | FedProx (local InfoNCE + structure + proximal) |
| fedbyol | 30.39 ± 0.54 | 1.55× | - | 5 | FedBYOL (twin online+target, ssl_runner) |
| fedu2 | 31.95 ± 0.73 | 1.63× | - | 5 | FedU2 (BYOL-like + FUR-UOT, ssl_runner) |
| orchestra | 34.78 ± 1.00 | 1.77× | - | 5 | Orchestra (twin + clustering memory, ssl_runner) |
| spilter_m4 | 20.29 ± 1.22 | 1.03× | 8.14 | 5 | Spilter top-m=4 (stitched selected scales) |

## FedCSL 损失消融

| arm | train_mean ± std (s) | × vs fedavg | client_max_mean (s) | n | note |
|---|---:|---:|---:|---:|---|
| base | 19.82 ± 0.45 | 1.01× | 8.11 | 5 | FedCSL path, base+structure only (no teacher/scale/ACF) |
| acf_only | 19.97 ± 0.61 | 1.02× | 8.13 | 5 | base + ACF period_score |
| joint_cl | 29.86 ± 0.33 | 1.52× | 12.28 | 5 | base + JointCL only (teacher forward) |
| joint_kd | 29.99 ± 0.45 | 1.53× | 12.25 | 5 | base + JointKD only (teacher forward) |
| joint_all | 30.11 ± 0.36 | 1.53× | 12.31 | 5 | base + JointCL + JointKD |
| scale_local | 20.95 ± 0.47 | 1.07× | 8.53 | 5 | base + per-scale local InfoNCE (no teacher) |
| scale_cl | 30.82 ± 0.42 | 1.57× | 12.58 | 5 | base + ScaleCL only (teacher + scale global CL) |
| scale_kd | 31.90 ± 0.40 | 1.62× | 13.01 | 5 | base + ScaleKD only (teacher + scale global KD) |
| scale_all | 33.94 ± 0.42 | 1.73× | 14.03 | 5 | base + scale-local + ScaleCL + ScaleKD |
| full_no_acf | 34.47 ± 0.58 | 1.75× | 14.15 | 5 | Full FedCSL losses without ACF |
| full | 34.28 ± 0.58 | 1.75× | 14.04 | 5 | Full FedCSL (ScaleBest + ACF) |

## 通信复杂度（每客户端/轮）

拆分：**模型通信量**（聚合权重上下行）vs **额外通信量**（质心/计划索引等旁路）。|θ|=整模；m/R=Spilter 尺度占比（HAR 常 4/8）。

| 算法 | 模型往返 | 额外通信 | 说明 |
|---|---:|---:|---|
| fedavg / fedprox | 2\|θ\| | 0 | 标准整模 |
| FedCSL 损失消融各臂 | 2\|θ\| | 0 | 损失不增通信 |
| spilter_m4 | ≈2(m/R)\|θ\| | ≈0 | 尺度分片；索引可忽略 |
| spilter+capacity | 同 spilter | ≈0 | 掩码减算力、不缩模型包 |
| fedbyol / fedu2 | 2\|θ_agg\|（无 target） | 0 | target 仅本地 |
| orchestra | 2\|θ_agg\| | K_ℓ·d | 额外上行 local centroids |

详见 data/fed_comm_complexity.md。
