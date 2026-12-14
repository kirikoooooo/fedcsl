# FedCSL 损失模块训练时间消融

> 日期：2026-12-10  
> 目标：以 **FedAvg** 为基线，量化 FedCSL 各损失项对**本地训练墙钟**的影响。  
> 驱动：`scripts/run_loss_timing_ablation.py`  
> 结果：`data/loss_timing_ablation_HAR.md` / `data/loss_timing_ablation_HAR.json`  
> 日志：`task_logs/loss_timing_ablation/timing_*.log`

## 1. 协议

| 项 | 取值 |
| --- | --- |
| 数据集 | HAR |
| K / α / seed | 10 / 0.1 / 42 |
| batch / lr / local epoch | 32 / 0.01 / 1 |
| 配置 | `config/configHARScaleBest.yml` |
| client-workers | **1**（串行，避免并发争用） |
| 轮数 | 6（统计 **round≥1**；round0 无教师） |
| 评估 | `--eval-every-n-rounds 10000`（跳过中途 SVM） |

主指标：日志行 `[round N] timing train=...s` 的均值；相对 FedAvg 的倍数。

## 2. 代码门控（计时可信前提）

旧实现里 `--disable-joint-* / --disable-scale-*` **只关 loss、不关 Global_Model 前向**，消融几乎看不出时间差。

`train.py` 全尺度路径已改为：

- 教师前向仅当 `UseJointCL|UseJointKD|UseScaleCL|UseScaleKD` 任一为真时执行；
- `loss_scale_local_weight≈0` 时跳过逐尺度本地 InfoNCE 计算；
- ACF/`period_score` 仍由 `UseACF` 门控。

## 3. 臂矩阵

| arm | 含义 |
| --- | --- |
| `fedavg` | `--algo fedavg`，关 joint/scale/ACF |
| `base` | FedCSL 路径，仅 local InfoNCE + CCA/SDL |
| `acf_only` | base + ACF |
| `joint_cl` / `joint_kd` / `joint_all` | base + Joint 项（触发教师前向） |
| `scale_local` | base + 逐尺度本地 InfoNCE |
| `scale_cl` / `scale_kd` / `scale_all` | base + 尺度全局项（± scale-local） |
| `full_no_acf` | 全损失关 ACF |
| `full` | ScaleBest 完整 FedCSL |

## 4. 运行

```bash
python scripts/run_loss_timing_ablation.py
python scripts/run_loss_timing_ablation.py --skip-run   # 只汇总已有日志
```

## 5. 2026-12-10 实测（本机）

整批墙钟约 **40.5 min**（预估 2.5–3.5 h 偏高：workers=1 下 FedAvg 仅 ~20s/轮，非按 workers=3 线性外推）。

要点：

- `base`/`acf_only` ≈ FedAvg（1.01–1.02×）；ACF 几乎不加时。
- **教师前向**是主成本：任一 Joint/Scale 全局项 ≈ **1.5–1.6×**。
- JointCL 与 JointKD 时间几乎相同；两者叠加相对单开几乎无额外开销。
- `scale_local` 仅 +7%；`full` = **1.75×** FedAvg，与 `full_no_acf` 持平。
- 表见 `data/loss_timing_ablation_HAR.md`。

## 6. 外部基线时间对照（2026-12-12）

补齐 `fedprox` / `fedbyol` / `fedu2` / `orchestra` / `spilter_m4`，与 FedCSL 损失消融同表：

```bash
python scripts/run_loss_timing_ablation.py --arms fedprox,fedbyol,fedu2,orchestra,spilter_m4
```

SSL 路径已写 `[round N] timing train=...`（`algo/ssl_runner.py`）。结果仍写入 `data/loss_timing_ablation_HAR.md`。

## 7. 计时开销与 scale 批量化（2026-12-11）

- 开销说明 + 批量化实验：`data/scale_batched_bench.md`
- 实现：`algo/contrastive/scale_batched.py`；开关 `FEDCSL_BATCHED_SCALE=1`
- 微基准 scale 损失 fwd+bwd：**6.8×**；整轮 `scale_all` 仅 **~1.06×**（教师前向仍占大头）

## 通信复杂度

与时间消融同批算法的联邦通信量分析见 docs/fed_comm_complexity.md / data/fed_comm_complexity.md。FedCSL 各损失臂与 FedAvg 同为整模往返；仅 Spilter 尺度分片降到约 \(m/R\)。

