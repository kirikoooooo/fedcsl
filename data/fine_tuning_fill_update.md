# 微调大表补漏更新记录（2026-11-10）

> 补齐论文 `tab:fine_tuning`（两版 tex）此前缺失的 Mem 与 1% 数据。
> 脚本：`scripts/run_fill_missing.sh`；日志：`task_logs/fill_*.log`。

## 1. 本机重跑的三个跨机器方法（20 轮，同协议，替换原服务器值并去掉 †）

| 方法 | 1% | 5% | 10% | 20% | 50% | 100% | 实测显存(mean round-max) |
|---|---|---|---|---|---|---|---|
| Epilepsy Spilter-m2 | 0.7339±0.149 | 0.9355±0.006 | 0.9541±0.004 | 0.9629±0.004 | 0.9713±0.004 | 0.9774±0.002 | **160MB** |
| LSST Spilter-m2 | 0.2722±0.021 | 0.3906±0.021 | 0.4255±0.003 | 0.4719±0.007 | 0.5305±0.005 | 0.5577±0.000 | **121MB** |
| LSST FedAvg | 0.2297±0.031 | 0.3593±0.017 | 0.3758±0.015 | 0.4390±0.012 | 0.4932±0.011 | 0.5315±0.002 | **170MB** |

> Epi-m2 的 1% 档 3 种子极差 32pp（0.52-0.84）——2 类 × 74 样本下的线性头训练对种子极敏感，正式复跑需 ≥5 种子。

## 2. ssl_runner 类方法的显存测量（10 轮，`SSL_MEM_LOG=1`，新加 trainer 日志）

| 方法 | mean round-max client peak |
|---|---|
| FedBYOL (HAR) | **606MB** |
| FedBYOL (FaceDetection) | **2356MB** |
| FedU2 (LSST) | **305MB** |

> 实现：`algo/flbench_compat/trainer.py` 的 `SequentialTrainer` 增加 env 开关显存日志
> （`SSL_MEM_LOG=1` 时每客户端 reset_peak → 训练 → 记录 max_memory_allocated，每轮打印 mean/round-max）。

## 3. 1% 微调补跑（ft-only：final-round checkpoint + `--num-rounds 0`）

| 方法 | 1% (mean±std) | 方法 | 1% (mean±std) |
|---|---|---|---|
| Epi FedCSL | 0.8157±0.024 | LSST FedCSL | 0.2330±0.032 |
| Epi Spilter-m4 | **0.8686±0.015** | LSST Spilter-m4 | **0.2789±0.034** |
| Epi FedAvg | 0.7651±0.028 | LSST FedU2 | 0.2443±0.033 |
| Epi MILP b45.6 | 0.8386±0.020 | LSST MILP b26 | 0.2666±0.029 |
| Epi MILP b91.1 | 0.8323±0.013 | LSST MILP b51.8 | 0.2557±0.037 |

## 4. 论文表格变更摘要

- 两版 tex 的 `tab:fine_tuning`：Mem 列与 1% 列全部填满，无 `$--$` 残留；† 行全部替换为本机值，caption 去掉 † 说明
- 加粗重算后 LSST 5% 档最优变为 m4（0.3925，本机 m2 为 0.3906）
- 结论：跨机器差异与同机重跑差值 <0.02，原 † 标记行数值在噪声范围内

## 5. 待办（不变）

- [ ] 低标注档（1%/5%）种子数 3 → 5
