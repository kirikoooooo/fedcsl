## 计时统计额外开销（对照上次消融）

主表用的 `timing train=` = **整轮 train_stage 墙钟**（workers=1 时≈各客户端串行求和）。

| 来源 | 是否计入 train_stage | 是否计入 client train_sec | 相对消融影响 |
|---|---|---|---|
| 每客户端训练前 `cuda.synchronize` + `reset_peak_memory` | 是（在 train() 外） | 否（timer 在 sync 之后开） | 各臂相近，约毫秒～数十毫秒级/客户端 |
| 每客户端训练后 `synchronize` + `max_memory_allocated` | 是 | 否（timer 已停） | 同上，**不进** client-time |
| 每 batch `_loss_record(...).item()` GPU 同步 | 是 | 是 | 各臂都有；快臂占比更高，但**不改变** full vs fedavg 排序 |
| DataLoader / tqdm / 状态 dict CPU 拷贝 | 是 | 部分 | 与损失无关，各臂近似常数 |

结论：相对倍数可信；绝对秒数略含同步与记账开销，**不是纯 kernel 时间**。 `scale_all−joint_all ≈ +3.8s` 主要来自 8 尺度小矩阵 InfoNCE/KL，而非计时伪影。

## 批量化小实验

- device: `cuda`；合成形状 B=32,R=8,D=120（对齐 mix 每尺度宽度量级）
- 数值差: local abs=0.00e+00 rel=0.00e+00; global abs=0.00e+00 rel=0.00e+00
- 微基准 (fwd+bwd, n=80): loop=22.802±2.231 ms, batched=3.344±0.769 ms, **speedup=6.82×**

### scale_all 短训（HAR, workers=1, 关 joint/ACF）

| variant | train_mean (s, round≥1) | wall (s) |
|---|---:|---:|
| loop | 34.255 | 133.0 |
| batched | 32.220 | 129.6 |
| speedup | **1.063×** | 1.027× |

开关：`FEDCSL_BATCHED_SCALE=1`（默认关，不改原训练路径）。
