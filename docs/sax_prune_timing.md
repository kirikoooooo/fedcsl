# SAX prune 剪枝比例训练时间测试

> 日期：2026-12-13  
> 驱动：`scripts/run_sax_prune_timing.py`  
> 结果：`data/sax_prune_timing_HAR.md` / `.json`  
> 日志：`task_logs/sax_prune_timing/`

## 协议

与损失计时消融一致：HAR / K=10 / α=0.1 / seed=42 / batch=32 / `client-workers=1` / 6 轮 / 跳过中途 SVM。

容量表：`result/discovery_plans/HAR_K10_alpha0.1/sax/spread_rXX.csv`，训练参数：

```text
--algo spilter --capacity-csv <csv> --capacity-eval union --spilter-top-m 4
```

## ρ 集合（spread）

| 文件 | ρ | 名义保留槽 |
| --- | --- | --- |
| `spread_r00.csv` | 0 | 320（全槽） |
| `spread_r25.csv` | 0.25 | ~240 |
| `spread_r50.csv` | 0.50 | ~160 |
| `spread_r75.csv` | 0.75 | ~80 |
| `spread_r875.csv` | 0.875 | ~40 |

另跑 `fedcsl_full`（无 capacity）作路径对照。

## 2026-12-13 结论：不是“只统计了第一轮”

统计明确是 **round≥1**（round0 无教师，约 21s；稳定轮约 35–40s）。逐轮日志一致，不是 round0 污染。

真正原因：**spread 中等 ρ 只减槽位、不关尺度**。

| CSV | 是否出现 m_s=0 | 训练侧 planned scales |
| --- | --- | --- |
| r00–r75 | 无（每尺度最少仍 ≥4） | 每客户端始终 `[0..7]` 全 8 尺度 |
| r875 | 有（多尺度被剪到 0） | 例如 c0→`[0,5]`，coverage `[10,8,4,4,3,5,6,6]` |

当前 Spilter+capacity **按“非零尺度”选尺度训练**；尺度内槽位掩码几乎不省前向。因此 ρ=0.25/0.50/0.75 时间≈r00；只有 ρ=0.875 整尺度归零后才降到 ~0.53×。

若要中等 ρ 也省算力，需要尺度内真正跳过被掩码的 shapelet 计算，或换 topk/mass 这类会关尺度的 decode。

## 后续：活跃槽前缀计算（已落地）

已实现尺度内只算前缀活跃槽（`FEDCSL_CAPACITY_SLOT_COMPUTE=active`，默认开），验证见 `docs/capacity_active_slot.md` / `data/capacity_active_slot_verify.md`。

短训（HAR，round≥1）相对旧「全算再掩码」：

| decode | train 加速 | best_acc Δ |
| --- | ---: | ---: |
| spread_r50 | 1.30× | 3.4e-4（SVM 噪声量级） |
| spread_r75 | 1.66× | 0 |

单步/多步特征与参数绝对差均为 0；判定为纯计算路径优化，不影响实验精度。
