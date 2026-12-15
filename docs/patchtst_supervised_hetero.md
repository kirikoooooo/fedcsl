# PatchTST 有监督 vs 自监督：异质性敏感度

> 日期：2026-12-07  
> 状态：**已停止扩跑**（小集快测未复现 SAD 有监督的大 Δ，不再排队 GPU 主批）

## 协议

| 项 | 有监督（本批） | 自监督（已有） |
|---|---|---|
| 骨干 | 官方 PatchTST 3L/16H/d=128 | 同（self_supervised 仓库） |
| 本地损失 | 交叉熵（标签进入） | 掩码 patch 重建（标签不进） |
| 下游指标 | 全局分类头测试准确率 last10 | 冻结表征 + SVM（5 轮均值） |
| 轮次 | 20 | 5 |
| K / seed / α | 10 / 42 / {0.05, 10} | 同 |

结果表：`data/patchtst_supervised_hetero.md`（仅 Epilepsy / StandWalkJump / FingerMovements / RacketSports）；  
自监督对照：`data/patchtst_ssl_hetero.md`；SAD 有监督全扫：`data/SAD_patchtst_hetero.md`。

驱动：`scripts/run_patchtst_supervised_hetero_batch.py`
