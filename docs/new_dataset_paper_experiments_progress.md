# 新数据集论文补实验实时进度

- 更新时间：2026-12-17T15:05:16+00:00
- 队列 PID：1033049；状态：`running`；阶段：FingerMovements / fedu2 / scale_only
- 本次 SSL 补实验：`4/27`；6 方法总计：`31/54`
- 当前训练器：PID 1042581 / dataset=FingerMovements / algo=fedcsl / `scalecl_FingerMovements_fedu2_scale_only_ft15_ft`
- 当前日志：`/root/rivermind-data/fedcsl/result/scalecl_transfer/logs/scalecl_FingerMovements_fedu2_scale_only_ft15_ft.log`

## 完成度

| Dataset | Exp1 shapelet | Exp1/Exp2 SSL | 6 方法总计 | Prune |
|---|---:|---:|---:|---:|
| FingerMovements | 9/9 | 4/9 | 13/18 | 6/6 |
| ArticularyWordRecognition | 9/9 | 0/9 | 9/18 | 6/6 |
| SelfRegulationSCP2 | 9/9 | 0/9 | 9/18 | 6/6 |

## SSL 27 项任务明细

| Dataset | Method | baseline | scale_only | joint_scale |
|---|---|---|---|---|
| FingerMovements | fedbyol | ok | ok | ok |
| FingerMovements | fedu2 | ok | running | pending |
| FingerMovements | orchestra | pending | pending | pending |
| ArticularyWordRecognition | fedbyol | pending | pending | pending |
| ArticularyWordRecognition | fedu2 | pending | pending | pending |
| ArticularyWordRecognition | orchestra | pending | pending | pending |
| SelfRegulationSCP2 | fedbyol | pending | pending | pending |
| SelfRegulationSCP2 | fedu2 | pending | pending | pending |
| SelfRegulationSCP2 | orchestra | pending | pending | pending |

## 6 方法结果（FT 1%/5%/100%，3 seeds）

每格为 `FT1 / FT5 / FT100`。

### FingerMovements

| Method | baseline | scale_only | joint_scale | best ΔFT1 |
|---|---|---|---|---:|
| fedavg | 0.5267/0.5100/0.5000 | 0.5400/0.4967/0.4900 | 0.5167/0.4967/0.5167 | +0.0133 |
| fedprox | 0.5433/0.4867/0.5300 | 0.5433/0.4733/0.5167 | 0.5367/0.4933/0.4767 | +0.0000 |
| fedcsl | 0.5500/0.4633/0.5233 | 0.5367/0.4767/0.5067 | 0.5367/0.4767/0.5367 | -0.0133 |
| fedbyol | 0.5167/0.4867/0.5033 | 0.5267/0.4800/0.5233 | 0.5333/0.4767/0.4867 | +0.0166 |
| fedu2 | 0.5100/0.5000/0.5000 | — | — | — |
| orchestra | — | — | — | — |

### ArticularyWordRecognition

| Method | baseline | scale_only | joint_scale | best ΔFT1 |
|---|---|---|---|---:|
| fedavg | 0.1222/0.4800/0.9789 | 0.1189/0.4800/0.9789 | 0.1178/0.4778/0.9789 | -0.0033 |
| fedprox | 0.1211/0.4222/0.9733 | 0.1222/0.4289/0.9756 | 0.1267/0.4367/0.9756 | +0.0056 |
| fedcsl | 0.1222/0.4233/0.9778 | 0.1144/0.4378/0.9733 | 0.1244/0.4367/0.9744 | +0.0022 |
| fedbyol | — | — | — | — |
| fedu2 | — | — | — | — |
| orchestra | — | — | — | — |

### SelfRegulationSCP2

| Method | baseline | scale_only | joint_scale | best ΔFT1 |
|---|---|---|---|---:|
| fedavg | 0.4926/0.4741/0.4741 | 0.4741/0.4759/0.4648 | 0.4722/0.4667/0.4852 | -0.0185 |
| fedprox | 0.4833/0.4778/0.4778 | 0.4796/0.4889/0.5000 | 0.4852/0.4907/0.4944 | +0.0019 |
| fedcsl | 0.4833/0.4778/0.4778 | 0.4815/0.4889/0.5000 | 0.4852/0.4907/0.4944 | +0.0019 |
| fedbyol | — | — | — | — |
| fedu2 | — | — | — | — |
| orchestra | — | — | — | — |

## 文件位置

- 队列日志：`task_logs/new_dataset_paper_supplement/queue.log`
- 状态 JSON：`result/new_dataset_paper_supplement/progress.json`
- 原始状态：`result/scalecl_transfer/status.jsonl`
- 分数据集报告：`data/scalecl_transfer_<Dataset>.md`
- 总表镜像：`data/scale_loss_transfer_all.md`
