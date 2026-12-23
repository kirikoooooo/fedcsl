# 新数据集论文实验与 FedCSL 调优进度

- 更新时间：2026-12-17T14:51:04+00:00
- 队列 PID：None；状态：`stopped_optimization`；阶段：optimization abandoned; paper SSL supplement running separately
- 当前训练器：无活跃 `FedCSL_All.py` 进程

## 数据集总览

| # | Dataset | 状态 | Exp1 | Prune | Tuning | Best candidate | FT1 | ΔFT1 | FT5 | ΔFT5 | FT100 | ΔFT100 | 优势确认 |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | FingerMovements | completed_no_advantage | done | done | done/done | `native_scale_only_s2` | 0.5467 | +0.0134 | 0.4800 | +0.0000 | 0.5300 | +0.0300 | not_confirmed |
| 2 | ArticularyWordRecognition | completed | done | done | done/done | `j_on_w010_t005_short_jw1` | 0.1233 | +0.0033 | 0.4778 | +0.0022 | 0.9789 | +0.0000 | confirmed |
| 3 | SelfRegulationSCP2 | optimization_abandoned | done | done | stopped/skipped | `—` | — | — | — | — | — | — | pending |

## 剪枝结果（FedCSL full vs ρ=0.50）

| Dataset | Full FT1 | ρ=0.50 FT1 | Full FT100 | ρ=0.50 FT100 | Prune 状态 |
|---|---:|---:|---:|---:|---|
| FingerMovements | 0.5467 | 0.5433 | 0.5133 | 0.5600 | done |
| ArticularyWordRecognition | 0.1178 | 0.1167 | 0.9767 | 0.9744 | done |
| SelfRegulationSCP2 | 0.4852 | 0.4889 | 0.4944 | 0.5111 | done |

### FingerMovements

- 状态：`completed_no_advantage`
- 步骤：`{"discovery": "done", "paper_exp1": "done", "paper_prune": "done", "tuning_screen": "done", "tuning_refine": "done", "final_validation": "done"}`
- 最佳配置：`native_scale_only_s2`（native），参数={"slug": "native_scale_only_s2", "kind": "native", "joint_on": false, "weight": null, "temperature": null, "profile": "uniform", "joint_weight": 0.0, "scale_global_weight": 2.0}
- 种子 42：FT1=0.5467 (Δ+0.0134)，FT5=0.4800 (Δ+0.0000)，FT100=0.5300 (Δ+0.0300)
- 多 seed（3）：优势=not_confirmed，mean ΔFT1=-0.0044，mean ΔFT5=+0.0133，mean ΔFT100=+0.0111
- 备注：Best FedCSL candidate did not show a robust FT1 advantage over FedAvg; see tuning_summary.md for best settings and gaps.
- 明细：`result/scale_transfer_new_datasets/FingerMovements/summary.md`
- 调优明细：`result/scale_transfer_new_datasets/FingerMovements/tuning_summary.md`
- 剪枝明细：`result/prune_acc_new_datasets/FingerMovements/summary.md`
- Exp1 明细：`data/scalecl_transfer_FingerMovements.md`

### ArticularyWordRecognition

- 状态：`completed`
- 步骤：`{"discovery": "done", "paper_exp1": "done", "paper_prune": "done", "tuning_screen": "done", "tuning_refine": "done", "final_validation": "done"}`
- 最佳配置：`j_on_w010_t005_short_jw1`（generic），参数={"slug": "j_on_w010_t005_short_jw1", "kind": "generic", "joint_on": true, "weight": 0.1, "temperature": 0.05, "profile": "short_focus", "joint_weight": 1.0, "scale_global_weight": null}
- 种子 42：FT1=0.1233 (Δ+0.0033)，FT5=0.4778 (Δ+0.0022)，FT100=0.9789 (Δ+0.0000)
- 多 seed（3）：优势=confirmed，mean ΔFT1=+0.0007，mean ΔFT5=+0.0015，mean ΔFT100=+0.0004
- 明细：`result/scale_transfer_new_datasets/ArticularyWordRecognition/summary.md`
- 调优明细：`result/scale_transfer_new_datasets/ArticularyWordRecognition/tuning_summary.md`
- 剪枝明细：`result/prune_acc_new_datasets/ArticularyWordRecognition/summary.md`
- Exp1 明细：`data/scalecl_transfer_ArticularyWordRecognition.md`

### SelfRegulationSCP2

- 状态：`optimization_abandoned`
- 步骤：`{"discovery": "done", "paper_exp1": "done", "paper_prune": "done", "tuning_screen": "stopped", "tuning_refine": "skipped", "final_validation": "skipped"}`
- 备注：Optimization stopped at user request; paper Exp1/Exp2 SSL supplement is running in a separate queue.
- 明细：`result/scale_transfer_new_datasets/SelfRegulationSCP2/summary.md`
- 调优明细：`result/scale_transfer_new_datasets/SelfRegulationSCP2/tuning_summary.md`
- 剪枝明细：`result/prune_acc_new_datasets/SelfRegulationSCP2/summary.md`
- Exp1 明细：`data/scalecl_transfer_SelfRegulationSCP2.md`

## 文件位置

- 队列日志：`task_logs/scale_transfer_new_datasets/queue.log`
- 进度 JSON：`result/scale_transfer_new_datasets/progress.json`
- 本进度文件：`data/scale_transfer_new_datasets_progress.md`
- 总表镜像：`data/scale_loss_transfer_all.md`
