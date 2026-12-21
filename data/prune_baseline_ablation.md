# SAX capacity prune × baseline ablation

- 更新：2026-12-19T11:07:12+00:00
- 状态：计划已生成
- 进度：0/20 个执行任务完成
- 数据集：SleepEDF
- 协议：K=10 / α=0.1 / seed=42 / 20r / batch=32；SVM=last-10，FT=0.01,0.05,1.0 (3 seeds, val_split=0.2)
- 剪枝接入：`--capacity-csv <plan> --capacity-arch-plug`（共享 shapelet encoder 按计划严格分配总槽数；所有 baseline 使用同一口径）
- FT 抽样：按类别分层；若每类下限 1 导致不同比例选中完全相同的子集，自动回退为按总配额的最大余数分层（日志见 `[ft-sampling]`）
- 剪枝臂：`spread_r50`
- Full 对照：复用 `result/scale_loss_transfer_all` 中同协议 baseline 记录；缺失项会自动重跑
- 产物：`result/prune_baseline_ablation/`、`data/prune_baseline_ablation.md`、`docs/prune_baseline_ablation.md`

## SleepEDF

### `spread_r50`（160/320 slots，保留 8 尺度）

| Method | Kind | Full SVM | +Prune SVM | ΔSVM | Full FT 1% | +Prune FT 1% | ΔFT 1% | Full FT 5% | +Prune FT 5% | ΔFT 5% | Slots | Prune wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg |  | — | — | — | — | — | — | — | — | — | — | — |
| fedprox |  | — | — | — | — | — | — | — | — | — | — | — |
| fedbyol |  | — | — | — | — | — | — | — | — | — | — | — |
| fedu2 |  | — | — | — | — | — | — | — | — | — | — | — |
| orchestra |  | — | — | — | — | — | — | — | — | — | — | — |
| fedcsl |  | — | — | — | — | — | — | — | — | — | — | — |
| scaffold |  | — | — | — | — | — | — | — | — | — | — | — |
| fedproto |  | — | — | — | — | — | — | — | — | — | — | — |
| moon |  | — | — | — | — | — | — | — | — | — | — | — |
| fedavg_sup |  | — | — | — | — | — | — | — | — | — | — | — |
