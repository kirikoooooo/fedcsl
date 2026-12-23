# SAX capacity prune × baseline ablation

驱动：`scripts/run_prune_baseline_ablation.py`
进度表：`data/prune_baseline_ablation.md`
状态：`result/prune_baseline_ablation/state.json` / `status.jsonl`
日志：`result/prune_baseline_ablation/logs/`

## 口径

- 剪枝臂把 SAX discovery 的 `spread_r50.csv` 作为容量计划，通过
  `--capacity-csv <csv> --capacity-arch-plug` 将共享 shapelet encoder 收窄为
  计划预算对应的每尺度槽宽（总槽数严格等于 `rXX` 预算，r50 = 160/320）；
  full 臂保持 320 槽。
- 同一 baseline 的 full/prune 臂使用相同方法配置、客户端划分、随机种子和下游协议。
- 默认数据集优先级：Epilepsy → UWaveGestureLibrary → SelfRegulationSCP1 → LSST → HAR → SleepEDF。
- SleepEDF 使用固定分层子集协议：train=10%、test=20%、subset_seed=42（K=10）。
- Full 对照默认复用 `result/scale_loss_transfer_all` 中同协议 baseline 记录；
  缺失或协议不一致时由本脚本重跑。
- FT 抽样：常规为按类别分层、每类至少 1 条；若该下限导致不同标注比例塌缩为相同子集，
  自动改用总配额 `round(N*ratio)` 的最大余数分层，并在日志输出 `[ft-sampling]` 与实际样本数。
- FedCSL 的 native per-client slot-mask（不带 `--capacity-arch-plug`）是另一种口径，
  已在 `discover_prune_rank` 中单独研究，不与非 FedCSL baseline 混用。

## 单卡排队

- 可传入 `--wait-for-flag result/queue_state/facedetection_scale_transfer_tuning_complete.flag`，
  等当前 FaceDetection 调优完成后再启动。
- 启动后写入 `result/queue_state/prune_baseline_ablation.lock`；
  `run_scale_loss_transfer._run_job` 会检查该锁，避免队列后续任务与本消融争抢 GPU。
- 进程退出或异常时会清理锁；若进程被强杀，后续 runner 会识别失效 PID 并清理。

## 运行

```bash
python scripts/run_prune_baseline_ablation.py --estimate-only
python -u scripts/run_prune_baseline_ablation.py \
  --datasets Epilepsy,UWaveGestureLibrary,SelfRegulationSCP1,LSST,HAR,SleepEDF \
  --arms full,spread_r50
```
