# OLD / 废弃内容清理记录

日期：2026-12-28

本仓库仅保留当前实验图中的剪枝算法、补充保留的 `moe_topk`，以及不剪枝的 `Full` 基线。

## 保留算法

- `moe_knapsack`
- `moe_topk`
- `random`
- `random_static`
- `large_memory_first`（默认算法）
- `small_memory_first`
- `dynamic_magnitude`
- `Full (no pruning)`：不设置 `--memory-budget` 的完整模型基线

## 已删除的 OLD / 废弃算法

- `knapsack_loss_dynamic`
- `coverage_uniform`
- `gini`
- `random_v2`
- `large_scale_first`
- `small_scale_first`

## 已删除的废弃代码

- `CSL/knapsack_pruning.py`
- `CSL/coverage_uniform_pruning.py`
- `CSL/gini_pruning.py`
- `CSL/rebudget_reports.py`
- `CSL/run_dataset_reports.py`
- `CSL/verify_random_v2.py`
- `CSL/verify_coverage_uniform.py`
- `CSL/verify_gini_pruning.py`

## 已删除的 OLD / 废弃文档与报告

- `CSL/fedavg_pruning_experiments.md`
- `CSL/design/全局覆盖性+全局最大化模块价值.MD`
- `CSL/design/联邦优化覆盖均匀剪枝.md`
- `CSL/design/联邦优化覆盖均匀剪枝_验证报告.md`
- `CSL/design/coverage_uniform_verify_results.json`
- `CSL/design/gini原版改进.md`
- `CSL/design/gini原版改进_实现与验证.md`
- `CSL/design/gini_verify_results.json`
- `CSL/experiment_reports/README.md`
- `CSL/experiment_reports/BasicMotions.md`
- `CSL/experiment_reports/Cricket.md`
- `CSL/experiment_reports/Cricket_three_methods_bs8_200r.md`
- `CSL/experiment_reports/DuckDuckGeese_three_methods_bs8_200r.md`
- `CSL/experiment_reports/Epilepsy.md`
- `CSL/experiment_reports/HAR.md`
- `CSL/experiment_reports/HandMovementDirection.md`
- `CSL/experiment_reports/HandMovementDirection_knapsack_bs8_200r.md`
- `CSL/experiment_reports/HandMovementDirection_three_methods_bs8_200r.md`
- `CSL/experiment_reports/LSST.md`
- `CSL/experiment_reports/PEMS-SF.md`
- `CSL/experiment_reports/SelfRegulationSCP1.md`
- `CSL/experiment_reports/SelfRegulationSCP1_knapsack_bs8_200r.md`
- `CSL/experiment_reports/UWaveGestureLibrary.md`
- `CSL/experiment_reports/UWaveGestureLibrary_knapsack_bs8_100r.md`
- `CSL/experiment_reports/UWaveGestureLibrary_knapsack_bs8_200r.md`

`CSL/experiment_reports/cosine_vs_mix_uea_screen.md` 与上述废弃剪枝算法无关，继续保留。

`CSL/design/moe_dynamic_selection_report.md` 作为 MoE 历史分析保留，并已标注为 OLD / 废弃，因为其中包含已删除的 `random_v2` 对比结果。
