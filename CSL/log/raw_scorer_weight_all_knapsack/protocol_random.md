# 背包 MoE 原始均值/标准差加权 vs random

- 日期：2026-12-25
- 输出：`CSL/log/raw_scorer_weight_all_knapsack/`
- 纯推理。Acc 口径：冻结表征 + 线性探针。

## 做法

1. 背包 MoE 数字沿用 `results.json`：encoder 吃 z-normalize 序列，打分器改看原始均值/标准差后加权。
2. random checkpoint 没有 `aggregated_scorer_state`，按官方全局评测走等权拼接，再训线性探针。
3. 另测把原始通道均值/标准差直接拼进探针的 leak 对照，random 和背包 MoE 都报。
4. 配对：同一实验组、数据集、seed、预算下的 `random`。加噪声背包没有单独 random 臂，对照同 seed 的 cosine `seeds/` random。

## 状态

- 2026-12-25：random 112/112 完成，墙钟约 186 s。对照见 `summary_vs_random.md`。
