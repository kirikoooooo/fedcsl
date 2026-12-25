# 全部背包 MoE：原始均值/标准差推理加权

- 日期：2026-12-25
- 输出：`CSL/log/raw_scorer_weight_all_knapsack/`
- 纯推理。加载已有 checkpoint 的 encoder 和 `aggregated_scorer_state`，两者冻结。
- Acc 口径：冻结表征 + 线性探针。

## 做法

1. encoder 仍吃 z-normalize 后的序列，全部模块打开。
2. 打分器改看未标准化原始序列的通道均值/标准差。
3. softmax 权重乘到对应模块特征切片。
4. L2 normalize、RobustScaler、线性探针。
5. 对照：等权拼接。另报把原始统计直接拼进探针的 leak 对照。

## 范围

当前仓库里全部背包 MoE checkpoint，共 148 个：

- `moe_knapsack` 112
- `moe_knapsack_noise` 18
- `moe_knapsack_noise_s0p25` 18

数据集：Epilepsy、Handwriting、BasicMotions、ERing、Libras、RacketSports、JapaneseVowels、NATOPS、FingerMovements。

rising 三 seed 队列此前暂停，只评估已经落盘的 checkpoint。SCP1 / Cricket / HMD 没有完成的背包 MoE 200r checkpoint，未纳入。

## 状态

- 2026-12-25：148/148 完成，墙钟约 505 s。见 `summary.md`。
