# 多数据集推理加权复测

- 日期：2026-12-25
- 输出：`CSL/log/scorer_weight_multi_infer/`
- 不重新训练。加载已有 `moe_knapsack` checkpoint 的 encoder 和 `aggregated_scorer_state`。
- Acc 口径：冻结表征 + 线性探针 `linear_test_acc`。

## 方法

1. `equal`：等权拼接
2. `z_meanstd`：现用 z-normalize 均值/标准差打分
3. `raw_meanstd`：未标准化序列的通道均值/标准差送进旧打分器，softmax 后乘到对应模块
4. `leak_raw_stats`：等权特征后面直接拼接原始均值/标准差，用来看增益是不是只来自幅度信息
5. `ridge_stats_z`：用训练集 min/max/偏度/峰度/粗糙度/自相关岭回归预测模块均值，再按样本标准化后 softmax

mix 模型按模块槽位加权：特征布局是每个长度上的 eu/cos/cc，打分器槽位顺序是全部 eu、全部 cos、全部 cc。

## 范围

- cosine α=1.0 / α=0.1：Epilepsy、Handwriting × seeds 42/43/44 × 25/50/75%，`moe_knapsack` 36 臂
- rising α=1.0 / α=0.1：BasicMotions、ERing、Libras、RacketSports、JapaneseVowels、NATOPS、FingerMovements × seed 42 × 25/50/75%，42 臂
- 合计 78 臂
- 不续跑已暂停的 rising 三 seed 队列

## 状态

- 2026-12-25：78/78 完成，墙钟约 282 s。见 `summary.md`。
