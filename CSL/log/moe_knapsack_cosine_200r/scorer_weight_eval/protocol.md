# 推理时用聚合 MoE 打分器给模块加权

- 日期：2026-12-25
- 输出：`CSL/log/moe_knapsack_cosine_200r/scorer_weight_eval/`
- 不重新训练 encoder。直接加载已有 `fedavg_model.pt` 里的聚合 encoder 和 `aggregated_scorer_state`。
- Acc 口径：冻结表征 + 线性探针 `linear_test_acc`。

## 对照

同一 checkpoint、同一数据上比较：

1. `equal`：当前全局评估。全部模块打开，特征等权拼接。
2. `softmax`：聚合打分器对每个样本输出 8 个 logit，softmax 后乘到对应模块的 40 维切片上，再走同样的 L2 normalize、RobustScaler 和线性探针。

线性探针在各自的表征上重新拟合，协议与训练日志相同：`probe-epochs=200`，`probe-lr=1e-3`，`probe-wd=1e-4`，probe seed `42`。

## 范围

- cosine 200r，α=1.0，seeds 42/43/44
- Epilepsy / Handwriting × 25/50/75%
- `moe_knapsack` 18 个 checkpoint（`../seeds/`）
- `moe_topk` 18 个 checkpoint（`../moe_topk/`）

`full` 没有 MoE 打分器，不纳入。

## 状态

- 2026-12-25：36 臂完成。softmax 加权相对等权拼接的平均 delta 接近 0。详见 `summary.md`。
