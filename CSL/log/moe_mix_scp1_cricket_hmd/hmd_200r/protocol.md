# HMD mix 200r：背包 MoE 原始均值/标准差推理加权

- 日期：2026-12-25
- 输出：`CSL/log/moe_mix_scp1_cricket_hmd/hmd_200r/`
- Acc 口径：冻结 encoder + 线性探针

## 为什么要新训

当前没有 HMD 的 `moe_knapsack` checkpoint，也没有聚合打分器。旧 `hmd_knapsack_bs8_200r` 是 `knapsack_loss_dynamic`，且未保存权重。要看这套推理加权，必须先训出带打分器的背包模型。

## 训练协议

与 rising / cosine 200r 对齐，距离改为 mix：

- `HandMovementDirection`，`dist_measure=mix`，24 模块
- `K=3`，Dirichlet `α=1.0`，200 轮
- `local_epochs=3`，`bs=8`，`lr=0.05`，`wd=0`，`momentum=0.9`，seed 42
- 预算来自 `../budgets.json`：25/50/75%
- 算法：`random`、`moe_knapsack`
- `--eval-method both --eval-every 10 --probe-epochs 200`
- 不启用 r10 门控，保证拿到完整 200r 权重

此前 mix lr 简验里，HMD 在 `lr=0.05` 上 r10 线性 Acc 未超过 r0。这次仍跑满 200 轮，目的是得到可做推理加权的 checkpoint。

## 推理测试

训练结束后，对 3 个 `moe_knapsack` 权重做与其他数据集相同的纯推理：

1. encoder 吃 z-normalize 序列，全部模块打开
2. 打分器改看原始通道均值/标准差
3. softmax 加权模块切片
4. 线性探针
5. 对照：等权、leak 拼接、同预算 random 等权 / leak

HMD 原始通道均值的样本间标准差约 `23.16`，原始幅度还在。

## 状态

- 2026-12-25：6/6 训练完成，墙钟约 48 分钟；随后推理加权完成。见 `summary.md`。
