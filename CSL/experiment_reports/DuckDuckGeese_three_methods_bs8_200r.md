# DuckDuckGeese：三种剪枝方法 200 轮实验（bs=8，前5轮+每10轮验证）

> 日期：2026-12-23；日志：`CSL/log/three_methods_bs8_200r/DuckDuckGeese/`

## 设置

- 数据集：DuckDuckGeese，train 形状 (50, 1345, 270)
- K=3，Dirichlet α=0.1，`rounds=200`，`local_epochs=1`，`batch_size=8`，seed=42
- 优化器：SGD `lr=0.01`，`wd=0`，`momentum=0`（与 CSL 原系统一致）
- 算法：`large_scale_first`、`small_scale_first`、`knapsack_loss_dynamic`（τ=0.0）；full 基线 `large_scale_first`
- 预算：bs=8 MAST full 预估 24815.16 MB 的 0.75 / 0.5 / 0.25
- 评估：round 1–5 每轮 + round 10…200 每 10 轮，线性探针 200 epochs
- 不使用早停，统一跑满 200 轮

### 预算列表

| 标签 | 预算 (GB) | 预算 (MB) |
|---|---:|---:|
| 0.75xfull | 18.1748 | 18611.0 |
| 0.5xfull | 12.1172 | 12408.0 |
| 0.25xfull | 6.0586 | 6204.0 |

## 结果

| 算法 | 配置 | 预算 (GB) | 保留/24 | 最终 Acc (%) | 最后20轮 loss 均值 | 耗时 (s) | 状态 |
|---|---|---:|---:|---:|---:|---:|---|
| large_scale_first | full |  | 24 | - | - | 67.1 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| large_scale_first | large_scale_first_0.75full | 18.1748 | 24 | - | - | 62.1 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| large_scale_first | large_scale_first_0.5full | 12.1172 | 24 | - | - | 49.7 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| large_scale_first | large_scale_first_0.25full | 6.0586 | 24 | - | - | 50.2 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| small_scale_first | small_scale_first_0.75full | 18.1748 | 24 | - | - | 47.4 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| small_scale_first | small_scale_first_0.5full | 12.1172 | 24 | - | - | 47.5 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| small_scale_first | small_scale_first_0.25full | 6.0586 | 24 | - | - | 36.8 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| knapsack_loss_dynamic | knapsack_loss_dynamic_0.75full | 18.1748 | 24 | - | - | 46.3 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| knapsack_loss_dynamic | knapsack_loss_dynamic_0.5full | 12.1172 | 24 | - | - | 36.9 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |
| knapsack_loss_dynamic | knapsack_loss_dynamic_0.25full | 6.0586 | 24 | - | - | 28.9 | 失败: RuntimeError: CUDA error: an illegal memory access was encou |

## 周期验证 Acc（test %，日志记录 round 1–5 及 10 的倍数）


## 逐轮 loss 节点

| 配置 | r1 | r20 | r40 | r60 | r80 | r100 | r120 | r140 | r160 | r180 | r200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## 失败记录

- `full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `large_scale_first_0.75full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `large_scale_first_0.5full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `large_scale_first_0.25full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `small_scale_first_0.75full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `small_scale_first_0.5full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `small_scale_first_0.25full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `knapsack_loss_dynamic_0.75full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `knapsack_loss_dynamic_0.5full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

- `knapsack_loss_dynamic_0.25full`: RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.


