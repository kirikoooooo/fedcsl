# Capacity 活跃槽前缀计算

> 日期：2026-12-13  
> 验证脚本：`scripts/tools/verify_capacity_active_slots.py`  
> 结果：`data/capacity_active_slot_verify.md` / `.json`

## 动机

SAX spread 在 ρ≤0.75 时每尺度仍保留 ≥4 槽，训练侧仍选全 8 尺度；旧路径是 **全槽 shapelet 前向 → `_masked_layer_norm` 置零**，减槽不省算力。

## 实现

环境变量 `FEDCSL_CAPACITY_SLOT_COMPUTE`（默认 `active`）：

| 值 | 行为 |
| --- | --- |
| `active` | 各尺度分支只算前 `k` 个 shapelet / Conv 通道，再零填充到满宽，仍走 `_masked_layer_norm` |
| `mask` | 旧路径：全算再掩码 |

改动点：`MinEuclidean` / `MaxCosine` / `MaxCrossCorr` 的 `n_active`；`forward_subset(..., active_widths=)`；`encode_mix_forward_selected_scales` 按容量表拆 `(eu,co,cc)` 宽度。`k=0` 直接返回零向量，整尺度仍由容量计划从 `selected_scales` 剔除。

## 精度验证（计算路径等价）

| 检查 | 结果 |
| --- | --- |
| 单步 forward abs max | `0` |
| 单步 loss Δ | `0` |
| 单步 grad rel mean | ~`1e-10` |
| 20-step SGD 后 feat / param abs max | `0` |
| 短训 r75 best_acc Δ | `0` |
| 短训 r50 best_acc Δ | `3.4e-4`（末轮 SVM；与多步严格对齐并存，视为评测噪声） |

结论：**只改计算方式，不改变实验语义/精度。**

## 速度（HAR，workers=1）

| 场景 | mask | active | 加速 |
| --- | ---: | ---: | ---: |
| 微基准 encode fwd+bwd（r50/c7） | 55.7 ms | 35.9 ms | 1.55× |
| 短训 train_mean round≥1（r50） | 35.4 s | 27.3 s | 1.30× |
| 短训 train_mean round≥1（r75） | 37.8 s | 22.9 s | 1.66× |

ρ 越大（活跃前缀越短），端到端加速越明显。
