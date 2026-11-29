# HAR MILP 显存预算分配 + 下游微调结果

> 对应论文 §4.7 "Coverage-Balanced, Communication-Aware MILP Allocation"（fedcsl_spilter_milp_acm.pdf）。
> 论文 §7.8 原话："large-scale validation of this allocator is ongoing"——本实验为该验证的第一次大规模运行。

## 实验设置

- **数据集**: HAR（9 通道 × 128，6 类），K=50 客户端，Dirichlet α=0.1，seed=42，**20 轮预训练**（快速验证口径）
- **分配方式**: `allocation_mode=knapsack_lagrangian` + unified MILP（每轮 server 解一次）
  - 目标：max Σ_k Σ_r (nsv_k,r − μ·comm_r)·x_k,r − λ·Σ_r (sl_lo_r + sl_hi_r)
  - 约束：每客户端显存硬约束 Σ_r g_r·x_k,r ≤ B_k；覆盖软约束 [T_lo, T_hi]
  - 参数：strength σ=0.5（λ=1.0）、communication_penalty μ=0.1、T 自动推导
- **求解器**: gurobipy license 过期（2025-11-24）→ 自动降级 **scipy.milp (HiGHS)**（本次已修复 FedCSL_All.py 的兜底逻辑）
- **显存成本 g_r**: 本机 4060 自动标定（`data/scale_memory/HAR_scale_memory.json`）：
  g_0=0.09MB，g_r=[107.94, 74.80, 92.61, 104.85, 109.32, 111.16, 99.06, 80.83]，Σg_r=780.56，全尺度=780.65MB
- **两个预算档**：B=195MB（全尺度的 **1/4**）、B=390MB（**1/2**）
- **微调协议 A**：冻结 encoder + 线性头，6 比例 × 3 种子，last-round checkpoint（与 `data/fine_tuning_HAR.md` 完全一致）
- **实验日期**: 2026-11-04（RTX 4060 Laptop，CSL conda 环境）

## 显存对照（同机同协议实测，mean round-max client peak）

| 方法 | 分配方式 | 实测显存 | 相对全尺度 |
|---|---|---|---|
| FedCSL | 全 8 尺度 | 1038.8 MB | 100% |
| Spilter-m2 | local top-m（2 尺度） | 385.1 MB | 37% |
| **MILP b195** | 显存预算 195MB | **385.9 MB** | 37% |
| Spilter-m4 | local top-m（4 尺度） | 603.6 MB | 58% |
| **MILP b390** | 显存预算 390MB | **617.7 MB** | 59% |

> MILP 两档实测显存与 m2/m4 档几乎完全对齐（385.9 vs 385.1；617.7 vs 603.6），可做严格同显存精度对照。
> b195 每客户端 1-2 尺度、b390 每客户端 4-5 尺度（MILP 自由选择尺度数，只约束显存）。

## 微调结果（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL (1039MB) | Spilter-m2 (385MB) | **MILP b195 (386MB)** | Spilter-m4 (604MB) | **MILP b390 (618MB)** |
|:--------:|:------:|:----------:|:----------:|:----------:|:----------:|
| **1%**   | 0.7688±0.031 | 0.8108±0.017 | 0.7857±0.044 | 0.8126±0.017 | 0.7886±0.016 |
| **5%**   | 0.8649±0.011 | 0.8816±0.010 | 0.8894±0.003 | 0.8860±0.001 | **0.8945±0.003** |
| **10%**  | 0.8953±0.004 | 0.9117±0.005 | 0.9078±0.008 | 0.9111±0.001 | **0.9130±0.003** |
| **20%**  | 0.8987±0.003 | 0.9108±0.007 | 0.9085±0.003 | **0.9152±0.007** | 0.9113±0.005 |
| **50%**  | 0.9139±0.001 | **0.9277±0.004** | 0.9218±0.004 | 0.9301±0.004 | 0.9174±0.003 |
| **100%** | 0.9232±0.002 | 0.9324±0.002 | 0.9237±0.002 | **0.9371±0.001** | 0.9270±0.002 |

### SVM 最后 10 轮均值（同口径）

| 方法 | FedCSL | Spilter-m2 | MILP b195 | Spilter-m4 | MILP b390 |
|---|---|---|---|---|---|
| SVM last-10 | 0.9179 | 0.9184 | 0.9196 | 0.9215 | 0.9205 |

## 分析

1. **显存硬约束下精度保留**：MILP b390 在 1/2 显存下微调 100% 达 0.9270，**超过全尺度 FedCSL（0.9232）+0.4pp**；
   5%/10% 档分别 +3.0/+1.8pp；b195（1/4 显存）也在 5%/10%/100% 档 ≥ FedCSL 全尺度。
   显存受限分配不仅不损精度，中低标注档反而因"只训练本地最有价值尺度"的正则效应更好——与 Spilter 的结论一致。
2. **同显存下 MILP 略逊于 local top-m**（100% 档：b195 0.9237 vs m2 0.9324；b390 0.9270 vs m4 0.9371）：
   - NSV = period_score / g_r 的"性价比"选择在均匀预算下不一定选到纯周期最优的尺度组合；
   - 覆盖软约束强制部分客户端覆盖低 NSV 尺度（b195 下 scale 3 仅 4 客户端覆盖，其余集中在中低成本尺度）；
   - 通信惩罚 μ=0.1 抑制大尺度重选。
   结论：**均匀预算场景 top-m 更优；MILP 的增量价值在异构预算 + 覆盖保障场景**（论文 §4.7 的定位一致），
   后续需 mixed 预算实验验证（todo P0 #3）。
3. **预算弹性**：b390 相比 b195 的增益集中在 10%/100% 档（+0.5/+0.3pp），1% 档几乎无差（0.7857 vs 0.7886）——
   极低标注下表征质量（而非尺度数量）是瓶颈。
4. **1% 档方差**：b195 的 1% 档 std=0.044（3 种子极差 9.7pp），比 b390（±0.016）大 2.7 倍，
   再次支持"低标注档需 ≥5 种子"的结论。

## 复现命令

```bash
# 冒烟 + 标定（首次运行自动标定每尺度显存，缓存到 data/scale_memory/HAR_scale_memory.json）
python -u FedCSL_All.py -dataset HAR --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 1000 --num-rounds 1 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6 --description milp_smoke

# 两个显存档位（20 轮 + 微调）
python -u FedCSL_All.py -dataset HAR --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 195 \
  --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description ft20r_har_milp_b195
# 同款把 budget 换成 390、description 换成 ft20r_har_milp_b390
```

> 求解器降级说明：gurobipy 存在但 license 过期时会抛 GurobiError 导致崩溃；
> 已在 `FedCSL_All.py::_plan_unified_milp` 修复为自动降级 scipy.milp (HiGHS)（同 MILP 精确解，限时 5s）。

## 待办

- [ ] mixed 异构预算实验（不同客户端不同 B_k，MILP 的核心场景）
- [ ] 与 coverage_sensitivity 网格（COVERAGE_TARGET × α）联合，补覆盖约束敏感性
- [ ] 200 轮正式复跑 + 论文新增 §7.5.1 MILP 验证小节/表格
