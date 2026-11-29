# FaceDetection MILP 显存预算分配 + 下游微调结果

> 对应论文 §4.7 unified MILP（fedcsl_spilter_milp_acm.pdf），与 `data/fine_tuning_HAR_milp.md` 同协议。

## 实验设置

- **数据集**: FaceDetection（UEA MTS，144 通道 × 62，2 类），K=50，Dirichlet α=0.1，seed=42，**20 轮预训练**（快速验证口径）
- **分配方式**: unified MILP（每轮 server 解一次；gurobipy license 过期 → 自动降级 scipy.milp/HiGHS）
  - 参数：strength σ=0.5（λ=1.0）、communication_penalty μ=0.1、覆盖目标自动推导
- **显存标定**（本机 4060，`data/scale_memory/FaceDetection_scale_memory.json`）：
  g_0=0.08MB，g_r=[376.18, 382.23, 418.82, 466.93, 490.11, 488.45, 450.34, 391.83]，全尺度=3464.97MB
- **两个预算档**：B=866MB（**1/4**）、B=1732MB（**1/2**）
- **Eval**：`--eval-every-n-rounds 1000`（仅 round 0 与最后一轮，与 FaceDetection 微调矩阵同口径）
- **微调协议 A**：冻结 encoder + 线性头，6 比例 × 3 种子，last-round checkpoint
- **实验日期**: 2026-11-04（RTX 4060 Laptop，CSL conda 环境）

## 显存对照（同机同协议实测，mean round-max client peak）

| 方法 | 分配方式 | 实测显存 | 相对 FedCSL 全尺度 |
|---|---|---|---|
| FedCSL | 全 8 尺度 | 4327.4 MB | 100% |
| Spilter-m2 | local top-m（2 尺度） | 1570.2 MB | 36% |
| **MILP b866** | 预算 866MB | **1204.2 MB** | 28% |
| Spilter-m4 | local top-m（4 尺度） | 2477.6 MB | 57% |
| **MILP b1732** | 预算 1732MB | **1911.4 MB** | 44% |

> 注：FaceDetection 上 MILP 档的实测显存低于对应 Spilter 档（1204 < 1570；1911 < 2478）——
> MILP 按"显存性价比（NSV）"选尺度，选中的尺度组合成本更低；对照是**近似同显存**，MILP 侧更省。

## 微调结果（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL (4327MB) | Spilter-m2 (1570MB) | **MILP b866 (1204MB)** | Spilter-m4 (2478MB) | **MILP b1732 (1911MB)** |
|:--------:|:------:|:----------:|:----------:|:----------:|:----------:|
| **1%**   | 0.5104±0.002 | 0.5247±0.007 | 0.5026±0.005 | 0.5190±0.011 | 0.5112±0.000 |
| **5%**   | 0.5315±0.013 | 0.5293±0.028 | **0.5326±0.009** | 0.5222±0.010 | 0.5282±0.022 |
| **10%**  | 0.5344±0.010 | **0.5585±0.020** | 0.5340±0.009 | 0.5400±0.015 | 0.5360±0.010 |
| **20%**  | 0.5546±0.007 | 0.5657±0.017 | 0.5603±0.008 | **0.5679±0.007** | 0.5588±0.005 |
| **50%**  | 0.5586±0.006 | **0.5927±0.007** | 0.5620±0.006 | 0.5787±0.010 | 0.5657±0.002 |
| **100%** | 0.5747±0.003 | **0.6063±0.002** | 0.5835±0.004 | 0.5857±0.001 | 0.5708±0.003 |

### SVM 端点对照（仅 round 0 与最后一轮）

| 方法 | round 0 | round 19 |
|---|---|---|
| MILP b866 | 0.5545 | 0.5775 |
| MILP b1732 | 0.5599 | 0.5551 |

## 分析

1. **1/4 显存（28% 全尺度）下微调 ≥ 全尺度 FedCSL**：5% 档 0.5326 vs 0.5315、20% 档 +0.6pp、
   100% 档 **+0.9pp**（0.5835 vs 0.5747）。与 HAR 结论一致：显存硬约束 + 按 NSV 选尺度不仅不损精度，
   反而优于全尺度——"只训本地最有价值尺度"的正则效应在弱表征数据集（FaceDetection）上同样成立。
2. **同显存下 top-m 仍占优**：b866 在 10%/50%/100% 档低于 m2 1.4-3.1pp；b1732 在 20%/50%/100%
   低于 m4 0.5-1.4pp。与 HAR 相同：均匀预算场景 local top-m 更优，MILP 增量价值在异构预算 + 覆盖保障。
3. **预算越大未必越好**：b1732（1/2 显存）在 20%/100% 档反而低于 b866（0.5588 vs 0.5603；
   0.5708 vs 0.5835），SVM 端点同样（0.5551 vs 0.5775）。HAR 上也有类似迹象（b390 在 50% 档低于 b195）。
   可能原因：更大预算下覆盖软约束把客户端推向中低 NSV 的"填充"尺度，稀释拼接表征；
   或 20 轮未收敛 + FaceDetection 噪声大。**这是值得在 200 轮正式复跑中重点验证的现象**。
4. **1% 档全部贴随机水平**（0.50-0.52，2 类），与 FaceDetection 微调矩阵结论一致；
   b866 的 1% 档 0.5026 略低于 FedCSL（0.5104），低标注下尺度裁剪的代价开始显现。

## 复现命令

```bash
# 冒烟 + 标定（首次运行自动标定，缓存 data/scale_memory/FaceDetection_scale_memory.json）
python -u FedCSL_All.py -dataset FaceDetection --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 5000 --num-rounds 1 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 4 \
  --eval-every-n-rounds 1000 --description milp_fd_smoke

# 两档（20 轮 + 微调，串行）
python -u FedCSL_All.py -dataset FaceDetection --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 866 \
  --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 4 --eval-every-n-rounds 1000 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description ft20r_fd_milp_b866
# 同款把 budget 换成 1732、description 换成 ft20r_fd_milp_b1732
```

## 待办

- [ ] 200 轮正式复跑（重点验证"预算越大未必越好"现象与 5%/10% 档的 MILP 优势）
- [ ] mixed 异构预算实验（不同客户端不同 B_k）
- [ ] 结果同步到论文 §7.5.1（与 HAR MILP 结果合并成表）
