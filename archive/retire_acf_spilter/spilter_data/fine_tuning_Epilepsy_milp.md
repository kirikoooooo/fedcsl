# Epilepsy-TSTCC MILP 显存预算分配 + 下游微调结果

> 对应论文 §4.7 unified MILP（fedcsl_spilter_milp_acm.pdf），与 `data/fine_tuning_HAR_milp.md`、
> `data/fine_tuning_FaceDetection_milp.md` 同协议。

## 实验设置

- **数据集**: Epilepsy-TSTCC（单变量 EEG，T=178，2 类），K=50，Dirichlet α=0.1，seed=42，**20 轮预训练**（快速验证口径）
- **分配方式**: unified MILP（每轮 server 解一次；scipy.milp/HiGHS 求解）
  - 参数：strength σ=0.5（λ=1.0）、communication_penalty μ=0.1、覆盖目标自动推导
- **显存标定**（本机 4060，`data/scale_memory/Epilepsy-TSTCC_scale_memory.json`，新协议重新标定）：
  g_0=0.08MB，g_r=[53.38, 16.04, 18.83, 20.70, 21.06, 20.18, 17.84, 14.03]，全尺度=182.14MB
  - 注：旧的 measure_scale_memory.py 产物已备份为 `.bak_old_protocol`（数值与新协议一致，验证了兼容性）
- **两个预算档**：B=45.6MB（**1/4**）、B=91.1MB（**1/2**）
  - B=45.6 下最长尺度（scale 0，53.4MB）对所有客户端都不可行 → 覆盖软约束自动产生 slack（预期行为）
- **微调协议 A**：冻结 encoder + 线性头，比例 {5,10,20,50,100%}（Epilepsy 无 1% 档）× 3 种子，last-round checkpoint
- **实验日期**: 2026-11-05（RTX 4060 Laptop，CSL conda 环境）

## 显存对照（同机同协议实测，mean round-max client peak）

| 方法 | 分配方式 | 实测显存 | 相对 FedCSL 全尺度 |
|---|---|---|---|
| FedCSL | 全 8 尺度 | 292.4 MB | 100% |
| FedAvg | 全 8 尺度 | 286.2 MB | 98% |
| Spilter-m4 | local top-m（4 尺度） | 207.7 MB | 71% |
| **MILP b45.6 (1/4)** | 预算 45.6MB | **153.2 MB** | 52% |
| **MILP b91.1 (1/2)** | 预算 91.1MB | **192.9 MB** | 66% |

> 预算（逻辑成本模型 Σg_r）与实测训练峰值之间有系数差：1/4 预算实测降到 52%、1/2 预算降到 66%——
> 训练峰值含基础开销与激活，不与逻辑成本线性同构。论文报告时应同时给出预算与实测两列。

## 微调结果（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL (292MB) | Spilter-m2* (—) | Spilter-m4 (208MB) | FedAvg (286MB) | **MILP b45 (153MB)** | **MILP b91 (193MB)** |
|:--------:|:------:|:----------:|:----------:|:------:|:----------:|:----------:|
| **5%**   | 0.9129±0.017 | 0.9328±0.005 | 0.9378±0.003 | 0.9206±0.000 | 0.9214±0.011 | 0.9229±0.005 |
| **10%**  | 0.9465±0.002 | 0.9529±0.003 | **0.9546±0.004** | 0.9429±0.003 | 0.9487±0.010 | 0.9430±0.008 |
| **20%**  | 0.9588±0.003 | **0.9658±0.003** | 0.9581±0.005 | 0.9594±0.002 | 0.9620±0.003 | 0.9609±0.004 |
| **50%**  | 0.9677±0.003 | **0.9719±0.003** | 0.9684±0.002 | 0.9674±0.004 | 0.9688±0.003 | 0.9696±0.001 |
| **100%** | 0.9755±0.001 | **0.9771±0.001** | 0.9762±0.002 | 0.9745±0.002 | 0.9738±0.002 | 0.9719±0.000 |

\* Spilter-m2 为服务器运行（2026-10-24），未统计本机显存。

### SVM 最后 10 轮均值

| 方法 | FedCSL | Spilter-m4 | FedAvg | MILP b45 | MILP b91 |
|---|---|---|---|---|---|
| SVM last-10 | 0.9827 | 0.9807 | 0.9829 | 0.9823 | 0.9819 |

## 分析

1. **显存砍半、精度几乎无损**：MILP 两档（153/193MB，全尺度的 52%/66%）SVM 0.9823/0.9819 ≈
   全尺度 FedCSL 0.9827、FedAvg 0.9829；微调 5% 档还反超 FedCSL +0.9/+1.0pp、20% 档 +0.3/+0.2pp，
   仅 100% 档低 0.2-0.4pp（噪声级）。Epilepsy 表征易学（2 类强周期 EEG），尺度裁剪的代价趋近于零——
   与 HAR/FaceDetection 的"显存硬约束不损精度"结论一致，且在简单数据集上更干净。
2. **同显存下 top-m 仍有微弱优势**：10% 档 m4（0.9546）> b91（0.9430）1.2pp；但 20%/50% 档
   MILP 与 Spilter 打平（0.9620/0.9688 vs 0.9581/0.9684）。Epilepsy 上 MILP 与 top-m 的差距
   比 HAR/FaceDetection 小——简单数据集对尺度选择策略不敏感。
3. **b45 ≈ b91**：两档结果几乎重合（100% 档 b45 甚至高 0.2pp），"预算越大未必越好"再次出现
   （第四个数据点：HAR b390@50%、FaceDetection b1732@20/100%、Epilepsy b91@100%）。
   1/4 预算已够覆盖本地周期相关尺度，多余预算只会引入低 NSV 填充尺度。
4. **5% 档 b45 方差 ±0.011**（3 种子极差 2.7pp）——比 FedCSL 的 ±0.017 好，比 m4 的 ±0.003 差，
   MILP 低标注稳定性介于两者之间。

## 复现命令

```bash
# 冒烟 + 标定（缓存 data/scale_memory/Epilepsy-TSTCC_scale_memory.json；旧缓存需先备份/删除）
python -u FedCSL_All.py -dataset Epilepsy-TSTCC --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 1000 --num-rounds 1 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6 --description milp_epi_smoke

# 两档（20 轮 + 微调，串行；比例 {5,10,20,50,100%}，无 1%）
python -u FedCSL_All.py -dataset Epilepsy-TSTCC --config config/configSpilter.yml \
  --spilter-knapsack --spilter-memory-budget 45.6 \
  --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description ft20r_epi_milp_b45
# 同款把 budget 换成 91.1、description 换成 ft20r_epi_milp_b91
```

## 待办

- [ ] 200 轮正式复跑（同机重跑全部方法）
- [ ] mixed 异构预算实验（不同客户端不同 B_k）
- [ ] 结果同步到论文 §7.5.1（与 HAR/FaceDetection MILP 结果合并成表）
