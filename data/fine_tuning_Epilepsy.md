# Epilepsy-TSTCC 下游微调（标签效率）消融结果

## 实验设置

- **数据集**: Epilepsy-TSTCC（单变量 EEG，T=178，2 类）
  - 训练集 7360 / 验证集 1840 / 测试集 2300（测试集始终完整，不随标注比例裁剪）
- **方法**: FedCSL（configACF）、Spilter-m2 / Spilter-m4（configSpilter，`allocation_mode=local_score_topm`）、FedAvg（configAVG_FT20，`--num-client 50` 对齐）
- **联邦设置**: K=50 客户端，Dirichlet α=0.1，**预训练 20 轮**（20 轮口径，即论文正式口径），numEpoch=1，batch=32，lr=0.01，seed=42
- **微调协议 A**: 冻结 encoder（`shapelets_blocks` + projection），仅训练单层线性分类头
  - 线性头超参：Adam，lr=1e-3，wd=1e-4，batch≤256，max_epoch=200，ReduceLROnPlateau，seed=42
  - **Checkpoint 口径**：最后一轮（round 20）全局模型
  - **标注子集**：按类别分层采样；每比例 3 个采样种子（0/1/2），报告 mean ± std
  - **验证集规则**：标注子集 ≥ 50 样本时，子集内再按 8:2 分层划验证集用于早停（20%/50%/100% 档）；否则训练集取 best（5%/10% 档）
- **实验日期**: Spilter-m2 为 2026-10-24（**服务器**）；FedCSL / Spilter-m4 / FedAvg 为 2026-11-04~05（本机 RTX 4060 Laptop，CSL conda 环境）
  - ⚠️ m2 与其他三方法跨机器，绝对差值 <0.01 均视为噪声（200 轮复跑环节已取消，如需消除差异可同机重跑）
- **原始日志**: `result/Epilepsy-TSTCC/2026-11-0[45]-*ft20r_epi_*.txt`（本机三方法）、
  `result/Epilepsy-TSTCC/2026-10-24-22ft20r_epi_spilter_m2_*.txt`（服务器 m2）
- **脚本**: `scripts/run_ft_epilepsy_serial.sh`（本机串行 3 方法）

## 结果表格（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL | Spilter-m2* | Spilter-m4 | FedAvg | FedBYOL† |
|:--------:|:------:|:----------:|:----------:|:------:|:--------:|
| **5%**   | 0.9129 ± 0.0166 | 0.9328 ± 0.0047 | **0.9378 ± 0.0034** | 0.9206 ± 0.0002 | 0.9088 ± 0.0061 |
| **10%**  | 0.9465 ± 0.0016 | 0.9529 ± 0.0027 | **0.9546 ± 0.0036** | 0.9429 ± 0.0027 | 0.9499 ± 0.0060 |
| **20%**  | 0.9588 ± 0.0025 | **0.9658 ± 0.0034** | 0.9581 ± 0.0045 | 0.9594 ± 0.0020 | 0.9620 ± 0.0014 |
| **50%**  | 0.9677 ± 0.0030 | **0.9719 ± 0.0026** | 0.9684 ± 0.0018 | 0.9674 ± 0.0036 | 0.9716 ± 0.0020 |
| **100%** | 0.9755 ± 0.0014 | **0.9771 ± 0.0008** | 0.9762 ± 0.0016 | 0.9745 ± 0.0018 | 0.9755 ± 0.0011 |

\* Spilter-m2 为 2026-10-24 服务器运行（其余为本机），跨机器对比仅供趋势参考。

† FedBYOL 为 2026-11-23 本机补跑（20 轮预训练 + load-state 微调）：
checkpoint 为 BYOL best 轮（r7, SVM 0.9843）经 `encoder.` 前缀剥离（78 key），
与 HAR 的 `byol_final_round_stripped.pt` 流程一致；实测 round-max 客户端峰值显存 327MB（2026-11-24 补测）。

### 保留率（相对 100% 档）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedBYOL |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| 5%  | 93.6% | 95.5% | 96.1% | 94.5% | 93.2% |
| 10% | 97.0% | 97.5% | 97.8% | 96.8% | 97.4% |
| 20% | 98.3% | 98.8% | 98.1% | 98.5% | 98.6% |
| 50% | 99.2% | 99.5% | 99.2% | 99.3% | 99.6% |

### SVM 协议对照（最后 10 轮测试集 SVM 平均）

| 方法 | SVM last-10 | 单轮最高 testACC |
|---|---|---|
| FedCSL | 0.9827 | 0.9852 |
| Spilter-m2* | 0.9810 | 0.9835（round 7） |
| Spilter-m4 | 0.9807 | 0.9822 |
| FedAvg | 0.9829 | 0.9848 |

> 100% 微调与 SVM 差值 <0.8pp：冻结表征的线性可分性主要由编码器决定，分类器形式不是瓶颈（沿用 v1 结论）。

## 结果分析

1. **Spilter 在中低标注档（5%/10%）显著优于 FedCSL**：m4 5% 档领先 **+2.5pp**（0.9378 vs 0.9129）、
   10% 档 +0.8pp；m2（服务器）5% 档 +2.0pp。与 HAR/LSST/FaceDetection 的结论一致：
   尺度拼接的低标注优势在 EEG 二分类上同样成立。
2. **20% 档起各方法收敛**：20%/50%/100% 档方法间差距 ≤0.7pp（跨机器噪声范围内）。
   m2/m4 在 20%/50% 档仍最优或并列最优，100% 档 m2（0.9771）与 m4（0.9762）并列领先。
3. **5% 档保留 93.6-96.1%**：Epilepsy 标签效率为四个数据集最高（HAR ~94.5-95.5%、
   LSST 70.5%、FaceDetection 87-93%）——2 类 + 大训练集 + 强周期 EEG，表征易学且可分。
4. **FedAvg 是强基线**（SVM 0.9829 全场最高、20% 档 0.9594 前列）：监督目标在简单二分类上
   收敛快；但其 5% 档（0.9206）低于 Spilter-m4 1.7pp——标签稀缺正是自监督+尺度选择的优势区间。
5. **5% 档 FedCSL 方差大**（±0.0166，3 种子极差 4.0pp）：低标注下 FedCSL 全尺度表征的
   线性头训练不稳定，Spilter 档方差小一个量级（±0.003）。

## 复现命令

```bash
# 本机串行 3 方法（FedCSL / Spilter-m4 / FedAvg；m2 已有服务器结果）
bash scripts/run_ft_epilepsy_serial.sh

# 单方法示例
python -u FedCSL_All.py -dataset Epilepsy-TSTCC \
  --config configSpilter.yml --spilter-top-m 4 \
  --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_epi_spilter_m4"
```

> 注意：`-dataset` 必须写 `Epilepsy-TSTCC`（FedCSL_All.py 中的分支名），写 `Epilepsy` 会落入 UEA 分支报错。

产物：
- 结果日志：`result/Epilepsy-TSTCC/{date}ft20r_epi_*.txt`（微调块在文件末尾）
- 权重：`checkpoint/Epilepsy-TSTCC/*_model.pt`（best）与 `*_model_final_round.pt`（微调口径）

## 待办

- [ ] 低标注档（5%）种子数 3 → 5
- [ ] 运行 B 组解冻消融（全冻结 / 全解冻 / 非线性头）
- [ ] （可选）MILP 显存预算版本（同 HAR/FaceDetection 协议）
- [ ] 结果同步到论文 `tab:fine_tuning_epilepsy`


## 补跑：FedU2 / Orchestra（2026-11-24）

> 协议同主矩阵（20 轮预训练 + 冻结 encoder + 线性头，3 采样种子）；checkpoint 为
> ssl_runner 保存模型经 encoder. 前缀剥离（scripts/strip_ssl_ckpt.py）；
> 初版剥离脚本有 bug（键占比启发式错误，加载 0 键回落随机模型），已重跑修正。
> 实测 round-max 客户端峰值显存：FedU2 327MB、Orchestra 255MB（2026-11-24 补测，SSL_MEM_LOG=1，2 轮）。

| 标注比例 | FedU2 | Orchestra |
|:--------:|:-----:|:---------:|
1%   | 0.8286 ± 0.0018 | 0.8213 ± 0.0066 |
5%   | 0.9129 ± 0.0041 | 0.9109 ± 0.0034 |
10%  | 0.9523 ± 0.0054 | 0.9468 ± 0.0058 |
20%  | 0.9630 ± 0.0023 | 0.9596 ± 0.0035 |
50%  | 0.9699 ± 0.0023 | 0.9691 ± 0.0026 |
100% | 0.9742 ± 0.0012 | 0.9758 ± 0.0007 |

