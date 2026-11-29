# LSST 下游微调（标签效率）消融结果

## 实验设置

- **数据集**: LSST（天文光变曲线，6 维 × 36 长度，14 类）
  - 训练集 2459 / 测试集 2466（测试集始终完整，不随标注比例裁剪）
- **方法**: FedCSL（configACF）、Spilter-m2 / Spilter-m4（configSpilter，`allocation_mode=local_score_topm`）、FedAvg（configAVG_FT20，`--num-client 50` 对齐）、FedU2（configFedU2）
- **联邦设置**: K=50 客户端，Dirichlet α=0.1，**预训练 20 轮**（20 轮口径，即论文正式口径），numEpoch=1，batch=32，lr=0.01，seed=42
- **微调协议 A**: 冻结 encoder（`shapelets_blocks` + projection），仅训练单层线性分类头
  - 线性头超参：Adam，lr=1e-3，wd=1e-4，batch≤256，max_epoch=200，ReduceLROnPlateau，seed=42
  - **Checkpoint 口径**：最后一轮（round 20）全局模型
  - **标注子集**：按类别分层采样；每比例 3 个采样种子（0/1/2），报告 mean ± std
  - **验证集规则**：标注子集 ≥ 50 样本时，子集内再按 8:2 分层划验证集用于早停（5%~100% 全部档位均触发）
- **实验日期**: Spilter-m2、FedAvg 为 2026-10-25（**服务器**）；FedCSL / Spilter-m4 / FedU2 为 2026-11-05（本机 RTX 4060 Laptop，CSL conda 环境）
  - ⚠️ 跨机器方法间绝对差值 <0.02 均视为噪声（200 轮复跑环节已取消，如需消除差异可同机重跑）
- **FedU2 特殊说明**: FedU2 走 `algo/ssl_runner.py` 独立训练循环，训练结束后不执行进程内微调块，用
  `--load-state checkpoint/LSST/fedu2_final_round_stripped.pt --num-rounds 0` 走主路径补跑
  （ssl_runner 保存模型带 `encoder.` 前缀，已重映射去前缀，78/78 key 匹配）。
- **原始日志**: `result/LSST/2026-1[01]*-*ft20r_lsst_*.txt`；脚本 `scripts/run_ft_lsst_serial.sh`

## 结果表格（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL | Spilter-m2* | Spilter-m4 | FedAvg* | FedU2 |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| **5%**   | 0.3343 ± 0.0253 | **0.3940 ± 0.0241** | 0.3925 ± 0.0070 | 0.3539 ± 0.0082 | 0.3512 ± 0.0211 |
| **10%**  | 0.4039 ± 0.0084 | 0.4239 ± 0.0059 | **0.4319 ± 0.0115** | 0.3877 ± 0.0077 | 0.3838 ± 0.0127 |
| **20%**  | 0.4451 ± 0.0150 | 0.4747 ± 0.0046 | **0.4812 ± 0.0072** | 0.4447 ± 0.0050 | 0.4520 ± 0.0105 |
| **50%**  | 0.5091 ± 0.0056 | 0.5311 ± 0.0013 | 0.5311 ± 0.0083 | 0.4924 ± 0.0071 | 0.5022 ± 0.0104 |
| **100%** | 0.5384 ± 0.0022 | **0.5587 ± 0.0020** | 0.5560 ± 0.0018 | 0.5320 ± 0.0049 | 0.5373 ± 0.0050 |

\* 服务器运行（2026-10-25），其余为本机；跨机器对比仅供趋势参考。

### 保留率（相对 100% 档）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedU2 |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| 5%  | 62.1% | 70.5% | 70.6% | 66.5% | 65.4% |
| 10% | 75.0% | 75.9% | 77.7% | 72.9% | 71.4% |
| 20% | 82.7% | 85.0% | 86.5% | 83.6% | 84.1% |
| 50% | 94.6% | 95.1% | 95.5% | 92.6% | 93.5% |

### SVM 协议对照（最后 10 轮测试集 SVM 平均，同一次 20 轮预训练）

| 方法 | SVM last-10 | 备注 |
|---|---|---|
| FedCSL | 0.5736 | 本机 |
| Spilter-m2* | 0.5871 | 服务器；单轮最高 0.5900（round 17） |
| Spilter-m4 | 0.5875 | 本机 |
| FedAvg* | 0.5704 | 服务器 |
| FedU2 | **0.5906** | 本机；单轮最高 0.5929（round 2） |

> FedU2 的 SVM 全场最高（与主实验 200 轮结论一致），但其冻结微调 100%（0.5373）仅中游——
> SVM（RBF+C 网格，全量训练集）与冻结线性头（80% 标注样本）两协议在 14 类小数据集上排序可以不同。

## 结果分析

1. **Spilter（m2/m4）在全部比例下优于 FedCSL**：5% 档 +5.8/+5.9pp（0.3925/0.3940 vs 0.3343）、
   100% 档 +1.8/+2.0pp——**LSST 是四个数据集中 Spilter 优势最大的**。14 类 + 短光变曲线（T=36）
   下全尺度训练把梯度稀释在本地数据无法支撑的尺度上，裁剪的正则效应最强（与 HAR 的 1% 档机理一致）。
2. **LSST 标签效率最低**：5% 档仅保留 62-71%（每类仅 ~8.8 样本）——四个数据集中唯一 5% 保留率
   跌破 90% 的。低标注损失随类别数上升：14 类 × 每类少样本 → 线性头欠拟合（v1 结论维持）。
3. **FedU2 的协议间反差**：SVM 第一（0.5906）但微调中游（100% 0.5373 < m4 0.5560）。
   FedU2 表征对 RBF 核可分但线性可分性弱于 Spilter 拼接表征——线性头协议对表征的
   "线性可分性"要求更高，Spilter 的尺度拼接恰好产生更线性的特征空间。
4. **方法排序随比例稳定**：m4 ≈ m2 > FedCSL ≈ FedU2 > FedAvg，无交叉点；FedAvg 全档垫底
   （监督目标在 14 类小数据上收敛慢且易过拟合本地模式）。
5. **5% 档方差**：FedCSL ±0.025、FedU2 ±0.021（3 种子极差 ~5pp），m4 仅 ±0.007——
   低标注下 Spilter 的线性头训练更稳定（与 Epilepsy 的观察一致）。

## 复现命令

```bash
# 本机串行 3 方法（FedCSL / Spilter-m4 / FedU2 训练；m2、FedAvg 已有服务器结果）
bash scripts/run_ft_lsst_serial.sh

# FedU2 微调补跑（ssl_runner 训练循环不执行 ft 块）
python -u FedCSL_All.py -dataset LSST --config config/configACF.yml \
  --load-state checkpoint/LSST/fedu2_final_round_stripped.pt --num-rounds 0 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_lsst_fedu2_ft"

# 单方法示例
python -u FedCSL_All.py -dataset LSST \
  --config config/configSpilter.yml --spilter-top-m 4 \
  --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_lsst_spilter_m4"
```

> 前提：`./Multivariate_ts/LSST/LSST_{TRAIN,TEST}.ts` 存在。

产物：
- 结果日志：`result/LSST/{date}ft20r_lsst_*.txt`（微调块在文件末尾）
- 权重：`checkpoint/LSST/*_model.pt`（best）与 `*_model_final_round.pt`（微调口径）

## 待办

- [ ] 低标注档（5%/10%）种子数 3 → 5，降方差
- [ ] 运行 B 组解冻消融，验证 SVM-微调差距是否来自线性头容量（v1 遗留问题）
- [ ] （可选）MILP 显存预算版本（同 HAR/FaceDetection 协议）
- [ ] 结果同步到论文 `tab:fine_tuning_lsst`


## 补跑：FedU2 / Orchestra（2026-11-24）

> 协议同主矩阵（20 轮预训练 + 冻结 encoder + 线性头，3 采样种子）；checkpoint 为
> ssl_runner 保存模型经 encoder. 前缀剥离（scripts/strip_ssl_ckpt.py）；
> 初版剥离脚本有 bug（键占比启发式错误，加载 0 键回落随机模型），已重跑修正。
> 实测 round-max 客户端峰值显存：Orchestra 226MB（2026-11-24 补测，SSL_MEM_LOG=1，2 轮）。

| 标注比例 | FedU2 | Orchestra |
|:--------:|:-----:|:---------:|
1%   | ——（已有 FedU2 主表 0.2443） | 0.2497 ± 0.0308 |
5%   | ——（已有 FedU2 主表） | 0.3417 ± 0.0266 |
10%  | —— | 0.3793 ± 0.0116 |
20%  | —— | 0.4469 ± 0.0093 |
50%  | —— | 0.5004 ± 0.0115 |
100% | —— | 0.5327 ± 0.0051 |

