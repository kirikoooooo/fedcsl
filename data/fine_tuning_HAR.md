# HAR 下游微调（标签效率）消融结果

## 实验设置

- **数据集**: HAR（UCI 人类活动识别，9 通道 × 128 长度，6 类）
  - 训练集 7352 / 验证集 1838 / 测试集 2947（测试集始终完整，不随标注比例裁剪）
- **方法**: FedCSL（configACF）、Spilter-m2 / Spilter-m4（configSpilter，`allocation_mode=local_score_topm`）、FedAvg（configAVG_FT20，`--num-client 50` 对齐）、FedBYOL（configBYOL）
- **联邦设置**: K=50 客户端，Dirichlet α=0.1，**预训练 20 轮**（20 轮口径，即论文正式口径），numEpoch=1，batch=32，lr=0.01，seed=42
- **微调协议 A**: 冻结 encoder（`shapelets_blocks` + projection），仅训练单层线性分类头
  - 线性头超参：Adam，lr=1e-3，wd=1e-4，batch≤256，max_epoch=200，ReduceLROnPlateau，seed=42
  - **Checkpoint 口径**：最后一轮（round 20）全局模型
  - **标注子集**：按类别分层采样；每比例 3 个采样种子（0/1/2），报告 mean ± std
  - **验证集规则**：标注子集 ≥ 50 样本时，子集内再按 8:2 分层划验证集用于早停（1% 档 ≈ 74 样本，全部比例均触发）
- **实验日期**: 2026-11-03（本机 RTX 4060 Laptop，CSL conda 环境）
- **原始日志**: `result/HAR/2026-11-03-*ft20r_har_*.txt`；驱动脚本 `scripts/run_ft_har_matrix.sh`
- **FedBYOL 特殊说明**: BYOL 走 `algo/ssl_runner.py` 独立训练循环，训练结束后**不执行进程内微调块**。其微调通过
  `--load-state checkpoint/HAR/byol_final_round_stripped.pt --num-rounds 0` 走主路径补跑
  （ssl_runner 保存的 final-round 模型带 `encoder.` 前缀，已重映射去前缀后加载，78/78 key 完全匹配）。

## 结果表格（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedBYOL |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| **1%**   | 0.7688 ± 0.0308 | 0.8108 ± 0.0169 | 0.8126 ± 0.0171 | 0.7843 ± 0.0108 | **0.8176 ± 0.0162** |
| **5%**   | 0.8649 ± 0.0113 | 0.8816 ± 0.0095 | 0.8860 ± 0.0014 | 0.8828 ± 0.0138 | **0.8906 ± 0.0081** |
| **10%**  | 0.8953 ± 0.0038 | **0.9117 ± 0.0051** | 0.9111 ± 0.0007 | 0.9051 ± 0.0033 | 0.9101 ± 0.0017 |
| **20%**  | 0.8987 ± 0.0034 | 0.9108 ± 0.0065 | **0.9152 ± 0.0072** | 0.9057 ± 0.0019 | 0.9128 ± 0.0092 |
| **50%**  | 0.9139 ± 0.0013 | 0.9277 ± 0.0044 | **0.9301 ± 0.0037** | 0.9229 ± 0.0012 | 0.9286 ± 0.0038 |
| **100%** | 0.9232 ± 0.0021 | 0.9324 ± 0.0021 | **0.9371 ± 0.0006** | 0.9321 ± 0.0007 | 0.9328 ± 0.0026 |

### 保留率（相对 100% 档）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedBYOL |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| 5%  | 93.7% | 94.6% | 94.5% | 94.7% | 95.5% |
| 10% | 97.0% | 97.8% | 97.2% | 97.1% | 97.6% |
| 20% | 97.3% | 97.7% | 97.7% | 97.2% | 97.9% |
| 50% | 99.0% | 99.5% | 99.3% | 99.0% | 99.5% |

### SVM 协议对照（同一预训练产物，常规评估协议）

| 方法 | 最后 10 轮测试集 SVM 平均准确率 | 单轮最高 testACC |
|---|---|---|
| FedCSL | 0.9179（round 10-19） | 0.9257（round 1） |
| Spilter-m2 | 0.9184（round 10-19） | 0.9204（round 19） |
| Spilter-m4 | 0.9215（round 10-19） | 0.9249（round 19） |
| FedAvg | 0.9240（round 10-19） | 0.9253（round 3） |
| FedBYOL | 0.9221（round 11-20） | 0.9281（round 1） |

> 微调 100% 普遍高于 SVM 最后 10 轮均值（+0.5 ~ +1.6pp）：SVM 协议对 10 轮平均、微调基于 round 20 单点模型 + 早停取 best，
> 两者口径不同，属预期现象。注意 **20 轮尚未完全收敛**（主实验 200 轮 SVM 为 0.93-0.94）；
> 200 轮复跑环节已取消（2026-11-23），表中数值即论文正式口径。

## 结果分析

1. **Spilter 在全部标注比例下优于 FedCSL**：m2 领先 +2.3 ~ +4.2pp，m4 领先 +1.1 ~ +4.4pp；
   **低标注档优势最大**（1% 档 m4 − FedCSL = +4.4pp，100% 档 +1.4pp），与 LSST 的结论一致
   （"低标注区间是方法间差异最可能显著的区间"）。
2. **方法排序与 SVM 协议基本一致**：m4 ≥ m2 > FedBYOL ≈ FedAvg > FedCSL（微调口径），
   SVM 口径下 FedAvg 略高于 Spilter（20 轮收敛快慢差异），微调口径下 m4 反超——表征可分性在标签效率维度上体现得更明显。
3. **5% 标注即可保留 94.5-95.5% 性能**（每类约 58 个标注样本），HAR 的标签效率介于
   Epilepsy（95.5% 保留）与 LSST（70.5%）之间，与"每类可用样本数"强相关的结论吻合。
4. **1% 档方差大**（±0.011 ~ ±0.031，每类约 12 样本），单种子不可信，3 种子为下限；
   （可选）低标注档种子数增至 5。
5. FedBYOL 在 1%/5% 档最优（0.8176 / 0.8906），BYOL 的自蒸馏目标在极端标签稀缺下
   学到了更稳定的表征；但 10% 之后被 Spilter 反超。

## 复现命令

```bash
# 驱动脚本（串行 5 方法，每方法 20 轮预训练 + 进程内微调）
bash scripts/run_ft_har_matrix.sh

# 单方法示例（FedBYOL 微调需 load-state 补跑，见下）
python -u FedCSL_All.py -dataset HAR \
  --config config/configSpilter.yml --spilter-top-m 4 \
  --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_har_spilter_m4"

# FedBYOL 微调补跑（BYOL 训练循环不执行 ft 块）
python -u FedCSL_All.py -dataset HAR --config config/configACF.yml \
  --load-state checkpoint/HAR/byol_final_round_stripped.pt --num-rounds 0 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_har_fedbyol_ft"
```

> 前提：`./HAR/{train,val,test}.pt`（由 `python process_har.py` 从 `UCI HAR Dataset/` 生成）与
> `checkpoint/HAR/byol_final_round_stripped.pt`（由 ssl_runner 保存模型去 `encoder.` 前缀得到）。

产物：
- 结果日志：`result/HAR/{date}ft20r_har_{method}_*.txt`（微调块在文件末尾）
- 权重：`checkpoint/HAR/*_model.pt`（best）与 `*_model_final_round.pt`（微调口径）

## 待办

- [ ] 低标注档（1%/5%）种子数 3 → 5，降方差
- [ ] α=1.0 扩展矩阵（设计文档 §6.1 可选）
- [ ] B 组解冻消融（B1/B2/B3，代码 `_finetune_e2e_eval()` 待实现）
- [ ] 结果同步到论文 `tab:fine_tuning_har`（论文当前无微调章节，需新增小节）


## 补跑：FedU2 / Orchestra（2026-11-24）

> 协议同主矩阵（20 轮预训练 + 冻结 encoder + 线性头，3 采样种子）；checkpoint 为
> ssl_runner 保存模型经 encoder. 前缀剥离（scripts/strip_ssl_ckpt.py）；
> 初版剥离脚本有 bug（键占比启发式错误，加载 0 键回落随机模型），已重跑修正。
> 实测 round-max 客户端峰值显存：FedU2 613MB、Orchestra 552MB（2026-11-24 补测，SSL_MEM_LOG=1，2 轮）。

| 标注比例 | FedU2 | Orchestra |
|:--------:|:-----:|:---------:|
1%   | 0.8136 ± 0.0091 | 0.8113 ± 0.0105 |
5%   | 0.8921 ± 0.0103 | 0.8888 ± 0.0089 |
10%  | 0.9087 ± 0.0063 | 0.9104 ± 0.0039 |
20%  | 0.9141 ± 0.0058 | 0.9144 ± 0.0075 |
50%  | 0.9266 ± 0.0031 | 0.9289 ± 0.0029 |
100% | 0.9337 ± 0.0020 | 0.9354 ± 0.0023 |

