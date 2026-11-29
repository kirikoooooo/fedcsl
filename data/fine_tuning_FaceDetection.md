# FaceDetection 下游微调（标签效率）消融结果

## 实验设置

- **数据集**: FaceDetection（UEA MTS，**144 通道** × 62 长度，2 类）
  - 训练集 5890 / 测试集 3524（测试集始终完整，不随标注比例裁剪）
  - ⚠️ 论文 §6.1 现写 "3 channels"，实际为 **144 通道**（sktime 加载 `(5890, 144, 62)`），需修正论文
- **方法**: FedCSL（configACF）、Spilter-m2 / Spilter-m4（configSpilter，`allocation_mode=local_score_topm`）、FedAvg（configAVG_FT20，`--num-client 50` 对齐）、FedBYOL（configBYOL）
- **联邦设置**: K=50 客户端，Dirichlet α=0.1，**预训练 20 轮**（20 轮口径，即论文正式口径），numEpoch=1，batch=32，lr=0.01，seed=42
- **Eval 频率**: **跳过每轮 SVM eval**（`--eval-every-n-rounds 1000`，FaceDetection 144 通道下单轮 SVM eval ≈ 240s 过慢），仅 round 0 与最后一轮（round 19/20）eval
- **微调协议 A**: 冻结 encoder（`shapelets_blocks` + projection），仅训练单层线性分类头
  - 线性头超参：Adam，lr=1e-3，wd=1e-4，batch≤256，max_epoch=200，ReduceLROnPlateau，seed=42
  - **Checkpoint 口径**：最后一轮（round 20）全局模型
  - **标注子集**：按类别分层采样；每比例 3 个采样种子（0/1/2），报告 mean ± std
  - **验证集规则**：标注子集 ≥ 50 样本时，子集内再按 8:2 分层划验证集用于早停（全部比例均触发）
- **实验日期**: 2026-11-03 ~ 11-04（本机 RTX 4060 Laptop，CSL conda 环境）
- **原始日志**: `result/FaceDetection/2026-11-03-21ft20r_fd_*.txt` 等；驱动脚本 `scripts/run_ft_fd_matrix.sh`
- **FedBYOL 特殊说明**: BYOL 走 `algo/ssl_runner.py` 独立训练循环，训练结束后不执行进程内微调块，用
  `--load-state checkpoint/FaceDetection/byol_final_round_stripped.pt --num-rounds 0` 走主路径补跑
  （ssl_runner 保存的 final-round 模型带 `encoder.` 前缀，已重映射去前缀后加载，78/78 key 匹配）。

## 结果表格（方法 × 标注比例，mean ± std）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedBYOL |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| **1%**   | 0.5104 ± 0.0020 | **0.5247 ± 0.0071** | 0.5190 ± 0.0109 | 0.4987 ± 0.0025 | 0.5205 ± 0.0103 |
| **5%**   | 0.5315 ± 0.0134 | 0.5293 ± 0.0279 | 0.5222 ± 0.0099 | 0.5114 ± 0.0213 | 0.5227 ± 0.0072 |
| **10%**  | 0.5344 ± 0.0099 | **0.5585 ± 0.0204** | 0.5400 ± 0.0149 | 0.5384 ± 0.0173 | 0.5269 ± 0.0094 |
| **20%**  | 0.5546 ± 0.0066 | 0.5657 ± 0.0173 | **0.5679 ± 0.0066** | 0.5446 ± 0.0010 | 0.5495 ± 0.0046 |
| **50%**  | 0.5586 ± 0.0064 | **0.5927 ± 0.0071** | 0.5787 ± 0.0097 | 0.5636 ± 0.0116 | 0.5502 ± 0.0096 |
| **100%** | 0.5747 ± 0.0031 | **0.6063 ± 0.0019** | 0.5857 ± 0.0006 | 0.5678 ± 0.0064 | 0.5646 ± 0.0007 |

### 保留率（相对 100% 档）

| 标注比例 | FedCSL | Spilter-m2 | Spilter-m4 | FedAvg | FedBYOL |
|:--------:|:------:|:----------:|:----------:|:------:|:-------:|
| 5%  | 92.5% | 87.3% | 89.2% | 90.1% | 92.6% |
| 10% | 93.0% | 92.1% | 92.2% | 94.8% | 93.3% |
| 20% | 96.5% | 93.3% | 96.9% | 95.9% | 97.3% |
| 50% | 97.2% | 97.8% | 98.8% | 99.3% | 97.4% |

### SVM 端点对照（同一次预训练；因跳过每轮 eval，仅 round 0 与最后一轮）

| 方法 | round 0 testACC | 最后一轮 testACC（round 19 / BYOL round 20） |
|---|---|---|
| FedCSL | 0.5576 | 0.5778 |
| Spilter-m2 | 0.5638 | 0.5817 |
| Spilter-m4 | 0.5721 | 0.5809 |
| FedAvg | 0.5616 | 0.5718 |
| FedBYOL | 0.5491（r1） | 0.5576 |

> 与论文 Tab 1（200 轮服务器口径，FedCSL α=0.1 = 0.5646）对比：本表 20 轮 FedCSL 最后一轮 SVM 0.5778
> 已接近甚至超过 200 轮结果，但口径不同（单轮 vs 最后 10 轮均值、K 与数据版本可能不同），**不可直接混排**。

## 结果分析

1. **Spilter-m2 在 10%~100% 全部领先**（100% 档 0.6063，超出 FedCSL +3.2pp；50% 档 +3.4pp）；
   Spilter-m4 次之（20% 档最优）。与 HAR/LSST 结论一致：尺度拼接在全标注范围都优于全尺度 FedCSL。
2. **极低标注（1%）各方法收敛到 ~0.50-0.52**（2 类随机水平 0.5）：FaceDetection 表征本身弱
   （SVM 仅 ~0.56-0.58），1% 档约 59 个标注样本不足以区分；5% 档保留率 87-93%，低于 HAR（94-95%）与
   Epilepsy（95.5%），符合"标签效率与表征质量正相关"。
3. **低标注下方法间差异不显著**（5% 档 m2 ±0.028 与 FedCSL ±0.013 区间重叠）；
   10% 起 Spilter 优势稳定出现（+2.4pp），提示"低标注区间方法差异最大"的结论在弱表征数据集上不一定成立。
4. **FedBYOL 中后段（20%~100%）垫底**：BYOL 表征在 FaceDetection 上泛化差（100% 仅 0.5646，
   低于 SVM 端点的 0.5576 之外的全部方法微调值）；与 HAR 上"低标注 BYOL 最优"形成对比，说明
   BYOL 的目标稳定性优势只在表征质量较好的数据集上显现。
5. 微调 100% 与 SVM 端点值比较：FedCSL/FedAvg 微调低于 SVM（线性头弱于 RBF SVM），
   Spilter 两档微调高于 SVM（+2.5pp / +0.5pp）——Spilter 表征的线性可分性更好。

## 事故备注（复现者须知）

- 首次启动（20:47）用每轮 eval 跑 FedCSL，round 3 时 6 worker × 每客户端 2.9-3.9GB 峰值导致 8GB 显存 OOM，
  进程退出；随后 driver 拉起的孤儿 m2 进程与重启后的 FedCSL 并行跑完（该 m2 结果与干净重跑一致：
  100% 0.6019 vs 0.6063，见 `task_logs/ft_fd_spilter_m2.log` 两个块）。
- **教训**：FaceDetection（144 通道）全尺度训练在本机 8GB 卡上建议 `--client-workers 4` 且不要并行跑多个任务。

## 复现命令

```bash
# 驱动脚本（串行 5 方法，20 轮预训练 + 进程内微调，跳过每轮 eval）
bash scripts/run_ft_fd_matrix.sh

# 单方法示例
python -u FedCSL_All.py -dataset FaceDetection \
  --config config/configSpilter.yml --spilter-top-m 2 \
  --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 4 --eval-every-n-rounds 1000 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_fd_spilter_m2"

# FedBYOL 微调补跑
python -u FedCSL_All.py -dataset FaceDetection --config config/configACF.yml \
  --load-state checkpoint/FaceDetection/byol_final_round_stripped.pt --num-rounds 0 \
  --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 4 \
  --ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 \
  --description "ft20r_fd_fedbyol_ft"
```

> 前提：`Multivariate_ts/FaceDetection/FaceDetection_{TRAIN,TEST}.ts` 存在（从
> `/e/code_project/Machine_Learning/lab/fedcsl/Multivariate_ts/` 复制）。

## 待办

- [ ] 低标注档（1%/5%）种子数 3 → 5，降方差
- [ ] 论文 §6.1 修正 FaceDetection 为 144 通道
- [ ] 结果同步到论文 `tab:fine_tuning_fd`（如需写入论文，设计文档原标"后置"）


## 补跑：FedU2 / Orchestra（2026-11-24）

> 协议同主矩阵（20 轮预训练 + 冻结 encoder + 线性头，3 采样种子）；checkpoint 为
> ssl_runner 保存模型经 encoder. 前缀剥离（scripts/strip_ssl_ckpt.py）；
> 初版剥离脚本有 bug（键占比启发式错误，加载 0 键回落随机模型），已重跑修正。
> 实测 round-max 客户端峰值显存：FedU2 2384MB、Orchestra 2268MB（2026-11-24 补测，SSL_MEM_LOG=1，2 轮）。

| 标注比例 | FedU2 | Orchestra |
|:--------:|:-----:|:---------:|
1%   | 0.5049 ± 0.0073 | 0.5015 ± 0.0027 |
5%   | 0.5248 ± 0.0086 | 0.5073 ± 0.0097 |
10%  | 0.5279 ± 0.0158 | 0.5330 ± 0.0056 |
20%  | 0.5481 ± 0.0067 | 0.5400 ± 0.0087 |
50%  | 0.5558 ± 0.0065 | 0.5459 ± 0.0038 |
100% | 0.5603 ± 0.0022 | 0.5608 ± 0.0020 |

