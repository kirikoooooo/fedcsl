# HAR Mixed-m 实验（同轮内客户端异构 m）

## 实验设置

- **数据集**: HAR（9 通道 × 128 长度，6 类）
- **联邦设置**: K=10 客户端，Dirichlet α=0.1，200 通信轮，numEpoch=1，batch=32，lr=0.01，seed=42
- **m 分配**: 客户端 0-2 → m=4；客户端 3-6 → m=2；客户端 7-9 → m=1（`config/configSpilterMixed.yml`，平均 m=2.4）
- **尺度选择**: 每客户端按本地周期评分 top-m（`allocation_mode=local_score_topm`），stitched 拼接
- **评估**: 每轮测试集 SVM 准确率，报告最后 10 轮均值（与主矩阵口径一致）
- **实验日期**: 2026-11-23（本机 RTX 4060 Laptop，CSL conda 环境）
- **驱动脚本**: `scripts/spilter_mixed_har.sh`
- **原始日志**: `result/HAR/2026-11-23-00HAR_spilter_mixed_topm_dir0.1_*.txt`

## 结果

| 指标 | 数值 |
|---|---|
| 最后 10 轮 test SVM 均值 | **0.9256** |
| 最后 10 轮 max / min | 0.9260 / 0.9253 |
| 每轮最大客户端峰值显存 | 137~303 MB（客户端间因 m 不同而异） |

### 与均匀 m 对照（α=0.1 主矩阵口径，200 轮）

| 方法 | 最后 10 轮 SVM |
|---|---|
| Spilter m=2（均匀） | 0.9446 |
| Spilter m=4（均匀） | ~0.94（m2 略领先） |
| **Spilter mixed（3×m4 + 4×m2 + 3×m1）** | **0.9256** |

## 结论

1. **Mixed-m 可用但略低于均匀 m2**（-1.9pp）：3 个 m=1 客户端只训 1 个尺度，
   其上传的梯度信息量有限，对全局模型的贡献弱于均匀 m2 配置。
2. **显存异构性得到体现**：同一轮内客户端峰值显存 137~303 MB，m 与显存正相关，
   验证了"按客户端能力分配 m"的机制本身工作正常。
3. 论文 §7.5 limitation (ii)（"mixed per-client m_k has not been evaluated"）现在有了首个数据点：
   mixed-m 是可行的部署模式，但精度上更接近 m 的加权平均（m=1 客户端是主要拖累），
   对资源受限设备应优先给它们至少 m=2。

## 待办

- [ ] （可选）`SPILTER_RANDOM=1 DIR_ALPHA=1.0` 随机基线对照
- [ ] （可选）弱客户端 m=2 起底的 mixed 配置（3×m4 + 4×m2 + 3×m2）对比 m=1 起底
