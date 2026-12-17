# 联邦自监督（FedSSL / FURL）对照方法来源

> **硬规则**：只收录论文/开源里**明确做联邦+无监督/自监督表征**的方法；禁止把单机 SSL 自行套 FedAvg 当新基线。  
> 仓库已有：`FedBYOL`、`Orchestra`、`FedU2`（及旁路 `PatchTST`）。下列 **10 个**为拟新增进 `ssl_runner` 的对照。

| # | 方法名（algo） | 论文 | 开源 | 要点（相对「裸 SSL+FedAvg」） |
|---|---|---|---|---|
| 1 | `fedsimclr` | EasyFL FedSSL / FedU 系：Zhuang et al., ICCV'21 & ICLR'22 FedEMA 文中的联邦 SimCLR；FedX (ECCV'22) 亦作 FedSimCLR 基线 | [EasyFL/fedssl](https://github.com/EasyFL-AI/EasyFL/tree/master/applications/fedssl) | 联邦 SSL 框架内命名的 SimCLR 路径 |
| 2 | `fedmoco` / `fedmocov2` | 同上 EasyFL FedSSL | 同上 | 联邦 MoCo(v1/v2)，动量队列在联邦设定下 |
| 3 | `fedsimsiam` | 同上 EasyFL FedSSL | 同上 | 联邦 SimSiam |
| 4 | `fedu` | Zhuang et al., **ICCV'21** Collaborative Unsupervised Visual Representation Learning | EasyFL FedSSL | **DAPU**：按散度决定是否更新 predictor（≠ FedU2） |
| 5 | `fedema` | Zhuang et al., **ICLR'22** Divergence-aware Federated Self-Supervised Learning | EasyFL FedSSL | **dynamic EMA / DAPU + auto scaler** |
| 6 | `fedx` | Han et al., **ECCV'22** FedX: Unsupervised FL with Cross KD | [Sungwon-Han/FEDX](https://github.com/Sungwon-Han/FEDX) | 双边知识蒸馏 + 对比 |
| 7 | `orchestra_specloss` | Lubana et al., **ICML'22** Orchestra 仓库中的联邦 SpecLoss 对照 | [akhilmathurs/orchestra](https://github.com/akhilmathurs/orchestra) | 论文配套联邦无监督对照（非自造） |
| 8 | `fedca` | Zhang et al., **FITEE'23** / arXiv:2010.08982 Federated Unsupervised Representation Learning | 算法见论文（公开实现较少） | **字典 negatives + 对齐模块** |
| 9 | `ldawa` | Rehman et al., **ICCV'23** L-DAWA | [yasar-rehman/L-DAWA](https://github.com/yasar-rehman/L-DAWA) | 层间散度感知聚合（FedSSL 设定） |
| 10 | `fedprotocl` | FedX (ECCV'22) 文中命名的 **FedProtoCL** 无监督联邦对照 | FedX 实验设定 / ProtoCL 联邦化在文中定义 | 原型对比联邦无监督基线 |

## 明确不收录（本次纠偏）

- 单机 **Barlow / VICReg / NNCLR / DINO / W-MSE / TiCo** 自行 + FedAvg（无对应 FedSSL 主论文）
- **MOON / FedProx / FedProc** 等监督或「有标签原型对比」主设定
- **FedUV**（CVPR'24 异质监督 FL，非 SSL 主设定）

## 实现约定

1. 每方法在代码/配置旁注释 **论文 + 仓库 URL**。  
2. 聚合/本地损失尽量对齐开源或论文伪代码；backbone 仍用本仓库 shapelet encoder 以便与 FedCSL 横比。  
3. 评测：四数据集 UWave / SCP1 / Epilepsy / LSST；Acc 1%/5%/100% = 线性探针。
