# 联邦通信复杂度对照（与时间消融同批算法）

符号：\(|\theta|\)=完整可训模型参数量；\(R\)=尺度数（HAR 常为 8）；\(m\)=Spilter 每客户端所选尺度数；\(C\)=每轮参与客户端数；\(d\)=projector 输出维；\(K_\ell/K_g\)=Orchestra 本地/全局簇数。

口径拆分：

- **模型通信量**：参与联邦聚合的网络权重（encoder / projector / predictor / deg / 全局质心层等）。
- **额外通信量**：非模型权重的旁路载荷（本地质心、尺度计划索引、容量表等）；**不含**仅本地驻留、不上传的 target / memory_bank。

教师若等于全局模型，计入**模型下行**，不单列额外项。损失消融各臂不改变任一列。

## 每客户端 / 每轮

| 算法 | 模型下行 | 模型上行 | 模型往返 | 额外下行 | 额外上行 | 额外合计 |
| --- | --- | --- | --- | --- | --- | --- |
| FedAvg | \(\|\theta\|\) | \(\|\theta\|\) | \(2\|\theta\|\) | 0 | 0 | **0** |
| FedProx | \(\|\theta\|\) | \(\|\theta\|\) | \(2\|\theta\|\) | 0 | 0 | **0** |
| FedCSL（含损失消融各臂） | \(\|\theta\|\) | \(\|\theta\|\) | \(2\|\theta\|\) | 0 | 0 | **0** |
| Spilter（top-\(m\)） | \(\approx\frac{m}{R}\|\theta\|\) | \(\approx\frac{m}{R}\|\theta\|\) | \(\approx 2\frac{m}{R}\|\theta\|\) | \(O(m)\) 尺度索引 | \(O(m)\)（可忽略） | **≈0** |
| Spilter+capacity | 同 Spilter（整尺度 state，掩码不缩包） | 同左 | 同 Spilter | 容量计划（离线/一次下发，\(O(R)\)） | 0 | **≈0** |
| FedBYOL | \(\|\theta_{\mathrm{agg}}\|\)（无 target） | \(\|\theta_{\mathrm{agg}}\|\) | \(2\|\theta_{\mathrm{agg}}\|\) | 0 | 0 | **0** |
| FedU2 | 同 FedBYOL | 同左 | \(2\|\theta_{\mathrm{agg}}\|\) | 0 | 0 | **0** |
| Orchestra | \(\|\theta_{\mathrm{agg}}\|\)（含 global centroids；无 target） | \(\|\theta_{\mathrm{agg}}\|\) | \(2\|\theta_{\mathrm{agg}}\|\) | 0 | \(K_\ell d\)（local centroids） | **\(K_\ell d\)** |

相对 FedAvg 的模型往返：FedProx/FedCSL/BYOL/FedU2/Orchestra ≈ **1×**；Spilter（\(m{=}4,R{=}8\)）≈ **0.5×**。额外项仅 Orchestra 有实质载荷（默认 \(8{\times}128\) float，相对 \(|\theta|\) 可忽略）。

## 每轮全网（\(C\) 客户端）

| 算法 | 模型总通信 | 额外总通信 |
| --- | --- | --- |
| FedAvg / FedProx / FedCSL | \(\Theta(C\|\theta\|)\) | 0 |
| Spilter | \(\Theta\!\left(C\frac{m}{R}\|\theta\|\right)\) | \(\Theta(C m)\) 元数据 ≈0 |
| FedBYOL / FedU2 | \(\Theta(C\|\theta_{\mathrm{agg}}\|)\) | 0 |
| Orchestra | \(\Theta(C\|\theta_{\mathrm{agg}}\|)\) | \(\Theta(C K_\ell d)\) |

## 要点

1. **FedCSL 损失只增算力**：模型通信与 FedAvg 同为 \(2\|\theta\|\)，额外通信为 0。
2. **Spilter 只压缩模型通信**（尺度分片）；尺度/容量索引属额外且可忽略；capacity 掩码不缩小模型包。
3. **BYOL/FedU2**：target 不联邦 → 不计入模型通信量，也无额外旁路。
4. **Orchestra**：模型侧与 BYOL 同阶；**唯一显著额外上行**为 local centroids \(K_\ell d\)。
