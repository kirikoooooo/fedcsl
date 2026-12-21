# Setting 总表：Dirichlet α=0.1（多源回填版）

> 审计说明见 `data/setting_table_data_audit.md`。
> **不是所有列同一 run**：SVM / 1% FT / 计时来源不同，已在设定表标明。
> 最近更新：2026-12-16 05:52:32 +08:00；`---` 表示尚未完成或暂无数据。

## 当前 Setting 回填进度（快照）

> 按 `result/setting_table_fill/status.jsonl` 的 `(dataset, kind, method_id)` 去重统计；失败项只有重跑成功后才计入完成。

| Dataset | 已完成 | 失败待重跑 | 计划总数 | 完成率 | 当前状态 |
|---|---:|---:|---:|---:|---|
| HAR | 7 | 0 | 7 | 100.0% | 已完成 |
| FaceDetection | 18 | 0 | 18 | 100.0% | 已完成 |
| LSST | 12 | 0 | 12 | 100.0% | 已完成 |
| Epilepsy | 10 | 0 | 10 | 100.0% | 已完成 |
| RacketSports | 10 | 0 | 10 | 100.0% | 已完成 |
| NATOPS | 10 | 0 | 10 | 100.0% | 已完成 |
| UWaveGestureLibrary | 9 | 0 | 9 | 100.0% | 已完成 |
| SelfRegulationSCP1 | 20 | 0 | 20 | 100.0% | 已完成 |
| PenDigits | 16 | 0 | 16 | 100.0% | 已完成 |
| Heartbeat | 22 | 0 | 22 | 100.0% | 已完成 |
| HandMovementDirection | 16 | 0 | 16 | 100.0% | 已完成 |
| PEMS-SF | 22 | 0 | 22 | 100.0% | 已完成 |

## 第一实验其他部分进度（UEA30 / HAR / SleepEDF）

> 总控队列在 Setting 表补齐后自动继续以下实验，不会在 Setting 表处停止。当前总控队列运行中。

| 实验块 | 已完成 | 计划总数 | 状态 | 说明 |
|---|---:|---:|---|---|
| UEA30 FedAvg α 扫描 | 180 | 180 | 已完成 | 30 数据集 × 6 α（1% 线性头） |
| UEA30 FedAvg 下游比例 | 1080 | 1080 | 已完成 | 30 数据集 × 6 α × 6 标注比例 |
| UEA30 FedCSL 下游比例 | 180 | 180 | 已完成 | 30 数据集 × 6 α（每格含 6 个标注比例） |
| UEA30 FedCSL 1% 异质性 | 60 | 60 | 已完成 | 30 数据集 × α=0.1/10.0 |
| UEA30 Full-label 异质性 | 30 | 30 | 已完成 | 30 数据集 × α=0.1/10.0 |
| UEA30 tuned α 扫描 | 10 | 10 | 已完成 | top-10 数据集 × 6 α |
| HAR / SleepEDF 1% α 矩阵 | 72 | 72 | 已完成 | 2 数据集 × 6 方法 × 6 α |
| SleepEDF 异质性诊断 | 12 | 12 | 已完成 | K=10/50 × α=0.1/10.0 × 3 方法 |

## 设定与来源

| 列 | 主协议 | 主要来源 |
|---|---|---|
| Acc (SVM) | **仅 20 轮**；HAR/LSST=last-10（`fine_tuning_*`）；FD=last-round；小 UEA/discover/fill=last-round（`Classification: test=`）。 **不用** 200r 矩阵 | `fine_tuning_*`；`discover_prune_rank` 日志；`setting_table_fill` |
| Acc (1% FT) | 冻结 encoder，1% 线性头；**HAR/FD/LSST 优先 fine_tuning（20r, K=50）**；小 UEA + spread ρ：discover / `setting_table_fill`（K=10） | `fine_tuning_*`；`discover_prune_rank`；`setting_table_fill` |
| Acc (5% FT) | 同 1% 协议，标注比例 5%；由已有权重 `ft_repair` / SSL `ssl_ft`（strip+FT）补齐 | `result/setting_table_fill` |
| Train (s/r) | K=10，α=0.1，6 轮，跳过 SVM，active-slot | `sax_prune_vs_baselines` + `stable_round_timing` + fill timing |
| Comm | 理论每客户端每轮 | `fed_comm_complexity.md` |

### 仍然真缺 / 进行中

- 旧 8 个数据集当前无 `---` 缺格。
- 全部 12 个 Setting 数据集的完成/失败/运行状态见顶部快照；失败项由总控队列续跑。
- UEA30 / HAR / SleepEDF 的完成情况见上方快照；缺口由总控队列在 Setting 表之后继续执行。
- 总表 **Epilepsy** ≠ `fine_tuning_Epilepsy.md` 的 **Epilepsy-TSTCC**，故未混填。
- joint / mass：暂不展示（落地路径为 spread）。

## 覆盖一览

| Dataset | SVM 基线 | 1% 基线 | spread ρ=0.50 1% | 时间基线 | spread ρ 时间 |
|---|---|---|---|---|---|
| HAR | Y | Y | Y | Y | Y |
| FaceDetection | Y | Y | Y | Y | Y |
| LSST | Y | Y | Y | Y | Y |
| Epilepsy | Y | Y | Y | Y | Y |
| RacketSports | Y | Y | Y | Y | Y |
| NATOPS | Y | Y | Y | Y | Y |
| UWaveGestureLibrary | Y | Y | Y | Y | Y |
| SelfRegulationSCP1 | Y | Y | Y | Y | Y |
| PenDigits | Y | Y | Y | Y | Y |
| Heartbeat | Y | Y | Y | Y | Y |
| HandMovementDirection | Y | Y | Y | Y | Y |
| PEMS-SF | Y | Y | Y | Y | Y |

## HAR

SVM：**20r** last-10（`fine_tuning_HAR`）+ 剪枝容量研究；FedProx/U2/Orchestra 的 20r SVM 补跑中。1%：`fine_tuning_HAR` + 周归档 FedProx；Train：prune 合并表。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.9240 | 0.7843 | 0.8828 | 19.64 | 1.00× | 2|θ| | 0 |
| FedProx | 0.9332 | 0.7305 | 0.8019 | 22.52 | 1.15× | 2|θ| | 0 |
| FedBYOL | 0.9221 | 0.8176 | 0.8906 | 30.39 | 1.55× | 2|θ_agg| | 0 |
| FedU2 | 0.9274 | 0.8136 | 0.8432 | 31.95 | 1.63× | 2|θ_agg| | 0 |
| Orchestra | 0.9250 | 0.8113 | 0.8302 | 34.78 | 1.77× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.9179 | 0.7688 | 0.8649 | 38.69 | 1.97× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.9389 | 0.7421 | 0.8238 | 39.29 | 2.00× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.9231 | 0.7644 | 0.8450 | 33.62 | 1.71× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.9163 | 0.7583 | 0.8304 | 28.12 | 1.43× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.9203 | 0.7836 | 0.8489 | 23.42 | 1.19× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.9226 | 0.7755 | 0.8447 | 15.29 | 0.78× | 2|θ| | O(R) once ≈0 |

## FaceDetection

SVM：**20r last-round**；1%：`fine_tuning_FaceDetection`；Train：队列中。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.5718 | 0.4987 | 0.5114 | 251.05 | 1.00× | 2|θ| | 0 |
| FedProx | 0.5675 | 0.5079 | 0.5071 | 269.56 | 1.07× | 2|θ| | 0 |
| FedBYOL | 0.5576 | 0.5205 | 0.5227 | 138.76 | 0.55× | 2|θ_agg| | 0 |
| FedU2 | 0.5621 | 0.5049 | 0.5072 | 140.30 | 0.56× | 2|θ_agg| | 0 |
| Orchestra | 0.5724 | 0.5015 | 0.5048 | 146.88 | 0.59× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.5778 | 0.5104 | 0.5315 | 138.85 | 0.55× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.5701 | 0.4869 | 0.4904 | 142.33 | 0.57× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.5732 | 0.5005 | 0.5090 | 115.95 | 0.46× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.5613 | 0.5052 | 0.5161 | 89.39 | 0.36× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.5201 | 0.5068 | 0.5137 | 59.95 | 0.24× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.5054 | 0.5064 | 0.5172 | 37.52 | 0.15× | 2|θ| | O(R) once ≈0 |

## LSST

SVM：**20r** last-10（`fine_tuning_LSST`）+ fill last-round；1%：fill/orchestra + fill Prox/spread；Train：stable + fill spread ρ。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.5704 | 0.2297 | 0.3539 | 6.18 | 1.00× | 2|θ| | 0 |
| FedProx | 0.5572 | 0.1825 | 0.2779 | 19.53 | 3.16× | 2|θ| | 0 |
| FedBYOL | 0.5900 | 0.2015 | 0.2699 | 10.09 | 1.63× | 2|θ_agg| | 0 |
| FedU2 | 0.5906 | 0.2443 | 0.3512 | 11.13 | 1.80× | 2|θ_agg| | 0 |
| Orchestra | 0.5916 | 0.2497 | 0.2735 | 12.50 | 2.02× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.5736 | 0.2330 | 0.3343 | 10.26 | 1.66× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.5811 | 0.1934 | 0.3071 | 10.27 | 1.66× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.5843 | 0.2064 | 0.3171 | 9.19 | 1.49× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.5989 | 0.1983 | 0.3026 | 7.95 | 1.29× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.5908 | 0.1969 | 0.2703 | 6.64 | 1.07× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.5389 | 0.1991 | 0.2753 | 5.58 | 0.90× | 2|θ| | O(R) once ≈0 |

## Epilepsy

UEA Epilepsy；SVM/1% 来自 discover last-round + fill；Train：timing；**不要**与 Epilepsy-TSTCC 混淆。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.8478 | 0.3816 | 0.4130 | 1.34 | 1.00× | 2|θ| | 0 |
| FedProx | 0.8551 | 0.3551 | 0.4130 | 3.43 | 2.55× | 2|θ| | 0 |
| FedBYOL | 0.8551 | 0.5097 | 0.5749 | 1.77 | 1.32× | 2|θ_agg| | 0 |
| FedU2 | 0.8623 | 0.5121 | 0.5749 | 1.93 | 1.43× | 2|θ_agg| | 0 |
| Orchestra | 0.8551 | 0.5121 | 0.5845 | 2.69 | 2.00× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.8261 | 0.4058 | 0.4348 | 2.18 | 1.63× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.8406 | 0.4203 | 0.4565 | 2.64 | 1.97× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.8188 | 0.4686 | 0.5048 | 2.35 | 1.75× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.8406 | 0.4469 | 0.5145 | 2.13 | 1.59× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.8478 | 0.4758 | 0.5242 | 1.74 | 1.30× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.8261 | 0.4928 | 0.5652 | 1.60 | 1.19× | 2|θ| | O(R) once ≈0 |

## RacketSports

SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.8553 | 0.4101 | 0.5351 | 1.31 | 1.00× | 2|θ| | 0 |
| FedProx | 0.8618 | 0.4057 | 0.5351 | 3.18 | 2.42× | 2|θ| | 0 |
| FedBYOL | 0.8487 | 0.3772 | 0.5088 | 1.95 | 1.49× | 2|θ_agg| | 0 |
| FedU2 | 0.8553 | 0.3575 | 0.4868 | 2.05 | 1.57× | 2|θ_agg| | 0 |
| Orchestra | 0.8684 | 0.3772 | 0.4956 | 2.94 | 2.24× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.8618 | 0.4079 | 0.4956 | 1.83 | 1.40× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.8618 | 0.4167 | 0.5439 | 2.05 | 1.56× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.8618 | 0.4364 | 0.5504 | 2.14 | 1.63× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.8553 | 0.4276 | 0.5044 | 1.85 | 1.42× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.8289 | 0.3838 | 0.5307 | 1.46 | 1.11× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.8289 | 0.3860 | 0.5110 | 1.43 | 1.09× | 2|θ| | O(R) once ≈0 |

## NATOPS

SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.7833 | 0.4241 | 0.4963 | 1.44 | 1.00× | 2|θ| | 0 |
| FedProx | 0.7722 | 0.4056 | 0.4889 | 4.07 | 2.82× | 2|θ| | 0 |
| FedBYOL | 0.8000 | 0.4815 | 0.5611 | 2.49 | 1.73× | 2|θ_agg| | 0 |
| FedU2 | 0.8167 | 0.4685 | 0.5722 | 2.67 | 1.85× | 2|θ_agg| | 0 |
| Orchestra | 0.7889 | 0.4741 | 0.5574 | 3.55 | 2.46× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.7944 | 0.4222 | 0.5093 | 2.37 | 1.64× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.7722 | 0.4463 | 0.5407 | 3.12 | 2.16× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.7667 | 0.4667 | 0.5352 | 2.82 | 1.95× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.7556 | 0.4537 | 0.5315 | 2.36 | 1.64× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.7556 | 0.4796 | 0.5463 | 1.94 | 1.35× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.7500 | 0.4907 | 0.5407 | 1.78 | 1.23× | 2|θ| | O(R) once ≈0 |

## UWaveGestureLibrary

SVM/1%：discover last-round + fill（K=10）；Train：prune/stable。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.8688 | 0.6010 | 0.6010 | 1.36 | 1.00× | 2|θ| | 0 |
| FedProx | 0.8656 | 0.6094 | 0.6094 | 3.46 | 2.54× | 2|θ| | 0 |
| FedBYOL | 0.9000 | 0.6521 | 0.6521 | 1.77 | 1.30× | 2|θ_agg| | 0 |
| FedU2 | 0.9000 | 0.6562 | 0.6562 | 1.91 | 1.40× | 2|θ_agg| | 0 |
| Orchestra | 0.8969 | 0.6604 | 0.6604 | 2.83 | 2.07× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.8875 | 0.6156 | 0.6156 | 2.28 | 1.67× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.8688 | 0.6281 | 0.6281 | 2.54 | 1.86× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.8781 | 0.6760 | 0.6760 | 2.36 | 1.73× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.8844 | 0.6802 | 0.6802 | 2.04 | 1.49× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.8875 | 0.7021 | 0.7021 | 1.79 | 1.32× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.8438 | 0.6646 | 0.6646 | 1.67 | 1.22× | 2|θ| | O(R) once ≈0 |

## SelfRegulationSCP1

1%：discover；SVM：discover last-round；Train：队列中。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.7952 | 0.5233 | 0.7076 | 15.34 | 1.00× | 2|θ| | 0 |
| FedProx | 0.7952 | 0.5313 | 0.7088 | 16.16 | 1.05× | 2|θ| | 0 |
| FedBYOL | 0.7884 | 0.6280 | 0.7975 | 8.58 | 0.56× | 2|θ_agg| | 0 |
| FedU2 | 0.8055 | 0.6189 | 0.7907 | 8.68 | 0.57× | 2|θ_agg| | 0 |
| Orchestra | 0.7850 | 0.5597 | 0.7406 | 11.78 | 0.77× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.7509 | 0.5825 | 0.7543 | 7.67 | 0.50× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.8089 | 0.5449 | 0.7372 | 8.17 | 0.53× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.8055 | 0.5859 | 0.6906 | 6.90 | 0.45× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.7850 | 0.6177 | 0.7042 | 5.42 | 0.35× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.7918 | 0.5529 | 0.6940 | 4.00 | 0.26× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.7986 | 0.5415 | 0.7349 | 3.20 | 0.21× | 2|θ| | O(R) once ≈0 |

## PenDigits

K=10，20r last-round SVM + 1%/5% FT；Train：stable 基线 + fill spread ρ。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.9834 | 0.8526 | 0.9285 | 18.59 | 1.00× | 2|θ| | 0 |
| FedProx | 0.9820 | 0.8444 | 0.9242 | 62.56 | 3.37× | 2|θ| | 0 |
| FedBYOL | 0.9826 | 0.7424 | 0.8266 | 28.66 | 1.54× | 2|θ_agg| | 0 |
| FedU2 | 0.9814 | 0.7451 | 0.8216 | 30.58 | 1.64× | 2|θ_agg| | 0 |
| Orchestra | 0.9814 | 0.7345 | 0.8309 | 32.79 | 1.76× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.9811 | 0.7207 | 0.8150 | 37.88 | 2.04× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.9837 | 0.7307 | 0.8105 | 109.68 | 5.90× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.9828 | 0.7298 | 0.8062 | 101.39 | 5.45× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.9840 | 0.7328 | 0.8148 | 67.38 | 3.62× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.9788 | 0.5308 | 0.7293 | 58.33 | 3.14× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.9611 | 0.5100 | 0.6346 | 51.40 | 2.77× | 2|θ| | O(R) once ≈0 |

## Heartbeat

K=10，20r last-round SVM + 1%/5% FT；Train：stable 缺省，由 fill timing 回填。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.7220 | 0.5220 | 0.5675 | 26.89 | 1.00× | 2|θ| | 0 |
| FedProx | 0.7220 | 0.5187 | 0.5577 | 50.84 | 1.89× | 2|θ| | 0 |
| FedBYOL | 0.7220 | 0.4439 | 0.5447 | 32.79 | 1.22× | 2|θ_agg| | 0 |
| FedU2 | 0.7220 | 0.4602 | 0.5431 | 34.88 | 1.30× | 2|θ_agg| | 0 |
| Orchestra | 0.7220 | 0.4894 | 0.5577 | 13.49 | 0.50× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.7220 | 0.4943 | 0.5642 | 16.09 | 0.60× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.7220 | 0.5138 | 0.5675 | 13.07 | 0.49× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.7220 | 0.5122 | 0.5984 | 10.43 | 0.39× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.7220 | 0.5333 | 0.5919 | 8.05 | 0.30× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.7220 | 0.5057 | 0.5821 | 5.00 | 0.19× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.7220 | 0.5431 | 0.5691 | 4.54 | 0.17× | 2|θ| | O(R) once ≈0 |

## HandMovementDirection

K=10，20r last-round SVM + 1%/5% FT；Train：stable 基线 + fill spread ρ。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.2838 | 0.3153 | 0.3018 | 1.98 | 1.00× | 2|θ| | 0 |
| FedProx | 0.3243 | 0.2748 | 0.2838 | 5.78 | 2.92× | 2|θ| | 0 |
| FedBYOL | 0.4189 | 0.2793 | 0.2793 | 3.29 | 1.66× | 2|θ_agg| | 0 |
| FedU2 | 0.3514 | 0.2793 | 0.2838 | 3.38 | 1.71× | 2|θ_agg| | 0 |
| Orchestra | 0.3514 | 0.2703 | 0.2523 | 4.18 | 2.11× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.3243 | 0.3198 | 0.2883 | 3.13 | 1.58× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.3784 | 0.2793 | 0.3063 | 3.70 | 1.87× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.3378 | 0.2748 | 0.2748 | 3.17 | 1.60× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.3243 | 0.2883 | 0.2658 | 4.58 | 2.31× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.3649 | 0.2973 | 0.2477 | 3.61 | 1.82× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.3378 | 0.2207 | 0.2387 | 3.39 | 1.71× | 2|θ| | O(R) once ≈0 |

## PEMS-SF

K=10，20r last-round SVM + 1%/5% FT；Train：stable 缺省，由 fill timing 回填；1% 的 FedAvg 参考早期 UEA30 sweep。

| Method | Acc (SVM) | Acc (1% FT) | Acc (5% FT) | Train (s/r) | ×FedAvg | Comm model | Comm extra |
|---|---:|---:|---:|---:|---:|---|---|
| FedAvg | 0.7919 | 0.4817 | 0.5780 | 154.34 | 1.00× | 2|θ| | 0 |
| FedProx | 0.7919 | 0.4933 | 0.5780 | 82.31 | 0.53× | 2|θ| | 0 |
| FedBYOL | 0.7977 | 0.4258 | 0.4701 | 64.54 | 0.42× | 2|θ_agg| | 0 |
| FedU2 | 0.8035 | 0.3854 | 0.4277 | 68.16 | 0.44× | 2|θ_agg| | 0 |
| Orchestra | 0.7977 | 0.4470 | 0.5010 | 73.83 | 0.48× | 2|θ_agg| | K_ℓ·d ↑ |
| FedCSL (full) | 0.7861 | 0.4566 | 0.5048 | 44.96 | 0.29× | 2|θ| | 0 |
| FedCSL spread ρ=0.00 | 0.7861 | 0.4566 | 0.5106 | 46.14 | 0.30× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.25 | 0.8555 | 0.4316 | 0.5279 | 36.85 | 0.24× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.50 | 0.8092 | 0.4778 | 0.5337 | 26.23 | 0.17× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.75 | 0.8092 | 0.4412 | 0.4913 | 17.60 | 0.11× | 2|θ| | O(R) once ≈0 |
| FedCSL spread ρ=0.875 | 0.7919 | 0.4258 | 0.4528 | 12.72 | 0.08× | 2|θ| | O(R) once ≈0 |

