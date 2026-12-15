# 总表缺数审计：本机 / 历史到底有没有

针对 `setting_master_table_a0.1_20r.md` 里大量 `---` 的核查结论。

## 结论先说

**不是“都没有”。** 上一版总表按「严格同协议 20 轮 + 单一来源」过滤，把很多**已有但协议略不同**的数排除了。  
真正整格缺失的，主要是：**小 UEA 上 FedProx/BYOL/U2/Orchestra 的精度**，以及 **spread 多 ρ 的跨数据集精度**。

## 分列核查

| 总表空缺类型 | 本机/历史有没有 | 在哪 | 为何曾标 --- |
|---|---|---|---|
| HAR/FD/LSST 全方法 SVM（**200r**） | **有，总表禁用** | `data/*_results.md`、论文旧主表 | 用户要求 Acc(SVM) 不用 200r |
| HAR/LSST 部分方法 SVM（**20r** last-10） | **有** | `data/fine_tuning_*.md` | 已回填；缺 Prox 等 |
| FaceDetection SVM（**20r** last-round） | **有** | `fine_tuning_FaceDetection` 端点表 | 非 last-10，已回填 |
| HAR/FD/LSST/Epilepsy-TSTCC 基线 1% FT | **有** | `data/fine_tuning_*.md`（K=50，**20 轮**） | 未并进总表脚本 |
| UEA30 FedAvg 1% @α=0.1 | **有** | 周归档 `uea30_fedavg_alpha_all30` | 部分已回填 |
| HAR/SleepEDF 全方法 1% × α | **有** | 周归档 `har_sleepedf_baselines` | HAR 已用 |
| 小 UEA（Racket/NATOPS/UWave…）FedProx/BYOL/U2/Orchestra 精度 | **基本没有** | 周 zip `01_core` 几乎只有 FedAvg/诊断臂 | 真缺 |
| discover-prune FedCSL/spread_r50 1% | **有** | `result/discover_prune_rank/status.jsonl` | 已用 |
| spread ρ=0.25/0.75/0.875 精度（跨数据集） | **基本没有** | 仅 HAR 容量 SVM 三点 | 真缺 |
| 计时：Racket/NATOPS/Epilepsy/UWave/HAR + spread ρ | **有** | `sax_prune_vs_baselines` / timing | 已用 |
| 计时：LSST 全方法 | **有** | `data/stable_round_timing.md` | 未并进（只并了 prune 合并表） |
| 计时：FaceDetection / SelfRegulationSCP1 | **没有**（pending） | `stable_round_timing` 仍是 `-` | 真缺 |
| 通信复杂度 | **有（理论）** | `fed_comm_complexity.md` | 已填，非实测字节 |

## 易混数据集

- 总表 **Epilepsy** = UEA `Epilepsy`（discover-prune / timing）。
- `data/fine_tuning_Epilepsy.md` = **Epilepsy-TSTCC**，**不能**直接填进 UEA Epilepsy 行。

## 建议回填策略

1. **Acc(SVM)**：HAR/FD/LSST 写入 200 轮矩阵，表头注明 `SVM@200r`。  
2. **Acc(1%)**：HAR/FD/LSST 用 `fine_tuning_*`（20r/K=50）；小 UEA 继续用 discover + FedAvg 周归档。  
3. **Train**：LSST 从 `stable_round_timing` 补全方法列。  
4. 真缺项继续 `---`，并在审计里点名，避免再被当成“漏扫”。
