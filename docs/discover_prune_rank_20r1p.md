# FedCSL + Discover + Prune 排名探索（20 轮 + 1% 标注）

> 日期：2026-12-07  
> 目的：在 UEA 异质性敏感排名上，检验哪种 **discovery × prune** 组合最好，用来替换论文里的 ACF-STFT 双分支选尺度。  
> 状态：Phase A 完成；Phase B 推进中（胜出剪枝 + 对照，按排名）

## 协议（组间固定）

| 项 | 取值 |
|---|---|
| 轮次 / 客户端 / seed | 20 / K=10 / 42 |
| 本地 epoch / batch | 1 / 32 |
| 损失与优化 | 用 `config/uea30_fedcsl_tuned/<Dataset>.yml` 的 lr、loss 权重、ablation |
| 主指标 | 训练结束后协议 A：冻结编码器 + 1% 分层标注线性头，3 个采样种子，mean±std |
| 中途 SVM | 关闭（`round_eval_interval=10000`），避免和 1% 口径混用 |
| Discovery 容量 | `--capacity-csv` + `--capacity-eval union`，要求 `algo=spilter`、`dist_measure=mix` |
| 对照 | `fedcsl_full`（tuned FedCSL 全尺度）、`acfstft_topm4`（论文 Spilter ACF-STFT） |

20 轮 + 1% 是筛选协议，不是 200 轮主表。

## 方法命名

矩阵为 **FedAvg + FedCSL 全尺度 + ACF-STFT 对照 + SAX 剪枝率三方案**（不做 topk / Length-IG / MP；**保留 `acfstft_topm4`**）：

| method_id | discovery | prune | 接入 |
|---|---|---|---|
| `fedavg` | 无 | 无 | algo=fedavg，同 20r+1% |
| `fedcsl_full` | 无 | 无（全 8 尺度） | algo=fedcsl |
| `acfstft_topm4` | ACF-STFT | topm4 | algo=spilter, `--spilter-top-m 4` |
| `sax_spread_r50` | SAX | spread ρ=0.5 | capacity CSV |
| `sax_joint_r50` | SAX | joint ρ=0.5 | capacity CSV |
| `sax_mass75_r50` | SAX | mass75 ρ=0.5 | capacity CSV |

剪枝解码中文说明：`docs/discovery_prune_decodes.md`。早期 topk 等臂结果仍在 `status.jsonl`。

## 数据集排名（先做完再扩）

1. RacketSports  
2. Epilepsy  
3. NATOPS  
4. HandMovementDirection  
5. DuckDuckGeese  
6. PenDigits  
7. StandWalkJump  
8. SelfRegulationSCP1  
9. Heartbeat  
10. UWaveGestureLibrary  

排名集与论文主集均按上表 **6 个 method**（20r + 1%，α=0.1）；已完成格子会跳过。当前优先 HAR→LSST→FaceDetection；主集结束后按表格缺格、**小规模优先**续跑：`UWaveGestureLibrary` → `SelfRegulationSCP1`（缺 sax ρ）→ `Heartbeat`（`--datasets fill`）。PenDigits 仍 SAX-skip；DDG fail 格暂不自动重试。

## 产物

- 进度与表：本文件 + `data/discover_prune_rank_20r1p.md`
- 状态：`result/discover_prune_rank/status.jsonl`
- 容量表：`result/discovery_plans/<Dataset>_K10_alpha0.1/`
- 驱动：`scripts/run_discover_prune_rank_20r1p.py`（`--datasets extra` 只跑 LSST）

## 进度

| 时间 | 事件 |
|---|---|
| 2026-12-07 | 远端已拉取；恢复 `decode_topk/joint/mass`；Phase A 启动 |
| 2026-12-07 | Phase A 完成（约 11.5 min）。剪枝排序：topk2 > topk4 ≈ mp_topk4 > mass/spread > joint；ACF-STFT 垫底 |
| 2026-12-07 | Phase B 启动：胜出剪枝 + 对照，从 Epilepsy 起按排名推进 |
| 2026-12-07 | Epilepsy 容量表尺度池错位：discovery 误走 `LoadDataset_Epilepsy`(T=178)，训练用 UEA(T=206)。已改为与 `FedCSL_All` 对齐并重导出后继续 |
| 2026-12-07 | Rank2–4 完成。DuckDuckGeese `fedcsl_full` OOM（1345 通道）；workers=1、batch=4 仍 OOM，标记跳过全尺度，只跑剪枝臂 |
| 2026-12-07 | 按要求改为**全部数据集保留 9 种方法**；停掉精简 Phase B，补跑缺格后继续 PenDigits 及以后 |
| 2026-12-07 | 表内追加 LSST（同 20r+1% 九方法）；排队接在当前 rest 队列之后 |
| 2026-12-08 | PenDigits SAX 导出 >19h CPU 仍无 CSV，停掉并 **SAX-skip 整行**；改跑 StandWalkJump→UWave + LSST |
| 2026-12-08 | **暂停 UEA 尾部**（SCP1 中途停下）；优先论文主集 HAR→LSST→FaceDetection（同 20r+1% 九方法） |
| 2026-12-08 | 停 topk/Length-IG/MP；矩阵改为 fedavg + fedcsl_full + acfstft_topm4 + sax_{spread,joint,mass75}_r50（**保留 ACF-STFT**） |
| 2026-12-09 | 主集队列后追加表格补缺：`--datasets fill` = UWave → SCP1 → Heartbeat（快→慢）；waiter 串接 paper acfstft 补跑再 fill |

## 结果（Phase A，RacketSports α=0.1）

| method_id | 1% mean±std | minutes | note |
|---|---:|---:|---|
| sax_topk2 | 0.5526±0.0335 | 0.89 | 胜出剪枝 |
| sax_topk4 | 0.5110±0.0224 | 1.18 | |
| mp_topk4 | 0.5066±0.0234 | 1.18 | |
| sax_mass75_r50 | 0.4737±0.0529 | 1.74 | |
| sax_spread_r50 | 0.4627±0.0434 | 1.74 | |
| lengthig_topm4 | 0.4561±0.0680 | 1.14 | |
| fedcsl_full | 0.4342±0.0352 | 0.94 | |
| sax_joint_r50 | 0.4123±0.0350 | 1.75 | |
| acfstft_topm4 | 0.3904±0.0645 | 0.91 | |
