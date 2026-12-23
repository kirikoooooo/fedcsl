# PEMS-SF Shapelet 剪枝评分机制实验（SAX / 动态活跃度）

- 更新：2026-12-21T00:13:16+00:00
- 状态：DONE
- 进度：20/20 stages（不含共享 SAX bank）
- 协议：K=10，α=0.1，seed=42，batch=16；20r 全量；训练侧 `wd=0`、`momentum=0`；JointCL/JointKD/ScaleCL/ScaleKD/ACF 全部关闭；纯 FedAvg 开启 `--sync-global-each-round`。
- 剪枝：完整 Shapelet，目标成本剪枝率 `p=0.50`，`allocation_mode=balanced_branch`，`min_slots_per_scale=3`。
- 下游探针：冻结 encoder + 线性头，FT `1%/5%/100%`，3 seeds，`val_split=0.2`，`max_epoch=200`。
- 隔离说明：本实验不修改默认 `std` 剪枝或主训练路径；动态评分使用独立 20r 训练 + 现有 `--save-rounds`，临时 round checkpoint 存于 `/dev/shm`。
- 实时查看：`tail -f result/pems_sf_shapelet_scoring/status.jsonl`

## 1. 精度对比

数值顺序均为 `FT 1% / 5% / 100%`。`std+balanced` 为上一轮已完成的默认响应 `std` 评分基线。

| Backbone | Scoring | FT 1/5/100% | Δ vs Full | Δ vs std |
|---|---|---|---|---|
| fedavg | Full@20 | 0.4143/0.4759/0.7726 | — | — |
| fedavg | std + balanced | 0.3796/0.4701/0.7033 | -3.47pp/-0.58pp/-6.93pp | — |
| fedavg | sax_ig | 0.4123/0.4817/0.7071 | -0.20pp/+0.58pp/-6.55pp | +3.27pp/+1.16pp/+0.38pp |
| fedavg | sax_freq | 0.3815/0.4701/0.7052 | -3.28pp/-0.58pp/-6.74pp | +0.19pp/+0.00pp/+0.19pp |
| fedavg | dynamic_activity | 0.3738/0.4509/0.7399 | -4.05pp/-2.50pp/-3.27pp | -0.58pp/-1.92pp/+3.66pp |
| fedu2 | Full@20 | 0.3988/0.4855/0.7611 | — | — |
| fedu2 | std + balanced | 0.3642/0.4798/0.7225 | -3.46pp/-0.57pp/-3.86pp | — |
| fedu2 | sax_ig | 0.3911/0.4759/0.7322 | -0.77pp/-0.96pp/-2.89pp | +2.69pp/-0.39pp/+0.97pp |
| fedu2 | sax_freq | 0.3815/0.4894/0.7360 | -1.73pp/+0.39pp/-2.51pp | +1.73pp/+0.96pp/+1.35pp |
| fedu2 | dynamic_activity | 0.4008/0.4663/0.7033 | +0.20pp/-1.92pp/-5.78pp | +3.66pp/-1.35pp/-1.92pp |

## 2. 结构预算与分支分配

| Backbone | Scoring | Actual cost prune | Budget error | Retained slots | Deleted EU/CO/CC | Overlap with std |
|---|---|---:|---:|---:|---|---:|
| fedavg | std + balanced | 0.5000 | 0 | 160/320 | 53/54/53 | — |
| fedavg | sax_ig | 0.5000 | 0 | 160/320 | 53/54/53 | 53.1% |
| fedavg | sax_freq | 0.5000 | 0 | 160/320 | 53/54/53 | 49.4% |
| fedavg | dynamic_activity | 0.5000 | 0 | 160/320 | 53/54/53 | 60.0% |
| fedu2 | std + balanced | 0.5000 | 0 | 160/320 | 53/54/53 | — |
| fedu2 | sax_ig | 0.5000 | 0 | 160/320 | 53/54/53 | 56.9% |
| fedu2 | sax_freq | 0.5000 | 0 | 160/320 | 53/54/53 | 53.8% |
| fedu2 | dynamic_activity | 0.5000 | 0 | 160/320 | 53/54/53 | 51.9% |

## 3. 评分计算代价

### 3.1 SAX 评分（一次性 motif bank + 每 checkpoint 槽位匹配）

- SAX bank：训练数据读取 `122.1185s`，motif 构建 `8.0778s`；窗口上限 `4096`，alphabet `4`，max motifs `64`。
- `fedavg/sax_ig`：槽位匹配 `0.2887s`，branch-agnostic=`True`（EU/CO/CC 共用同一 SAX 先验）。
- `fedavg/sax_freq`：槽位匹配 `0.2877s`，branch-agnostic=`True`（EU/CO/CC 共用同一 SAX 先验）。
- `fedu2/sax_ig`：槽位匹配 `0.2733s`，branch-agnostic=`True`（EU/CO/CC 共用同一 SAX 先验）。
- `fedu2/sax_freq`：槽位匹配 `0.287s`，branch-agnostic=`True`（EU/CO/CC 共用同一 SAX 先验）。

### 3.2 动态活跃度评分（CUDA 实测，逐轮增量）

| Backbone | Rounds→Transitions | Score CUDA mean s | Extract→Device mean s | Load mean s | Total mean s | CUDA peak total MB | CUDA peak extra MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 20→19 | 0.0081 | 0.0135 | 0.0445 | 0.0661 | 162.6 | 0.6 |
| fedu2 | 20→19 | 0.0069 | 0.0135 | 0.0445 | 0.0649 | 162.6 | 0.6 |

- `fedavg` 逐轮评分开销：score CUDA min/median/max = 0.0058/0.0059/0.0470 s；单轮总开销 min/median/max = 0.0564/0.0616/0.1262 s；逐轮明细见 `result/pems_sf_shapelet_scoring/scores/PEMS-SF/fedavg/dynamic_activity_cost.json` 的 `per_transition`。
- `fedu2` 逐轮评分开销：score CUDA min/median/max = 0.0055/0.0057/0.0306 s；单轮总开销 min/median/max = 0.0567/0.0620/0.1040 s；逐轮明细见 `result/pems_sf_shapelet_scoring/scores/PEMS-SF/fedu2/dynamic_activity_cost.json` 的 `per_transition`。

### 3.3 训练轮次开销对照（动态训练 vs 原全量训练日志）

| Backbone | Baseline mean train s/round | Dynamic mean train s/round | Baseline mean total s/round | Dynamic mean total s/round |
|---|---:|---:|---:|---:|
| fedavg | 43.36 | 43.52 | 45.27 | 45.53 |
| fedu2 | 66.70 | 66.51 | 67.58 | 67.40 |

## 4. 删除槽位与评分分布

| Backbone | Scoring | Deleted/Retained mean (EU) | Deleted/Retained mean (CO) | Deleted/Retained mean (CC) |
|---|---|---|---|---|
| fedavg | sax_ig | 0.0107 / 0.0175 | 0.0110 / 0.0175 | 0.0123 / 0.0181 |
| fedavg | sax_freq | 0.0104 / 0.0154 | 0.0108 / 0.0153 | 0.0115 / 0.0157 |
| fedavg | dynamic_activity | 6.609e-09 / 6.829e-09 | 1.275e-07 / 1.821e-07 | 1.266e-05 / 1.844e-05 |
| fedu2 | sax_ig | 0.0107 / 0.0175 | 0.0110 / 0.0175 | 0.0110 / 0.0171 |
| fedu2 | sax_freq | 0.0104 / 0.0154 | 0.0108 / 0.0153 | 0.0105 / 0.0150 |
| fedu2 | dynamic_activity | 1.585e-10 / 1.882e-10 | 1.439e-07 / 1.668e-07 | 2.460e-05 / 2.942e-05 |

## 5. 阶段状态

- `fedavg`：sax_ig/score=ok, sax_ig/prune=ok, sax_ig/ft=ok, sax_freq/score=ok, sax_freq/prune=ok, sax_freq/ft=ok, dynamic_activity/train=ok, dynamic_activity/score=ok, dynamic_activity/prune=ok, dynamic_activity/ft=ok
- `fedu2`：sax_ig/score=ok, sax_ig/prune=ok, sax_ig/ft=ok, sax_freq/score=ok, sax_freq/prune=ok, sax_freq/ft=ok, dynamic_activity/train=ok, dynamic_activity/score=ok, dynamic_activity/prune=ok, dynamic_activity/ft=ok

## 6. 产物

- 状态流水：`result/pems_sf_shapelet_scoring/status.jsonl`
- 汇总：`result/pems_sf_shapelet_scoring/summary.md` / `result/pems_sf_shapelet_scoring/summary.json`
- SAX motif bank：`result/pems_sf_shapelet_scoring/sax_bank`
- 评分 JSON：`result/pems_sf_shapelet_scoring/scores/PEMS-SF`
- 剪枝计划：`result/pems_sf_shapelet_scoring/plans/PEMS-SF`
- 权重与日志：`result/pems_sf_shapelet_scoring/checkpoints/PEMS-SF`、`result/pems_sf_shapelet_scoring/logs/PEMS-SF`
- 动态训练：`result/pems_sf_shapelet_scoring/dynamic_training`
