# LSST：discovery + 二维分布剪枝（50 轮探索）

目的：给「用 shapelet discovery 的二维分布剪枝替换论文里 ACF-STFT 双分支选尺度」提供同协议证据，并筛出比 Spilter 更高、跨 α 更稳的一种方案。

状态：α=0.1 筛选与 ρ=0 / ρ=0.25 补跑都已完成（2026-12-04）。没有 discovery 方案超过 Spilter m4 或 FedCSL，不进入跨 α 复跑。

## 协议（组间严格一致）

对齐 `data/LSST_results.md` 的主表，只把通信轮从 200 改成 50。

| 项 | 取值 |
|---|---|
| 数据集 | LSST，T=36，尺度池 `[3,6,10,13,17,20,24,28]` |
| K / seed / epoch / batch / lr | 10 / 42 / 1 / 32 / 0.01 |
| 距离 | mix |
| 客户端选择 | 关 |
| workers / GPU | 3 / cuda:0（server 与 client 都在 0） |
| 指标 | 最后 10 轮测试 SVM 均值（`--eval-last-rounds 10`，C 网格与配置文件相同） |
| Spilter 与 discovery | 同一个 `config/configSpilter.yml`（gamma=0.7）。m 只由 `--spilter-top-m` 改变 |
| FedCSL 参照 | `config/configACF.yml`（gamma=0.5，与主表 FedCSL 一致），不参与选尺度消融 |
| 评估掩码 | discovery 用 `--capacity-eval union` |

200 轮主表的数字不能和这批评 50 轮的数字横比。对照只在本文件内部。

计时（2026-12-04，RTX 4060 Laptop，3 轮冒烟 `LSST50_smoke_m4`）：无评估轮约 5–6.5 秒，带 SVM 的轮约 36 秒。50 轮且只评最后 10 轮，每组约 11 分钟。α=0.1 筛选 18 组约 3.3 小时。跨 α 复跑在筛选之后，只对胜出方案和 Spilter m2/m4 做。

## 容量方案

程序：`scripts/tools/export_discovery_plans.py`  
挖掘：`scripts/tools/benchmark_discovery_methods.py` 的 dbscan / kmeans / matrix_profile / sax（无标签）。sax_ig 用了类别，不作为 ACF-STFT 的无监督替代。  
解码在 `scripts/tools/discover_capacity.py`：

| 解码 | 含义 | 和 ACF-STFT 的关系 |
|---|---|---|
| spread_rXX | 预算 B=⌈(1−ρ)·320⌉ 按边缘 p(s) 摊到 8 个尺度 | 现有 discovery 方案。HAR 上 ρ=0.5 会把槽摊进低价值尺度 |
| topk_kK | p(s) 最高的 K 个尺度各 40 槽，其余为 0 | 与 local_top_m=K 同容量，只换打分 |
| joint_rXX | 权重 = p(s)×cumthr_m(s; τ=0.8)，再归一化到同一预算 | 用到尺度内的 p(m\|s) |
| mass75_rXX | 按 p(s) 从高到低保留，直到累积质量 ≥ 0.75，再在保留集上分预算 | 分布越尖，保留尺度越少 |

α=0.1、K=10 的计划统计（`result/discovery_plans/LSST_K10_alpha0.1/manifest.json`）：

- dbscan spread_r75：80 槽，平均 7.1 个尺度仍开着（几乎不剪尺度）
- dbscan mass75_r75：80 槽，平均 4.0 个尺度
- sax mass75_r75：80 槽，平均 3.4 个尺度
- topk_k2 / topk_k4：严格 2 / 4 个尺度，80 / 160 槽
- matrix_profile/topk_k2 与 sax/topk_k2 的容量表相同，筛选只跑 matrix_profile 这一份

## α=0.1 筛选队列

`scripts/jobs/lsst50_screen.json`，驱动 `scripts/run_lsst_discovery_50r.py`。  
日志：`result/LSST/*LSST50_a0.1_*`。汇总：`result/discovery_plans/lsst50_summary.csv`。

| 方案 | 槽 / 活跃尺度 | SVM last-10 | 相对 Spilter m4 |
|---|---|---:|---:|
| FedCSL | 320 / 8 | **0.6002** | +0.26pp |
| Spilter m4（ACF-STFT） | 160 / 4 | 0.5977 | — |
| Spilter m2（ACF-STFT） | 80 / 2 | 0.5946 | −0.30pp |
| sax topk_k4 | 160 / 4（全是短尺度 3–13） | 0.5908 | −0.69pp |
| matrix_profile topk_k4 | 160 / 4（全是短尺度 3–13） | 0.5902 | −0.75pp |
| Spilter m1（ACF-STFT） | 40 / 1 | 0.5900 | −0.77pp |
| dbscan topk_k2 | 80 / 2 | 0.5808 | −1.69pp |
| dbscan spread_r50 | 160 / ~7.8 | 0.5744 | −2.33pp |
| dbscan topk_k4 | 160 / 4 | 0.5735 | −2.42pp |
| dbscan spread_r75 | 80 / ~7.1 | 0.5641 | −3.36pp |
| matrix_profile topk_k2 | 80 / 2 | 0.5605 | −3.72pp |
| kmeans topk_k4 | 160 / 4（偏向长尺度 17–28） | 0.5594 | −3.82pp |
| kmeans mass75_r75 | 80 / ~5.0 | 0.5559 | −4.18pp |
| sax mass75_r75 | 80 / ~3.4 | 0.5553 | −4.24pp |
| dbscan mass75_r75 | 80 / ~4.0 | 0.5550 | −4.27pp |
| dbscan joint_r75 | 80 / ~7.3 | 0.5546 | −4.31pp |
| kmeans topk_k2 | 80 / 2 | 0.5423 | −5.54pp |
| kmeans spread_r75 | 80 / ~7.9 | 0.5275 | −7.02pp |

α=0.1 上，discovery 的最好结果是 SAX / Matrix Profile 的 top-4，仍比 ACF-STFT m4 低约 0.7pp，也低于全尺度 FedCSL。按 p(s) 把预算摊开或做质量剪枝更差：槽越少、尺度越散，掉得越多。kmeans 把 4 个槽位集中到长尺度，反而比短尺度 top-4 更低。

因此这一批评不进入跨 α 复跑。HAR 上最好的轻剪枝是 ρ=0.25（240 槽），补跑结果（同一 50 轮协议，`scripts/jobs/lsst50_rho_light.json`）：

| 方案 | 槽 | SVM last-10 | 相对 Spilter m4 | 相对 FedCSL |
|---|---:|---:|---:|---:|
| dbscan spread ρ=0 | 320 | 0.5914 | −0.63pp | −0.88pp |
| dbscan spread ρ=0.25 | 240 | 0.5732 | −2.45pp | −2.71pp |

ρ=0 用的是 Spilter 配置（gamma=0.7）加上全槽掩码，不是 `configACF` 的 FedCSL，所以它低于 FedCSL 0.6002 不能单独当成管线错误。在这条容量曲线上，剪掉槽位继续掉点：0.5914 → 0.5732，仍低于 ACF-STFT m4。

## 结论

在 LSST、K=10、seed=42、α=0.1、50 轮、最后 10 轮 SVM 这一协议下，dbscan / kmeans / matrix profile / SAX 配合 spread、topk、joint、mass 剪枝，都没有替换掉 ACF-STFT 双分支选尺度。尺度选择里最好的仍是 Spilter m4（0.5977）；全尺度 FedCSL 更高（0.6002）。discovery 里最高的是 SAX top-4（0.5908）。

六个 α 的容量表在 `result/discovery_plans/LSST_K10_alpha*/`，没有对应的训练复跑。
