# SleepEDF 快速实验计划（2026-12-01 修订）

## 0. 数据与运行环境

- 压缩包：`fedcsl/sleepEDF/SleepEDF.zip`，SHA-256 `fe914aeb08b48d7f17d277607172b1d2840de8fd6e7d536c3b07fe80b0cc3cf9`。
- 解压位置：`fedcsl/sleepEDF/`，与 `dataset_utils.LoadDataset_SleepEDF()` 及 `FedCSL_All.py` 的固定读取路径一致。
- 数据校验：train = 25,612 × 1 × 3,000；val = 7,786 × 1 × 3,000；test = 8,910 × 1 × 3,000；5 类。
- Python：`/opt/conda/envs/fedcsl/bin/python`。
- 硬件：单卡 RTX 2080 Ti 22 GB。阶段 A 使用 1 个 client worker，避免 K=50 时的显存 OOM。

## 1. 快速模式变更

- 只先执行下游微调 / 标签效率实验（阶段 A）。
- 每个方法训练 20 轮；只保留第 20 轮的一次下游评估。
- 修复 SSL 分支未传递评估裁剪参数的问题，FedU2 与 Orchestra 不再评估第 1 轮。
- 阶段 B（54 个 200 轮 alpha 主矩阵任务）默认关闭；需要时显式设置 `RUN_ALPHA=1`。
- 已完成方法的结果和 marker 保留，不重复训练。

## 2. 实验范围

### A. 下游微调 / 标签效率矩阵（当前执行）

- 方法：FedCSL、Spilter-m2、Spilter-m4、FedAvg、FedBYOL、FedU2、Orchestra（7 个）。
- 预训练：K=50、alpha=0.1、20 轮、seed=42、batch=32、1 个本地 epoch。
- 下游：冻结 encoder + 线性头；比例 1/5/10/20/50/100%，每比例 3 个分层采样种子。
- 评估：每个方法只在第 20 轮评估一次；保留最终模型的下游标签效率矩阵。

### B. Dirichlet alpha 主矩阵（暂缓）

- 方法：FedAvg、FedProx、FedBYOL、FedU2、Orchestra、FedCSL、Spilter-m1/m2/m4（9 个）。
- alpha：0.05、0.1、0.3、0.5、1.0、10.0（6 个）。
- 协议：K=10、200 轮、最后 10 轮平均测试 SVM 准确率。
- 默认不启动；运行 `RUN_ALPHA=1 bash scripts/sleepedf/run_alpha_matrix.sh` 才会执行。

## 3. 当前结果（2026-12-01 04:31 UTC）

| 方法 | 末轮 testacc | 100% 标签线性头 | 状态 |
|---|---:|---:|---|
| FedCSL | 71.43% | 70.29% ± 0.06% | 已完成 |
| Spilter-m2 | 72.66% | 70.69% ± 0.23% | 已完成 |
| Spilter-m4 | 70.95% | 69.71% ± 0.03% | 已完成 |
| FedAvg | 73.23% | 71.83% ± 0.10% | 已完成 |
| FedBYOL | 待末轮 | — | 运行中，约 13/20 轮 |
| FedU2 | — | — | 排队 |
| Orchestra | — | — | 排队 |

完整 1/5/10/20/50/100% 标签效率结果保存在 `result/SleepEDF/` 的对应结果文件中。

## 4. 执行顺序与预计时间

快速队列沿用当前在跑的正式队列，保留 FedBYOL 已完成的训练轮，不从头重跑。预计：

| 阶段 | 内容 | 预计耗时 | 预计完成（UTC） |
|---|---:|---:|---|
| A-已完成 | 4 个方法的 20 轮训练 + 末轮评估 + 标签效率 | — | 已完成 |
| A-当前 | FedBYOL 剩余训练 + 末轮评估 + 标签效率 | 1.5–2.5 h | 2026-12-01 06:00–07:00 |
| A-剩余 | FedU2 + Orchestra | 7–10 h | 2026-12-01 14:30–16:30 |
| B | alpha 主矩阵 | 暂缓 | 不启动 |

快速模式下预计约 **10–12 小时**完成阶段 A，相比原计划约 31–34 天大幅缩短。若之后启用阶段 B，仍需额外约 30 天。

## 5. 输出

- 原始训练/评估日志：`result/SleepEDF/`。
- 队列日志：`task_logs/sleepedf/queue.log` 及每方法日志。
- 完成标记：`task_logs/sleepedf/markers/`。
- 模型检查点：`checkpoint/SleepEDF/`。
