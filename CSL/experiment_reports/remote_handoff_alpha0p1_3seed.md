# 远端续跑交接：α=0.1 三 seed 未完成实验

- 日期：2026-12-29
- 原因：本地 GPU 被限制在约 15 W / 210 MHz，rising α=0.1 三 seed 跑了约 29 h 仍未完成。本地训练已停止，改由远端续跑。
- 代码基线：已同步 `origin/feat/observability-argo-prom-grafana` 到 `52fc8c2`
- 工作目录：仓库里的 `CSL/`
- 入口：`fedavg_train.py`
- Acc：冻结 encoder + 线性探针 `linear_test_acc`。不要用 SVM / `testACC` 填 Acc 表。

同步后要注意：

- 现行剪枝算法只保留 `moe_knapsack` / `moe_topk` / `random` / `random_static` / `large_memory_first` / `small_memory_first` / `dynamic_magnitude`。`random_v2` 已从代码删除，不要再开新的 `random_v2` 训练。cosine α=0.1 已完成的 `random_v2` 结果只作历史对照。
- `--dataset-path` 默认改成了 `./Multivariate_ts`。下面队列脚本仍显式传路径；从 `CSL/` 启动时继续用 `../Multivariate_ts`。
- `CSL/` 整体在 `.gitignore` 里。服务器 `git pull` 只能拿到代码、`useful_data/` 归档和本文。rising / cosine 的队列脚本、profile、已完成臂结果都在本地 `CSL/log/`，需要另行拷到服务器。

本地已停掉的进程：

- `log/moe_vs_random_rising/alpha0p1/seeds/run_queue.py`
- `log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/run_after_rising.py`

不要在本地再启动这两个脚本。远端不要跑 `run_after_rising.py`，两条队列分开跑即可。

## 1. 还没完成什么

当前要补的是两批，合计 **84 臂**：

| 批次 | 输出目录 | 已完成 | 未完成 | 说明 |
| --- | --- | ---: | ---: | --- |
| rising α=0.1 三 seed | `log/moe_vs_random_rising/alpha0p1/seeds/` | seed43 60/63；seed42 复用上一级 | **66** | seed43 剩 FingerMovements 75% 三臂；seed44 63 臂全缺 |
| cosine α=0.1 幅值背包三 seed | `log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/` | 0/18 | **18** | 对照用的 random / random_v2 / moe_knapsack 三 seed 已齐 |

### 1.1 rising α=0.1：seed 43 未完成

seed 43 已完成 BasicMotions / ERing / Libras / RacketSports / JapaneseVowels / NATOPS 的全部 25/50/75% × `random` / `moe_knapsack` / `dynamic_magnitude`，以及 FingerMovements 的 25% 与 50%。

未完成，远端必须整臂重跑，不要接着半成品续：

| 臂 | 本地状态 |
| --- | --- |
| `seed43/FingerMovements/budget75_200r/random` | 停在第 1 轮，无 `DONE` |
| `seed43/FingerMovements/budget75_200r/moe_knapsack` | 已建目录，日志还没有完整 round，无 `DONE` |
| `seed43/FingerMovements/budget75_200r/dynamic_magnitude` | 未开始 |

队列脚本只跳过同时有 `DONE` 和 `metrics.csv` 的臂。上面两臂半成品会被覆盖重跑。

### 1.2 rising α=0.1：seed 44 全部未开始

7 数据集 × 25/50/75% × 3 算法 = 63 臂，目录还不存在。

数据集与 setting：

| 数据集 | `dist_measure` | 模块数 |
| --- | --- | ---: |
| BasicMotions | mix | 24 |
| ERing | cosine | 8 |
| Libras | cosine | 8 |
| RacketSports | cosine | 8 |
| JapaneseVowels | cosine | 8 |
| NATOPS | mix | 24 |
| FingerMovements | mix | 24 |

### 1.3 cosine α=0.1：幅值背包 18 臂全部未开始

| seed | 数据集 | 预算 |
| --- | --- | --- |
| 42 / 43 / 44 | Epilepsy / Handwriting | 25% / 50% / 75% |

算法一律 `dynamic_magnitude`。α=1.0 的 `log/moe_knapsack_cosine_200r/magnitude_knapsack/` 是另一套协议，不能拿来当 α=0.1 结果。

### 1.4 已完成、远端不要重跑

- rising α=0.1 seed 42：`random` / `moe_knapsack` 在 `log/moe_vs_random_rising/alpha0p1/{dataset}/{budget}/{algo}/`；`dynamic_magnitude` 在 `log/moe_vs_random_rising/alpha0p1/magnitude_knapsack/{dataset}/{budget}/`
- rising α=0.1 seed 43 的 60 个已 `DONE` 臂
- cosine α=0.1 的 54 臂：`log/moe_knapsack_cosine_200r/alpha0p1/seed{42,43,44}/` 下 `random` / `random_v2` / `moe_knapsack`

### 1.5 这次不续跑

`log/moe_vs_random_rising/seeds/` 是更早的 rising **α=1.0** 三 seed 队列，2026-12-24 已暂停。当时完成 69 臂。除非另行要求，不要续跑。

## 2. 共同训练协议

两批都是 CSL FedAvg 距离模块剪枝，不是论文主链 `FedCSL_All.py`。

| 项 | 值 |
| --- | --- |
| 客户端 | `K=3` |
| 划分 | Dirichlet |
| 轮数 | 200 |
| `local_epochs` | 3 |
| `batch_size` | 8 |
| `lr` | 0.05 |
| `wd` | 0 |
| `momentum` | 0.9 |
| `optimizer-mode` | `per_round` |
| `client-state-mode` | `sync` |
| `loss-base-weight` / `loss-scale-weight` | 1.0 / 1.0 |
| 评估 | `--eval-method both --eval-every 10 --probe-epochs 200` |
| 设备 | CUDA |

`wd=0`、`momentum=0.9` 是这组 CSL 剪枝对照的既有协议，不要改成论文主链 FedAvg 的 `momentum=0`。

数据目录：从 `CSL/` 启动时传 `--dataset-path ../Multivariate_ts`。当前代码默认值是 `./Multivariate_ts`，不要省略这个参数。

## 3. 算法

| 名字 | 用途 |
| --- | --- |
| `random` | v1 随机装填；超预算则该客户端本轮不换模块 |
| `moe_knapsack` | 客户端本地 MoE 线性打分器给模块打分，再按背包装填。打分器联邦聚合，但不下发到全局推理模型。本轮不加噪声 |
| `dynamic_magnitude` | 现行背包版动态权重幅值剪枝。第 1 轮与 v1 `random` 相同；之后用全尺寸全局模型 RMS 权重幅值作价值，按 `幅值 / 模块单独显存成本` 装填，装不下就跳过并继续试后面的模块 |
| `random_v2` | 已从现行代码删除。只保留 cosine α=0.1 已完成结果作历史对照，这次不要新跑 |

不要用已弃用的 `dynamic_magnitude_topk`。`dynamic_magnitude_knapsack` 与现行 `dynamic_magnitude` 是同一背包实现；远端统一传 `dynamic_magnitude`。

## 4. rising α=0.1 三 seed 细节

- 协议文件：`log/moe_vs_random_rising/alpha0p1/seeds/protocol.md`
- 队列：`log/moe_vs_random_rising/alpha0p1/seeds/run_queue.py`
- seeds：脚本只跑 **43 和 44**。seed 42 继续复用上一级结果
- α：`0.1`
- 预算与 profile：`log/moe_vs_random_rising/budgets.json`、`log/moe_vs_random_rising/profiles/`
- 输出：`seeds/seed{seed}/{dataset}/{budget}/{algo}/`

预算，单位与脚本 `--memory-budget` 一致，三个客户端相同：

| 数据集 | 25% | 50% | 75% | profile |
| --- | ---: | ---: | ---: | --- |
| BasicMotions | 0.021074 | 0.025482 | 0.029890 | `profiles/BasicMotions_mix_profile.json` |
| ERing | 0.017190 | 0.017923 | 0.018656 | `profiles/ERing_cosine_profile.json` |
| Libras | 0.016652 | 0.016930 | 0.017208 | `profiles/Libras_cosine_profile.json` |
| RacketSports | 0.016752 | 0.017077 | 0.017409 | `profiles/RacketSports_cosine_profile.json` |
| JapaneseVowels | 0.016962 | 0.017438 | 0.017915 | `profiles/JapaneseVowels_cosine_profile.json` |
| NATOPS | 0.022637 | 0.028265 | 0.033894 | `profiles/NATOPS_mix_profile.json` |
| FingerMovements | 0.023427 | 0.029738 | 0.036048 | `profiles/FingerMovements_mix_profile.json` |

`budgets.json` 里的 `profile` 仍是本机 Windows 绝对路径。队列脚本已改成只取文件名，再拼到 `log/moe_vs_random_rising/profiles/`。远端只要带着这个目录和改过的 `run_queue.py`。

单臂命令形态：

```bash
python -u fedavg_train.py FingerMovements \
  --dataset-path ../Multivariate_ts \
  --num-clients 3 \
  --partition dirichlet \
  --dirichlet-alpha 0.1 \
  --rounds 200 \
  --local-epochs 3 \
  --batch-size 8 \
  --lr 0.05 \
  --wd 0 \
  --momentum 0.9 \
  --dist-measure mix \
  --optimizer-mode per_round \
  --client-state-mode sync \
  --loss-base-weight 1.0 \
  --loss-scale-weight 1.0 \
  --device cuda \
  --eval-method both \
  --eval-every 10 \
  --probe-epochs 200 \
  --seed 43 \
  --memory-profile-json log/moe_vs_random_rising/profiles/FingerMovements_mix_profile.json \
  --memory-budget 0.036048,0.036048,0.036048 \
  --value-algorithm random \
  --save-dir log/moe_vs_random_rising/alpha0p1/seeds/seed43/FingerMovements/budget75_200r/random
```

推荐直接跑队列。已完成臂会跳过：

```bash
cd CSL
python -u log/moe_vs_random_rising/alpha0p1/seeds/run_queue.py
```

队列默认 2 workers。远端显存不够就先改脚本里的 `WORKERS`。

全部成功后脚本会写 `seeds/DONE`。然后：

```bash
python -u log/moe_vs_random_rising/alpha0p1/seeds/summarize.py
python -u log/moe_vs_random_rising/alpha0p1/seeds/plot_3seed_curves.py
```

汇总读 seed 42 的上一级结果，以及 seed 43/44 的新结果。图和表都在 `seeds/`：

- `summary.md`
- `compare_3seed.json`
- `accuracy_curves.png`
- `loss_curves.png`

## 5. cosine α=0.1 幅值背包三 seed 细节

- 协议文件：`log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/protocol.md`
- 队列：`log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/run_queue.py`
- seeds：42 / 43 / 44，18 臂全部新跑
- α：`0.1`
- `dist_measure=cosine`
- 算法：`dynamic_magnitude`
- 输出：`magnitude_knapsack/seed{seed}/{dataset}/{budget}/`

预算：

| 数据集 | 25% | 50% | 75% | profile |
| --- | ---: | ---: | ---: | --- |
| Epilepsy | 0.020539 | 0.024420 | 0.028302 | `log/gini_trace/Epilepsy/epilepsy_cosine_profile.json` |
| Handwriting | 0.0189 | 0.0212 | 0.0235 | `log/gini_trace/handwriting_cosine_profile.json` |

对照结果已经在：

- `log/moe_knapsack_cosine_200r/alpha0p1/seed{42,43,44}/{dataset}/{budget}/{random,random_v2,moe_knapsack}/`

启动：

```bash
cd CSL
python -u log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/run_queue.py
```

完成后：

```bash
python -u log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/summarize.py
python -u log/moe_knapsack_cosine_200r/alpha0p1/magnitude_knapsack/plot_3seed_curves.py
```

图会把新跑的 `dynamic_magnitude` 与已有 random / random_v2 / moe_knapsack 画在一起。

## 6. 远端需要带走的东西

服务器先拉代码：

```bash
git fetch origin
git checkout feat/observability-argo-prom-grafana
git pull --ff-only origin feat/observability-argo-prom-grafana
```

代码、`CSL/useful_data/` 和本文会随 git 到达。下面这些仍被 `CSL/` ignore，必须从本地另拷：

- `Multivariate_ts/` 里上述 9 个数据集
- `CSL/log/moe_vs_random_rising/budgets.json`
- `CSL/log/moe_vs_random_rising/profiles/`
- `CSL/log/gini_trace/Epilepsy/epilepsy_cosine_profile.json`
- `CSL/log/gini_trace/handwriting_cosine_profile.json`
- 已完成的 rising seed42 / seed43 结果，以及 cosine α=0.1 的 54 臂对照
- 两个 `run_queue.py` 和后面的 summarize / plot 脚本

半成品可以不带。带了也没关系，队列会重跑没有 `DONE` 的臂。

一臂成功的标志：

- 目录里有 `DONE`
- 有 `metrics.csv`
- `metrics.csv` 含 round 200 的 `linear_test_acc`
- `run.log` 无 Traceback / CUDA OOM

## 7. 时间估计

下面按本地正常满功耗实测，不是这次被限功耗后的速度。

rising α=0.1 seed 42 串行：

- random 21 臂：197.0 min
- moe_knapsack 21 臂：240.6 min
- dynamic_magnitude 21 臂：175.3 min
- 三种方法合计 612.9 min，约 9.7 min/臂

未完成 rising 66 臂：

- 串行约 10.5–11.5 h
- 2 workers 墙钟约 5.5–6.5 h

cosine α=0.1 已完成臂平均约 6.3 min；α=1.0 幅值背包单臂约 4–11 min。18 臂：

- 串行约 1.8–2.4 h
- 2 workers 墙钟约 1.0–1.4 h

两批串行衔接、都用 2 workers 时，远端合计大约 **7–8 h**。FingerMovements 和 NATOPS 会明显慢于 ERing / Libras。

本地这次后半段单臂到过 4–8 h，是限功耗造成的，不要拿来估远端时间。

## 8. 建议顺序

1. 先跑 rising：`seeds/run_queue.py`，补 seed43 剩余 3 臂和 seed44 全部 63 臂
2. 再跑 cosine：`magnitude_knapsack/run_queue.py`，18 臂
3. 两批都齐后分别 summarize 和画图
4. 把结果同步回 `CSL/log/...` 对应目录

不要覆盖已有 seed42，也不要重跑已经 `DONE` 的 seed43 臂。
