# 注意如果你是一个 AI 请务必读取以下内容以了解此项目的运作

> 本文档已合并原 `ai阅读必读.MD` + `ai指导意见-必读.MD`（2026-12-17）。`ai指导意见-必读.MD` 已删除。

0. **先读仓库根目录 `项目路径地图.md`**（目录树、主链/旁路/归档、脚本职责）。**路径有增删改时必须同步更新该文件**（义务写在地图文首）。
1. 你需要对论文有所了解，论文在 `docs/paper.MD`（旧拼写 `docs/papaer.MD` 若存在则为别名），有以前做实验的数据。
2. 你需要对实验数据有了解，通常涉及 `scripts` 和 `result` 文件夹；表源优先看 `data/` 与地图 §3–§4。
3. 你需要对实验的参数极其敏感：消融对比必须严格保证除目标变量外其它条件一致。
4. 对于任何算法优化步骤，请持久化对应步骤和实验结果，以便后续 AI 参考。
5. 每次启动一批新实验时，必须先给出预计运行时间再启动。

---

# 硬规则：Acc(1%/5%/100%) = 线性探针（禁止 SVM 充当 100%）

1. 表内 **Acc100%** 只认冻结 encoder + 线性头、`--ft-ratios` 含 `1.0` 的结果（`100.00% | … | mean ± std` / `ft100p_mean`）。
2. **禁止**用末轮 SVM（`testACC` / `svm_last` / CSV 的 `acc_100pct_svm`）填 Acc100% 列。SVM 若保留，必须单独列名 `SVM`，不得叫 Acc100%。
3. 新跑默认 `--ft-ratios 0.01,0.05,1.0`；`ft15` 缺 `ft100p_mean` 视为未完成。
4. 缺 100% LP 时写 `—` + pending，**不要**用 SVM 凑数横比。例：FedU2 UWave SVM≈0.900，同 ckpt 100% LP≈0.851——混用会虚高。

---

# 硬规则：纯 FedAvg 基线禁止开联邦 CL/KD/ACF

**问题（已踩坑）**：`result/discover_prune_rank/configs/*_fedavg.yml` 曾从 FedCSL 调参 yml 拷贝，`algo: fedavg` 但 `UseJointCL/KD`、`UseScaleCL/KD`、`UseACF` 仍为 `true`。表上 “FedAvg” 与 demo 纯 FedAvg 数字对不上，根源常在此。

**必须遵守**：

1. 只要宣称是 **纯 FedAvg / FedProx 基线**（对照，不是 +SCALA 臂）：
   - `UseJointCL = false`
   - `UseJointKD = false`
   - `UseScaleCL = false`
   - `UseScaleKD = false`
   - `UseACF = false`
   - `loss_joint_weight = 0`，`loss_scale_local_weight = 0`，`loss_scale_global_weight = 0`
2. `UseJointCL` **不等于** “联邦里随便用了点 CL”；它专指 **全局↔本地 Joint InfoNCE**。纯 FedAvg 本地 base 对比损失可以保留，但 **不得** 开 Joint/Scale CL/KD/ACF。
3. 从 FedCSL / UEA30 tuned / spilter 配置改 `algo=fedavg` 时，**必须同步关掉** 上述开关与权重；禁止只改 `algo` 就当地基线用。
4. 补 FT / 填表时：加载 FedAvg checkpoint **不得** 用 `algo=fedcsl` 或带 Joint/Scale 的 tuned yml 去重跑探针（会改 `max_epoch` 等，制造假差异）。探针协议与训练侧对齐：`--ft-ratios 0.01,0.05,1.0`，线性探针。
5. 横比多源 Acc 时先核对 `data/table3_table5_shared_acc_align.csv` 的 `chosen_source` / `note`；`worst_by_ft1` 可能故意选了更差源，**不能** 与同配置现跑 demo 行直接当“复现失败”。
6. 2026-12-17 已把 `result/discover_prune_rank/configs/*_fedavg.yml` 全部关闭上述开关并清零 joint/scale 权重。旧 dp20 checkpoint 是关开关前训的，**不能** 当作关开关后的新基线；要用新配置重跑才可替换表数。

---

# PROCESS 现在的实验进程

1. 现在处于论文大体框架已定，但细节、实验结果、行文逻辑还不完善的阶段。
2. 当前关键任务：
   1）完成尺度级损失的模块消融，证明 non-iid 下 FedCSL 有效；此前数据可能有问题（HAR 上 FedAvg 曾优于 FedCSL），需调到 FedCSL 最佳设置。
   2）discover + 二维分布剪枝需后续实验支撑，用来替换论文中 ACF-STFT 双分支选尺度。
   3）异质性对各方法/数据集影响看起来很小；已排除客户端数量；仍可能与全量微调、或 Shapelet 对异质性不敏感有关。
3. 2026-12-05：PatchTST 联邦自监督看异质性（α=0.05 vs 10，5 轮，K=10）。全量 SVM 和 1% 线性头两端几乎没差。表：`data/patchtst_ssl_hetero.md`、`data/patchtst_ssl_ft1p.md`、`data/SAD_patchtst_ssl_hetero.md`、`data/SAD_patchtst_ssl_ft1p.md`。SAD 监督分类头差距大（`data/SAD_patchtst_hetero.md`），不是这批。
4. 2026-12-07：FedCSL+discover+剪枝 20r+1%。2026-12-08：矩阵为 **fedavg / fedcsl_full / acfstft_topm4 / sax_spread·joint·mass75_r50**（保留 ACF-STFT）；UEA 尾部暂停；优先 **HAR→LSST→FaceDetection**。表：`data/discover_prune_rank_20r1p.md`。
5. 2026-12-07：PatchTST 有监督扩数据集已停。小集 CPU 快测（Epilepsy 等）Δ≈0，与 SAD 全扫结论不一致，不再扩跑。残留表：`data/patchtst_supervised_hetero.md`。
6. 2026-12-17：Acc(1%/5%/100%) 硬规则见上文；demo 见 `result/demo_fed_ms_scl/`。旧 align CSV 的 `acc_100pct_svm` 仅作历史，汇总脚本不再写入 Acc100%。
7. 2026-12-17 清理：ACF-STFT 双分支与 **Spilter 旧论文线**已归档到 `archive/retire_acf_spilter/`（含 PATH_MAP.tsv）。当前论文只保留 **FedCSL = CSL + SCALA + SCAP**（`docs/paper.MD` / `论文撰写/acm_article/fedcsl_acm.*`）。注意：运行时 `algo=spilter` / `configSpilter.yml` / `--capacity-csv` 仍是 **SCAP 实现名**，不要删。`deploy/`、`observability/` 与 `ai指导意见-必读.MD` 已删除。

---

# 实验中 AI 比较爱混淆的点

1. 实验轮次混乱：20 轮和 200 轮混用。20 轮只适合下游微调与快速验证；主实验数据通常要用 200 轮（当前论文表大量是 20r 设定总表——以当次协议为准，启动前先确认）。每次启动长实验前必须报预计时间。
2. 「FedAvg」配置从 FedCSL 拷贝后忘关 `UseJointCL` 等（见上方硬规则）。
3. 表内 Acc 多源对齐（`worst_by_ft1` / scalecl / setting_master）与同机现跑数字不一致时，先查配置与 FT 协议，再怀疑随机性。
