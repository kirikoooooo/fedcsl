# Official Implementation of the Contrastive Shapelet Learning (CSL) Approach for General-purpose Unsupervised (Self-supervised) Multivariate Time Series Representation Learning

## Requirements
* Python3.x
* Pytorch
* Numpy
* Sklearn
* tslearn
* tsaug

## Datasets
We use the 30 datasets from UEA archive and four anomaly detection datasets in this study.

* [UEA Archive](http://www.timeseriesclassification.com/)

* [Soil Moisture Active Passive satellite (SMAP)
and Mars Science Laboratory rover (SML) datasets](https://dl.acm.org/doi/10.1145/3219819.3219845)

* [Server Machine
Dataset, SMD](https://dl.acm.org/doi/10.1145/3292500.3330672)

* [Application Server Dataset, ASD](https://dl.acm.org/doi/10.1145/3447548.3467075)

The UEA datasets should be in the "Multivariate_ts/" folder with the structure `Multivariate_ts/[dataset_name]/[dataset_name]_TRAIN.ts` and `Multivariate_ts/[dataset_name]/[dataset_name]_TEST.ts`.

For SMAP and MSL datasets, create a folder named `SMAP&MSL` under 'AD_data/', and put the `.npy` data files into `AD_data/SMAP&MSL/`.

Similarly, to test SMD and ASD datasets, create a folder named `SMD&ASD` under 'AD_data/' then put the data files of `.pkl` into the folder `AD_data/SMD&ASD/`.


## Usage

> **Note:** Training must only be run with `lr=0.01` and `bs=8`
> (`--lr 0.01 --batch-size 8`); do not change these values.

### Commands for CSL

To evaluate the UEA datasets using the commands:

Classification:

`python UEA.py [dataset_name]`

Clustering:

`python UEA.py [dataset_name] --task clustering`

For anomaly detection, use the following command:

`python CSL_AD.py [dataset_name] --window-size [window-size]`

Use `-h` or `--help` option for the detailed messages of the other options, such as the hyper-parameters and the random seed.

### Pure FedAvg training: `fedavg_train.py`

`python fedavg_train.py [dataset_name]` trains CSL with plain federated averaging:

* The local objective is the unchanged CSL self-supervised loss in `train.py`
  (local InfoNCE + CCA + SDL). Each client trains only on its own partition.
* The server only performs sample-count-weighted averaging of client model
  parameters / BatchNorm buffers. There is no server teacher, global
  contrastive loss, server optimizer/momentum, or covariance-buffer sharing.
* Defaults: `--num-clients 3 --rounds 200 --local-epochs 1 --frac 1.0
  --partition dirichlet --dirichlet-alpha 0.1`, SGD `--lr 0.01` with
  `--wd 0 --momentum 0`.
* Default downstream evaluation is a frozen linear probe
  (`--eval-method linear`, evaluated every `--eval-every 10` rounds plus the
  final round; `svm`/`both` available, `none` skips evaluation).
* Distance-module memory profiling (CUDA): on startup, each
  `(distance type, shapelet length)` block's peak memory is measured
  MAST-style on a reference batch and printed as a table (forward/backward
  peaks and parameter memory).
* Optional per-client local pruning (`--memory-budget` in GB; scalar or
  comma-separated per-client budgets): the **server** decides each client's
  pruned submodel from its memory budget and a registered module-value
  algorithm (`--value-algorithm`, alias `--prune-strategy`; default
  `large_memory_first` (prune largest-memory slots first), also
  `small_memory_first` (prune smallest-memory slots first), `random` (uniform random
  budget filling: sample slots from the remaining set until the next sampled
  slot would exceed the estimated memory budget, then discard it and stop),
  `random_static` (same round-1 sampling as `random`, then freezes each
  client's active module set for all later rounds),
  `dynamic_magnitude` (round 1 uses `random`; later rounds pack modules as a
  0-1 knapsack with RMS weight magnitude as value and solo MAST memory cost as
  weight, and skip any slot whose addition would exceed the budget;
  `dynamic_magnitude_knapsack` is the same packer; deprecated
  `dynamic_magnitude_topk` peels the lowest-magnitude modules until the budget
  fits),
  `moe_joint` (client-local MoE linear scorer; `moe_knapsack` is the
  historical CLI alias: raw series -> raw module logits are used directly as
  standard 0-1 knapsack values under the memory budget, with solo module cost
  as weight and `budget - pre_forward` as capacity, no shift and no
  value-density greedy; current mainline is
  `--scorer-joint` with `meanstd` or `flatten` features and official noisy
  gating; scorers are FedAvg-aggregated for logging/evaluation but **not**
  redispatched, and global evaluation weights all module features with the
  aggregated scorer's clean softmax; design in
  `design/moe线性打分器背包.md`), and `moe_topk` (same client-local MoE scorer,
  modules considered in descending logit rank with overflowing slots skipped)),
  dynamically re-planning every round and dispatching the active
  distance-module slot indices to the client.  Every distance module
  has a unique slot index; FedAvg aggregates each module's parameters back to
  the same slot 1-to-1 across clients whose submodel contains it.  New value
  algorithms plug in via `register_module_value_algorithm` in
  `distance_module.py`.  Peak memory for any active module subset is predicted
  with MAST's retained-activation formulas (`M_e/M_c/M_x`) plus a lifetime
  simulation over the two-view q/k forward and backward passes; pruned modules
  are skipped in the local forward and excluded from that client's FedAvg
  contribution, while shared parameters (BN/projection) are averaged normally.
* Use `--save-dir DIR` to write `config.json`, per-round `metrics.csv`, and the
  final `fedavg_model.pt`.
* `--memory-profile-json PATH` loads a cached `ModuleMemoryProfile` JSON instead
  of re-running CUDA profiling (allows pruning on `--device cpu` for debugging
  or short traces).

Examples:

```bash
python fedavg_train.py BasicMotions --num-clients 3 --rounds 200
python fedavg_train.py Cricket --partition iid --eval-method both --save-dir ./log/cricket_fedavg
python fedavg_train.py BasicMotions --memory-budget 0.026,0.028,0.030 \
  --value-algorithm large_memory_first
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_joint
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_joint --scorer-joint \
  --scorer-feature-mode meanstd --scorer-noisy-gating
python fedavg_train.py HAR --memory-budget 0.133714151569 \
  --value-algorithm moe_joint --scorer-joint \
  --scorer-feature-mode flatten --scorer-noisy-gating
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_topk
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_joint --scorer-noisy-gating
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm dynamic_magnitude
```

`--stop-if-r10-not-above-r0`：第 10 轮线性探针 Acc 若没有超过第 0 轮，立即停止该次训练。

MoE 打分器在所有阶段都使用 raw series（不做 z-normalize）；encoder 仍按
CSL 原协议使用 z-normalize 输入。`--scorer-raw-input` 仅为旧命令兼容保留，
MoE 算法会强制启用 raw 输入。`--scorer-feature-mode` 支持 `meanstd`
（默认）、`flatten`（ours）和 `cnn`。

`moe_joint`（历史别名 `moe_knapsack`）的模块选择是标准精确 0-1 背包：
直接使用原始 logits 作为 value，不因正负平移或压缩；每个模块的 weight 为
`module_solo_cost_bytes`，capacity 为 `budget_bytes - pre_forward_bytes`；
通过 meet-in-the-middle 最大化所选原始 logit 之和，不使用价值密度贪心。

`--scorer-noisy-gating` 接入 Shazeer / tensor2tensor 官方可学习噪声：
`noise_epsilon=1e-2`，`W_noise` 零初始化。噪声在联合/单独训练前向和服务器
选模块打分时启用；全局推理阶段使用 clean logits，不注入噪声。
强度用 `--scorer-noise-scale` 调节，默认 `1.0` 为官方强度。

`--scorer-load-balance-weight` 可在联合训练中加入 Switch Transformer 标准
负载均衡损失 `M * sum_i f_i P_i`（默认 `0` 关闭，标准系数 `0.01`）；
`P_i` 为 batch 平均 softmax 路由概率，`f_i` 为 argmax 路由比例。损失只在
训练时加入 CSL loss，推理仍使用 clean 加权。

MoE 全局评估打开全部模块，在 GPU 上用服务器聚合打分器的 clean softmax
权重拼接模块特征，不再回退等权；训练开始前会先聚合初始 scorer，因此
round 0 也可直接做加权评估。当前 20 轮 HAR / SleepEDF 队列每轮评估并保存
`fedavg_model_round_XX.pt`。

以下为历史结果，使用旧打分器输入与旧模块选择协议（logits 平移为正 + 价值密度贪心），不代表当前 `moe_joint` 的 raw logits + 标准精确 0-1 背包口径。

cosine 200r 统一协议对照（Epilepsy / Handwriting，25/50/75% 预算）见
`log/moe_knapsack_cosine_200r/summary.md`。三 seed 对照见
`log/moe_knapsack_cosine_200r/seeds/summary.md`。加噪声三 seed 见
`log/moe_knapsack_cosine_200r/noisy/summary.md`。噪声强度筛选与
`noise_scale=0.25` 三 seed 见 `log/moe_knapsack_cosine_200r/noisy/scale_sweep/summary.md`
与 `log/moe_knapsack_cosine_200r/noisy/scale0p25/summary.md`。Acc 为线性探针。

稳定上升数据集上 random vs `moe_knapsack` 见
`log/moe_vs_random_rising/summary.md`。

HMD / Cricket / SCP1 mix 对照先做了 lr 简验（`lr=0.01` vs `0.05`，full mix，r10 门控）。
六臂第 10 轮线性 Acc 都未超过第 0 轮，因此未启动后续 200r 剪枝对照。
结果见 `log/moe_mix_scp1_cricket_hmd/lr_screen/summary.md`。

旧剪枝实验报告清理记录见 `experiment_reports/OLD_DEPRECATED.md`。

### New: Efficient and memory-aware activation checkpointing is now supported using our MAST planner 

* [MAST](https://github.com/real2fish/CSL/tree/main/MAST)
