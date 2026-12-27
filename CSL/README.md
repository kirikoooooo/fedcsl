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
  `large_scale_first`, also `small_scale_first`, `large_memory_first`
  (prune largest-memory slots first), `small_memory_first` (prune
  smallest-memory slots first), `random` (uniform random
  budget filling: sample slots from the remaining set until the next sampled
  slot would exceed the estimated memory budget, then discard it and stop),
  `random_v2` (same random fill, but an overflowing draw is skipped and
  sampling continues until no remaining slot fits the memory budget),
  `random_static` (same round-1 sampling as `random`, then freezes each
  client's active module set for all later rounds),
  `coverage_uniform` (federated optimization coverage-uniform pruning: joint
  per-round module coverage/value maximization + coverage uniformity under the
  `estimated_peak_bytes` estimator constraint; configurable via
  `--coverage-lambda`, `--coverage-mu`, `--coverage-value-algorithm`; design
  in `design/联邦优化覆盖均匀剪枝.md`), stateful
  `knapsack_loss_dynamic` with `--knapsack-threshold` tau, and
  `gini` (GFS Gini-fairness objective over per-client selected-module benefit
  totals under the estimator budget; configurable via `--gini-alpha` and
  `--gini-solver {auto,greedy,exact}`; design in `design/gini原版改进.md`),
  and `moe_knapsack` (client-local MoE linear scorer in front of the
  shapelet encoder: 24 mix-module logits become knapsack values under the
  memory budget; scorers are FedAvg-aggregated but **not** redispatched, and
  the global model does not enable this sparse scorer; design in
  `design/moe线性打分器背包.md`)),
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
python fedavg_train.py BasicMotions --memory-budget 0.026,0.028,0.030
python fedavg_train.py UWaveGestureLibrary --memory-budget 0.075 \
  --value-algorithm knapsack_loss_dynamic --knapsack-threshold 0.0
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_knapsack
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm moe_knapsack --scorer-noisy-gating
python fedavg_train.py Epilepsy --memory-budget 0.03 \
  --value-algorithm random_v2
```

`--stop-if-r10-not-above-r0`：第 10 轮线性探针 Acc 若没有超过第 0 轮，立即停止该次训练。

`--scorer-noisy-gating` 接入 Shazeer / tensor2tensor 官方可学习噪声：
`noise_epsilon=1e-2`，`W_noise` 零初始化。噪声只在训练期打分加入。
强度用 `--scorer-noise-scale` 调节，默认 `1.0` 为官方强度。

cosine 200r 统一协议对照（Epilepsy / Handwriting，25/50/75% 预算）见
`log/moe_knapsack_cosine_200r/summary.md`。三 seed 对照见
`log/moe_knapsack_cosine_200r/seeds/summary.md`。加噪声三 seed 见
`log/moe_knapsack_cosine_200r/noisy/summary.md`。噪声强度筛选与
`noise_scale=0.25` 三 seed 见 `log/moe_knapsack_cosine_200r/noisy/scale_sweep/summary.md`
与 `log/moe_knapsack_cosine_200r/noisy/scale0p25/summary.md`。`random_v2` 三 seed 见
`log/moe_knapsack_cosine_200r/random_v2/summary.md`。Acc 为线性探针。

稳定上升数据集上 random vs `moe_knapsack` 见
`log/moe_vs_random_rising/summary.md`。

HMD / Cricket / SCP1 mix 对照先做了 lr 简验（`lr=0.01` vs `0.05`，full mix，r10 门控）。
六臂第 10 轮线性 Acc 都未超过第 0 轮，因此未启动后续 200r 剪枝对照。
结果见 `log/moe_mix_scp1_cricket_hmd/lr_screen/summary.md`。

See `fedavg_pruning_experiments.md` for the distance-module pruning experiment log
(datasets, protocols, accuracy / memory / timing tables, and observations).

### New: Efficient and memory-aware activation checkpointing is now supported using our MAST planner 

* [MAST](https://github.com/real2fish/CSL/tree/main/MAST)
