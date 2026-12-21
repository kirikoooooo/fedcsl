# ScaleCL transfer experiment progress

- Updated: 2026-12-19T16:38:40+00:00
- Protocol: 10 methods × {baseline, +ScaleCL}; SVM accuracy and frozen-encoder 1%/5% linear-probe FT.
- `+ScaleCL` disables joint/scale CL+KD switches and adds a per-scale global-teacher InfoNCE loss; no KD.
- HAR tuning treats JointCL on/off (and `loss_joint_weight`) as tuning dimensions alongside ScaleCL; ACF/JointKD/ScaleKD stay off.

## Live status

- Queue: stopped (PID 8629)
- Queue phase: [2026-12-16T05:52:52+00:00] ScaleCL tuning FaceDetection: attempt 1, current full-protocol completion 0/20
- Active trainer: `SleepEDF` / `moon` (PID 1644857)
- Run description: `slt_moon_scalecl_SleepEDF_k10_r20_s42`
- Latest training log: `result/scale_loss_transfer_all/logs/pretrain_moon_scalecl_SleepEDF.log`
- Current progress: `[round 1] timing train=51.976s distribution=0.000s agg=0.116s eval=0.000s total=52.097s`
- Last completed record: `SleepEDF` / `moon` / `baseline` — status=ok, svm_last10=0.6735, ft1=0.3461, ft5=0.4530, at 2026-12-19T16:36:28+00:00

## Priority tuning

### HAR

- Status: running (JointCL on/off × ScaleCL joint search; K=10, R=20; synced FedAvg base; ACF/JointKD/ScaleKD off) — 12/12 started arms completed
- Base: standard synced FedAvg SVM 0.9281 / FT1 0.7580 / FT5 0.8718; existing JointCL-off reference `w010_t005_unif` 0.9304 / 0.7592 / 0.8746
- Best completed arm: `j_off_w020_t005_unif` — SVM 0.9308, FT1 0.7607, FT5 0.8741
- Search: JointCL on vs off, scale weight 0.05/0.10/0.20, T=0.05/0.10, uniform vs short5, and JointCL weight 0.2/0.5/1.0/2.0
- Details: `result/scale_transfer_tuning/HAR/fedavg_jointcl_scalecl_k10_screen/`

| Arm | JointCL | ScaleCL | jw | SVM | FT1 | FT5 | Δ vs FedAvg (SVM / FT1 / FT5) | Status |
|---|---|---|---:|---:|---:|---:|---|---|
| `j_on_w010_t005_unif_jw1` | on | w=0.1, T=0.05, uniform | 1 | 0.9291 | 0.7521 | 0.8752 | +0.0010 / -0.0059 / +0.0034 | ok |
| `j_on_w005_t005_unif_jw1` | on | w=0.05, T=0.05, uniform | 1 | 0.9253 | 0.7349 | 0.8680 | -0.0028 / -0.0231 / -0.0038 | ok |
| `j_on_w020_t005_unif_jw1` | on | w=0.2, T=0.05, uniform | 1 | 0.9315 | 0.7456 | 0.8767 | +0.0034 / -0.0124 / +0.0049 | ok |
| `j_on_w010_t005_unif_jw05` | on | w=0.1, T=0.05, uniform | 0.5 | 0.9284 | 0.7385 | 0.8715 | +0.0003 / -0.0195 / -0.0003 | ok |
| `j_on_w010_t005_unif_jw02` | on | w=0.1, T=0.05, uniform | 0.2 | 0.9332 | 0.7557 | 0.8722 | +0.0051 / -0.0023 / +0.0004 | ok |
| `j_on_w010_t005_unif_jw20` | on | w=0.1, T=0.05, uniform | 2 | 0.9325 | 0.7530 | 0.8739 | +0.0044 / -0.0050 / +0.0021 | ok |
| `j_on_w010_t010_unif_jw1` | on | w=0.1, T=0.1, uniform | 1 | 0.9352 | 0.7401 | 0.8743 | +0.0071 / -0.0179 / +0.0025 | ok |
| `j_on_w020_t005_short5_jw1` | on | w=0.2, T=0.05, short5 | 1 | 0.9328 | 0.7509 | 0.8817 | +0.0047 / -0.0071 / +0.0099 | ok |
| `j_on_w010_t005_short5_jw1` | on | w=0.1, T=0.05, short5 | 1 | 0.9270 | 0.7504 | 0.8739 | -0.0011 / -0.0076 / +0.0021 | ok |
| `j_off_w005_t005_unif` | off | w=0.05, T=0.05, uniform | — | 0.9287 | 0.7566 | 0.8720 | +0.0006 / -0.0014 / +0.0002 | ok |
| `j_off_w020_t005_unif` | off | w=0.2, T=0.05, uniform | — | 0.9308 | 0.7607 | 0.8741 | +0.0027 / +0.0027 / +0.0023 | ok |
| `j_off_w010_t005_short5` | off | w=0.1, T=0.05, short5 | — | 0.9362 | 0.7515 | 0.8737 | +0.0081 / -0.0065 / +0.0019 | ok |


### Epilepsy

- Status: selected
- Ranking updated: 2026-12-16T05:45:42+00:00 (stage=refined)
- Best screen candidate: `w010_t010` — complete 5/5, SVM W/L/net 4/1/3, mean ΔSVM -0.0016, mean ΔFT5 +0.0048, mean ΔFT1 +0.0087
- Selected config: `w010_t010` (weight=0.1, temperature=0.1, symmetric=false, scale_weights=uniform, replace_existing=true)
- Details: `result/scale_transfer_tuning/Epilepsy/summary.md`

### FaceDetection

- Status: pending (no tuning output yet)

## Completion

| Dataset | K | Rounds | Completed | Total | Status |
|---|---:|---:|---:|---:|---|
| LSST | 50 | 20 | 20 | 20 | done |
| PenDigits | 10 | 20 | 17 | 20 | running |
| HAR | 10 | 20 | 13 | 20 | running |
| SleepEDF | 10 | 20 | 17 | 20 | running |
| UWaveGestureLibrary | None | None | 0 | 20 | pending |
| RacketSports | None | None | 0 | 20 | pending |
| Epilepsy | 10 | 20 | 20 | 20 | done |
| SelfRegulationSCP1 | None | None | 0 | 20 | pending |
| NATOPS | None | None | 0 | 20 | pending |
| PEMS-SF | None | None | 0 | 20 | pending |
| Heartbeat | None | None | 0 | 20 | pending |
| FaceDetection | None | None | 0 | 20 | pending |
| HandMovementDirection | None | None | 0 | 20 | pending |

## LSST

K=50, rounds=20

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.5671 | 0.5770 | +0.0100 | 0.2318 ± 0.0303 | 0.2370 ± 0.0266 | +0.0052 | 0.3681 ± 0.0150 | 0.3625 ± 0.0137 | -0.0056 |
| fedprox | 0.5672 | 0.5770 | +0.0099 | 0.2330 ± 0.0304 | 0.2367 ± 0.0264 | +0.0037 | 0.3642 ± 0.0106 | 0.3627 ± 0.0139 | -0.0015 |
| fedbyol | 0.5898 | 0.5915 | +0.0016 | 0.2015 ± 0.0222 | 0.2011 ± 0.0222 | -0.0004 | 0.2699 ± 0.0159 | 0.2730 ± 0.0195 | +0.0031 |
| fedu2 | 0.5922 | 0.5921 | -0.0001 | 0.2041 ± 0.0230 | 0.2025 ± 0.0253 | -0.0016 | 0.2786 ± 0.0195 | 0.2594 ± 0.0339 | -0.0192 |
| orchestra | 0.5910 | 0.5926 | +0.0017 | 0.2002 ± 0.0224 | 0.2001 ± 0.0219 | -0.0001 | 0.2735 ± 0.0200 | 0.2533 ± 0.0456 | -0.0202 |
| fedcsl | 0.5744 | 0.5767 | +0.0022 | 0.1883 ± 0.0121 | 0.1872 ± 0.0122 | -0.0011 | 0.2858 ± 0.0100 | 0.2920 ± 0.0124 | +0.0062 |
| scaffold | 0.5915 | 0.5920 | +0.0005 | 0.2067 ± 0.0240 | 0.2067 ± 0.0242 | +0.0000 | 0.2828 ± 0.0266 | 0.2689 ± 0.0329 | -0.0139 |
| fedproto | 0.5928 | 0.5932 | +0.0004 | 0.2019 ± 0.0212 | 0.2014 ± 0.0208 | -0.0005 | 0.2671 ± 0.0112 | 0.2671 ± 0.0151 | +0.0000 |
| moon | 0.5922 | 0.5961 | +0.0039 | 0.2330 ± 0.0223 | 0.2332 ± 0.0229 | +0.0002 | 0.3491 ± 0.0275 | 0.3363 ± 0.0166 | -0.0128 |
| fedavg_sup | 0.5925 | 0.5928 | +0.0003 | 0.2024 ± 0.0220 | 0.2019 ± 0.0215 | -0.0005 | 0.2763 ± 0.0209 | 0.2753 ± 0.0195 | -0.0010 |

## PenDigits

K=10, rounds=20

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.9854 | 0.9839 | -0.0016 | 0.8461 ± 0.0250 | 0.8554 ± 0.0337 | +0.0093 | 0.9282 ± 0.0086 | 0.9269 ± 0.0143 | -0.0013 |
| fedprox | 0.9853 | 0.9840 | -0.0013 | 0.8499 ± 0.0278 | 0.8554 ± 0.0330 | +0.0055 | 0.9258 ± 0.0090 | 0.9270 ± 0.0144 | +0.0012 |
| fedbyol | 0.9855 | 0.9861 | +0.0006 | 0.7423 ± 0.0286 | 0.7380 ± 0.0274 | -0.0043 | 0.8266 ± 0.0090 | 0.8214 ± 0.0112 | -0.0052 |
| fedu2 | 0.9855 | 0.9853 | -0.0002 | 0.7446 ± 0.0318 | 0.7422 ± 0.0312 | -0.0024 | 0.8222 ± 0.0117 | 0.8273 ± 0.0104 | +0.0051 |
| orchestra | 0.9868 | 0.9857 | -0.0012 | 0.7347 ± 0.0381 | 0.7095 ± 0.0215 | -0.0252 | 0.8291 ± 0.0139 | 0.8253 ± 0.0129 | -0.0038 |
| fedcsl | 0.9831 | 0.9846 | +0.0014 | 0.7072 ± 0.0087 | 0.7495 ± 0.0155 | +0.0423 | 0.8165 ± 0.0051 | 0.8227 ± 0.0061 | +0.0062 |
| scaffold | 0.9867 | 0.9871 | +0.0004 | 0.7604 ± 0.0320 | 0.7577 ± 0.0267 | -0.0027 | 0.8432 ± 0.0142 | 0.8411 ± 0.0143 | -0.0021 |
| fedproto | 0.9862 | 0.9864 | +0.0002 | 0.7499 ± 0.0300 | 0.7470 ± 0.0288 | -0.0029 | 0.8338 ± 0.0132 | 0.8101 ± 0.0096 | -0.0237 |
| moon | 0.9852 | — | — | 0.8349 ± 0.0315 | — | — | 0.9325 ± 0.0125 | — | — |
| fedavg_sup | — | — | — | — | — | — | — | — | — |

## HAR

K=10, rounds=20

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.9400 | 0.9323 | -0.0076 | 0.8022 ± 0.0174 | 0.7815 ± 0.0128 | -0.0207 | 0.8862 ± 0.0141 | 0.8760 ± 0.0145 | -0.0102 |
| fedprox | 0.9357 | 0.9347 | -0.0010 | 0.8079 ± 0.0303 | 0.8327 ± 0.0038 | +0.0248 | 0.8981 ± 0.0094 | 0.8987 ± 0.0019 | +0.0006 |
| fedbyol | 0.9291 | 0.9340 | +0.0049 | 0.7814 ± 0.0171 | 0.7500 ± 0.0774 | -0.0314 | 0.8524 ± 0.0012 | 0.8600 ± 0.0037 | +0.0076 |
| fedu2 | 0.9243 | 0.9230 | -0.0013 | 0.7482 ± 0.0215 | 0.7544 ± 0.0069 | +0.0062 | 0.8398 ± 0.0103 | 0.8447 ± 0.0106 | +0.0049 |
| orchestra | 0.9293 | 0.9304 | +0.0012 | 0.7512 ± 0.0616 | 0.7050 ± 0.1248 | -0.0462 | 0.8419 ± 0.0048 | 0.8553 ± 0.0064 | +0.0134 |
| fedcsl | 0.9390 | 0.9330 | -0.0060 | 0.7758 ± 0.0147 | 0.7240 ± 0.0431 | -0.0518 | 0.8272 ± 0.0210 | 0.8221 ± 0.0121 | -0.0051 |
| scaffold | 0.9404 | — | — | 0.7775 ± 0.0989 | — | — | 0.8869 ± 0.0045 | — | — |
| fedproto | — | — | — | — | — | — | — | — | — |
| moon | — | — | — | — | — | — | — | — | — |
| fedavg_sup | — | — | — | — | — | — | — | — | — |

## SleepEDF

K=10, rounds=20

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.6540 | 0.6393 | -0.0147 | 0.3356 ± 0.0076 | 0.3363 ± 0.0126 | +0.0007 | 0.4332 ± 0.0501 | 0.4115 ± 0.0465 | -0.0217 |
| fedprox | 0.6366 | 0.6405 | +0.0039 | 0.3309 ± 0.0217 | 0.3382 ± 0.0098 | +0.0073 | 0.4347 ± 0.0073 | 0.4420 ± 0.0167 | +0.0073 |
| fedbyol | 0.6434 | 0.6438 | +0.0004 | 0.3139 ± 0.0253 | 0.3090 ± 0.0236 | -0.0049 | 0.4050 ± 0.0152 | 0.4100 ± 0.0229 | +0.0050 |
| fedu2 | 0.6328 | 0.6340 | +0.0011 | 0.3064 ± 0.0176 | 0.3144 ± 0.0246 | +0.0080 | 0.4022 ± 0.0188 | 0.3990 ± 0.0237 | -0.0032 |
| orchestra | 0.6156 | 0.6357 | +0.0201 | 0.2972 ± 0.0291 | 0.3161 ± 0.0298 | +0.0189 | 0.3908 ± 0.0203 | 0.3947 ± 0.0197 | +0.0039 |
| fedcsl | 0.6363 | 0.6327 | -0.0036 | 0.3363 ± 0.0174 | 0.3382 ± 0.0180 | +0.0019 | 0.3807 ± 0.0620 | 0.4143 ± 0.0133 | +0.0336 |
| scaffold | 0.6710 | 0.6693 | -0.0017 | 0.3687 ± 0.0064 | 0.3586 ± 0.0058 | -0.0101 | 0.4572 ± 0.0078 | 0.4613 ± 0.0097 | +0.0041 |
| fedproto | 0.6456 | 0.6452 | -0.0004 | 0.3122 ± 0.0191 | 0.3182 ± 0.0211 | +0.0060 | 0.3765 ± 0.0143 | 0.4022 ± 0.0130 | +0.0257 |
| moon | 0.6735 | — | — | 0.3461 ± 0.0233 | — | — | 0.4530 ± 0.0285 | — | — |
| fedavg_sup | — | — | — | — | — | — | — | — | — |

## Epilepsy

K=10, rounds=20

| Method | Baseline SVM | +ScaleCL SVM | ΔSVM | Baseline FT 1% | +ScaleCL FT 1% | ΔFT 1% | Baseline FT 5% | +ScaleCL FT 5% | ΔFT 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fedavg | 0.8551 | 0.8427 | -0.0123 | 0.3986 ± 0.0470 | 0.4203 ± 0.0414 | +0.0217 | 0.4469 ± 0.0246 | 0.4638 ± 0.0414 | +0.0169 |
| fedprox | 0.8500 | 0.8427 | -0.0072 | 0.4106 ± 0.0362 | 0.4203 ± 0.0414 | +0.0097 | 0.4565 ± 0.0414 | 0.4638 ± 0.0414 | +0.0073 |
| fedbyol | 0.8551 | 0.8573 | +0.0022 | 0.5072 ± 0.0329 | 0.5193 ± 0.0267 | +0.0121 | 0.5797 ± 0.0667 | 0.5797 ± 0.0667 | +0.0000 |
| fedu2 | 0.8623 | 0.8623 | +0.0000 | 0.5121 ± 0.0304 | 0.5121 ± 0.0304 | +0.0000 | 0.5749 ± 0.0581 | 0.5749 ± 0.0581 | +0.0000 |
| orchestra | 0.8601 | 0.8623 | +0.0022 | 0.5145 ± 0.0271 | 0.5121 ± 0.0208 | -0.0024 | 0.5821 ± 0.0584 | 0.5821 ± 0.0633 | +0.0000 |
| fedcsl | 0.8232 | 0.8232 | +0.0000 | 0.4010 ± 0.0376 | 0.4034 ± 0.0304 | +0.0024 | 0.4372 ± 0.0380 | 0.4396 ± 0.0123 | +0.0024 |
| scaffold | 0.8717 | 0.8724 | +0.0007 | 0.5435 ± 0.0271 | 0.5435 ± 0.0271 | +0.0000 | 0.6135 ± 0.0681 | 0.6135 ± 0.0740 | +0.0000 |
| fedproto | 0.8623 | 0.8623 | +0.0000 | 0.5217 ± 0.0205 | 0.5242 ± 0.0171 | +0.0025 | 0.5773 ± 0.0701 | 0.5773 ± 0.0701 | +0.0000 |
| moon | 0.8645 | 0.8660 | +0.0014 | 0.5097 ± 0.0280 | 0.5169 ± 0.0298 | +0.0072 | 0.5700 ± 0.0654 | 0.5749 ± 0.0803 | +0.0049 |
| fedavg_sup | 0.8623 | 0.8623 | +0.0000 | 0.5290 ± 0.0102 | 0.5290 ± 0.0102 | +0.0000 | 0.5990 ± 0.0681 | 0.5990 ± 0.0681 | +0.0000 |

<!-- NEW_DATASET_QUEUE_START -->
## 新数据集长任务（FingerMovements → ArticularyWordRecognition → SelfRegulationSCP2）

- 更新时间：2026-12-17T14:51:04+00:00
- 队列状态：`stopped_optimization` / optimization abandoned; paper SSL supplement running separately
- 完整实时进度：`data/scale_transfer_new_datasets_progress.md`

| Dataset | 状态 | Exp1 | Prune | Best | FT1 | ΔFT1 | FT5 | ΔFT5 | FT100 | ΔFT100 | 优势确认 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| FingerMovements | completed_no_advantage | done | done | `native_scale_only_s2` | 0.5467 | +0.0134 | 0.4800 | +0.0000 | 0.5300 | +0.0300 | not_confirmed |
| ArticularyWordRecognition | completed | done | done | `j_on_w010_t005_short_jw1` | 0.1233 | +0.0033 | 0.4778 | +0.0022 | 0.9789 | +0.0000 | confirmed |
| SelfRegulationSCP2 | optimization_abandoned | done | done | `—` | — | — | — | — | — | — | pending |
<!-- NEW_DATASET_QUEUE_END -->

<!-- PAPER_SUPPLEMENT_START -->
## 新数据集论文补实验（Exp1/Exp2 联邦 SSL）

- 更新时间：2026-12-17T15:05:16+00:00
- 队列 PID：1033049；状态：`running`；阶段：FingerMovements / fedu2 / scale_only
- 本次 SSL 补实验：`4/27`；6 方法总计：`31/54`
- 明细进度：`data/new_dataset_paper_experiments_progress.md`
- 当前训练器：FingerMovements / fedcsl / `scalecl_FingerMovements_fedu2_scale_only_ft15_ft`

| Dataset | Exp1 shapelet | Exp1/Exp2 SSL | 6 方法总计 | Prune |
|---|---:|---:|---:|---:|
| FingerMovements | 9/9 | 4/9 | 13/18 | 6/6 |
| ArticularyWordRecognition | 9/9 | 0/9 | 9/18 | 6/6 |
| SelfRegulationSCP2 | 9/9 | 0/9 | 9/18 | 6/6 |
<!-- PAPER_SUPPLEMENT_END -->
