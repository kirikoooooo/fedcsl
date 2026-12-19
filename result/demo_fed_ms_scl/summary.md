# Demo: FedAvg + Fed-MS-SCL losses vs external baselines

Protocol: K=10, 20r, α=0.1, seed=42; **Acc 1%/5%/100% = linear probe only**.
Isolation: `demo/fed_ms_scl` monkey-patch; formal `train.py` untouched.

External FT1%/5% from `data/table3_table5_shared_acc_align.csv` (+ setting_master gaps).
- **Acc100%**：只填线性探针（`--ft-ratios` 含 `1.0`）。旧 SVM **不再**写入此列。
- 外部 Acc100% 优先 `acc100_lp_status.jsonl`（对齐表同 ckpt FT-only），否则 scalecl `ft100p_mean`；仍缺则 `—`。
- LSST 外部部分源为 K=50；本 demo 为 K=10（见 align CSV note）。

## UWaveGestureLibrary

| Method | FT 1% | FT 5% | Acc100% | source |
|---|---:|---:|---:|---|
| FedAvg | 0.6010 | 0.6010 | 0.8208 | ext |
| FedProx | 0.6083 | 0.6083 | 0.8229 | ext |
| FedBYOL | 0.6542 | 0.6542 | 0.8531 | ext |
| FedU2 | 0.6562 | 0.6562 | 0.8510 | ext |
| Orchestra | 0.6552 | 0.6552 | 0.8479 | ext |
| FedCSL | 0.6698 | 0.6698 | 0.8427 | ext · joint_scale full |
| | | | | |
| FedAvg (demo) | 0.6094 | 0.6094 | 0.8750 | demo |
| +MIRC (demo) | 0.6229 | 0.6229 | 0.8781 | demo |
| +FPDC (demo) | 0.6177 | 0.6177 | 0.8740 | demo |
| +MCPC (demo) | 0.6313 | 0.6313 | 0.8750 | demo |
| +FCSC (demo) | 0.6354 | 0.6354 | 0.8896 | demo |
| +MSCC (demo) | 0.6260 | 0.6260 | 0.8812 | demo |

## SelfRegulationSCP1

| Method | FT 1% | FT 5% | Acc100% | source |
|---|---:|---:|---:|---|
| FedAvg | 0.5199 | 0.7110 | 0.7372 | ext |
| FedProx | 0.5199 | 0.7076 | 0.7611 | ext |
| FedBYOL | 0.5472 | 0.7611 | 0.8089 | ext |
| FedU2 | 0.6166 | 0.7907 | 0.8316 | ext |
| Orchestra | 0.6052 | 0.7702 | 0.8203 | ext |
| FedCSL | 0.5825 | 0.7395 | 0.7861 | ext · joint_scale full |
| | | | | |
| FedAvg (demo) | 0.5552 | 0.7213 | 0.7986 | demo |
| +MIRC (demo) | 0.5722 | 0.7531 | 0.7918 | demo |
| +FPDC (demo) | 0.5051 | 0.7372 | 0.7895 | demo |
| +MCPC (demo) | 0.5597 | 0.7338 | 0.7907 | demo |
| +FCSC (demo) | 0.5449 | 0.7509 | 0.7895 | demo |
| +MSCC (demo) | 0.5324 | 0.7270 | 0.7998 | demo |

## Epilepsy

| Method | FT 1% | FT 5% | Acc100% | source |
|---|---:|---:|---:|---|
| FedAvg | 0.3816 | 0.4130 | 0.7512 | ext |
| FedProx | 0.3551 | 0.4130 | 0.7512 | ext |
| FedBYOL | 0.5097 | 0.5773 | 0.7705 | ext |
| FedU2 | 0.5097 | 0.5749 | 0.7729 | ext |
| Orchestra | 0.5121 | 0.5797 | 0.7729 | ext |
| FedCSL | 0.5024 | 0.5266 | 0.7923 | ext · joint_scale full |
| | | | | |
| FedAvg (demo) | 0.4179 | 0.4565 | 0.8406 | demo |
| +MIRC (demo) | 0.4275 | 0.4855 | 0.8551 | demo |
| +FPDC (demo) | 0.4227 | 0.4734 | 0.8599 | demo |
| +MCPC (demo) | 0.4444 | 0.4807 | 0.8309 | demo |
| +FCSC (demo) | 0.4469 | 0.4614 | 0.8382 | demo |
| +MSCC (demo) | 0.4372 | 0.4783 | 0.8454 | demo |

## LSST

| Method | FT 1% | FT 5% | Acc100% | source |
|---|---:|---:|---:|---|
| FedAvg | 0.2294 | 0.3571 | 0.5318 | ext · ft5 fill |
| FedProx | 0.1825 | 0.2779 | 0.5232 | ext |
| FedBYOL | 0.2015 | 0.2705 | 0.5314 | ext · setting_master |
| FedU2 | 0.2443 | 0.3512 | 0.5330 | ext · setting_master |
| Orchestra | 0.2497 | 0.2728 | 0.5323 | ext · setting_master |
| FedCSL | 0.2618 | 0.3778 | 0.5424 | ext · joint_scale full |
| | | | | |
| FedAvg (demo) | 0.2432 | 0.3648 | 0.5331 | demo |
| +MIRC (demo) | 0.2428 | 0.3654 | 0.5399 | demo |
| +FPDC (demo) | 0.2510 | 0.3697 | 0.5415 | demo |
| +MCPC (demo) | 0.2424 | 0.3601 | 0.5358 | demo |
| +FCSC (demo) | 0.2510 | 0.3659 | 0.5345 | demo |
| +MSCC (demo) | 0.2422 | 0.3619 | 0.5362 | demo |

Acc100% = frozen-encoder linear probe at ratio 1.0. SVM is not used for this column.
