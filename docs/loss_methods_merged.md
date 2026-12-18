# Merged loss / SSL Acc table

Protocol: K=10, 20r, α=0.1, seed=42（LSST 上 FedAvg+SCALA 转移臂为 K=50，见 `data/scalecl_transfer_LSST.md`）。
**Acc 1%/5%/100% = 线性探针**。FedAvg+SCALA 的 Acc100% 来自 `result/scalecl_transfer/acc100_lp_fedavg/`（FT-only 回填）；缺则 `—`。

Sources:
- FedSSL → `result/fedssl_extra/summary.md`
- FedAvg+SCALA / FedAvg+Joint+SCALA → `data/scalecl_transfer_*.md` + Acc100 LP backfill
- FedCSL full → `result/demo_fed_ms_scl/summary.md`（ext · joint_scale）
- MS-SCL 单损失 → `result/demo_fed_ms_scl/summary.md`（demo）
- MS-SCL 组合 → `result/demo_fed_ms_scl_combos/summary.md`
- 配置差异说明 → `docs/fedcsl_vs_fedavg_scala_config.md`

Regenerate: `python scripts/tools/_write_loss_methods_merged.py`

## UWaveGestureLibrary

| Group | Method | FT 1% | FT 5% | Acc100% | source |
|---|---|---:|---:|---:|---|
| FedSSL | fedsimclr | 0.6562 | 0.6562 | 0.8531 | fedssl_extra |
| FedSSL | fedmoco | 0.6688 | 0.6688 | 0.8542 | fedssl_extra |
| FedSSL | fedsimsiam | 0.6542 | 0.6542 | 0.8510 | fedssl_extra |
| FedSSL | fedu | 0.6542 | 0.6542 | 0.8531 | fedssl_extra |
| FedSSL | fedema | 0.6542 | 0.6542 | 0.8531 | fedssl_extra |
| FedSSL | fedx | 0.6667 | 0.6667 | 0.8552 | fedssl_extra |
| FedSSL | specloss | 0.6531 | 0.6531 | 0.8531 | fedssl_extra |
| FedSSL | fedca | 0.6542 | 0.6542 | 0.8510 | fedssl_extra |
| FedSSL | ldawa | 0.6542 | 0.6542 | 0.8542 | fedssl_extra |
| FedSSL | fedprotocl | 0.6604 | 0.6604 | 0.8500 | fedssl_extra |
| | | | | | |
| FedAvg+SCALA | FedAvg+SCALA | 0.6646 | 0.6646 | 0.8740 | scalecl_transfer + acc100_lp_fedavg |
| FedAvg+SCALA | FedAvg+Joint+SCALA | 0.6552 | 0.6552 | 0.8677 | scalecl_transfer + acc100_lp_fedavg |
| | | | | | |
| FedCSL | FedCSL (joint_scale full) | 0.6698 | 0.6698 | 0.8427 | demo_fed_ms_scl · ext |
| | | | | | |
| MS-SCL single | FedAvg | 0.6094 | 0.6094 | 0.8750 | demo_fed_ms_scl |
| MS-SCL single | +MIRC | 0.6229 | 0.6229 | 0.8781 | demo_fed_ms_scl |
| MS-SCL single | +FPDC | 0.6177 | 0.6177 | 0.8740 | demo_fed_ms_scl |
| MS-SCL single | +MCPC | 0.6313 | 0.6313 | 0.8750 | demo_fed_ms_scl |
| MS-SCL single | +FCSC | 0.6354 | 0.6354 | 0.8896 | demo_fed_ms_scl |
| MS-SCL single | +MSCC | 0.6260 | 0.6260 | 0.8812 | demo_fed_ms_scl |
| | | | | | |
| MS-SCL combo | mirc+mcpc | 0.6219 | 0.6219 | 0.8833 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc | 0.6135 | 0.6135 | 0.8823 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fcsc | 0.6323 | 0.6323 | 0.8667 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc | 0.6281 | 0.6281 | 0.8760 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc+mscc | 0.6365 | 0.6365 | 0.8740 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fpdc | 0.6208 | 0.6208 | 0.8729 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fcsc | 0.6188 | 0.6188 | 0.8823 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mscc | 0.6344 | 0.6344 | 0.8750 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fpdc | 0.6135 | 0.6135 | 0.8865 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fcsc | 0.6135 | 0.6135 | 0.8708 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+mscc | 0.6052 | 0.6052 | 0.8823 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+fcsc | 0.6063 | 0.6063 | 0.8875 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+mscc | 0.6167 | 0.6167 | 0.8854 | demo_fed_ms_scl_combos |
| MS-SCL combo | fcsc+mscc | 0.6177 | 0.6177 | 0.8812 | demo_fed_ms_scl_combos |

## SelfRegulationSCP1

| Group | Method | FT 1% | FT 5% | Acc100% | source |
|---|---|---:|---:|---:|---|
| FedSSL | fedsimclr | 0.5882 | 0.7827 | 0.8203 | fedssl_extra |
| FedSSL | fedmoco | 0.5859 | 0.7827 | 0.8225 | fedssl_extra |
| FedSSL | fedsimsiam | 0.6177 | 0.7816 | 0.7907 | fedssl_extra |
| FedSSL | fedu | 0.5472 | 0.7611 | 0.8089 | fedssl_extra |
| FedSSL | fedema | 0.5791 | 0.7861 | 0.8043 | fedssl_extra |
| FedSSL | fedx | 0.5893 | 0.7577 | 0.8248 | fedssl_extra |
| FedSSL | specloss | 0.6359 | 0.7816 | 0.8180 | fedssl_extra |
| FedSSL | fedca | 0.6121 | 0.7838 | 0.7941 | fedssl_extra |
| FedSSL | ldawa | 0.6007 | 0.7907 | 0.8237 | fedssl_extra |
| FedSSL | fedprotocl | 0.5165 | 0.7588 | 0.8259 | fedssl_extra |
| | | | | | |
| FedAvg+SCALA | FedAvg+SCALA | 0.5427 | 0.7395 | — | scalecl_transfer · Acc100%=LP pending |
| FedAvg+SCALA | FedAvg+Joint+SCALA | 0.5449 | 0.7509 | 0.7759 | scalecl_transfer + acc100_lp_fedavg |
| | | | | | |
| FedCSL | FedCSL (joint_scale full) | 0.5825 | 0.7395 | 0.7861 | demo_fed_ms_scl · ext |
| | | | | | |
| MS-SCL single | FedAvg | 0.5552 | 0.7213 | 0.7986 | demo_fed_ms_scl |
| MS-SCL single | +MIRC | 0.5722 | 0.7531 | 0.7918 | demo_fed_ms_scl |
| MS-SCL single | +FPDC | 0.5051 | 0.7372 | 0.7895 | demo_fed_ms_scl |
| MS-SCL single | +MCPC | 0.5597 | 0.7338 | 0.7907 | demo_fed_ms_scl |
| MS-SCL single | +FCSC | 0.5449 | 0.7509 | 0.7895 | demo_fed_ms_scl |
| MS-SCL single | +MSCC | 0.5324 | 0.7270 | 0.7998 | demo_fed_ms_scl |
| | | | | | |
| MS-SCL combo | mirc+mcpc | 0.5256 | 0.7395 | 0.8089 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc | 0.5358 | 0.7372 | 0.8077 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fcsc | 0.5654 | 0.7235 | 0.7713 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc | 0.5370 | 0.7406 | 0.8032 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc+mscc | 0.5631 | 0.7292 | 0.7656 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fpdc | 0.5427 | 0.7224 | 0.7964 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fcsc | 0.5677 | 0.7235 | 0.7759 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mscc | 0.5620 | 0.7304 | 0.7929 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fpdc | 0.5836 | 0.7395 | 0.7895 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fcsc | 0.5324 | 0.7270 | 0.7770 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+mscc | 0.5597 | 0.7065 | 0.7804 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+fcsc | 0.5609 | 0.7440 | 0.7861 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+mscc | 0.4972 | 0.7031 | 0.7452 | demo_fed_ms_scl_combos |
| MS-SCL combo | fcsc+mscc | 0.5609 | 0.7224 | 0.7918 | demo_fed_ms_scl_combos |

## Epilepsy

| Group | Method | FT 1% | FT 5% | Acc100% | source |
|---|---|---:|---:|---:|---|
| FedSSL | fedsimclr | 0.5121 | 0.5942 | 0.7754 | fedssl_extra |
| FedSSL | fedmoco | 0.5193 | 0.5966 | 0.7826 | fedssl_extra |
| FedSSL | fedsimsiam | 0.5121 | 0.5749 | 0.7705 | fedssl_extra |
| FedSSL | fedu | 0.5097 | 0.5773 | 0.7705 | fedssl_extra |
| FedSSL | fedema | 0.5097 | 0.5773 | 0.7705 | fedssl_extra |
| FedSSL | fedx | 0.5145 | 0.5821 | 0.7729 | fedssl_extra |
| FedSSL | specloss | 0.5193 | 0.5797 | 0.7754 | fedssl_extra |
| FedSSL | fedca | 0.5193 | 0.5821 | 0.7899 | fedssl_extra |
| FedSSL | ldawa | 0.5072 | 0.5749 | 0.7705 | fedssl_extra |
| FedSSL | fedprotocl | 0.5097 | 0.5773 | 0.7729 | fedssl_extra |
| | | | | | |
| FedAvg+SCALA | FedAvg+SCALA | 0.4807 | 0.5169 | 0.8575 | scalecl_transfer + acc100_lp_fedavg |
| FedAvg+SCALA | FedAvg+Joint+SCALA | 0.4855 | 0.5386 | 0.8527 | scalecl_transfer + acc100_lp_fedavg |
| | | | | | |
| FedCSL | FedCSL (joint_scale full) | 0.5024 | 0.5266 | 0.7923 | demo_fed_ms_scl · ext |
| | | | | | |
| MS-SCL single | FedAvg | 0.4179 | 0.4565 | 0.8406 | demo_fed_ms_scl |
| MS-SCL single | +MIRC | 0.4275 | 0.4855 | 0.8551 | demo_fed_ms_scl |
| MS-SCL single | +FPDC | 0.4227 | 0.4734 | 0.8599 | demo_fed_ms_scl |
| MS-SCL single | +MCPC | 0.4444 | 0.4807 | 0.8309 | demo_fed_ms_scl |
| MS-SCL single | +FCSC | 0.4469 | 0.4614 | 0.8382 | demo_fed_ms_scl |
| MS-SCL single | +MSCC | 0.4372 | 0.4783 | 0.8454 | demo_fed_ms_scl |
| | | | | | |
| MS-SCL combo | mirc+mcpc | 0.4227 | 0.4831 | 0.8623 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc | 0.4130 | 0.4734 | 0.8357 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fcsc | 0.4251 | 0.4879 | 0.8575 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc | 0.4348 | 0.4710 | 0.8527 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc+mscc | 0.4227 | 0.4807 | 0.8768 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fpdc | 0.4493 | 0.4928 | 0.8502 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fcsc | 0.4300 | 0.4662 | 0.8502 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mscc | 0.4227 | 0.4855 | 0.8527 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fpdc | 0.4203 | 0.4758 | 0.8575 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fcsc | 0.4082 | 0.4517 | 0.8551 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+mscc | 0.4179 | 0.4589 | 0.8744 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+fcsc | 0.4203 | 0.4686 | 0.8647 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+mscc | 0.4275 | 0.4662 | 0.8454 | demo_fed_ms_scl_combos |
| MS-SCL combo | fcsc+mscc | 0.4372 | 0.4783 | 0.8406 | demo_fed_ms_scl_combos |

## LSST

| Group | Method | FT 1% | FT 5% | Acc100% | source |
|---|---|---:|---:|---:|---|
| FedSSL | fedsimclr | 0.2069 | 0.2910 | 0.5415 | fedssl_extra |
| FedSSL | fedmoco | 0.2106 | 0.2881 | 0.5473 | fedssl_extra |
| FedSSL | fedsimsiam | 0.2033 | 0.2745 | 0.5287 | fedssl_extra |
| FedSSL | fedu | 0.2040 | 0.2695 | 0.5334 | fedssl_extra |
| FedSSL | fedema | 0.2041 | 0.2687 | 0.5331 | fedssl_extra |
| FedSSL | fedx | 0.2107 | 0.2798 | 0.5460 | fedssl_extra |
| FedSSL | specloss | 0.2067 | 0.2744 | 0.5438 | fedssl_extra |
| FedSSL | fedca | 0.2129 | 0.3016 | 0.5461 | fedssl_extra |
| FedSSL | ldawa | 0.2041 | 0.2694 | 0.5345 | fedssl_extra |
| FedSSL | fedprotocl | 0.2049 | 0.2730 | 0.5366 | fedssl_extra |
| | | | | | |
| FedAvg+SCALA | FedAvg+SCALA | 0.2378 | — | 0.5305 | scalecl_transfer + acc100_lp_fedavg |
| FedAvg+SCALA | FedAvg+Joint+SCALA | 0.2390 | — | 0.5337 | scalecl_transfer + acc100_lp_fedavg |
| | | | | | |
| FedCSL | FedCSL (joint_scale full) | 0.2618 | 0.3778 | 0.5424 | demo_fed_ms_scl · ext |
| | | | | | |
| MS-SCL single | FedAvg | 0.2432 | 0.3648 | 0.5331 | demo_fed_ms_scl |
| MS-SCL single | +MIRC | 0.2428 | 0.3654 | 0.5399 | demo_fed_ms_scl |
| MS-SCL single | +FPDC | 0.2510 | 0.3697 | 0.5415 | demo_fed_ms_scl |
| MS-SCL single | +MCPC | 0.2424 | 0.3601 | 0.5358 | demo_fed_ms_scl |
| MS-SCL single | +FCSC | 0.2510 | 0.3659 | 0.5345 | demo_fed_ms_scl |
| MS-SCL single | +MSCC | 0.2422 | 0.3619 | 0.5362 | demo_fed_ms_scl |
| | | | | | |
| MS-SCL combo | mirc+mcpc | 0.2548 | 0.3660 | 0.5381 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc | 0.2453 | 0.3675 | 0.5303 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fcsc | 0.2463 | 0.3631 | 0.5333 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc | 0.2478 | 0.3608 | 0.5415 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mcpc+fpdc+fcsc+mscc | 0.2532 | 0.3723 | 0.5368 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fpdc | 0.2474 | 0.3650 | 0.5383 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+fcsc | 0.2503 | 0.3601 | 0.5369 | demo_fed_ms_scl_combos |
| MS-SCL combo | mirc+mscc | 0.2474 | 0.3574 | 0.5338 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fpdc | 0.2420 | 0.3650 | 0.5280 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+fcsc | 0.2472 | 0.3659 | 0.5257 | demo_fed_ms_scl_combos |
| MS-SCL combo | mcpc+mscc | 0.2516 | 0.3678 | 0.5343 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+fcsc | 0.2475 | 0.3719 | 0.5304 | demo_fed_ms_scl_combos |
| MS-SCL combo | fpdc+mscc | 0.2426 | 0.3625 | 0.5341 | demo_fed_ms_scl_combos |
| MS-SCL combo | fcsc+mscc | 0.2564 | 0.3681 | 0.5307 | demo_fed_ms_scl_combos |

