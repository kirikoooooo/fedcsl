# UEA MTS dataset specs

Regenerate: `python scripts/tools/_write_uea_dataset_specs.py`

Source geometry: `Multivariate_ts/<Dataset>/*_{TRAIN,TEST}.ts`.
Acc columns: `setting_master` = α=0.1 20r FT1%；`cmp200` = FedCSL vs FedU2 @200r。

| dataset | C | T | cls | train | test | role | effect_note | table_index |
|---|---:|---:|---:|---:|---:|---|---|---|
| Epilepsy | 3 | 206 | 4 | 137 | 138 | setting_master_8,loss_focus_4 | setting_master(20r): FedAvg1%=0.3816, FedU21%=0.5097, FedCSL1%=0.5024 | FT1% best=Orchestra(0.5121) worst=FedProx(0.3551) gap=0.1570 | 20r: FedCSL FT1% 低于 FedU2（少标签 SSL 更强） | compare_200r: FedU2 FT1%=0.5145/Acc100%=0.7754; FedCSL FT1%=0.5000/Acc100%=0.8792 | 200r: 少标签仍偏 FedU2；看 Acc100% 是否 FedCSL 更强 | 200r: Acc100% FedCSL>FedU2 | loss_merged: FedCSL=0.5024 vs FedAvg=0.4179 (FT1%) | data/setting_master_table_a0.1_20r.md; data/loss_methods_merged.md; data/scalecl_transfer_*.md; data/compare_fedcsl_fedu2_200r.md; data/table3_table5_shared_acc_align.csv |
| LSST | 6 | 36 | 14 | 2459 | 2466 | setting_master_8,loss_focus_4 | setting_master(20r): FedAvg1%=0.2294, FedU21%=0.2443, FedCSL1%=0.2618 | FT1% best=FedCSL(0.2618) worst=FedProx(0.1825) gap=0.0793 | 20r: FedCSL FT1% 高于 FedU2 | compare_200r: FedU2 FT1%=0.1955/Acc100%=0.5400; FedCSL FT1%=/Acc100%= | loss_merged: FedCSL=0.2618 vs FedAvg=0.2432 (FT1%) | data/setting_master_table_a0.1_20r.md; data/loss_methods_merged.md; data/scalecl_transfer_*.md; data/compare_fedcsl_fedu2_200r.md; data/table3_table5_shared_acc_align.csv |
| SelfRegulationSCP1 | 6 | 896 | 2 | 268 | 293 | setting_master_8,loss_focus_4 | setting_master(20r): FedAvg1%=0.5199, FedU21%=0.6166, FedCSL1%=0.5825 | FT1% best=FedU2(0.6166) worst=FedAvg(0.5199) gap=0.0967 | 20r: FedCSL FT1% 低于 FedU2（少标签 SSL 更强） | compare_200r: FedU2 FT1%=0.5950/Acc100%=0.8248; FedCSL FT1%=0.5119/Acc100%=0.7611 | 200r: 少标签仍偏 FedU2；看 Acc100% 是否 FedCSL 更强 | 200r: Acc100% FedCSL<FedU2 | loss_merged: FedCSL=0.5825 vs FedAvg=0.5552 (FT1%) | data/setting_master_table_a0.1_20r.md; data/loss_methods_merged.md; data/scalecl_transfer_*.md; data/compare_fedcsl_fedu2_200r.md; data/table3_table5_shared_acc_align.csv |
| UWaveGestureLibrary | 3 | 315 | 8 | 120 | 320 | setting_master_8,loss_focus_4 | setting_master(20r): FedAvg1%=0.6010, FedU21%=0.6562, FedCSL1%=0.6698 | FT1% best=FedCSL(0.6698) worst=FedAvg(0.6010) gap=0.0688 | 20r: FedCSL FT1% 高于 FedU2 | compare_200r: FedU2 FT1%=0.6625/Acc100%=0.8500; FedCSL FT1%=0.6271/Acc100%=0.8792 | 200r: 少标签仍偏 FedU2；看 Acc100% 是否 FedCSL 更强 | 200r: Acc100% FedCSL>FedU2 | loss_merged: FedCSL=0.6698 vs FedAvg=0.6094 (FT1%) | data/setting_master_table_a0.1_20r.md; data/loss_methods_merged.md; data/scalecl_transfer_*.md; data/compare_fedcsl_fedu2_200r.md; data/table3_table5_shared_acc_align.csv |
| FaceDetection | 144 | 62 | 2 | 5890 | 3524 | setting_master_8 | setting_master(20r): FedAvg1%=0.4987, FedU21%=0.5049, FedCSL1%=0.5104 | FT1% best=FedBYOL(0.5205) worst=FedAvg(0.4987) gap=0.0218 | 20r: FedCSL FT1% 高于 FedU2 | data/setting_master_table_a0.1_20r.md |
| NATOPS | 24 | 51 | 6 | 180 | 180 | setting_master_8 | setting_master(20r): FedAvg1%=0.4241, FedU21%=0.4481, FedCSL1%=0.4259 | FT1% best=FedBYOL(0.4907) worst=FedProx(0.4056) gap=0.0851 | 20r: FedCSL FT1% 低于 FedU2（少标签 SSL 更强） | data/setting_master_table_a0.1_20r.md |
| RacketSports | 6 | 30 | 4 | 151 | 152 | setting_master_8 | setting_master(20r): FedAvg1%=0.4101, FedU21%=0.3575, FedCSL1%=0.4342 | FT1% best=FedCSL(0.4342) worst=FedU2(0.3575) gap=0.0767 | 20r: FedCSL FT1% 高于 FedU2 | data/setting_master_table_a0.1_20r.md |
| ArticularyWordRecognition | 9 | 144 | 25 | 275 | 300 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| AtrialFibrillation | 2 | 640 | 3 | 15 | 15 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| BasicMotions | 6 | 100 | 4 | 40 | 40 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| CharacterTrajectories | 3 | None | 20 | 1422 | 1436 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| Cricket | 6 | 1197 | 12 | 108 | 72 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| DuckDuckGeese | 1345 | 270 | 5 | 50 | 50 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| ERing | 4 | 65 | 6 | 30 | 270 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| EigenWorms | 6 | 17984 | 5 | 128 | 131 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| EthanolConcentration | 3 | 1751 | 4 | 261 | 263 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| FingerMovements | 28 | 50 | 2 | 316 | 100 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| HandMovementDirection | 10 | 400 | 4 | 160 | 74 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| Handwriting | 3 | 152 | 26 | 150 | 850 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| Heartbeat | 61 | 405 | 2 | 204 | 205 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| InsectWingbeat | 200 | None | 10 | 25000 | 25000 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| JapaneseVowels | 12 | None | 9 | 270 | 370 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| Libras | 2 | 45 | 15 | 180 | 180 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| MotorImagery | 64 | 3000 | 2 | 278 | 100 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| PEMS-SF | 963 | 144 | 7 | 267 | 173 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| PenDigits | 2 | 8 | 10 | 7494 | 3498 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| PhonemeSpectra | 11 | 217 | 39 | 3315 | 3353 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| SelfRegulationSCP2 | 7 | 1152 | 2 | 200 | 180 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| SpokenArabicDigits | 13 | None | 10 | 6599 | 2199 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
| StandWalkJump | 4 | 2500 | 3 | 12 | 15 | uea_archive_only | 尚无本仓库主表 Acc；仅规格可用 | Multivariate_ts/<name>/*.ts |
