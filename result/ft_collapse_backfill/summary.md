# FT collapse backfill (new quota sampling, isolated — not merged into paper tables)

Updated: 2026-12-20T17:18:16+08:00
旧采样: 1% 与 5% 每类取数塌缩 -> FT1==FT5（同种子）。
新采样: 塌缩检测 + 总量配额（quota 模式）。本目录仅存修正值，未写入任何表格。

| Dataset | Method | old FT1=FT5 | new FT 1% | new FT 5% | Acc100% | wall_s | status | ckpt |
|---|---|---:|---:|---:|---:|---:|---|---|
| UWaveGestureLibrary | fedcsl_full | 0.6698 | 0.2354 | 0.5375 | 0.8427 | 7.6 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-12prune_best_UWaveGestureLibrary_fedcsl_full_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r00 | 0.6521 | 0.2354 | 0.5292 | 0.8312 | 7.4 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-13prune_best_UWaveGestureLibrary_sax_spread_r00_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r25 | 0.7010 | 0.2031 | 0.5490 | 0.8438 | 7.5 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-13prune_best_UWaveGestureLibrary_sax_spread_r25_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r50 | 0.6937 | 0.2271 | 0.5479 | 0.8469 | 7.5 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-13prune_best_UWaveGestureLibrary_sax_spread_r50_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r75 | 0.6823 | 0.2125 | 0.5667 | 0.8656 | 7.6 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-13prune_best_UWaveGestureLibrary_sax_spread_r75_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r875 | 0.5625 | 0.2146 | 0.5698 | 0.8542 | 7.5 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-13prune_best_UWaveGestureLibrary_sax_spread_r875_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_joint_r50 | 0.6875 | 0.2417 | 0.5833 | 0.8479 | 7.6 | ok | checkpoint/UWaveGestureLibrary/2026-12-19-20decode_best_UWaveGestureLibrary_sax_joint_r50_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_mass75_r50 | 0.6771 | 0.1854 | 0.5469 | 0.8521 | 7.6 | ok | checkpoint/UWaveGestureLibrary/2026-12-19-20decode_best_UWaveGestureLibrary_sax_mass75_r50_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | magnitude | 0.6448 | 0.2323 | 0.5698 | 0.8396 | 7.6 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-17scap_alloc_UWaveGestureLibrary_magnitude_r50_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | magnitude | 0.5917 | 0.2760 | 0.6167 | 0.8552 | 8.1 | ok | checkpoint/UWaveGestureLibrary/2026-12-20-00scap_alloc_UWaveGestureLibrary_magnitude_r75_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | random | 0.6896 | 0.2771 | 0.5990 | 0.8635 | 7.5 | ok | checkpoint/UWaveGestureLibrary/2026-12-20-00scap_alloc_UWaveGestureLibrary_random_r75_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread | 0.6990 | 0.2240 | 0.5635 | 0.8396 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-17-17scap_alloc_UWaveGestureLibrary_sax_spread_r50_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | fedbyol | 0.6542 | 0.2406 | 0.5781 | 0.8531 | 8.2 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_fedbyol_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | fedprox | 0.6094 | 0.2302 | 0.5000 | 0.8281 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-14-20fill20_acc_UWaveGestureLibrary_fedprox_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | fedu2 | 0.6562 | 0.2354 | 0.5823 | 0.8510 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_fedu2_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | orchestra | 0.6552 | 0.2323 | 0.5750 | 0.8479 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_orchestra_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r00 | 0.6281 | 0.2458 | 0.5208 | 0.8302 | 7.9 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_sax_spread_r00_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r25 | 0.6760 | 0.2479 | 0.5635 | 0.8531 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_sax_spread_r25_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r75 | 0.7021 | 0.2188 | 0.5917 | 0.8771 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-14-20fill20_acc_UWaveGestureLibrary_sax_spread_r75_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | sax_spread_r875 | 0.6646 | 0.2125 | 0.5771 | 0.8542 | 7.5 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-08fill_ft_UWaveGestureLibrary_sax_spread_r875_k10_UWaveGestureLibrary_model_final_round.pt |
| UWaveGestureLibrary | fedavg | 0.6010 | 0.2240 | 0.4938 | 0.8344 | 7.7 | ok | checkpoint/UWaveGestureLibrary/2026-12-15-13fill_ft5gap_UWaveGestureLibrary_fedavg_UWaveGestureLibrary_model_final_round.pt |
