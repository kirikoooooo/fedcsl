# Baselines + FedCSL @ 20 rounds (extra datasets)

Updated: 2026-12-19T11:17:34+08:00
Protocol: 20r, α=0.1, seed=42, K=10; Acc=linear probe 1%/5%/100%（**无 SVM**）。
对照 FedAvg/FedProx/FedBYOL/FedU2/Orchestra：`wd=0 momentum=0`；FedCSL：`configACF` JointCL+ScaleCL（KD/ACF off），`wd=1e-4 momentum=0.9`。
Datasets: HandMovementDirection / Heartbeat / SelfRegulationSCP2 / PhonemeSpectra / SpokenArabicDigits。

| Dataset | Method | FT 1% | FT 5% | Acc100% (LP) | wall_s |
|---|---|---:|---:|---:|---:|
| HandMovementDirection | fedavg | 0.2703 | 0.2748 | 0.3153 | 58.3 |
| HandMovementDirection | fedprox | 0.2883 | 0.2387 | 0.3153 | 140.4 |
| HandMovementDirection | fedbyol | 0.2883 | 0.3018 | 0.2973 | 99.2 |
| HandMovementDirection | fedu2 | 0.2793 | 0.2838 | 0.2928 | 102.0 |
| HandMovementDirection | orchestra | 0.2703 | 0.2703 | 0.2207 | 130.3 |
| HandMovementDirection | fedcsl | 0.3198 | 0.2793 | 0.3649 | 97.6 |
| | | | | | |
| Heartbeat | fedavg | 0.5089 | 0.5821 | 0.6634 | 1692.8 |
| Heartbeat | fedprox | 0.5008 | 0.5789 | 0.6488 | 3971.1 |
| Heartbeat | fedbyol | 0.4488 | 0.5528 | 0.6211 | 2598.6 |
| Heartbeat | fedu2 | 0.4780 | 0.5317 | 0.5626 | 3010.9 |
| Heartbeat | orchestra | 0.4569 | 0.5463 | 0.5659 | 5475.9 |
| Heartbeat | fedcsl | 0.4862 | 0.5675 | 0.6488 | 1579.3 |
| | | | | | |
| SelfRegulationSCP2 | fedavg | 0.4981 | 0.4889 | 0.5000 | 4048.3 |
| SelfRegulationSCP2 | fedprox | 0.4852 | 0.5037 | 0.4981 | 5253.8 |
| SelfRegulationSCP2 | fedbyol | 0.4870 | 0.4407 | 0.4611 | 3060.3 |
| SelfRegulationSCP2 | fedu2 | 0.4815 | 0.4648 | 0.4963 | 1574.9 |
| SelfRegulationSCP2 | orchestra | 0.4833 | 0.4907 | 0.4852 | 2487.0 |
| SelfRegulationSCP2 | fedcsl | 0.4870 | 0.4963 | 0.5074 | 1069.9 |
| | | | | | |
| PhonemeSpectra | fedavg | 0.0638 | 0.0789 | 0.1944 | 1052.0 |
| PhonemeSpectra | fedprox | 0.0636 | 0.0836 | 0.1891 | 3240.2 |
| PhonemeSpectra | fedbyol | 0.0591 | 0.0617 | 0.1967 | 1520.7 |
| PhonemeSpectra | fedu2 | 0.0666 | 0.0756 | 0.2030 | 1585.4 |
| PhonemeSpectra | orchestra | 0.0616 | 0.0827 | 0.1992 | 1612.2 |
| PhonemeSpectra | fedcsl | 0.0613 | 0.0716 | 0.1922 | 1677.7 |
| | | | | | |
| SpokenArabicDigits | fedavg | 0.5590 | 0.8311 | 0.9591 | 1921.0 |
| SpokenArabicDigits | fedprox | 0.5654 | 0.8037 | 0.9597 | 5786.3 |
| SpokenArabicDigits | fedbyol | 0.6210 | 0.8545 | 0.9456 | 2423.6 |
| SpokenArabicDigits | fedu2 | 0.6165 | 0.8320 | 0.9377 | 2507.8 |
| SpokenArabicDigits | orchestra | 0.6071 | 0.8311 | 0.9275 | 2483.9 |
| SpokenArabicDigits | fedcsl | 0.5862 | 0.8098 | 0.9548 | 2954.5 |
| | | | | | |

Acc100% = linear probe only。
