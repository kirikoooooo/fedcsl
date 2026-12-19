# FedCSL Joint/Scale weight search @ 20 rounds

Updated: 2026-12-19T15:48:58+08:00
Protocol: FedCSL `configACF`, 20r, α=0.1, seed=42, K=10; `wd=1e-4 momentum=0.9`; JointCL+ScaleCL, KD/ACF off, `w_sl=0`.
Acc=linear probe 1%/5%/100%（**无 SVM**）。batch=16, workers=2。
Grid: scale_only `w_j=0`, `w_sg∈{0.5,1,2,4}`; joint `w_j∈{0.5,1,2} × w_sg∈{1,2}`。
Default `(w_j=1, w_sg=2)` reused from `compare_fedcsl_fedu2_extra20r`。
Rank: FT 1% then Acc100%。

## SelfRegulationSCP2

| w_j | w_sg | FT 1% | FT 5% | Acc100% (LP) | wall_s | note |
|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 1.0 | 0.5074 | 0.4981 | 0.4907 | 1817.9 | — |
| 0.0 | 0.5 | 0.5019 | 0.4833 | 0.5056 | 1102.3 | — |
| 0.0 | 1.0 | 0.4981 | 0.4815 | 0.5148 | 1436.0 | — |
| 0.0 | 2.0 | 0.4981 | 0.5037 | 0.5093 | 1739.0 | — |
| 0.5 | 2.0 | 0.4907 | 0.4907 | 0.5167 | 1468.7 | — |
| 0.0 | 4.0 | 0.4889 | 0.5093 | 0.5000 | 1531.0 | — |
| 1.0 | 2.0 | 0.4870 | 0.4963 | 0.5074 | 1069.9 | default, reused |
| 1.0 | 1.0 | 0.4778 | 0.4944 | 0.4796 | 969.8 | — |
| 2.0 | 1.0 | — | — | — | — | pending |
| 2.0 | 2.0 | — | — | — | — | pending |

Best by FT1%: `w_j=0.5`, `w_sg=1.0` (FT1%=0.5074, Acc100%=0.4907).

## PhonemeSpectra

| w_j | w_sg | FT 1% | FT 5% | Acc100% (LP) | wall_s | note |
|---:|---:|---:|---:|---:|---:|---|
| 1.0 | 2.0 | 0.0613 | 0.0716 | 0.1922 | 1677.7 | default, reused |
| 0.0 | 0.5 | — | — | — | — | pending |
| 0.0 | 1.0 | — | — | — | — | pending |
| 0.0 | 2.0 | — | — | — | — | pending |
| 0.0 | 4.0 | — | — | — | — | pending |
| 0.5 | 1.0 | — | — | — | — | pending |
| 0.5 | 2.0 | — | — | — | — | pending |
| 1.0 | 1.0 | — | — | — | — | pending |
| 2.0 | 1.0 | — | — | — | — | pending |
| 2.0 | 2.0 | — | — | — | — | pending |

Best by FT1%: `w_j=1.0`, `w_sg=2.0` (FT1%=0.0613, Acc100%=0.1922).

## SpokenArabicDigits

| w_j | w_sg | FT 1% | FT 5% | Acc100% (LP) | wall_s | note |
|---:|---:|---:|---:|---:|---:|---|
| 1.0 | 2.0 | 0.5862 | 0.8098 | 0.9548 | 2954.5 | default, reused |
| 0.0 | 0.5 | — | — | — | — | pending |
| 0.0 | 1.0 | — | — | — | — | pending |
| 0.0 | 2.0 | — | — | — | — | pending |
| 0.0 | 4.0 | — | — | — | — | pending |
| 0.5 | 1.0 | — | — | — | — | pending |
| 0.5 | 2.0 | — | — | — | — | pending |
| 1.0 | 1.0 | — | — | — | — | pending |
| 2.0 | 1.0 | — | — | — | — | pending |
| 2.0 | 2.0 | — | — | — | — | pending |

Best by FT1%: `w_j=1.0`, `w_sg=2.0` (FT1%=0.5862, Acc100%=0.9548).

Acc100% = linear probe only。
