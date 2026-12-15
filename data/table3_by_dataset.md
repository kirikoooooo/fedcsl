# Table 3 格式：按数据集分表

协议（时间）：$K{=}10$ / $\alpha{=}0.1$ / seed $42$ / workers$=1$ / 6 轮 / 跳过中途 SVM / `active-slot`。  
来源：`data/sax_prune_vs_baselines.json`。  
$\times$ FedAvg 用同数据集 FedAvg 的 train 均值。最快时间行加粗。

**Acc 口径（混协议，读表时注意）：**

| 数据集 | 未剪枝 Acc | 剪枝 Acc |
|---|---|---|
| HAR | Table 1 SVM，$\alpha{=}0.1$（主表） | 20 轮容量研究 last-10 SVM，$K{=}50$（$\rho{=}0.875$ 未测） |
| RacketSports / NATOPS / Epilepsy / UWave | 无同协议 SVM；表中填 **1% 线性头**（`discover_prune`，$K{=}50$，20 轮，$\alpha{=}0.1$） | 同左，仅有 $\rho{=}0.50$ 的 spread；其余 ρ 为 --- |

无数字处写 `---`。

---

## HAR

| Method | Train (s) ↓ | × FedAvg | Acc. |
|---|---:|---:|---:|
| FedAvg | 19.64 | 1.00× | 0.9370 |
| FedProx | 22.52 | 1.15× | 0.9399 |
| FedBYOL | 30.39 | 1.55× | 0.9285 |
| FedU2 | 31.95 | 1.63× | 0.9240 |
| Orchestra | 34.78 | 1.77× | 0.9336 |
| FedCSL (full) | 38.69 | 1.97× | 0.9339 |
| FedCSL, spread ρ=0.25 | 33.62 | 1.71× | 0.9231 |
| FedCSL, spread ρ=0.50 | 28.12 | 1.43× | 0.9163 |
| FedCSL, spread ρ=0.75 | 23.42 | 1.19× | 0.9203 |
| FedCSL, spread ρ=0.875 | **15.29** | 0.78× | --- |

---

## RacketSports

| Method | Train (s) ↓ | × FedAvg | Acc. (1% FT) |
|---|---:|---:|---:|
| FedAvg | **1.31** | 1.00× | --- |
| FedProx | 3.18 | 2.42× | --- |
| FedBYOL | 1.95 | 1.49× | --- |
| FedU2 | 2.05 | 1.57× | --- |
| Orchestra | 2.94 | 2.24× | --- |
| FedCSL (full) | 1.83 | 1.40× | 0.4342 |
| FedCSL, spread ρ=0.25 | 2.14 | 1.63× | --- |
| FedCSL, spread ρ=0.50 | 1.85 | 1.42× | 0.4627 |
| FedCSL, spread ρ=0.75 | 1.46 | 1.11× | --- |
| FedCSL, spread ρ=0.875 | 1.43 | 1.09× | --- |

---

## NATOPS

| Method | Train (s) ↓ | × FedAvg | Acc. (1% FT) |
|---|---:|---:|---:|
| FedAvg | **1.44** | 1.00× | --- |
| FedProx | 4.07 | 2.82× | --- |
| FedBYOL | 2.49 | 1.73× | --- |
| FedU2 | 2.67 | 1.85× | --- |
| Orchestra | 3.55 | 2.46× | --- |
| FedCSL (full) | 2.37 | 1.64× | 0.4259 |
| FedCSL, spread ρ=0.25 | 2.82 | 1.95× | --- |
| FedCSL, spread ρ=0.50 | 2.36 | 1.64× | 0.4407 |
| FedCSL, spread ρ=0.75 | 1.94 | 1.35× | --- |
| FedCSL, spread ρ=0.875 | 1.78 | 1.23× | --- |

---

## Epilepsy

| Method | Train (s) ↓ | × FedAvg | Acc. (1% FT) |
|---|---:|---:|---:|
| FedAvg | **1.34** | 1.00× | --- |
| FedProx | 3.43 | 2.55× | --- |
| FedBYOL | 1.77 | 1.32× | --- |
| FedU2 | 1.93 | 1.43× | --- |
| Orchestra | 2.69 | 2.00× | --- |
| FedCSL (full) | 2.18 | 1.63× | 0.4034 |
| FedCSL, spread ρ=0.25 | 2.35 | 1.75× | --- |
| FedCSL, spread ρ=0.50 | 2.13 | 1.59× | 0.4493 |
| FedCSL, spread ρ=0.75 | 1.74 | 1.30× | --- |
| FedCSL, spread ρ=0.875 | 1.60 | 1.19× | --- |

---

## UWaveGestureLibrary

| Method | Train (s) ↓ | × FedAvg | Acc. (1% FT) |
|---|---:|---:|---:|
| FedAvg | **1.36** | 1.00× | 0.6010 |
| FedProx | 3.46 | 2.54× | --- |
| FedBYOL | 1.77 | 1.30× | --- |
| FedU2 | 1.91 | 1.40× | --- |
| Orchestra | 2.83 | 2.07× | --- |
| FedCSL (full) | 2.28 | 1.67× | 0.6135 |
| FedCSL, spread ρ=0.25 | 2.36 | 1.73× | --- |
| FedCSL, spread ρ=0.50 | 2.04 | 1.49× | 0.6698 |
| FedCSL, spread ρ=0.75 | 1.79 | 1.32× | --- |
| FedCSL, spread ρ=0.875 | 1.67 | 1.22× | --- |

---

## 读表摘要

- **HAR**：唯一具备主表 SVM Acc 的 Table 3；ρ↑ 时间单调下降，ρ=0.875 已快于 FedAvg；ρ∈{0.25,0.75} Acc 相对 matched full 约 −0.5pp 量级。
- **小集**：时间上 FedAvg 始终最快；ρ≥0.75 后 spread 快于 full FedCSL；ρ=0.25 常反而更慢。
- **小集 Acc**：仅 1% FT；ρ=0.50 相对 full 在 RacketSports / Epilepsy / UWave / NATOPS 上均不差或更好，但与时间表不是同一次 run。
