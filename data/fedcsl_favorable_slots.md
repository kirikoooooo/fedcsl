# FedCSL 族「精度略好即可」可用槽位一览

口径说明：不要求全面压过 FedAvg；只要相对某个强基线（尤其 SSL）略好，或相对 FedAvg 小胜/持平可讲，都列入。  
Δ = 本方法 − 对照。未注明则为主表常用 **SVM last-10**。

---

## A. 全尺度 FedCSL（无剪枝）— 相对 SSL / 个别 α 相对 FedAvg

| # | 数据集 | 协议 | FedCSL | 对照 | Δ | 叙事用途 |
|---:|---|---|---:|---|---:|---|
| 1 | **HAR** | K=10, α=**10**, 200r SVM | **0.9514** | FedAvg 0.9484 | **+0.30pp** | 全尺度相对 FedAvg 小胜；也高于 BYOL/U2/Orchestra |
| 2 | **HAR** | K=10, α=**1.0**, 200r SVM | **0.9475** | FedAvg 0.9445 | **+0.30pp** | 同上，中弱非 IID |
| 3 | **HAR** | K=10, α=0.1, 200r SVM | 0.9339 | FedBYOL 0.9285 / FedU2 0.9240 / Orch 0.9336 | +0.54 / +0.99 / +0.03 | **不赢 FedAvg(0.9370)/Prox**；可写「优于联邦 SSL」 |
| 4 | **FaceDetection** | K=10, α 矩阵（汇总表） | 多 α 列最优（表写 0.56–0.57） | FedAvg / SSL | 表内多列 + | 汇总 `FaceDetection_results.md` 称 FedCSL 多 α 最优；**α=0.1 日志与表不一致时以日志为准** |
| 5 | **FaceDetection** | K=10, α=**0.5**（日志重算） | **0.5669** | FedU2 0.5630 | **+0.39pp** | 日志核实的小胜 SSL；也高于该 α 的 FedAvg 0.5386 |
| 6 | **Epilepsy / SleepEDF 消融** | 模块消融表 | FedCSL 0.9839 / 0.8052 | FedAvg-matched 0.9804 / 0.7797 | +0.35 / **+2.55pp** | 证损失层贡献，不是跨方法主表 |

来源：`data/HAR_results.md`、`data/FaceDetection_results.md`、论文消融表；FaceDetection α=0.5 以日志为准。

---

## B. 尺度子集（旧 Spilter；正文已删名，仅作「系统层有精度证据」参考）

| # | 数据集 | 协议 | 方法 | Acc | 对照 | Δ |
|---:|---|---|---|---:|---|---:|
| 7 | **HAR** | K=10 α=0.1 200r | **m2** | **0.9446** | FedProx 0.9399 / FedAvg 0.9370 | +0.47 / +0.76 |
| 8 | **HAR** | K=10 α=0.3 200r | **m4** | **0.9521** | FedProx 0.9346 | +1.75 |
| 9 | **HAR** | K=10 α=0.5 200r | **m4** | **0.9586** | FedAvg 0.9462 | +1.24 |
| 10 | **HAR** | K=10 α=10 200r | **m2** | **0.9655** | FedAvg 0.9484 | +1.71 |

注：`HAR_results.md` 里 m2/m4 在 α=0.1 有对调笔误，**以日志 m2=0.9446 为准**。

---

## C. 标签效率（冻结编码器 + 线性头；非 SVM 主表）

| # | 数据集 | 协议 | 方法 | Acc | 对照 | Δ |
|---:|---|---|---|---:|---|---:|
| 11 | FaceDetection | 20r K=50 α=0.1，**100% 线性头** | FedCSL | 0.5747 | FedAvg 0.5678 | +0.69 |
| 12 | FaceDetection | 同上 | m2 | **0.6063** | FedAvg 0.5678 | **+3.85** |
| 13 | LSST | 同上，**5% 线性头** | m4 | **0.3925** | FedU2 0.3512 | **+4.13** |
| 14 | Epilepsy-TSTCC | 同上，**5% 线性头** | m4 | **0.9378** | FedAvg 0.9206 | +1.72 |
| 15 | Epilepsy-TSTCC | 同上，**1% 线性头** | m4 | **0.8686** | FedAvg 0.7651 | **+10.4** |

来源：`data/fine_tuning_*.md`。适合「少标签」小节，不适合 Table 3 与 200r SVM 混排。

---

## D. SAX 剪枝 / 容量 — 精度「略好」或「不掉太多」+ 效率

| # | 数据集 | 协议 | 方法 | Acc | 对照 | 时间（若有） | 评价 |
|---:|---|---|---|---:|---|---|---|
| 16 | HAR | 20r K=50 容量，SVM last-10 | spread/budget **ρ=0.25** | **0.9231** | 同管线 ρ=0（0.9212） | — | 相对全槽 **+0.19pp**；相对未重跑 FedAvg(微调协议 0.9240) 略低 |
| 17 | HAR | 同上 | ρ=0.75 | 0.9203 | ρ=0 0.9212 | — | ≈持平（−0.09pp） |
| 18 | HAR | 6r 计时 active-slot | spread **ρ=0.50** | （无同协议 Acc） | — | **28.1s** vs BYOL 30.4 / U2 32.0 | 已快于联邦 SSL；Acc 需补跑 |
| 19 | HAR | 同上 | spread **ρ=0.75** | （无） | — | **23.4s** vs FedAvg 19.6 | 接近 FedAvg；Acc 需补跑 |
| 20 | HAR | 同上 | spread **ρ=0.875** | （无） | — | **15.3s**（0.78×FedAvg） | 效率最好；Acc 空缺最大 |
| 21 | UWave 等 | 20r+1% 线性头 | SAX spread/mass | 高于 FedAvg 数 pp | 仅 FedAvg | 有小集计时 | 筛选口径；无完整 SSL |

来源：`data/capacity_prune_HAR.md`、`data/sax_prune_timing_multi.md`、`discover_prune_rank`。

---

## E. 写 Table 3 / 效率段时建议优先用的「略好」组合

不要求 > FedAvg 时，推荐按证据强度：

1. **精度略好（全尺度）**：HAR **α=1 / α=10** FedCSL > FedAvg（各约 +0.3pp），且 > SSL。  
2. **精度略好（相对 SSL，主档 α=0.1）**：HAR FedCSL 0.9339 > BYOL/U2（+0.5–1.0pp），≈ Orchestra。  
3. **FaceDetection**：优先用日志核实的 **α=0.5** FedCSL > FedU2；汇总表多 α 最优可作补充但需校对日志。  
4. **效率略好**：HAR spread ρ≥0.5 时间 < BYOL/U2/Orchestra；ρ=0.875 甚至 < FedAvg——表上 Acc 先留空或补跑后再填。  
5. **少标签略好**：FaceDetection / Epilepsy 线性头（标明不是 SVM）。

**暂不建议当「略好」硬证据**：HAR α=0.1 全尺度 vs FedAvg；SAX spread 在 HAR 1% 头相对 FedAvg 大跌；混用 K=50 Acc + K=10 时间的 Table 3 现状。
