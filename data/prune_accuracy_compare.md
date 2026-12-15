# 剪枝后精度对照

## 1. Discover-prune（有精度；主表）

- 协议：K=50，α=0.1，20 轮，冻结 encoder，**1% 线性头**（3 seeds）。
- 来源：`result/discover_prune_rank/status.jsonl`。
- 剪枝臂：`sax_spread_r50` / `sax_joint_r50` / `sax_mass75_r50`。
- Δ = 剪枝 − `fedcsl_full`。

| dataset | fedavg | fedcsl_full | spread_r50 | joint_r50 | mass75_r50 | best prune | Δbest | Δspread |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| StandWalkJump | --- | 0.4444 | 0.5556 | 0.4444 | 0.4222 | sax_spread_r50 | 0.1112 | 0.1112 |
| Epilepsy | --- | 0.4034 | 0.4493 | 0.4565 | 0.4710 | sax_mass75_r50 | 0.0676 | 0.0459 |
| SelfRegulationSCP1 | 0.5233 | 0.5916 | 0.6451 | 0.6507 | 0.6496 | sax_joint_r50 | 0.0591 | 0.0535 |
| UWaveGestureLibrary | 0.6010 | 0.6135 | 0.6698 | 0.6500 | 0.6292 | sax_spread_r50 | 0.0563 | 0.0563 |
| RacketSports | --- | 0.4342 | 0.4627 | 0.4123 | 0.4737 | sax_mass75_r50 | 0.0395 | 0.0285 |
| NATOPS | --- | 0.4259 | 0.4407 | 0.4389 | 0.4222 | sax_spread_r50 | 0.0148 | 0.0148 |
| HandMovementDirection | --- | 0.3423 | 0.2793 | 0.2748 | 0.3468 | sax_mass75_r50 | 0.0045 | -0.0630 |
| FaceDetection | 0.4972 | 0.5058 | 0.5045 | 0.5027 | 0.5083 | sax_mass75_r50 | 0.0025 | -0.0013 |
| LSST | 0.1895 | 0.1923 | 0.1786 | 0.1705 | 0.1863 | sax_mass75_r50 | -0.0060 | -0.0137 |
| HAR | 0.7557 | 0.7593 | 0.6842 | 0.6670 | 0.6953 | sax_mass75_r50 | -0.0640 | -0.0751 |
| Heartbeat | 0.4846 | 0.5057 | --- | --- | --- | --- | --- | --- |

相对 full，至少一种 SAX 剪枝更好：**8/10**。

### 剪枝精度相对 full 最好

1. **StandWalkJump**：sax_spread_r50=0.5556，full=0.4444，Δ=+0.1112
2. **Epilepsy**：sax_mass75_r50=0.4710，full=0.4034，Δ=+0.0676
3. **SelfRegulationSCP1**：sax_joint_r50=0.6507，full=0.5916，Δ=+0.0591
4. **UWaveGestureLibrary**：sax_spread_r50=0.6698，full=0.6135，Δ=+0.0563
5. **RacketSports**：sax_mass75_r50=0.4737，full=0.4342，Δ=+0.0395
6. **NATOPS**：sax_spread_r50=0.4407，full=0.4259，Δ=+0.0148
7. **HandMovementDirection**：sax_mass75_r50=0.3468，full=0.3423，Δ=+0.0045
8. **FaceDetection**：sax_mass75_r50=0.5083，full=0.5058，Δ=+0.0025

## 2. HAR 容量研究 last-10 SVM（K=50，α=0.1，20 轮）

论文 Table 3 所用；matched full-slot ≈ 0.9212。

| variant | Acc | vs full |
|---|---:|---:|
| spread ρ=0.25 | 0.9231 | +0.0019 |
| spread ρ=0.50 | 0.9163 | -0.0049 |
| spread ρ=0.75 | 0.9203 | -0.0009 |
| spread ρ=0.875 | --- | --- |

## 3. 没有 / 不要混用的数据

- `sax_prune_timing_*`：**只有时间，无 Acc**（6 轮、跳过 SVM）。
- 近一周 zip 的 `phase_n_capacity_sweep`：随机 shapelet + head-only，**不是** SAX 槽位剪枝精度。
- 多 ρ（0.25/0.75/0.875）的跨数据集 1% FT：目前几乎没有；筛选用的是 ρ≈0.5 三解码器。
