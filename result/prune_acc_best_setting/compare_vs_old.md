# joint_scale prune Acc vs old setting_master（先看，未改文章）

## Setting 差异

| | 旧剪枝 Acc（setting_master） | 本次 best（=scalecl FedCSL `joint_scale`） |
|---|---|---|
| config | `uea30_fedcsl_tuned/*.yml` | `config/configACF.yml` |
| ACF / KD | 开 | 关 |
| JointCL / ScaleCL | 开，但 `w_j=0.5`, `w_sg≈0.02` | 开，`w_j=1.0`, `w_sg=2.0` |
| K / rounds | 10 / 20（LSST Acc 亦常为 K=10） | 10 / 20 全表统一 |

## FT 1%：旧 → 新（同设定下 full vs ρ=0）

| Dataset | old full | old ρ=0 | **new full** | **new ρ=0** | new 最优 ρ |
|---|---:|---:|---:|---:|---|
| UWave | 0.6135 | 0.6281 | **0.6698** | 0.6521 | ρ=0.25 → **0.7010** |
| SCP1 | 0.5916 | 0.5449 | **0.5825** | 0.5643 | ρ=0.75 → **0.6633** |
| Epilepsy | 0.4034 | 0.4203 | **0.5024** | **0.5024** | ρ=0.875 → **0.5338** |
| LSST | 0.2330 | 0.1934 | 0.2618 | **0.2651** | ρ=0.75 → **0.2882** |

## 读结论（给改表前）

1. 文章里 full 普遍 > ρ=0，很大一块是 **Acc 来源不一致**：full 用了 joint_scale 最优臂，ρ 曲线仍是旧 tuned+ACF/KD。
2. **同一 best setting 下**：full 与 ρ=0 **基本持平**（Epilepsy 完全相同；UWave/SCP1 full 略高 ~0.02；LSST ρ=0 略高）。
3. 中等剪枝（ρ=0.25–0.75）在 UWave / SCP1 / LSST 上 **经常超过 full**，叙事上更干净：剪枝不伤精度、甚至可涨点。
4. 未改 tex/PDF；完整表见 `summary.md`。
