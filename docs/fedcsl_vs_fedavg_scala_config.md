# FedAvg+SCALA vs FedCSL：计算流差异（不是只差开关名）

对照对象（当前主实验 CLI 习惯：`--disable-acf --disable-joint-kd --disable-scale-kd`，`w_sg=2`）：

| 简称 | 入口 | `--algo` | ScaleCL | JointCL |
|------|------|----------|---------|---------|
| **FedAvg+SCALA** | `configAVG_FT20.yml` | `fedavg` | 开 `w_sg=2` | **关** |
| **FedAvg+Joint+SCALA** | 同左 | `fedavg` | 开 `w_sg=2` | 开 `w_j=1` |
| **FedCSL full** | `configACF.yml` | `fedcsl` | 开 `w_sg=2` | 开 `w_j=1` |

代码入口：本地一步都在 `train.py` 的 `LearningShapelets.fit` / 对比学习分支；联邦外壳在 `FedCSL_All.py`。

---

## 1. 每个 client、每个 batch 的计算流（同构部分）

三条线**共用**下面这段（`algo` 不影响）：

```
x → 两路增强 x_q, x_k
  → student 前向 q,k（全尺度拼接特征）
  → L_base = local_InfoNCE(q,k) · γ · base_weight
  → 按尺度切 qi,ki
  → L_structure = l3 · (CCA + l4 · SDL)   # 始终加，不看 algo
```

也就是说：**本地 base 对比 + 多尺度结构正则，FedAvg 底座和 FedCSL 底座是同一条路**。

---

## 2. 真正分叉点 A：要不要「全局教师」前向 + Joint / Scale

```
若 UseJointCL 或 UseScaleCL 打开 且 Global_Model 非空（通常 round≥1）：
  → teacher 前向 q_g, k_g
  → [UseJointCL] L_joint = InfoNCE(q_g, k)          # 全特征维
  → [UseScaleCL] L_scale = Σ_r InfoNCE(q_g^{(r)}, k^{(r)}) · w_r
  → loss += L_scale · ζ · 0.1 · w_sg
  → loss += L_joint · γ · 0.5 · w_j
```

| | 教师前向 | L_scale (SCALA) | L_joint |
|---|---|---|---|
| FedAvg+SCALA | 有 | **有** | **无**（`w_j=0`，不进图） |
| FedAvg+Joint+SCALA | 有 | **有** | **有** |
| FedCSL full | 有 | **有** | **有** |

因此：

- **FedAvg+SCALA vs FedCSL**：少了一整块 **JointCL**（全局↔本地全维 InfoNCE）。
- **FedAvg+Joint+SCALA vs FedCSL**：在「损失项集合」上已经对齐到 Joint+Scale；差别主要不在「多了哪种 loss 名字」。

`UseACF` 关掉时，尺度权重 `w_r≡1`（等权）；打开才会用 ACF+STFT `period_score` 改 `precisions`。主实验两边都关。

---

## 3. 真正分叉点 B：`algo=fedcsl` 外壳在每轮开始多做的事

`FedCSL_All.py`：

```text
if algo ∈ {fedcsl, spilter, ...} and 不是 capacity_csv:
    用 period_score / 特征能量 预计算每个 client 的尺度分
    （并可能做 top-m / knapsack 规划 → Selected_Scales）
```

- **`algo=fedavg`**：整段 **跳过**。
- **`algo=fedcsl` 且非 spilter**：会算 `Cached_Scale_Scores`，但  
  - `_uses_selected_scale_algo()` 仅对 **spilter** 为真 → **不会**走「只训选中尺度」的短路径；  
  - `Cached_Scale_Scores` **只在 `UseACF=true` 时**进入损失加权。  
  → 主实验 `--disable-acf` 时：这段预计算 **基本不改梯度**，只多耗时。

若以后开 **spilter/SCAP 选尺度**，FedCSL 才会改成「只对选中尺度做前向/损失」，那才是另一条计算图；当前表里的 FedCSL full **不是**这条。

---

## 4. 真正分叉点 C：优化器超参（`wd` / `momentum` 协议）

两边都是 `SGD(lr, weight_decay=wd, momentum)`。代码缺省 `wd=1e-4`、`momentum=0.9`——对照必须**显式写 0**。

| | `configAVG_FT20` (FedAvg+* 对照) | `configACF` (本文 FedCSL) |
|---|---|---|
| `wd` | **0** | **1e-4** |
| `momentum` | **0** | **0.9** |

**硬规则**（`ai阅读必读.MD`）：对照 **禁止** 非零训练 `wd` / `momentum`；仅本文方法可用。主对照 yml 已对齐；`result/` 旧拷贝仍可能违规。

---

## 5. 一张对照图（本地一步）

```
                    ┌─ L_base (local InfoNCE) ──────────── 三者都有
x → aug → encoder ─┼─ L_structure (CCA+SDL) ───────────── 三者都有
                    ├─ L_scale / SCALA (teacher↔local/尺度) ┐
                    │     FedAvg+SCALA ✓                   │
                    │     FedAvg+Joint+SCALA ✓             ├─ 有教师时
                    │     FedCSL ✓                         ┘
                    └─ L_joint (teacher↔local/全维)
                          FedAvg+SCALA ✗
                          FedAvg+Joint+SCALA ✓
                          FedCSL ✓

外环：FedCSL 每轮可预计算尺度分（ACF 关则通常不影响 loss）
优化：FedCSL wd=1e-4 + momentum=0.9；对照线 wd=0 + momentum=0
```

---

## 6. 怎么读表上的「FedCSL 更强」

1. 相对 **FedAvg+SCALA**：强一截很正常——**少了 JointCL**，不是「SCALA 不如 FedCSL」。
2. 相对 **FedAvg+Joint+SCALA**：损失项已对齐；按协议对照 `wd=0`、本文 `wd=1e-4`，Acc 差含 **有意的优化器差**，不是「FedCSL 多了一种神秘算子」。
3. 要公平比 SCALA 本身：固定同一 `algo`+同一 `yml`，只扫 `w_j/w_sg`（`scripts/run_scala_weight_search.py`）。

脚本对应关系：

- FedAvg±SCALA：`scripts/run_scalecl_transfer.py` → `CFG[fedavg]=configAVG_FT20.yml` + `_arm_flags`
- FedCSL full：`scripts/run_prune_acc_best_setting.py` → `configACF.yml` + joint_scale flags
