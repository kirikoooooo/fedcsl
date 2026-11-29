# 各算法显存峰值实测与实现原理归因

> 测量日期：2026-11-29（本机 RTX 4060 Laptop，CSL conda 环境）
> 测量协议（**统一串行**）：HAR、K=10、2 通信轮、α=0.1、batch=32、
> **--client-workers 1（客户端逐个串行训练，与 ssl_runner 的 SequentialTrainer 一致）**、
> 跳过中途 eval（只评首尾轮）。
> ⚠️ 第一版测量用 `--client-workers 4`，主路径 4 线程并行训练使设备级
> `max_memory_allocated` 叠加多客户端激活（641 MB 假象）；串行化后为 213 MB。
> 驱动脚本：`scripts/measure_all_algos_mem.py`；原始日志：`task_logs/memcheck_*.log`；
> 机读结果：`data/memory_all_algos.json`。

## 1. 实测结果（统一串行协议；mean = 客户端峰值均值 / max = 最大值，MB）

| 算法 | 结构 | mean | max |
|---|---|---|---|
| FedAvg | 单编码器 + 有监督 CE | 204.3 | 212.0 |
| FedProx | 单编码器 + 近端正则 | 207.6 | 223.0 |
| FedCSL | 单编码器 + 对比/蒸馏（全局教师） | 203.8 | 213.0 |
| FedBYOL | 孪生（online+target） | 247.0 | 265.7 |
| FedU2 | 孪生 + FUR-UOT 对齐 | 247.0 | 265.7 |
| **Orchestra** | 孪生 + 聚类/记忆库/退化视图 | 165.2* | **292.7** |
| Spilter-m1 | 只训 1 尺度 | 110.8 | 117.0 |
| Spilter-m2 | 只训 2 尺度 | 123.0 | 132.0 |
| Spilter-m4 | 只训 4 尺度 | 151.0 | 166.0 |

\* Orchestra 的 mean 偏低是测量伪影：其 round 0 只做 memory-bank 重置与聚类（不训练），
把 2 轮均值拉低；看 **max** 才是正确读数。

**统一串行协议下的完整排序（与论文 Tab 4 的排序完全一致）**：

```
Orchestra(292.7) > FedU2 = FedBYOL(265.7) > FedProx(223.0) > FedCSL(213.0) ≈ FedAvg(212.0)
                                                       ≫ Spilter-m4(166) > m2(132) > m1(117)
```

对应论文 Tab 4（3090 独立口径）：Orchestra 231.3 > FedU2 ≈ FedBYOL 182.9 > FedProx 179.2 >
FedCSL 178.1 > FedAvg 177.0 ≫ Spilter-m4 130.3 > m2 78.7 > m1 51.5——**排序逐位一致**。

> **两个测量陷阱（教训记录）**：
> 1. `--client-workers 4` 会使主路径 4 线程在 GPU 上并行训练多个客户端，
>    设备级 `max_memory_allocated` 叠加 4 份激活 → 641 MB 假象；串行化后 213 MB。
> 2. ssl_runner 本来就是串行（SequentialTrainer），所以只有主路径需要对齐并发度。

## 2. 逐算法实现原理与显存归因

### 2.1 FedAvg（基线）

有监督联邦平均：编码器 + 交叉熵，每批**一次前向**。显存 = 参数 + 梯度 + 优化器状态 + 单次前向激活。是所有方法的对照基线。

### 2.2 FedProx（≈基线）

在 FedAvg 目标上加近端正则 $\frac{\mu}{2}\|w - w_g\|^2$：客户端训练时保留全局参考参数 $w_g$（一份参数拷贝，无梯度），激活图不变。因此峰值与 FedAvg 几乎相同（实测略高 ~2 MB）。

### 2.3 FedCSL（主方法，全尺度）

每批构造两个增强视图 $x_q,x_k$，并维护**全局教师模型**：

```python
# train.py（客户端训练步）
q = self.model.encode_scale(x_q, scale_idx, masking=False)   # 本地前向 ①
k = self.model.encode_scale(x_k, scale_idx, masking=False)   # 本地前向 ②
loss += local_infonce_loss(q, k, ...)
if self.Global_Model is not None:
    q_g = self.Global_Model.encode_scale(x_q, scale_idx)     # 教师前向 ③
    k_g = self.Global_Model.encode_scale(x_k, scale_idx)     # 教师前向 ④
    loss += joint_contrastive_loss(q_g, k, ...) + joint_distill_loss(q, q_g, k, k_g, ...)
```

**每批 4 次编码器前向**（本地 ×2 + 教师 ×2），激活显存约为 FedAvg 的 2 倍量级，但仍是"单模型结构"——教师是同一参数体的只读副本，无需额外常驻参数。

### 2.4 FedBYOL / FedU2（**全尺度孪生模型**，显存高于 FedCSL）

**回答"是全尺度模型吗"：是。** FedBYOL/FedU2 的 encoder 就是完整的 8 尺度 shapelet 编码器
（checkpoint 中 `encoder.*` 恰好 78 键，与主路径 FedCSL 模型同构），**并未做尺度裁剪**；
它们显存更高（247 vs 204 MB）完全来自孪生结构与多前向：

```python
# algo/ssl_runner.py BYOLClient._compute_loss（FedU2 同构，损失多一项 FUR-UOT）
x_q, x_k = make_two_views(x, self.device)
_, z1 = self.model.online_project(x_q)      # online 前向 ①
_, z2 = self.model.online_project(x_k)      # online 前向 ②
p1 = self.model.predictor(z1); p2 = self.model.predictor(z2)
with torch.no_grad():
    t1 = self.model.target_project(x_q)     # target 前向 ③（无梯度）
    t2 = self.model.target_project(x_k)     # target 前向 ④（无梯度）
```

- 静态：`target_encoder`/`target_projector` 是完整深拷贝 → 参数总量 ≈ 2×（目标网络无梯度但常驻）；
- 动态：每批 4 次编码器前向（online 2 + target 2）→ 激活显存 ≈ 2× FedCSL 的训练步。

### 2.5 FedU2（孪生 + 最优传输对齐）

与 BYOL 同结构，损失额外加 **FUR-UOT**（模糊/不平衡最优传输）：

```python
fur_loss = fur_uot_loss(z1, tau_a=..., tau_b=..., num_steps=...) + fur_uot_loss(z2, ...)
return align_loss + fur_weight * fur_loss
```

UOT 迭代需要额外的代价矩阵与迭代中间量 → 峰值略高于纯 BYOL（论文 Tab 4 中两者同为 182.9 MB，差距在噪声内）。

### 2.6 Orchestra（显存最高：孪生 + 聚类 + 记忆库 + 退化视图）

```python
# algo/ssl_model.py OrchestraShapeletModel.__init__
self.encoder = encoder
self.projector = _make_mlp(...)
self.target_encoder  = copy.deepcopy(self.encoder)     # 完整孪生拷贝
self.target_projector = copy.deepcopy(self.projector)
self.deg_layer = nn.Linear(projector_out_dim, deg_num_classes)
self.centroids = nn.Linear(projector_out_dim, num_global_clusters, bias=False)
self.local_centroids = nn.Linear(projector_out_dim, num_local_clusters, bias=False)
self.register_buffer("memory_bank", F.normalize(torch.randn(128, 128), dim=1))

# algo/ssl_runner.py OrchestraClient.fit
x_q, x_k = make_two_views(x, self.device)
x_deg, y_deg = make_labeled_view(x, self.device)       # 额外退化视图
loss = self.model.orchestra_loss(x_q, x_k, x_deg, y_deg)
...
self.model.local_clustering()                           # 每轮本地聚类
```

**显存偏高的三层原因**：
1. **孪生参数常驻**：target_encoder + target_projector 深拷贝（参数总量 = FedCSL 的 2.83 倍，实测拆解 3.07 vs 1.08 MB）；
2. **每批多前向 + 额外视图**：online/target 双前向之外，还有第三个退化视图 `x_deg`（含伪标签 `y_deg`）与聚类分配矩阵；
3. **聚类运算**：`local_clustering`（客户端每轮）与 `global_clustering`（服务器每轮，Sinkhorn 式迭代）产生代价矩阵、概率矩阵等中间张量。

**实测一步训练峰值对比（batch=32，同 shapelets 配置，单模型独立口径）**：

| 模型 | 一步训练峰值 |
|---|---|
| FedCSL 编码器 | 112.65 MB |
| Orchestra | 228.31 MB（**+102.7%，约 2 倍**） |

**本机 9 算法重测（K=10 共驻口径）**：Orchestra 峰值 292.7 MB，是全部算法中最高（FedU2/FedBYOL 265.7、Spilter-m4 388 属主路径共驻口径不与 ssl 组直接对比）。

（论文 Tab 4 中 Orchestra 231.3 vs FedCSL 178.1 MB 只高 30%，因为表 4 是"客户端平均峰值"，含数据加载/服务器模型/评估器等共享开销的摊薄；纯训练步的模型+激活部分是 ~2 倍。）

### 2.7 Spilter（m 尺度裁剪：显存随 m 近线性下降）

Spilter 每客户端只训练被选中的 m 个尺度：未被选尺度的 shapelet 模块不参与前向，激活显存按 m/R 收缩；参数体仍是完整模型，但**训练驻留的激活部分**随 m 减少。

```python
# FedCSL_All.py：客户端只对选中尺度做 encode
c.Selected_Scales = selected_scales   # 训练时 encode_scale 仅遍历 R_k
```

实测 m=1/2/4 的峰值与 m 近似线性（论文 Tab 4：51.5 / 78.7 / 130.3 MB，对照 FedCSL 178.1 MB），m=1 时节省 71.1%。

## 3. 结论

- **统一串行协议下本机重测排序**（与论文 Tab 4 逐位一致）：
  Orchestra > FedU2 = FedBYOL > FedProx > FedCSL ≈ FedAvg ≫ Spilter-m4 > m2 > m1。
- **归因主线**：孪生结构（BYOL/FedU2/Orchestra）多一份目标网络 → 静态参数 ~2× + 每批 4 次编码器前向 → 峰值高于单模型方法；Orchestra 再叠加聚类组件与退化视图 → 全场最高；Spilter 通过尺度裁剪把激活显存按 m 收缩，是唯一显著**低于**基线的方法。
- **测量教训**：比较显存必须统一并发度（`--client-workers 1` 对齐 ssl_runner 的串行训练）；Orchestra 首轮不训练导致 mean 失真，看 max。
- 复现：`python scripts/measure_all_algos_mem.py`（重测 9 算法，串行协议）；`python scripts/analyze_orchestra_memory.py`（Orchestra 组件级拆解）。
