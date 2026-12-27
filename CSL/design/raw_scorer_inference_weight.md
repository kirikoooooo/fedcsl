# 推理侧：聚合 MoE 打分器按原始均值/标准差加权

> 状态：后验探针，**不改** `fedavg_train.py` 的官方全局评估。  
> 官方全局评估仍打开全部模块、等权拼接，再做线性探针。  
> 脚本与明细在 `CSL/log/` 对应目录。

## 做法

1. 加载已有 `moe_knapsack` checkpoint 的 encoder 和 `aggregated_scorer_state`，两者冻结。
2. encoder 仍吃 z-normalize 后的序列，全部模块打开。
3. 打分器改看未标准化原始序列的通道均值/标准差。
4. 对 logits 做 softmax，乘到对应模块特征切片；mix 按原来的每尺度 `eu/cos/cc` 顺序重建。
5. L2 normalize、RobustScaler、线性探针。Acc 只报线性探针。

训练时打分器看的是标准化后的均值/标准差。z-normalize 后这些统计几乎不随样本变，所以官方输入上的 softmax 加权几乎等于等权。

random checkpoint 没有打分器，对照只跑官方等权探针。leak 对照是把原始通道均值/标准差直接拼进探针，不经过打分器。

## 复现入口

- 全部背包 MoE：`CSL/log/raw_scorer_weight_all_knapsack/eval_all.py`
- 同组 random：`CSL/log/raw_scorer_weight_all_knapsack/eval_random.py`
- mix 辅助函数：`CSL/log/scorer_weight_multi_infer/eval_multi_infer.py`
- HMD：`CSL/log/moe_mix_scp1_cricket_hmd/hmd_200r/eval_infer.py`

## 结果摘要

全部已有背包 MoE 148 臂，9 个数据集。平均 delta `+0.0097`。

| 数据集 | equal | raw 加权 | delta |
| --- | ---: | ---: | ---: |
| Epilepsy | 0.9497 | 0.9726 | +0.0229 |
| BasicMotions | 0.9375 | 0.9812 | +0.0437 |
| NATOPS | 0.8284 | 0.8549 | +0.0265 |
| JapaneseVowels | 0.8027 | 0.8338 | +0.0311 |
| Handwriting | 0.5347 | 0.5360 | +0.0013 |
| ERing | 0.9265 | 0.9275 | +0.0009 |
| Libras | 0.8713 | 0.8708 | -0.0005 |
| RacketSports | 0.8394 | 0.8174 | -0.0219 |
| FingerMovements | 0.5244 | 0.4956 | -0.0289 |

`moe_knapsack` 112 臂对照同组 random：未加权时平均几乎持平；加权后 knapsack 平均高出 random `+0.0092`。Epilepsy 上加权 `0.9710` vs random `0.9465`。

HMD 需先补训 mix 200r。三档平均 knapsack 等权 `0.3604`，raw 加权 `0.3153`。原始幅度很大，softmax 容易塌到少数模块。

Handwriting、ERing 的原始文件已经接近标准化，权重和 Acc 几乎不动。这套加权不是所有数据集都有效，目前仍是试探结果，不是默认推理协议。

温度扫描见 `CSL/log/raw_scorer_weight_temperature/summary.md`。`T=1` 全体平均最高；若要减轻少数模块占满权重，`T=4` 是更折中的值。
