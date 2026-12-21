# SelfRegulationSCP1 CCA 相关性惩罚检查（末轮联邦 / 末轮本地，同 20 个训练量级）

M1 = 跨尺度逐点方差（与 train.py loss_cca 完全同口径，/N 均值）——CCA 惩罚该项小，
所以 **cca_on 的 M1 应显著大于 cca_off**。
M2 = 8 个尺度块特征向量两两 Pearson |r| 平均——cca_on 应更低。

| Model | M1 cross-scale var | M2 mean\|r\| |
|---|---:|---:|
| fed_cca_on | 0.945 | 0.6883 |
| fed_cca_off | 0.950 | 0.6828 |
| nonfed_cca_on | 0.929 | 0.6940 |
| nonfed_cca_off | 0.915 | 0.6795 |
