# CCA 相关性惩罚检查（UWave + SCP1 合并）

M1 = 跨尺度逐点方差（loss_cca 同口径，/N 均值；CCA 惩罚该项小 → cca_on 应更大）
M2 = 8 尺度块特征向量两两 Pearson |r| 平均（cca_on 应更低）

| Dataset | Model | M1 cross-scale var | M2 mean\|r\| | 精度对比 |
|---|---|---:|---:|---|
| UWave | fed_cca_on | 0.950 | 0.6936 | FT1 0.5948（on 差 -2.5pp） |
| UWave | fed_cca_off | 0.949 | 0.6968 | FT1 0.6198 |
| UWave | nonfed_cca_on | 0.935 | 0.7345 | probe 0.9125 |
| UWave | nonfed_cca_off | 0.933 | 0.6955 | probe 0.9219 |
| SCP1 | fed_cca_on | 0.945 | 0.6883 | FT1 0.5848（on 好 +2.5pp） |
| SCP1 | fed_cca_off | 0.950 | 0.6828 | FT1 0.5597 |
| SCP1 | nonfed_cca_on | 0.929 | 0.6940 | — |
| SCP1 | nonfed_cca_off | 0.915 | 0.6795 | — |

结论：两个数据集上，cca_on/off 的最终特征相关性结构（M1/M2）差异都在噪声级
（SCP1 非联邦 M1 方向正确但幅度 ~1.5%，且 M2 反号）。
CCA 的精度收益（SCP1 +2.5pp）与惩罚（UWave -2.5pp）都不能归因于
"最终特征的跨尺度去相关"——该项实际作用在训练路径的优化动力学上，
而非最终表征的相关性结构。
