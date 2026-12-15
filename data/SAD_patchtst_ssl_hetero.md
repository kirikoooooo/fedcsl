# SpokenArabicDigits FedAvg + 官方 PatchTST 自监督

代码是 `third_party/PatchTST/PatchTST_self_supervised`。
预训练是 RevIN 后的掩码 patch 重建，标签不进入本地损失。
下游是全局骨干按 patch 均值池化后的 SVM，C 网格和 FedCSL 相同。
K=10，seed=42，5 轮，本地 1 epoch。表中数值是这 5 轮测试 SVM 的均值。

| alpha | 5轮均值 | 每轮 |
|---:|---:|---|
| 0.05 | 0.9584 | 0.950 0.956 0.961 0.962 0.963 |
| 10.0 | 0.9548 | 0.948 0.954 0.956 0.957 0.959 |
