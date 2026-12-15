# 20 轮 FedAvg / FedCSL non-IID

K=10，seed=42，20 轮，最后 10 轮测试 SVM 均值。
FedCSL 用 `config/configACF.yml`（epoch=1）。FedAvg 用 `config/configAVG.yml`（epoch=3，wd=0）。
这是 20 轮快速对比，不能和 200 轮主表放在一起。

| dataset | method | alpha | last10 SVM | minutes | rc |
|---|---|---:|---:|---:|---:|
| PenDigits | fedcsl | 0.05 | 0.9783 | 14.24 | 0 |
| PenDigits | fedavg | 0.05 | 0.9830 | 17.29 | 0 |
| PenDigits | fedcsl | 10.0 | 0.9820 | 14.01 | 0 |
| PenDigits | fedavg | 10.0 | 0.9828 | 17.34 | 0 |
| SpokenArabicDigits | fedcsl | 0.05 | 0.9319 | 34.94 | 0 |
| SpokenArabicDigits | fedavg | 0.05 | 0.9452 | 45.9 | 0 |
| SpokenArabicDigits | fedcsl | 10.0 | 0.9490 | 33.36 | 0 |
| SpokenArabicDigits | fedavg | 10.0 | 0.9412 | 44.54 | 0 |
