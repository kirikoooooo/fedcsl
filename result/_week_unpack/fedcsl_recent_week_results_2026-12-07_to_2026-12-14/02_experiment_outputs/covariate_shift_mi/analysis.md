# Covariate-shift result analysis

Delta is paired by dataset/participation/seed against `clean_iid`.
A negative delta means lower clean-test accuracy. `delta_vs_global`
compares each client-concentrated cell (`alpha=0.1`, `alpha=1`) with the
same transform whose nuisance marginal is global (`alpha=10`).

| Dataset | Participation | Cell | Severity | n | Acc mean±std | Δ clean | Δ vs global α=10 | Label NMI | Bin NMI |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ArticularyWordRecognition | 0.3 | clean_iid | default | 3 | 0.9622±0.0077 | +0.0000 | — | 0.1744 | 0.0648 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.9544±0.0107 | -0.0078 | -0.0011±0.0051 (n=3) | 0.1744 | 0.8786 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.9567±0.0100 | -0.0056 | +0.0011±0.0107 (n=3) | 0.1744 | 0.8478 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.9511±0.0154 | -0.0111 | -0.0044±0.0117 (n=3) | 0.1744 | 0.6545 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.9556±0.0051 | -0.0067 | +0.0000±0.0058 (n=3) | 0.1744 | 0.5196 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.9556±0.0069 | -0.0067 | — | 0.1744 | 0.0726 |
| AtrialFibrillation | 0.3 | clean_iid | default | 3 | 0.3556±0.1388 | +0.0000 | — | 0.4359 | 0.7218 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.3111±0.1540 | -0.0444 | +0.0222±0.1388 (n=3) | 0.4359 | 0.8819 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.3111±0.1388 | -0.0444 | +0.0222±0.1018 (n=3) | 0.4359 | 0.8593 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.2444±0.1678 | -0.1111 | -0.0444±0.1388 (n=3) | 0.4359 | 0.8177 |
| AtrialFibrillation | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.2000±0.1764 | -0.1556 | -0.0889±0.1388 (n=3) | 0.4359 | 0.7879 |
| AtrialFibrillation | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.2889±0.0385 | -0.0667 | — | 0.4359 | 0.7316 |
| ERing | 0.3 | clean_iid | default | 3 | 0.9185±0.0128 | +0.0000 | — | 0.4289 | 0.5394 |
| ERing | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.8926±0.0570 | -0.0259 | -0.0173±0.0373 (n=3) | 0.4289 | 0.8786 |
| ERing | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.9198±0.0140 | +0.0012 | +0.0099±0.0113 (n=3) | 0.4289 | 0.8473 |
| ERing | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.9062±0.0119 | -0.0123 | -0.0037±0.0134 (n=3) | 0.4289 | 0.7161 |
| ERing | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.8975±0.0154 | -0.0210 | -0.0123±0.0217 (n=3) | 0.4289 | 0.6369 |
| ERing | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.9099±0.0252 | -0.0086 | — | 0.4289 | 0.5280 |
| Epilepsy-TSTCC | 0.3 | clean_iid | default | 3 | 0.9720±0.0015 | +0.0000 | — | 0.0004 | 0.0025 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.9665±0.0072 | -0.0055 | -0.0001±0.0089 (n=3) | 0.0004 | 0.8786 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | default | 1 | 0.9665±0.0000 | -0.0070 | -0.0061 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.9386±0.0280 | -0.0335 | -0.0281±0.0261 (n=3) | 0.0004 | 0.8473 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.9662±0.0031 | -0.0058 | -0.0004±0.0049 (n=3) | 0.0004 | 0.6507 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.9652±0.0057 | -0.0068 | -0.0014±0.0074 (n=3) | 0.0004 | 0.4975 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | default | 1 | 0.9726±0.0000 | -0.0009 | — | 0.0004 | 0.0027 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.9667±0.0020 | -0.0054 | — | 0.0004 | 0.0025 |
| Epilepsy-TSTCC | 0.3 | cov_time_a0.1 | default | 1 | 0.9735±0.0000 | +0.0000 | +0.0057 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | 0.3 | cov_time_a10 | default | 1 | 0.9678±0.0000 | -0.0057 | — | 0.0004 | 0.0031 |
| Epilepsy-TSTCC | 1 | clean_iid | default | 1 | 0.9678±0.0000 | +0.0000 | — | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | 1 | cov_time_a0.1 | default | 1 | 0.9665±0.0000 | -0.0013 | — | 0.0004 | 0.8069 |
| FaceDetection | 0.3 | clean_iid | default | 3 | 0.5739±0.0024 | +0.0000 | — | 0.0003 | 0.0028 |
| FaceDetection | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.5689±0.0061 | -0.0050 | -0.0003±0.0174 (n=3) | 0.0003 | 0.8786 |
| FaceDetection | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.5628±0.0088 | -0.0111 | -0.0063±0.0123 (n=3) | 0.0003 | 0.8473 |
| FaceDetection | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.5756±0.0077 | +0.0017 | +0.0064±0.0057 (n=3) | 0.0003 | 0.6514 |
| FaceDetection | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.5658±0.0024 | -0.0080 | -0.0033±0.0091 (n=3) | 0.0003 | 0.4978 |
| FaceDetection | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.5691±0.0114 | -0.0047 | — | 0.0003 | 0.0029 |
| HAR | 0.3 | clean_iid | default | 3 | 0.9457±0.0012 | +0.0000 | — | 0.0022 | 0.0029 |
| HAR | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.8903±0.0410 | -0.0554 | -0.0244±0.0418 (n=3) | 0.0022 | 0.8786 |
| HAR | 0.3 | cov_sensor_a0.1 | default | 1 | 0.9277±0.0000 | -0.0166 | -0.0027 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.9122±0.0201 | -0.0335 | -0.0025±0.0216 (n=3) | 0.0022 | 0.8473 |
| HAR | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.9083±0.0025 | -0.0374 | -0.0064±0.0056 (n=3) | 0.0022 | 0.6489 |
| HAR | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.9154±0.0075 | -0.0303 | +0.0007±0.0104 (n=3) | 0.0022 | 0.5007 |
| HAR | 0.3 | cov_sensor_a10 | default | 1 | 0.9304±0.0000 | -0.0139 | — | 0.0026 | 0.0034 |
| HAR | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.9147±0.0035 | -0.0310 | — | 0.0022 | 0.0031 |
| HAR | 0.3 | cov_time_a0.1 | default | 1 | 0.9427±0.0000 | -0.0017 | +0.0000 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_time_a0.1 | td0.5 | 1 | 0.9430±0.0000 | -0.0014 | -0.0010 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_time_a10 | default | 1 | 0.9427±0.0000 | -0.0017 | — | 0.0026 | 0.0034 |
| HAR | 0.3 | cov_time_a10 | td0.5 | 1 | 0.9440±0.0000 | -0.0003 | — | 0.0026 | 0.0034 |
| Handwriting | 0.3 | clean_iid | default | 3 | 0.3200±0.0156 | +0.0000 | — | 0.2964 | 0.1455 |
| Handwriting | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.2349±0.0407 | -0.0851 | -0.0271±0.0548 (n=3) | 0.2964 | 0.8786 |
| Handwriting | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.2725±0.0318 | -0.0475 | +0.0106±0.0082 (n=3) | 0.2964 | 0.8473 |
| Handwriting | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.2694±0.0194 | -0.0506 | +0.0075±0.0289 (n=3) | 0.2964 | 0.6514 |
| Handwriting | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.2639±0.0341 | -0.0561 | +0.0020±0.0107 (n=3) | 0.2964 | 0.5350 |
| Handwriting | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.2620±0.0397 | -0.0580 | — | 0.2964 | 0.1465 |
| JapaneseVowels | 0.3 | clean_iid | default | 3 | 0.8216±0.0162 | +0.0000 | — | 0.0635 | 0.0648 |
| JapaneseVowels | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.7378±0.0097 | -0.0838 | +0.0198±0.0041 (n=3) | 0.0635 | 0.8786 |
| JapaneseVowels | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.7315±0.0466 | -0.0901 | +0.0135±0.0447 (n=3) | 0.0635 | 0.8473 |
| JapaneseVowels | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.7018±0.0122 | -0.1198 | -0.0162±0.0169 (n=3) | 0.0635 | 0.6556 |
| JapaneseVowels | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.7135±0.0124 | -0.1081 | -0.0045±0.0163 (n=3) | 0.0635 | 0.5162 |
| JapaneseVowels | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.7180±0.0056 | -0.1036 | — | 0.0635 | 0.0671 |
| LSST | 0.3 | clean_iid | default | 3 | 0.5512±0.0055 | +0.0000 | — | 0.0118 | 0.0068 |
| LSST | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.5145±0.0041 | -0.0368 | +0.0057±0.0056 (n=3) | 0.0118 | 0.8786 |
| LSST | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.4954±0.0249 | -0.0558 | -0.0134±0.0268 (n=3) | 0.0118 | 0.8473 |
| LSST | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.5103±0.0157 | -0.0410 | +0.0015±0.0130 (n=3) | 0.0118 | 0.6497 |
| LSST | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.5112±0.0098 | -0.0400 | +0.0024±0.0108 (n=3) | 0.0118 | 0.4953 |
| LSST | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.5088±0.0087 | -0.0424 | — | 0.0118 | 0.0071 |
| Libras | 0.3 | clean_iid | default | 3 | 0.7389±0.0200 | +0.0000 | — | 0.1809 | 0.1160 |
| Libras | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.6963±0.0116 | -0.0426 | +0.0167±0.0255 (n=3) | 0.1809 | 0.8786 |
| Libras | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.6704±0.0085 | -0.0685 | -0.0093±0.0417 (n=3) | 0.1809 | 0.8473 |
| Libras | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.6963±0.0321 | -0.0426 | +0.0167±0.0294 (n=3) | 0.1809 | 0.6578 |
| Libras | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.6667±0.0278 | -0.0722 | -0.0130±0.0140 (n=3) | 0.1809 | 0.5271 |
| Libras | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.6796±0.0357 | -0.0593 | — | 0.1809 | 0.0964 |
| SpokenArabicDigits | 0.3 | clean_iid | default | 3 | 0.9592±0.0011 | +0.0000 | — | 0.0024 | 0.0026 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 3 | 0.9468±0.0060 | -0.0124 | +0.0052±0.0046 (n=3) | 0.0024 | 0.8786 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 3 | 0.9397±0.0035 | -0.0196 | -0.0020±0.0050 (n=3) | 0.0024 | 0.8473 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 3 | 0.9430±0.0120 | -0.0162 | +0.0014±0.0045 (n=3) | 0.0024 | 0.6496 |
| SpokenArabicDigits | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 3 | 0.9432±0.0136 | -0.0161 | +0.0015±0.0065 (n=3) | 0.0024 | 0.4975 |
| SpokenArabicDigits | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 3 | 0.9416±0.0078 | -0.0176 | — | 0.0024 | 0.0028 |

## Seed-level rows

| Dataset | Participation | Cell | Severity | Seed | Acc | Label NMI | Bin NMI |
|---|---:|---|---|---:|---:|---:|---:|
| ArticularyWordRecognition | 0.3 | clean_iid | default | 42 | 0.9667 | 0.1689 | 0.0817 |
| ArticularyWordRecognition | 0.3 | clean_iid | default | 43 | 0.9667 | 0.1949 | 0.0467 |
| ArticularyWordRecognition | 0.3 | clean_iid | default | 44 | 0.9533 | 0.1595 | 0.0660 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.9500 | 0.1689 | 0.8867 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.9667 | 0.1949 | 0.9014 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.9467 | 0.1595 | 0.8477 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.9467 | 0.1689 | 0.8079 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.9567 | 0.1949 | 0.8874 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.9667 | 0.1595 | 0.8481 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.9333 | 0.1689 | 0.6371 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.9600 | 0.1949 | 0.6891 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.9600 | 0.1595 | 0.6372 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.9567 | 0.1689 | 0.5023 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.9600 | 0.1949 | 0.5544 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.9500 | 0.1595 | 0.5022 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.9500 | 0.1689 | 0.0728 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.9633 | 0.1949 | 0.0680 |
| ArticularyWordRecognition | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.9533 | 0.1595 | 0.0769 |
| AtrialFibrillation | 0.3 | clean_iid | default | 42 | 0.4667 | 0.4912 | 0.7218 |
| AtrialFibrillation | 0.3 | clean_iid | default | 43 | 0.4000 | 0.4359 | 0.7218 |
| AtrialFibrillation | 0.3 | clean_iid | default | 44 | 0.2000 | 0.3806 | 0.7218 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.4000 | 0.4912 | 0.8853 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.4000 | 0.4359 | 0.9163 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.1333 | 0.3806 | 0.8440 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.4667 | 0.4912 | 0.8280 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.2667 | 0.4359 | 0.9010 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.2000 | 0.3806 | 0.8490 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.4000 | 0.4912 | 0.9053 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.2667 | 0.4359 | 0.7755 |
| AtrialFibrillation | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.0667 | 0.3806 | 0.7723 |
| AtrialFibrillation | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.4000 | 0.4912 | 0.7992 |
| AtrialFibrillation | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.0667 | 0.4359 | 0.7654 |
| AtrialFibrillation | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.1333 | 0.3806 | 0.7992 |
| AtrialFibrillation | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.3333 | 0.4912 | 0.6933 |
| AtrialFibrillation | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.2667 | 0.4359 | 0.7425 |
| AtrialFibrillation | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.2667 | 0.3806 | 0.7591 |
| ERing | 0.3 | clean_iid | default | 42 | 0.9259 | 0.4515 | 0.6210 |
| ERing | 0.3 | clean_iid | default | 43 | 0.9259 | 0.4063 | 0.5339 |
| ERing | 0.3 | clean_iid | default | 44 | 0.9037 | 0.4289 | 0.4633 |
| ERing | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.9074 | 0.4515 | 0.8868 |
| ERing | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.9407 | 0.4063 | 0.9007 |
| ERing | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.8296 | 0.4289 | 0.8482 |
| ERing | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.9296 | 0.4515 | 0.8069 |
| ERing | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.9259 | 0.4063 | 0.8868 |
| ERing | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.9037 | 0.4289 | 0.8482 |
| ERing | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.9148 | 0.4515 | 0.8058 |
| ERing | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.9111 | 0.4063 | 0.6985 |
| ERing | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.8926 | 0.4289 | 0.6441 |
| ERing | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.8926 | 0.4515 | 0.7068 |
| ERing | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.9148 | 0.4063 | 0.5969 |
| ERing | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.8852 | 0.4289 | 0.6072 |
| ERing | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.9296 | 0.4515 | 0.5236 |
| ERing | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.9185 | 0.4063 | 0.5247 |
| ERing | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.8815 | 0.4289 | 0.5356 |
| Epilepsy-TSTCC | 0.3 | clean_iid | default | 42 | 0.9735 | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | 0.3 | clean_iid | default | 43 | 0.9704 | 0.0002 | 0.0025 |
| Epilepsy-TSTCC | 0.3 | clean_iid | default | 44 | 0.9722 | 0.0004 | 0.0025 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.9696 | 0.0004 | 0.8868 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.9717 | 0.0002 | 0.9007 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.9583 | 0.0004 | 0.8482 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.9078 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | default | 42 | 0.9665 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.9452 | 0.0002 | 0.8868 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.9626 | 0.0004 | 0.8482 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.9678 | 0.0004 | 0.6415 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.9683 | 0.0002 | 0.6765 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.9626 | 0.0004 | 0.6342 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.9678 | 0.0004 | 0.4898 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.9691 | 0.0002 | 0.5178 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.9587 | 0.0004 | 0.4849 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.9648 | 0.0004 | 0.0027 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | default | 42 | 0.9726 | 0.0004 | 0.0027 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.9665 | 0.0002 | 0.0028 |
| Epilepsy-TSTCC | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.9687 | 0.0004 | 0.0020 |
| Epilepsy-TSTCC | 0.3 | cov_time_a0.1 | default | 42 | 0.9735 | 0.0004 | 0.8069 |
| Epilepsy-TSTCC | 0.3 | cov_time_a10 | default | 42 | 0.9678 | 0.0004 | 0.0031 |
| Epilepsy-TSTCC | 1 | clean_iid | default | 42 | 0.9678 | 0.0004 | 0.0026 |
| Epilepsy-TSTCC | 1 | cov_time_a0.1 | default | 42 | 0.9665 | 0.0004 | 0.8069 |
| FaceDetection | 0.3 | clean_iid | default | 42 | 0.5766 | 0.0003 | 0.0032 |
| FaceDetection | 0.3 | clean_iid | default | 43 | 0.5729 | 0.0002 | 0.0030 |
| FaceDetection | 0.3 | clean_iid | default | 44 | 0.5721 | 0.0005 | 0.0024 |
| FaceDetection | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.5675 | 0.0003 | 0.8868 |
| FaceDetection | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.5636 | 0.0002 | 0.9007 |
| FaceDetection | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.5755 | 0.0005 | 0.8482 |
| FaceDetection | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.5729 | 0.0003 | 0.8069 |
| FaceDetection | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.5570 | 0.0002 | 0.8868 |
| FaceDetection | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.5585 | 0.0005 | 0.8482 |
| FaceDetection | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.5746 | 0.0003 | 0.6433 |
| FaceDetection | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.5837 | 0.0002 | 0.6783 |
| FaceDetection | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.5684 | 0.0005 | 0.6325 |
| FaceDetection | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.5661 | 0.0003 | 0.4904 |
| FaceDetection | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.5681 | 0.0002 | 0.5206 |
| FaceDetection | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.5633 | 0.0005 | 0.4825 |
| FaceDetection | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.5738 | 0.0003 | 0.0026 |
| FaceDetection | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.5775 | 0.0002 | 0.0038 |
| FaceDetection | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.5562 | 0.0005 | 0.0023 |
| HAR | 0.3 | clean_iid | default | 42 | 0.9444 | 0.0026 | 0.0032 |
| HAR | 0.3 | clean_iid | default | 43 | 0.9460 | 0.0017 | 0.0030 |
| HAR | 0.3 | clean_iid | default | 44 | 0.9467 | 0.0022 | 0.0024 |
| HAR | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.9186 | 0.0026 | 0.8868 |
| HAR | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.9091 | 0.0017 | 0.9007 |
| HAR | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.8432 | 0.0022 | 0.8482 |
| HAR | 0.3 | cov_sensor_a0.1 | default | 42 | 0.9277 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.8907 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.9155 | 0.0017 | 0.8868 |
| HAR | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.9304 | 0.0022 | 0.8483 |
| HAR | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.9084 | 0.0026 | 0.6424 |
| HAR | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.9108 | 0.0017 | 0.6716 |
| HAR | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.9057 | 0.0022 | 0.6328 |
| HAR | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.9067 | 0.0026 | 0.4961 |
| HAR | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.9199 | 0.0017 | 0.5212 |
| HAR | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.9196 | 0.0022 | 0.4846 |
| HAR | 0.3 | cov_sensor_a10 | default | 42 | 0.9304 | 0.0026 | 0.0034 |
| HAR | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.9175 | 0.0026 | 0.0034 |
| HAR | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.9108 | 0.0017 | 0.0030 |
| HAR | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.9158 | 0.0022 | 0.0030 |
| HAR | 0.3 | cov_time_a0.1 | default | 42 | 0.9427 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_time_a0.1 | td0.5 | 42 | 0.9430 | 0.0026 | 0.8069 |
| HAR | 0.3 | cov_time_a10 | default | 42 | 0.9427 | 0.0026 | 0.0034 |
| HAR | 0.3 | cov_time_a10 | td0.5 | 42 | 0.9440 | 0.0026 | 0.0034 |
| Handwriting | 0.3 | clean_iid | default | 42 | 0.3259 | 0.2910 | 0.1536 |
| Handwriting | 0.3 | clean_iid | default | 43 | 0.3024 | 0.2877 | 0.1141 |
| Handwriting | 0.3 | clean_iid | default | 44 | 0.3318 | 0.3105 | 0.1689 |
| Handwriting | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.2706 | 0.2910 | 0.8868 |
| Handwriting | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.2435 | 0.2877 | 0.9007 |
| Handwriting | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.1906 | 0.3105 | 0.8482 |
| Handwriting | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.3000 | 0.2910 | 0.8069 |
| Handwriting | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.2376 | 0.2877 | 0.8868 |
| Handwriting | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.2800 | 0.3105 | 0.8482 |
| Handwriting | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.2918 | 0.2910 | 0.6222 |
| Handwriting | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.2576 | 0.2877 | 0.6614 |
| Handwriting | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.2588 | 0.3105 | 0.6706 |
| Handwriting | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.2976 | 0.2910 | 0.5024 |
| Handwriting | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.2294 | 0.2877 | 0.5816 |
| Handwriting | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.2647 | 0.3105 | 0.5209 |
| Handwriting | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.2941 | 0.2910 | 0.1389 |
| Handwriting | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.2176 | 0.2877 | 0.1502 |
| Handwriting | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.2741 | 0.3105 | 0.1504 |
| JapaneseVowels | 0.3 | clean_iid | default | 42 | 0.8216 | 0.0497 | 0.0747 |
| JapaneseVowels | 0.3 | clean_iid | default | 43 | 0.8054 | 0.0619 | 0.0442 |
| JapaneseVowels | 0.3 | clean_iid | default | 44 | 0.8378 | 0.0787 | 0.0754 |
| JapaneseVowels | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.7297 | 0.0497 | 0.8868 |
| JapaneseVowels | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.7351 | 0.0619 | 0.9007 |
| JapaneseVowels | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.7486 | 0.0787 | 0.8482 |
| JapaneseVowels | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.6811 | 0.0497 | 0.8069 |
| JapaneseVowels | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.7730 | 0.0619 | 0.8868 |
| JapaneseVowels | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.7405 | 0.0787 | 0.8482 |
| JapaneseVowels | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.7027 | 0.0497 | 0.6533 |
| JapaneseVowels | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.7135 | 0.0619 | 0.6719 |
| JapaneseVowels | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.6892 | 0.0787 | 0.6415 |
| JapaneseVowels | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.7108 | 0.0497 | 0.5235 |
| JapaneseVowels | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.7270 | 0.0619 | 0.5320 |
| JapaneseVowels | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.7027 | 0.0787 | 0.4931 |
| JapaneseVowels | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.7135 | 0.0497 | 0.0800 |
| JapaneseVowels | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.7162 | 0.0619 | 0.0687 |
| JapaneseVowels | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.7243 | 0.0787 | 0.0526 |
| LSST | 0.3 | clean_iid | default | 42 | 0.5531 | 0.0124 | 0.0075 |
| LSST | 0.3 | clean_iid | default | 43 | 0.5556 | 0.0117 | 0.0069 |
| LSST | 0.3 | clean_iid | default | 44 | 0.5450 | 0.0114 | 0.0061 |
| LSST | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.5191 | 0.0124 | 0.8869 |
| LSST | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.5130 | 0.0117 | 0.9008 |
| LSST | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.5114 | 0.0114 | 0.8482 |
| LSST | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.5032 | 0.0124 | 0.8069 |
| LSST | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.5154 | 0.0117 | 0.8868 |
| LSST | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.4676 | 0.0114 | 0.8483 |
| LSST | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.5150 | 0.0124 | 0.6428 |
| LSST | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.4927 | 0.0117 | 0.6727 |
| LSST | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.5231 | 0.0114 | 0.6336 |
| LSST | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.5182 | 0.0124 | 0.4889 |
| LSST | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.5154 | 0.0117 | 0.5144 |
| LSST | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.5000 | 0.0114 | 0.4826 |
| LSST | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.5182 | 0.0124 | 0.0077 |
| LSST | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.5012 | 0.0117 | 0.0068 |
| LSST | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.5069 | 0.0114 | 0.0068 |
| Libras | 0.3 | clean_iid | default | 42 | 0.7167 | 0.1763 | 0.1267 |
| Libras | 0.3 | clean_iid | default | 43 | 0.7444 | 0.1725 | 0.0894 |
| Libras | 0.3 | clean_iid | default | 44 | 0.7556 | 0.1938 | 0.1318 |
| Libras | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.6833 | 0.1763 | 0.8868 |
| Libras | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.7000 | 0.1725 | 0.9007 |
| Libras | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.7056 | 0.1938 | 0.8482 |
| Libras | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.6778 | 0.1763 | 0.8069 |
| Libras | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.6722 | 0.1725 | 0.8868 |
| Libras | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.6611 | 0.1938 | 0.8482 |
| Libras | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.6778 | 0.1763 | 0.6489 |
| Libras | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.7333 | 0.1725 | 0.6872 |
| Libras | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.6778 | 0.1938 | 0.6373 |
| Libras | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.6389 | 0.1763 | 0.5253 |
| Libras | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.6944 | 0.1725 | 0.5730 |
| Libras | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.6667 | 0.1938 | 0.4830 |
| Libras | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.6389 | 0.1763 | 0.1021 |
| Libras | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.7056 | 0.1725 | 0.0880 |
| Libras | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.6944 | 0.1938 | 0.0990 |
| SpokenArabicDigits | 0.3 | clean_iid | default | 42 | 0.9604 | 0.0020 | 0.0028 |
| SpokenArabicDigits | 0.3 | clean_iid | default | 43 | 0.9586 | 0.0024 | 0.0026 |
| SpokenArabicDigits | 0.3 | clean_iid | default | 44 | 0.9586 | 0.0028 | 0.0024 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 42 | 0.9513 | 0.0020 | 0.8868 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 43 | 0.9400 | 0.0024 | 0.9007 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.01 | ga0.8_oa0.4_lp3 | 44 | 0.9491 | 0.0028 | 0.8482 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 42 | 0.9427 | 0.0020 | 0.8069 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 43 | 0.9359 | 0.0024 | 0.8868 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.1 | ga0.8_oa0.4_lp3 | 44 | 0.9404 | 0.0028 | 0.8482 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 42 | 0.9568 | 0.0020 | 0.6412 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 43 | 0.9354 | 0.0024 | 0.6772 |
| SpokenArabicDigits | 0.3 | cov_sensor_a0.5 | ga0.8_oa0.4_lp3 | 44 | 0.9368 | 0.0028 | 0.6305 |
| SpokenArabicDigits | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 42 | 0.9568 | 0.0020 | 0.4894 |
| SpokenArabicDigits | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 43 | 0.9295 | 0.0024 | 0.5197 |
| SpokenArabicDigits | 0.3 | cov_sensor_a1 | ga0.8_oa0.4_lp3 | 44 | 0.9432 | 0.0028 | 0.4833 |
| SpokenArabicDigits | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 42 | 0.9504 | 0.0020 | 0.0030 |
| SpokenArabicDigits | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 43 | 0.9354 | 0.0024 | 0.0026 |
| SpokenArabicDigits | 0.3 | cov_sensor_a10 | ga0.8_oa0.4_lp3 | 44 | 0.9391 | 0.0028 | 0.0029 |
