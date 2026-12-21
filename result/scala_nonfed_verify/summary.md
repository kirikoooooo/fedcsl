# SCALA 非联邦对照（20 epochs, CPU, lr=0.01, momentum=0.9, wd=1e-4）

臂：base=仅局部 InfoNCE；scala=+ScaleCL（全局拷贝教师, w_sg=2.0, JointCL 关）。

| Dataset | Arm | total@20 | base@20 | scale@20 | probe_full |
|---|---|---:|---:|---:|---:|
| UWaveGestureLibrary | base | 2.1919 | 0.7907 | 0.0000 | 0.9281 |
| UWaveGestureLibrary | scala | 3.4567 | 0.7682 | 1.2834 | 0.9219 |
| SelfRegulationSCP1 | base | 3.9306 | 1.3903 | 0.0000 | 0.8020 |
| SelfRegulationSCP1 | scala | 7.0063 | 1.6811 | 2.7528 | 0.8464 |
| Epilepsy | base | 3.5853 | 1.9678 | 0.0000 | 0.9203 |
| Epilepsy | scala | 6.8200 | 1.8208 | 3.3876 | 0.8768 |
| LSST | base | 2.6740 | 0.6802 | 0.0000 | 0.5511 |
| LSST | scala | 4.3743 | 0.6571 | 1.6610 | 0.5418 |
