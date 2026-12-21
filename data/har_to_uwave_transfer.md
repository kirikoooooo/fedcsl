# HAR -> UWaveGestureLibrary cross-domain transfer

- Updated: 2026-12-20T10:01:22+00:00
- Source: HAR round-100 encoders from the listed methods.
- Target: UWaveGestureLibrary (3 channels, length 315, 8 classes; 120 train / 320 test).
- Channel adaptation: `body_acc` (HAR body-acc channels 0:3 vs UWave tri-axial accelerometer); HAR scale bank `[12..102]` is preserved.
- Head adaptation: the source 6-class linear head is replaced by a new 8-class head.
- Split: stratified 80% train / 20% validation from the 120-sample UWave training split; official 320-sample test set; seeds=[42, 43, 44].
- Linear probe: frozen adapted encoder, linear head (Adam lr=0.001, wd=0.0001, epochs=200).
- Full fine-tune: all encoder + head parameters (AdamW encoder lr=0.0003, head lr=0.003, wd=0.0001, batch=16, epochs=80); best checkpoint selected by validation accuracy/loss.
- `FedCSL`/dep variants use `wd=1e-4, momentum=0.9` with SCALA; three pure baselines use `wd=0, momentum=0`.

## Summary

| Method | Group | Linear probe (FT 100%) | Full fine-tune |
|---|---|---:|---:|
| FedAvg | Baseline | 0.8740 ± 0.0141 | 0.8927 ± 0.0115 |
| FedBYOL | Baseline | 0.8781 ± 0.0077 | 0.9010 ± 0.0156 |
| FedU2 | Baseline | 0.8875 ± 0.0117 | 0.8802 ± 0.0245 |
| FedCSL ref | FedCSL | 0.8552 ± 0.0115 | 0.8917 ± 0.0103 |
| FedCSL + CS-negative | FedCSL variant | 0.8719 ± 0.0000 | 0.9042 ± 0.0156 |
| FedCSL + CS-positive | FedCSL variant | 0.8677 ± 0.0121 | 0.8698 ± 0.0448 |
| FedCSL + ScaleReg | FedCSL variant | 0.8573 ± 0.0059 | 0.8958 ± 0.0097 |
| FedCSL + Dep-kernel | Dep-kernel | 0.8781 ± 0.0077 | 0.8969 ± 0.0179 |
| FedCSL + Dep-moment | Dep-kernel | 0.8625 ± 0.0026 | 0.8990 ± 0.0195 |
| FedCSL + Dep-cos2 | Dep-kernel | 0.8615 ± 0.0059 | 0.8812 ± 0.0184 |
| Random-init control | Control | 0.8740 ± 0.0064 | 0.8917 ± 0.0118 |

## Per-seed details

| Method | Protocol | Seed | Val acc | Test acc | Best epoch |
|---|---|---:|---:|---:|---:|
| FedAvg | lp | 42 | 1.0000 | 0.8656 | 200 |
| FedAvg | lp | 43 | 1.0000 | 0.8938 | 200 |
| FedAvg | lp | 44 | 0.9167 | 0.8625 | 87 |
| FedAvg | ft | 42 | 1.0000 | 0.8938 | 78 |
| FedAvg | ft | 43 | 1.0000 | 0.9062 | 42 |
| FedAvg | ft | 44 | 0.9167 | 0.8781 | 6 |
| FedBYOL | lp | 42 | 1.0000 | 0.8781 | 62 |
| FedBYOL | lp | 43 | 1.0000 | 0.8875 | 200 |
| FedBYOL | lp | 44 | 0.9167 | 0.8688 | 200 |
| FedBYOL | ft | 42 | 1.0000 | 0.8969 | 78 |
| FedBYOL | ft | 43 | 0.9583 | 0.9219 | 75 |
| FedBYOL | ft | 44 | 0.9167 | 0.8844 | 5 |
| FedU2 | lp | 42 | 1.0000 | 0.9000 | 200 |
| FedU2 | lp | 43 | 0.9583 | 0.8906 | 200 |
| FedU2 | lp | 44 | 0.9167 | 0.8719 | 200 |
| FedU2 | ft | 42 | 1.0000 | 0.9125 | 78 |
| FedU2 | ft | 43 | 0.9583 | 0.8531 | 3 |
| FedU2 | ft | 44 | 0.9167 | 0.8750 | 5 |
| FedCSL ref | lp | 42 | 0.9583 | 0.8406 | 119 |
| FedCSL ref | lp | 43 | 0.9583 | 0.8688 | 200 |
| FedCSL ref | lp | 44 | 0.9167 | 0.8562 | 200 |
| FedCSL ref | ft | 42 | 1.0000 | 0.8844 | 7 |
| FedCSL ref | ft | 43 | 0.9583 | 0.9062 | 23 |
| FedCSL ref | ft | 44 | 0.9167 | 0.8844 | 14 |
| FedCSL + CS-negative | lp | 42 | 0.9583 | 0.8719 | 200 |
| FedCSL + CS-negative | lp | 43 | 0.9583 | 0.8719 | 200 |
| FedCSL + CS-negative | lp | 44 | 0.9167 | 0.8719 | 200 |
| FedCSL + CS-negative | ft | 42 | 1.0000 | 0.8875 | 7 |
| FedCSL + CS-negative | ft | 43 | 0.9583 | 0.9250 | 31 |
| FedCSL + CS-negative | ft | 44 | 0.9167 | 0.9000 | 13 |
| FedCSL + CS-positive | lp | 42 | 0.9583 | 0.8562 | 200 |
| FedCSL + CS-positive | lp | 43 | 0.9583 | 0.8844 | 200 |
| FedCSL + CS-positive | lp | 44 | 0.8750 | 0.8625 | 200 |
| FedCSL + CS-positive | ft | 42 | 1.0000 | 0.8125 | 5 |
| FedCSL + CS-positive | ft | 43 | 1.0000 | 0.9219 | 58 |
| FedCSL + CS-positive | ft | 44 | 0.9167 | 0.8750 | 11 |
| FedCSL + ScaleReg | lp | 42 | 1.0000 | 0.8531 | 152 |
| FedCSL + ScaleReg | lp | 43 | 0.9583 | 0.8656 | 200 |
| FedCSL + ScaleReg | lp | 44 | 0.9167 | 0.8531 | 200 |
| FedCSL + ScaleReg | ft | 42 | 1.0000 | 0.8906 | 7 |
| FedCSL + ScaleReg | ft | 43 | 0.9583 | 0.9094 | 26 |
| FedCSL + ScaleReg | ft | 44 | 0.9167 | 0.8875 | 13 |
| FedCSL + Dep-kernel | lp | 42 | 0.9583 | 0.8688 | 200 |
| FedCSL + Dep-kernel | lp | 43 | 0.9583 | 0.8781 | 200 |
| FedCSL + Dep-kernel | lp | 44 | 0.8750 | 0.8875 | 200 |
| FedCSL + Dep-kernel | ft | 42 | 1.0000 | 0.8875 | 80 |
| FedCSL + Dep-kernel | ft | 43 | 0.9583 | 0.9219 | 65 |
| FedCSL + Dep-kernel | ft | 44 | 0.8750 | 0.8812 | 12 |
| FedCSL + Dep-moment | lp | 42 | 0.9167 | 0.8656 | 200 |
| FedCSL + Dep-moment | lp | 43 | 0.9583 | 0.8625 | 200 |
| FedCSL + Dep-moment | lp | 44 | 0.9167 | 0.8594 | 200 |
| FedCSL + Dep-moment | ft | 42 | 0.9583 | 0.8781 | 80 |
| FedCSL + Dep-moment | ft | 43 | 0.9583 | 0.9250 | 79 |
| FedCSL + Dep-moment | ft | 44 | 0.9167 | 0.8938 | 13 |
| FedCSL + Dep-cos2 | lp | 42 | 0.9583 | 0.8531 | 200 |
| FedCSL + Dep-cos2 | lp | 43 | 0.9583 | 0.8656 | 200 |
| FedCSL + Dep-cos2 | lp | 44 | 0.9167 | 0.8656 | 200 |
| FedCSL + Dep-cos2 | ft | 42 | 1.0000 | 0.8562 | 7 |
| FedCSL + Dep-cos2 | ft | 43 | 0.9167 | 0.9000 | 31 |
| FedCSL + Dep-cos2 | ft | 44 | 0.9167 | 0.8875 | 13 |
| Random-init control | lp | 42 | 0.9583 | 0.8812 | 200 |
| Random-init control | lp | 43 | 0.9583 | 0.8656 | 200 |
| Random-init control | lp | 44 | 0.8750 | 0.8750 | 200 |
| Random-init control | ft | 42 | 1.0000 | 0.9000 | 80 |
| Random-init control | ft | 43 | 0.9167 | 0.9000 | 19 |
| Random-init control | ft | 44 | 0.8750 | 0.8750 | 10 |

