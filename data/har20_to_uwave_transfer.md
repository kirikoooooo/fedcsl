# HAR-20r -> UWaveGestureLibrary cross-domain transfer

- Updated: 2026-12-20T10:10:42+00:00
- Source: HAR round-20 encoders from the listed methods.
- Target: UWaveGestureLibrary (3 channels, length 315, 8 classes; 120 train / 320 test).
- Channel adaptation: `body_acc` (HAR body-acc channels 0:3 vs UWave tri-axial accelerometer); HAR scale bank `[12..102]` is preserved.
- Head adaptation: the source 6-class linear head is replaced by a new 8-class head.
- Split: stratified 80% train / 20% validation from the 120-sample UWave training split; official 320-sample test set; seeds=[42, 43, 44].
- Linear probe: frozen adapted encoder, linear head (Adam lr=0.001, wd=0.0001, epochs=200).
- Full fine-tune: all encoder + head parameters (AdamW encoder lr=0.0003, head lr=0.003, wd=0.0001, batch=16, epochs=80); best checkpoint selected by validation accuracy/loss.
- Source models: 20-round HAR checkpoints (K=10, alpha=0.1, seed=42) from scale_loss_transfer_all; no HAR retraining.

## Summary

| Method | Group | Linear probe (FT 100%) | Full fine-tune |
|---|---|---:|---:|
| FedAvg (20r) | FL baseline (20r) | 0.8677 ± 0.0059 | 0.8917 ± 0.0121 |
| FedProx (20r) | FL baseline (20r) | 0.8875 ± 0.0088 | 0.9156 ± 0.0111 |
| SCAFFOLD (20r) | FL baseline (20r) | 0.8844 ± 0.0111 | 0.9104 ± 0.0106 |
| FedBYOL (20r) | Contrastive/SSL baseline (20r) | 0.8802 ± 0.0015 | 0.9042 ± 0.0181 |
| FedU2 (20r) | Contrastive/SSL baseline (20r) | 0.8896 ± 0.0115 | 0.9062 ± 0.0167 |
| Orchestra (20r) | Contrastive/SSL baseline (20r) | 0.8854 ± 0.0174 | 0.9021 ± 0.0236 |
| FedCSL ref (20r) | FedCSL (20r) | 0.9031 ± 0.0026 | 0.9115 ± 0.0150 |
| Random-init control | Control | 0.8740 ± 0.0064 | 0.8917 ± 0.0118 |

## Per-seed details

| Method | Protocol | Seed | Val acc | Test acc | Best epoch |
|---|---|---:|---:|---:|---:|
| FedAvg (20r) | lp | 42 | 1.0000 | 0.8719 | 200 |
| FedAvg (20r) | lp | 43 | 1.0000 | 0.8719 | 200 |
| FedAvg (20r) | lp | 44 | 0.9167 | 0.8594 | 200 |
| FedAvg (20r) | ft | 42 | 1.0000 | 0.8969 | 80 |
| FedAvg (20r) | ft | 43 | 1.0000 | 0.9031 | 79 |
| FedAvg (20r) | ft | 44 | 0.9167 | 0.8750 | 5 |
| FedProx (20r) | lp | 42 | 1.0000 | 0.9000 | 200 |
| FedProx (20r) | lp | 43 | 0.9583 | 0.8812 | 200 |
| FedProx (20r) | lp | 44 | 0.9167 | 0.8812 | 200 |
| FedProx (20r) | ft | 42 | 1.0000 | 0.9219 | 80 |
| FedProx (20r) | ft | 43 | 1.0000 | 0.9250 | 65 |
| FedProx (20r) | ft | 44 | 0.9167 | 0.9000 | 13 |
| SCAFFOLD (20r) | lp | 42 | 0.9583 | 0.8938 | 200 |
| SCAFFOLD (20r) | lp | 43 | 1.0000 | 0.8906 | 166 |
| SCAFFOLD (20r) | lp | 44 | 0.9167 | 0.8688 | 137 |
| SCAFFOLD (20r) | ft | 42 | 1.0000 | 0.9000 | 76 |
| SCAFFOLD (20r) | ft | 43 | 0.9583 | 0.9250 | 79 |
| SCAFFOLD (20r) | ft | 44 | 0.9167 | 0.9062 | 12 |
| FedBYOL (20r) | lp | 42 | 1.0000 | 0.8781 | 61 |
| FedBYOL (20r) | lp | 43 | 0.9583 | 0.8812 | 200 |
| FedBYOL (20r) | lp | 44 | 0.9167 | 0.8812 | 200 |
| FedBYOL (20r) | ft | 42 | 1.0000 | 0.9000 | 72 |
| FedBYOL (20r) | ft | 43 | 0.9583 | 0.9281 | 79 |
| FedBYOL (20r) | ft | 44 | 0.9167 | 0.8844 | 5 |
| FedU2 (20r) | lp | 42 | 1.0000 | 0.8906 | 200 |
| FedU2 (20r) | lp | 43 | 1.0000 | 0.9031 | 200 |
| FedU2 (20r) | lp | 44 | 0.9167 | 0.8750 | 113 |
| FedU2 (20r) | ft | 42 | 1.0000 | 0.9094 | 80 |
| FedU2 (20r) | ft | 43 | 0.9583 | 0.9250 | 79 |
| FedU2 (20r) | ft | 44 | 0.9167 | 0.8844 | 5 |
| Orchestra (20r) | lp | 42 | 1.0000 | 0.8688 | 200 |
| Orchestra (20r) | lp | 43 | 0.9583 | 0.9094 | 200 |
| Orchestra (20r) | lp | 44 | 0.8750 | 0.8781 | 200 |
| Orchestra (20r) | ft | 42 | 1.0000 | 0.9187 | 80 |
| Orchestra (20r) | ft | 43 | 0.9583 | 0.9187 | 75 |
| Orchestra (20r) | ft | 44 | 0.9167 | 0.8688 | 5 |
| FedCSL ref (20r) | lp | 42 | 1.0000 | 0.9031 | 200 |
| FedCSL ref (20r) | lp | 43 | 0.9583 | 0.9000 | 200 |
| FedCSL ref (20r) | lp | 44 | 0.9167 | 0.9062 | 200 |
| FedCSL ref (20r) | ft | 42 | 1.0000 | 0.9187 | 80 |
| FedCSL ref (20r) | ft | 43 | 1.0000 | 0.9250 | 79 |
| FedCSL ref (20r) | ft | 44 | 0.9167 | 0.8906 | 12 |
| Random-init control | lp | 42 | 0.9583 | 0.8812 | 200 |
| Random-init control | lp | 43 | 0.9583 | 0.8656 | 200 |
| Random-init control | lp | 44 | 0.8750 | 0.8750 | 200 |
| Random-init control | ft | 42 | 1.0000 | 0.9000 | 80 |
| Random-init control | ft | 43 | 0.9167 | 0.9000 | 19 |
| Random-init control | ft | 44 | 0.8750 | 0.8750 | 10 |

