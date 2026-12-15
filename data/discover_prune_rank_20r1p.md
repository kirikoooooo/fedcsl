# Discover + prune screen（20r + 1%）

主指标是冻结编码器后 1% 线性头（3 seeds）。α=0.1。协议见 `docs/discover_prune_rank_20r1p.md`。
方法矩阵：**fedavg / fedcsl_full / acfstft_topm4 / sax_spread_r50 / sax_joint_r50 / sax_mass75_r50**（保留 ACF-STFT 对照；不做 topk / Length-IG / MP）。
优先论文主集 HAR→LSST→FaceDetection；早期 top 臂结果仍在 `status.jsonl`。
UEA 行的 `fedavg` 若未重跑，暂用 UEA30 FedAvg 1% 扫描 α=0.1；主集需实跑。

| rank | dataset               | fedavg | fedcsl_full | acfstft_topm4 | sax_spread_r50 | sax_joint_r50 | sax_mass75_r50 |
| ---: | --------------------- | -----: | ----------: | ------------: | -------------: | ------------: | -------------: |
| 1    | RacketSports          | 0.4079 | 0.4342      | 0.3904        | 0.4627         | 0.4123        | 0.4737         |
| 2    | Epilepsy              | 0.3478 | 0.4034      | 0.4179        | 0.4493         | 0.4565        | 0.4710         |
| 3    | NATOPS                | 0.4185 | 0.4259      | 0.4500        | 0.4407         | 0.4389        | 0.4222         |
| 4    | HandMovementDirection | 0.2928 | 0.3423      | 0.2883        | 0.2793         | 0.2748        | 0.3468         |
| 5    | DuckDuckGeese         | 0.2467 | OOM-skip    | 0.2467        | fail           | fail          | 0.2267         |
| 6    | PenDigits             | 0.7146 | SAX-skip    | SAX-skip      | SAX-skip       | SAX-skip      | SAX-skip       |
| 7    | StandWalkJump         | 0.4444 | 0.4444      | 0.4222        | 0.5556         | 0.4444        | 0.4222         |
| 8    | SelfRegulationSCP1    | 0.5233 | 0.5916      | 0.6689        | 0.6451         | 0.6507        | 0.6496         |
| 9    | Heartbeat             | 0.4846 | 0.5057      | 0.4667        | fail           | fail          | fail           |
| 10   | UWaveGestureLibrary   | 0.6010 | 0.6135      | 0.6562        | 0.6698         | 0.6500        | 0.6292         |
| -    | HAR                   | 0.7557 | 0.7593      | 0.7673        | 0.6842         | 0.6670        | 0.6953         |
| -    | LSST                  | 0.1795 | 0.1923      | 0.2113        | 0.1786         | 0.1705        | 0.1863         |
| -    | FaceDetection         | 0.4872 | 0.5058      | 0.5148        | 0.5045         | 0.5027        | 0.5083         |
