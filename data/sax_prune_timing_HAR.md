# HAR SAX prune 剪枝比例训练时间

- 协议：HAR / K=10 / α=0.1 / seed=42 / batch=32 / client-workers=1 / 跳过中途 SVM
- 容量：`result/discovery_plans/HAR_K10_alpha0.1/sax/spread_rXX.csv` + `--capacity-eval union`
- 统计：round≥1 的 `timing train=`；×full 相对 `fedcsl_full`，×r00 相对同路径 `spread_r00`

| arm | ρ | mean_slots | train_mean ± std (s) | × vs full | × vs r00 | n | note |
|---|---:|---:|---:|---:|---:|---:|---|
| fedcsl_full | - | - | 35.62 ± 1.75 | 1.00× | 0.93× | 5 | Full FedCSL, no capacity prune |
| sax_spread_r00 | 0 | 320.0 | 38.10 ± 1.52 | 1.07× | 1.00× | 5 | SAX spread ρ=0（全槽 ≈320） |
| sax_spread_r25 | 0.25 | 240.0 | 38.76 ± 1.10 | 1.09× | 1.02× | 5 | SAX spread ρ=0.25（约 75% 槽） |
| sax_spread_r50 | 0.5 | 160.0 | 38.54 ± 0.99 | 1.08× | 1.01× | 5 | SAX spread ρ=0.50（约 50% 槽） |
| sax_spread_r75 | 0.75 | 80.0 | 38.51 ± 1.05 | 1.08× | 1.01× | 5 | SAX spread ρ=0.75（约 25% 槽） |
| sax_spread_r875 | 0.875 | 40.0 | 20.27 ± 0.82 | 0.57× | 0.53× | 5 | SAX spread ρ=0.875（约 12.5% 槽） |
