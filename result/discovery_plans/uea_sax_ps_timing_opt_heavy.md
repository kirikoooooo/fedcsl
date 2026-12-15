# UEA SAX → p(s) timing（优化抽窗）

- protocol: K=10, alpha=0.1, seed=42, method=sax
- path: extract → method_sax → build_distributions
- datasets_done=4 ok=4

| dataset | n_train | C | T | windows_s | sax_s | dist_s | total_to_ps_s | opt | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| MotorImagery | 278 | 64 | 3000 | 5.722 | 14.641 | 0.0039 | 20.366 | True | True |
| FaceDetection | 5890 | 144 | 62 | 6.078 | 4.298 | 0.0008 | 10.377 | True | True |
| EigenWorms | 128 | 6 | 17984 | 1.408 | 5.001 | 0.0007 | 6.409 | True | True |
| InsectWingbeat | 25000 | 200 | 22 | 2.301 | 1.651 | 0.0051 | 3.957 | True | True |

Sum total_to_ps_s (ok only) = **41.11 s** (0.69 min).


## opt_cfg

- `MotorImagery`: `{"overlap": 0.5, "example_rate": 1.0, "max_examples": 0, "max_channels": 64, "cap": 600}`
- `FaceDetection`: `{"overlap": 0.5, "example_rate": 0.35, "max_examples": 400, "max_channels": 64, "cap": 600}`
- `EigenWorms`: `{"overlap": 0.0, "example_rate": 1.0, "max_examples": 0, "max_channels": 0, "cap": 600}`
- `InsectWingbeat`: `{"overlap": 0.25, "example_rate": 0.05, "max_examples": 200, "max_channels": 32, "cap": 400}`
