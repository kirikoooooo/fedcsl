# PenDigits window-opt bench

- dataset=PenDigits K=10 alpha=0.1 seed=42
- T=8 scale_pool=[3, 3, 3, 4, 4, 5, 5, 6] unique_scales=[3, 4, 5, 6]
- clients_timed=10 cap=600 overlap=0.5 sample_rate=0.25 sax=True
- load_s=1.540

| variant | seconds | total_windows | empty_pairs | mean_stride | sax_s | motifs |
|---|---:|---:|---:|---:|---:|---:|
| baseline_full_then_cap | 2.161 | 23704 | 0 |  | 0.898 | 434 |
| stride_overlap | 2.123 | 21682 | 0 |  | 0.815 | 385 |
| dynamic_stride | 2.297 | 23704 | 0 | 4.925 | 0.894 | 400 |
| fixed_N_direct | 1.661 | 21682 | 0 |  | 0.821 | 407 |
| sample_rate_examples_0.25 | 1.06 | 19716 | 0 |  | 0.737 | 408 |

Note: PenDigits UEA is short (T=8, C=2) but many examples; bottleneck is #samples×channels, not long-T sliding.
