# CSL HAR / SleepEDF 20-Round Experiment Archive

This directory contains the paper-writing and front-end replay assets for the complete
`CSL/log/moe_knapsack_20r_har_sleepedf` experiment. It is organized as:

```text
useful_data/<experiment>/<dataset>/<artifact-type>/
```

- Level 1 (`experiment`): the main method and baseline/ablation experiment families.
- Level 2 (`dataset`): `HAR` and `SleepEDF_sub10`.
- Level 3 (`artifact-type`): `summary`, `figures`, `checkpoint_results`, `runs`, `logs`, and `replay`.

## Experiment Layout

```text
useful_data/
├── README.md
├── manifest.json
├── replay_index.json
├── moe_knapsack_20r/                  # Main proposed method
├── dynamic_magnitude_20r/
├── dynamic_magnitude_20r_legacy_peel/
├── full_20r/
├── memory_20r/
├── random_20r/
├── static_random_20r/
└── pilot_smoke/                       # Small smoke/pilot runs, kept as raw diagnostics
    ├── HAR/
    └── SleepEDF_sub10/
```

Every formal experiment below contains `HAR/` and `SleepEDF_sub10/`, and each dataset
contains the following artifact directories (where data exists):

| Directory | Contents |
| --- | --- |
| `summary/` | Aggregated CSV/Markdown/JSON tables and suite summaries. Cross-dataset originals are also copied under `summary/cross_dataset/`. The main experiment also archives shared reproduction scripts under `summary/cross_dataset/scripts/`. |
| `figures/` | Paper figures. Combined HAR/SleepEDF figures are copied under each dataset's `figures/cross_dataset/`. |
| `checkpoint_results/` | Per-round checkpoint evaluation JSON (`seed_*/<run>/round_*.json`). Every experiment exposes the primary-method metric set at top-level `metrics`; the main method also retains both inference variants and probe weight statistics under `methods`. |
| `runs/` | Per-run `config.json`, `metrics.csv`, and `run_summary.json`. Seeds are normalized to `runs/seed_42/`, `runs/seed_43/`, and `runs/seed_44/` even when seed 42 was originally stored directly under the dataset directory. For `moe_knapsack_20r`, the evaluation columns in `metrics.csv` are backfilled from the primary `raw_meanstd_T8` checkpoint results to match the other experiments. |
| `logs/` | Original training and supervisor logs (all individual `.log` files are under 1 MB). Seed-42 logs are normalized under `logs/seed_42/`. |
| `replay/` | Curated, front-end-friendly JSON plus raw memory-estimator inputs. |

## Formal Experiments

| Experiment | Runs | Description |
| --- | ---: | --- |
| `moe_knapsack_20r` | 18 | Main MoE linear scorer + knapsack shapelet pruning (3 seeds × 3 budgets × 2 datasets). |
| `dynamic_magnitude_20r` | 18 | Dynamic weight-magnitude pruning. |
| `dynamic_magnitude_20r_legacy_peel` | 18 | Legacy peel variant of dynamic weight-magnitude pruning. |
| `full_20r` | 6 | Full model with pruning disabled (3 seeds × 2 datasets). |
| `memory_20r` | 36 | `large_memory_first` and `small_memory_first` baselines (2 strategies × 3 budgets × 3 seeds × 2 datasets). |
| `random_20r` | 18 | Per-round random pruning baseline. |
| `static_random_20r` | 18 | Static random-submodel baseline. |

`pilot_smoke/` contains the small smoke runs found in the source tree. They are preserved as
diagnostic evidence and are not included in the curated replay index.

## Front-End Replay Files

Each formal `<experiment>/<dataset>/replay/` directory contains:

- `index.json`: run inventory, normalized source paths, budget metadata, and feature flags.
- `round_metrics.json`: compact per-round loss and evaluation metrics. Top-level fields include
  `avg_loss`, `accuracy`, `train_accuracy`, `auc_roc`, `f1`, `auc_pr`, and `map` for curve rendering.
  The flat primary-method metric set is always available under `metrics`; for the main experiment,
  per-round inference metadata for both `equal` and `raw_meanstd_T8` is retained under `inference`.
- `pruning_replay.json`: 24-module metadata plus per-round, per-client pruning plans:
  selected module indices, selected slots with distance/length metadata, estimated peak memory,
  memory budget, and the available knapsack scores, MoE scorer utilities, and magnitude values.
- `memory_timeline.json`: per-round, per-client estimated peak memory and per-round maximum.
  This archive comes from logs and estimator profiles; it does **not** contain CUDA allocator
  snapshots or `memory_viz.html` traces.
- `inference_weights.json` (main experiment only): per-round mean inference weights for each of
  the 24 modules, separately for `equal` and `raw_meanstd_T8`, together with weight-entropy and
  effective-module statistics.
- `memory_profile.json` and `memory_budgets.json`: raw memory-estimator inputs copied from the
  referenced dataset profiles. They contain per-module forward/backward/retained/parameter bytes
  and the 25%/50%/75%/full budget table.

`useful_data/replay_index.json` indexes all 14 formal experiment/dataset replay datasets
(132 runs total).

## Data Caveats Preserved from the Source

- `moe_knapsack_20r/SleepEDF_sub10` seed 44, budget `0.25xfull`: the source training log and
  `metrics.csv` were partially zero-filled with NUL bytes. The archive removes the NUL bytes,
  reconstructs the 20-round `metrics.csv` from the complete checkpoint evaluation results, and
  recovers `avg_loss` for rounds 17–20. Training loss for rounds 1–16 was not recoverable from the
  source; the replay marks rounds 2–16 under `missing_event_rounds` and keeps `avg_loss: null` for
  rounds 1–16. All 20 rounds of evaluation accuracy and metrics are complete.
- `random_20r`: logs for all three seeds resume at round 11, so per-round pruning events are only
  available from round 11 onward. `checkpoint_results/` contains the evaluated intermediate rounds
  11–19, while `metrics.csv` and the replay accuracy curves cover rounds 0–20 completely. Earlier
  checkpoint evaluation JSONs cannot be reconstructed from the archive because the corresponding
  `*.pt` checkpoints were not saved or are excluded.
- `full_20r`, `memory_20r`, and `static_random_20r` only log submodel changes. The replay
  forward-fills each client's last observed submodel for later rounds and marks those entries with
  `carried_forward: true`; rounds with no direct log event are listed in `missing_event_rounds`.
- Some cross-dataset summaries and figures are intentionally duplicated into both dataset
  directories so that each dataset subtree is self-contained.

## Archive Repairs

- Backfilled top-level `metrics` (primary `raw_meanstd_T8`) in all 360 `moe_knapsack_20r`
  checkpoint JSONs and the 10 evaluation columns in all 18 `runs/.../metrics.csv` files.
- Rebuilt the NUL-damaged `moe_knapsack_20r/SleepEDF_sub10/runs/seed_44/moe_knapsack_0.25xfull/metrics.csv`
  with 20 rounds, complete evaluation metrics, and surviving `avg_loss` for rounds 17–20; stripped the
  NUL bytes from the matching training log.
- Synced `moe_knapsack_20r/{HAR,SleepEDF_sub10}/replay/round_metrics.json` so every round exposes
  `metrics.linear_test_acc` and the recovered round-17 `avg_loss`.
- Updated `manifest.json` sizes, totals, and notes. The original source tree under
  `CSL/log/moe_knapsack_20r_har_sleepedf` remains untouched.

## Exclusion Policy

Only paper/front-end data was copied. The following were deliberately excluded:

- `*.pt` model checkpoints: 2,640 files,
  4,306.44 MB.
- `__pycache__`, `.pyc`, `.lock`, and `.pid` runtime/cache files.
- No original `.log` was skipped: all 172 source log files are below 1 MB and are included
  (173 log copies total because `full_20r/logs/run_suite.log` is shared by both datasets).

The exact target-to-source mapping, file sizes, categories, and exclusion totals are recorded in
`manifest.json`. The source tree `CSL/log/moe_knapsack_20r_har_sleepedf` was left untouched.
