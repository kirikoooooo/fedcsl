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
| `checkpoint_results/` | Per-round checkpoint evaluation JSON (`seed_*/<run>/round_*.json`), including per-method metrics and, for the main method, inference-probe weight statistics. |
| `runs/` | Per-run `config.json`, `metrics.csv`, and `run_summary.json`. Seeds are normalized to `runs/seed_42/`, `runs/seed_43/`, and `runs/seed_44/` even when seed 42 was originally stored directly under the dataset directory. |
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
  Full method metrics and per-round inference metadata are retained under `metrics` / `inference`.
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

- `moe_knapsack_20r/SleepEDF_sub10` seed 44, budget `0.25xfull`: the source training log only
  contains rounds 1 and 17–20; checkpoint evaluation and round metrics are complete. The replay
  marks rounds 2–16 under `missing_event_rounds`.
- `random_20r` seed-42 logs resume at round 11 in the source data. Early-round pruning events are
  therefore unavailable; metric curves remain complete.
- `full_20r`, `memory_20r`, and `static_random_20r` only log submodel changes. The replay
  forward-fills each client's last observed submodel for later rounds and marks those entries with
  `carried_forward: true`; rounds with no direct log event are listed in `missing_event_rounds`.
- Some cross-dataset summaries and figures are intentionally duplicated into both dataset
  directories so that each dataset subtree is self-contained.

## Exclusion Policy

Only paper/front-end data was copied. The following were deliberately excluded:

- `*.pt` model checkpoints: 2,640 files,
  4,306.44 MB.
- `__pycache__`, `.pyc`, `.lock`, and `.pid` runtime/cache files.
- No original `.log` was skipped: all 172 source log files are below 1 MB and are included
  (173 log copies total because `full_20r/logs/run_suite.log` is shared by both datasets).

The exact target-to-source mapping, file sizes, categories, and exclusion totals are recorded in
`manifest.json`. The source tree `CSL/log/moe_knapsack_20r_har_sleepedf` was left untouched.
