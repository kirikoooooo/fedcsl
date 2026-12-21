# FedAvg + SSL under controllable covariate shift

## Question

Does client-specific input nuisance, with the label marginal held fixed,
degrade the clean-test representation learned by FedAvg + local InfoNCE?
This is the time-series analogue of the covariate-shift experiment in
Louizos et al., ICLR 2024, *A Mutual Information Perspective on Federated
Contrastive Learning*.

The paper first splits labels IID across clients, assigns client-specific
rotation bins with a Dirichlet distribution, applies a sampled rotation to
each local image, and evaluates on non-rotated images. The key property is
`p(y|s) = p(y)` while `p(x|y,s)` changes with the client ID `s`. The paper
reports that a global federated objective can be worse than local training
in this setting because client identity is irrelevant to the downstream
label.

## Time-series construction

Pure covariate-shift cells use an IID label split. Ten nuisance bins are
assigned to each client by a symmetric Dirichlet draw. The active bins per
client are:

| Cov alpha | Active bins per client | Interpretation |
|---:|---:|---|
| `< 0.3` | 1 | strong client-style concentration |
| `0.3 .. 1` | 2 | moderate concentration |
| `1 .. 10` | 3 | weak concentration |
| `>= 10` | all 10 | nuisance marginal is global, no client correlation |

Each sample draws a bin from its client's active-bin distribution and then
receives that bin's transform. The test set is never transformed.

### Temporal covariate shift (`time`)

For bin `b` in `[0, B-1]`, severity is

`u_b = 2b/(B-1) - 1`

and the trace is resampled with factor

`f = 1 + delta * (u_b + jitter)`, `delta = 0.25`, `jitter ~ U(-0.02, 0.02)`.

The resampled trace is mapped back to the original length. This changes the
effective temporal scale without changing shape. It is intentionally not a
pure shift: a pure shift can be absorbed by max-pooling or cropping.

### Sensor-response covariate shift (`sensor`)

Each bin selects a deterministic channel gain/offset profile plus a severity
controlled low-pass response. Per-sample gain jitter is 3%. The profile is
shared only inside a client/bin, so it behaves like a sensor or acquisition
domain nuisance. It is not a label-conditioned transform.

### Joint shift

`joint_*` cells keep the original Dirichlet label partition (`alpha=0.1`)
and apply the same client-level nuisance transform. These are secondary
cells for checking whether label skew interacts with the nuisance.

## Federated protocol

- Model: local InfoNCE shapelet SSL from `config/diagnosis_fedavg_ssl_e5.yml`.
- Optimizer: SGD, batch size 32, five local epochs in the initial control.
- FedAvg clients are synchronized to the current global model at the start
  of every local round, with fresh local momentum. Runs produced before this
  correction are archived under `invalid_pre_sync/` and must not be mixed
  with the tables below.
- Labels are unobserved during SSL; the downstream probe is fitted only on
  transformed client training data.
- Probe: the repository's fixed linear probe (`lr=1e-3`, `wd=1e-4`,
  batch 256, 30 epochs), evaluated on the clean test set.
- Full-participation control: every client trains and is aggregated.
- Cross-device control: `--selection-ratio 0.3`, uniform sampling before
  local training. The existing selector samples all clients in round zero;
  later rounds train only the selected 3/10 clients. The pilot with full
  participation is retained as an explicit control.

## Cells

| Cell | Labels | Input transform | Purpose |
|---|---|---|---|
| `clean_iid` | IID | none | clean reference |
| `label_a0.1` | Dirichlet 0.1 | none | label-skew reference |
| `cov_time_a0.01` | IID | extreme one-bin temporal | temporal concentration endpoint |
| `cov_time_a0.1` | IID | strong temporal | temporal-shift stressor |
| `cov_time_a0.5` | IID | two-bin temporal | temporal concentration interpolation |
| `cov_time_a1` | IID | three-bin temporal | temporal concentration interpolation |
| `cov_time_a10` | IID | global temporal | nuisance without client correlation |
| `cov_sensor_a0.1` | IID | strong sensor | primary shift |
| `cov_sensor_a0.01` | IID | extreme one-bin sensor | concentration endpoint |
| `cov_sensor_a0.5` | IID | two-bin sensor | concentration interpolation |
| `cov_sensor_a1` | IID | moderate sensor | concentration interpolation |
| `cov_sensor_a10` | IID | global sensor | nuisance control |
| `joint_time_a0.1` | Dirichlet 0.1 | temporal | label + nuisance interaction |
| `joint_sensor_a0.1` | Dirichlet 0.1 | sensor | label + nuisance interaction |

The causal comparison is `cov_*_a0.1` versus `clean_iid`, while
`cov_*_a10` separates the effect of a transformed marginal from the effect
of client-specific style concentration.

## Diagnostics

Every run records:

- `label_client_nmi`: NMI between sample label and client ID. It should be
  near zero in pure covariate cells.
- `bin_client_nmi`: NMI between the sampled nuisance bin and client ID.
  It should be high for `alpha=0.1` and near zero for global `alpha=10`.
- per-client active bins and bin counts;
- applied temporal-scale mean/std;
- an explicit `test_data_transformed: false` flag.

## Commands

Full participation control:

```bash
python scripts/run_covariate_shift_fedavg_ssl.py \
  --datasets Epilepsy-TSTCC --seeds 42 --rounds 5 --epochs 5 --parallel 2
```

Cross-device covariate-shift pilot:

```bash
python scripts/run_covariate_shift_fedavg_ssl.py \
  --datasets Epilepsy-TSTCC --seeds 42 --rounds 5 --epochs 5 \
  --selection-ratio 0.3 --parallel 1 \
  --cells clean_iid cov_time_a0.1 cov_sensor_a0.1 cov_time_a10 cov_sensor_a10
```

The same runner accepts `--time-delta`, `--gain-amp`, `--offset-amp`, and
`--lowpass-sigma` for a severity sweep. Non-default values are encoded in the
artifact key and summary table.

Rebuild summaries from all completed run files:

```bash
python scripts/run_covariate_shift_fedavg_ssl.py --summarize-only
```

## Outputs

- `summary.md` / `summary.csv` / `summary.json`: all completed runs.
- `RESULTS.md`: compact interpreted comparison and caveats.
- `analysis.md` / `cell_aggregate.csv`: paired clean deltas and NMI checks.
- `runs/<artifact>.json`: parsed metrics plus metadata.
- `meta/<artifact>.json`: shift construction audit.
- `logs/<artifact>.log`: full training log.
- `orchestrator.log`: queue history.
- `paper/`: downloaded paper and extracted text.
- `construction_audit.json`: synthetic invariant checks for label IID,
  client-bin concentration, global-nuisance control, sample count, and clean
  test isolation.

## Interpretation rule

Report a covariate-shift effect only if the pure covariate cells have low
label-client NMI and high bin-client NMI. A drop in `clean_iid` or in the
`a10` global-nuisance controls indicates a generic corruption or training
failure, not the client-specific covariate-shift mechanism.

