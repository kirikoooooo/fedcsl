# Covariate-shift results (3 seeds, 3 datasets)

Protocol: FedAvg + local InfoNCE, 10 clients, 5 communication rounds,
5 local epochs, SGD batch size 32, 30% uniform participation (3/10 clients
after round 0), and a clean, untransformed test set. Pure covariate-shift
cells use an IID label split. The downstream evaluator is a fixed linear
probe fitted on the shifted client training data, never on clean training
data. Results are mean plus/minus sample standard deviation over seeds
42, 43, and 44.

The transform is the time-series analogue of the paper's client-rotation
bin: 10 nuisance bins are assigned to clients by a Dirichlet distribution.
For `alpha=0.1`, each client has one active bin; for `alpha=0.5`, two bins;
for `alpha=1`, three bins; for `alpha=10`, every client has the global
uniform marginal over all bins.
The alpha=10 cell preserves the transform family while removing client
concentration, so it is the control for client-specific covariate shift.

## Strong sensor-response shift with an alpha sweep

Strong sensor shift uses channel gain amplitude 0.8, offset amplitude 0.4,
and low-pass sigma 3.0. It models acquisition/sensor differences between
clients rather than a label-conditioned change.

| Dataset | Clean | alpha=0.1 | alpha=0.5 | alpha=1 | alpha=10 | Delta clean 0.1 | Delta clean 0.5 | Delta clean 1 | Delta clean 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilepsy-TSTCC | 0.9720±0.0015 | 0.9386±0.0280 | 0.9662±0.0031 | 0.9652±0.0057 | 0.9667±0.0020 | -0.0335±0.0289 | -0.0058±0.0031 | -0.0068±0.0062 | -0.0054±0.0029 |
| HAR | 0.9457±0.0012 | 0.9122±0.0201 | 0.9083±0.0025 | 0.9154±0.0075 | 0.9147±0.0035 | -0.0335±0.0188 | -0.0374±0.0025 | -0.0303±0.0064 | -0.0310±0.0042 |
| LSST | 0.5512±0.0055 | 0.4954±0.0249 | 0.5103±0.0157 | 0.5112±0.0098 | 0.5088±0.0087 | -0.0558±0.0194 | -0.0410±0.0157 | -0.0400±0.0051 | -0.0424±0.0104 |

The concentration effect below is paired by dataset, severity, and training
seed. Negative values mean that a concentrated nuisance is worse than the
same transform with a global marginal.

| Dataset | alpha=0.1 minus alpha=10 | alpha=0.5 minus alpha=10 | alpha=1 minus alpha=10 |
|---|---:|---:|---:|
| Epilepsy-TSTCC | -0.0281±0.0261 | -0.0004±0.0049 | -0.0014±0.0074 |
| HAR | -0.0025±0.0216 | -0.0064±0.0056 | +0.0007±0.0104 |
| LSST | -0.0134±0.0268 | +0.0015±0.0130 | +0.0024±0.0108 |

### Interpretation

1. Strong sensor-response covariate shift interferes with FedAvg + SSL on all
   three datasets. Clean-test accuracy falls by 3.3 points on Epilepsy and
   HAR at the most concentrated setting, and by 4.0-5.6 points on LSST across
   the sweep.
2. The concentration effect is strongly nonlinear. Alpha=0.5 (two bins,
   bin-client NMI around 0.65) and alpha=1 (three bins, NMI around 0.50) are
   both statistically indistinguishable from the global alpha=10 control on
   Epilepsy and LSST. HAR shows only a small, non-monotonic difference.
3. Alpha=0.1 has one bin per client and bin-client NMI around 0.85. It adds a
   clear extra loss on Epilepsy (-2.81±2.61 points versus alpha=10), a
   directionally consistent but noisy extra loss on LSST (-1.34±2.68), and no
   stable extra loss on HAR (-0.25±2.16).
4. The two- and three-bin manipulations change the nuisance marginal without
   reproducing the alpha=0.1 client-concentration failure. This argues that
   extreme client style concentration, rather than any nonzero client
   correlation, is the relevant failure mode in this construction.
5. On HAR, most of the loss comes from exposing the encoder to the transformed
   marginal at all. On Epilepsy and LSST, the strongest concentration adds
   damage beyond that marginal effect, although the three-seed confidence
   interval is still wide.

## Temporal-scale shift

Temporal resampling changes the effective time scale while mapping every
trace back to its original length. It is a second, geometry-like covariate
shift candidate.

| Dataset | Severity | Clean | Time alpha=0.1 | Time alpha=10 |
|---|---|---:|---:|---:|
| Epilepsy-TSTCC | default, 30% participation | 0.9735 | 0.9735 | 0.9678 |
| Epilepsy-TSTCC | default, full participation | 0.9678 | 0.9665 | — |
| HAR | default, 30% participation | 0.9444 | 0.9427 | 0.9427 |
| HAR | strong (time delta 0.5), 30% participation | 0.9444 | 0.9430 | 0.9440 |

This shift is largely absorbed by the current shapelet/time-pooling
representation. It is a useful negative control, but not a strong
covariate-shift stressor for these datasets. The temporal cells are still a
single seed and should be repeated before making a multi-seed claim.

## Construction checks

- Synthetic audit passed: train sample count is unchanged and the test set is
  never transformed.
- In real pure-covariate runs, label-client NMI is 0.0002-0.0124. LSST is at
  the upper end because it has 14 classes and finite samples; no label-skew
  partition is used in these cells.
- Bin-client NMI separates the intervention cleanly: alpha=0.1 is 0.81-0.89,
  alpha=0.5 is 0.63-0.68, alpha=1 is 0.48-0.52, and alpha=10 is 0.002-0.008.
- The clean reference uses the same client partition, participation pattern,
  optimizer, probe, and seeds as the shifted cells.

## Scope and caveat

This experiment tests FedAvg + local SSL. It shows that label-independent,
client-specific sensor covariate shift can interfere with representation
learning under a clean test distribution. It does not establish the paper's
stronger local-versus-federated comparison; a local-SSL control has not been
run. The pilot uses five rounds and three seeds, so the alpha=0.1 concentration
effect is mechanistically clear on Epilepsy but its confidence interval is
still wide. LSST has three seeds and all four cells but also wide intervals.

## Protocol correction and files

Historical FedAvg runs did not reload the global model at the start of each
round. That is persistent-local training plus server averaging, not FedAvg.
The corrected runner enables `--sync-global-each-round` and true uniform
partial participation via `--select-before-local-training`. Invalid pre-fix
results are archived under `invalid_pre_sync/` and are excluded here.

- `summary.md`, `summary.csv`, `summary.json`: all completed run metrics.
- `wide_tables.md`: compact accuracy and paired-delta tables for all datasets.
- `analysis.md`, `cell_aggregate.csv`: paired deltas, concentration effects,
  and NMI diagnostics.
- `construction_audit.json`: synthetic invariant checks.
- `DESIGN.md`: paper mapping, transform definitions, and commands.
- `runs/`, `logs/`, `meta/`: per-run metrics, training logs, shift audits.
- `paper/2405.02081.pdf`, `paper/2405.02081.txt`: reference paper.
