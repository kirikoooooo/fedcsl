# UEA30 tuned-FedCSL heterogeneity alpha sweep

After the top-10 parameter search completes, each dataset is rerun with its
persisted best config at `alpha={0.05, 0.3, 0.5, 1.0}`. The tuned search already
provides `alpha=0.1` and `alpha=10.0`, so the final table has six points per
dataset: `0.05, 0.1, 0.3, 0.5, 1.0, 10.0`.

Protocol is unchanged from the main comparison: K=10, 20 rounds, seed=42, one
local epoch, frozen encoder, class-stratified 1% linear head with three sampling
seeds, and the full test set.

Outputs:

- `task_logs/uea30_tuned_alpha_sweep/summary.md`
- `task_logs/uea30_tuned_alpha_sweep/summary.json`
- `task_logs/uea30_tuned_alpha_sweep/runs/<Dataset>/`
- `task_logs/uea30_tuned_alpha_sweep/orchestrator.log`

The sweep runs strictly after all ten tuned configs are available and processes
datasets in the same heterogeneity-sensitivity order as the parameter search.
