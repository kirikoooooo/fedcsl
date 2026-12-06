# UEA30 FedCSL top-10 heterogeneity-sensitive tuning

## Goal

After the FedAvg 1%-label screen finishes, tune FedCSL on the ten datasets whose
20-round 1%-label accuracy changes most between `alpha=0.1` and `alpha=10.0`.
FedCSL must be compared against FedAvg with the same data partition, encoder,
20-round budget, and frozen-encoder 1% linear-head evaluation.

## Sensitivity definition

For each dataset with both FedCSL and FedAvg summaries:

```text
delta_method = accuracy(alpha=0.1) - accuracy(alpha=10.0)
sensitivity = mean(|delta_FedAvg|, |delta_FedCSL|)
```

Datasets are processed in descending sensitivity order. The ranking is persisted
in `task_logs/uea30_tuning/sensitivity_ranking.md` and
`task_logs/uea30_tuning/top10_datasets.json`.

## Search protocol

- 20 federated rounds, K=10, seed=42, one local epoch.
- Same 1% class-stratified linear-head evaluation with three sampling seeds.
- Stage 1 screens eight candidates at `alpha=0.1`.
- Stage 2 evaluates the best two candidates at `alpha=10.0`.
- If no pair beats FedAvg on the two-alpha mean, four fallback candidates are run.
- Selection objective is mean accuracy margin over both alphas; strict wins at
  both alphas are reported separately.

The search varies the scale-loss balance, joint-loss weight, local/global
`gamma`, learning rate, and in fallback cases ACF/beta/base-weight settings.

## Persistence and outputs

- Best per-dataset config: `config/uea30_fedcsl_tuned/<Dataset>.yml`
- Machine-readable results: `task_logs/uea30_tuning/best_params.json`
- Human-readable results: `task_logs/uea30_tuning/summary.md`
- Candidate run cache: `task_logs/uea30_tuning/runs/<Dataset>/`
- Candidate configs: `task_logs/uea30_tuning/candidate_configs/<Dataset>/`

Successful candidate runs are cached. Restarting the orchestrator resumes missing
runs and completed datasets rather than rerunning them.
