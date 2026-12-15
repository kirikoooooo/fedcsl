# FedAvg UEA30 heterogeneity × downstream label ratio

Updated: 2026-12-08T11:44:35+00:00

Protocol: reuse 20-round FedAvg checkpoints, freeze the encoder, extract features once per checkpoint, train a linear head for each labeled fraction, and evaluate the full test set (3 class-stratified subset seeds).

- Completed ratio cells: 1060/1080
- Completed datasets: 29/30
- `1%` cells reuse the existing sweep and are not rerun.
- Raw results: `ft_ratios/runs/<dataset>/a<alpha>.json`
- Full logs: `ft_ratios/logs/<dataset>/a<alpha>.log`

## Tables by label ratio

- [1%](tables/ratio_1pct.md)
- [5%](tables/ratio_5pct.md)
- [10%](tables/ratio_10pct.md)
- [20%](tables/ratio_20pct.md)
- [50%](tables/ratio_50pct.md)
- [100%](tables/ratio_100pct.md)
