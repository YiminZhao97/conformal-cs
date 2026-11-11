# Radius sensitivity on Setting 3

```bash
python experiments/run_simulation.py --setting low_dim/setting3 \
  --n-reps 3 --generate-only --output /tmp/radius-data
python experiments/sensitivity_analysis/radius/run_radius_sensitivity.py \
  --n_reps 3 --data_dir /tmp/radius-data/data --result_dir /tmp/radius-results
```

The paper’s radius grid is `0.005 0.01 0.015 0.02 0.025 0.05`. DRO-CP uses
chi-squared divergence; iso-DRL and WRCP use KL divergence and logistic
propensity models. The summary reports coverage, pooled finite interval widths,
and the percentage of infinite intervals. Use 500 repetitions for the paper
analysis. Run `--help` for method/radius selection.
