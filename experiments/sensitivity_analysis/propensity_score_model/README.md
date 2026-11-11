# Propensity-model sensitivity: Setting 3

Generate a baseline with the same datasets:

```bash
python experiments/run_simulation.py --setting low_dim/setting3 --n-reps 3 \
  --methods core wrcp iso_drl --write-legacy --output /tmp/propensity-base
python experiments/sensitivity_analysis/propensity_score_model/run_propensity_score_sensitivity.py \
  --analysis both --task all --n_reps 3 --n_jobs 1 \
  --data_dir /tmp/propensity-base/data --source_result_dir /tmp/propensity-base/res \
  --result_dir /tmp/propensity-results
```

The original logistic/default comparisons, nuisance fits, and result reuse are
preserved. Use 500 repetitions for the full analysis; `--rhos` overrides its
grid. Results and the combined CSV summary are written under `--result_dir`.

The paper compares both propensity specifications at `rho=0.05` for iso-DRL
and `rho=0.005` for WRCP. Use those rows from the saved six-radius sweep.
