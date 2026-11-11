# Correlated-covariate extension of Setting 3

Generate the appendix’s correlated Setting 3: Gaussian covariates with
equicorrelation 0.2, 3,000 source and 2,000 target observations.

The data generator comes from `experiments/simulations/low_dim/setting8/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting sensitivity_analysis/correlated_covariates \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-run
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the experiment guide for radius and output options.
