# low_dim/setting1

Generate paper Setting 1 with a linear conditional mean and homoskedastic noise:

    y = 21 + 2.74*x1 + 1.37*x2 + 1.37*x3 + 1.37*x4 + eps,
    eps ~ N(0, 1).

Covariate shift uses the same exponential-tilt target resampling as
Settings 2 and 3:

    w(x) = exp(x^T alpha),
    alpha = (-1, 0.5, -0.25, -0.1).

The data generator comes from `experiments/simulations/low_dim/setting1/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting low_dim/setting1 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-run
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the experiment guide for radius and output options.
