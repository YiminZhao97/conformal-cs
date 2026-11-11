# Low-dimensional experiments

These four directories match the setting numbers in the main manuscript.

| Setting | Covariate shift | Conditional mean | Noise | Ridge specification |
| --- | --- | --- | --- | --- |
| [1](setting1/README.md) | Exponential target resampling from `N(0, I4)` | `21 + 2.74*X1 + 1.37*X2 + 1.37*X3 + 1.37*X4` | `N(0, 1)` | Correct |
| [2](setting2/README.md) | Exponential target resampling from `N(0, I4)` | `21 + 2.74*exp(X1) + 1.37*X2 + 1.37*X3^2 + 1.37*X4` | `N(0, 1)` | Misspecified |
| [3](setting3/README.md) | Exponential target resampling from `N(0, I4)` | Same as Setting 2 | `(1 + 3*X1^2) N(0, 1)` | Misspecified |
| [4](setting4/README.md) | `Uniform(1,20)^5` source, `Uniform(10,20)^5` target | `X1 + X2 + X3 + X4 + X5` | `sqrt(2 + X1^2) N(0, 1)` | Correct mean, changing residual scale |

All four main settings have 3,000 source observations (1,500 training and 1,500
calibration) and 2,000 target observations, with 500 replications and nominal
coverage 0.90. Settings 1–3 have four covariates; Setting 4 has five.

The shared runner applies the paper’s validated scaled exact entropy-balancing
procedure automatically in Setting 4. The appendix’s smaller Setting 4 and
correlated Setting 3 are in [sensitivity_analysis](../sensitivity_analysis/README.md).

```bash
python experiments/run_simulation.py --setting low_dim/setting4 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/low4
```

Every generated design is listed by `python experiments/run_simulation.py
--list-settings`. See [the experiment guide](../README.md) for saving data,
legacy result dictionaries, plotting, and complete repetitions.

`setting4/run_entropy_balancing_scaled.py` also provides the original full
500-replication scaled EB runner. Use `--help` for its data and result paths.
