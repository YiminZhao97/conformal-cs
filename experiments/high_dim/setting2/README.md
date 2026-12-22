# high_dim/setting2

HD2 applies the exponential function to the first 100 features in the
conditional mean. The target shift has norm `GAMMA = 2.0` and acts on
the first 50 features.

The covariate-shift sampler matches the active low-dimensional Settings 1--3:
an unweighted source is selected from one finite Gaussian population and the
remaining target pool is resampled with exponential-tilt weights by the
airfoil-reference max-normalized rejection-thinning algorithm.

The data generator comes from `experiments/simulations/high_dim/setting2/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting high_dim/setting2 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-hd2
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the [full replication commands](../README.md#reproduce-the-high-dimensional-tables).
