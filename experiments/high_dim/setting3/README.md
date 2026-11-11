# high_dim/setting3

Generate high-dimensional Setting 3 (shift-direction nonlinearity) data.

The covariate-shift sampler matches the active low-dimensional Settings 1--3:
an unweighted source is selected from one finite Gaussian population and the
remaining target pool is resampled with exponential-tilt weights by the
airfoil-reference max-normalized rejection-thinning algorithm.

The data generator comes from `experiments/simulations/high_dim/setting3/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting high_dim/setting3 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-run
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the experiment guide for radius and output options.
