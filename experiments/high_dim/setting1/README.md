# high_dim/setting1

Generate high-dimensional Setting 1 (linear, homoskedastic) data.

This follows the active low-dimensional Settings 1--3 covariate-shift sampler:
draw one finite ``N(0, I_p)`` population, choose an unweighted labeled source
sample, and resample the remaining target pool with weights ``exp(X @ eta)``
using the airfoil-reference max-normalized rejection-thinning algorithm.

The data generator comes from `experiments/simulations/high_dim/setting1/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting high_dim/setting1 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-run
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the experiment guide for radius and output options.
