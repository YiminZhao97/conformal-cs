# High-dimensional experiments

All three original 400-feature designs are included:

- [Setting 1](setting1/README.md): linear conditional mean and homoskedastic noise.
- [Setting 2](setting2/README.md): nonlinear conditional mean.
- [Setting 3](setting3/README.md): a linear signal plus an exponential term along the shift direction.

Each generator preserves the original source/target sampling, active features,
noise model, and seeds. Each replication has 400 source observations
(200 training / 200 calibration) and 200 target observations. The shared runner
automatically selects the paper’s setting-specific entropy-balancing grid:
HD1 uses tolerances from 0.30 to 3.30, and HD2/HD3 use
`0.55 0.80 0.95 1.20 1.50 2.00 2.50 3.50 5.00 7.50`.
The exact grids are recorded in `experiments/settings.json`.

```bash
python experiments/run_simulation.py --setting high_dim/setting3 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --write-legacy \
  --output /tmp/high3
```

After running all methods with `--write-legacy`, use
`python experiments/high_dim/summarize_results.py --setting-dir /tmp/high3`
to summarize the saved dictionaries. See [the experiment guide](../README.md)
for complete CPCG runs and checkpointing.
