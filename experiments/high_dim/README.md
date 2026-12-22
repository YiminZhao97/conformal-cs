# High-dimensional experiments

All three designs use 400 features. The parameter `GAMMA` is the Euclidean
norm of the shift vector, denoted by `r_eta` in the paper. The first 50
coordinates of the vector are each `GAMMA / sqrt(50)`. The rest are zero.

| Setting | Conditional mean | `GAMMA` |
| --- | --- | ---: |
| [HD1](setting1/README.md) | Linear | 1.5 |
| [HD2](setting2/README.md) | Coordinatewise exponential terms on the first 100 features | 2.0 |
| [HD3](setting3/README.md) | Linear signal plus an exponential term along the unit shift direction | 2.0 |

All three designs use the same sampling procedure, active shift coordinates,
noise distribution, and seeds. Each replication has 400 source observations
(200 training / 200 calibration) and 200 target observations. The shared runner
automatically selects the paper’s setting-specific entropy-balancing grid:
HD1 uses tolerances from 0.30 to 3.30, and HD2/HD3 use
`0.55 0.80 0.95 1.20 1.50 2.00 2.50 3.50 5.00 7.50`.
The exact grids are recorded in `experiments/settings.json`.

## Reproduce the high-dimensional tables

Run from the repository root after following the [installation instructions](../README.md).
Use fresh output directories for HD2 and HD3. Datasets and CPCG checkpoints
from earlier runs with `GAMMA = 3.0` correspond to a different target sample.
The `--data-dir` option reuses the supplied data without regenerating it.

The commands below run all eight methods on seeds 42 through 541 and write
one `RESULTS.md` per setting.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for setting in 1 2 3; do
  output="experiments/high_dim/results/setting${setting}"
  python experiments/run_simulation.py --setting "high_dim/setting${setting}" \
    --n-reps 500 --seed 42 --write-legacy --output "$output" &&
    python experiments/high_dim/summarize_results.py --setting-dir "$output"
done
```

For each fixed-grid method, the main table uses the radius with mean coverage
closest to 0.90 across the 500 replications. This retrospective choice uses
target labels. The DRO-CP-OLS column uses the separate adaptive procedure.
For HD2 the selected DRO-CP radius is 0.005. For HD3 it is 0.050.
Use the full grid and both adaptive DRO-CP rows for the appendix.

For a quick check, use `--n-reps 3` and a separate output directory.
Each method's JSON file records `gamma` for newly generated high-dimensional
data. See the [experiment guide](../README.md) for CPCG checkpointing.
