# Experiments

Run all commands from the repository root after installing:

```bash
python -m pip install -c reproducibility/constraints.txt '.[all,experiments]'
```

| Directory | Contents |
| --- | --- |
| [low_dim](low_dim/README.md) | Paper Settings 1–4; 3,000 source / 2,000 target observations |
| [high_dim](high_dim/README.md) | Settings 1–3 with 400 features |
| [real_data](real_data/README.md) | Communities and Crime; four median-based domain partitions |
| [sensitivity_analysis](sensitivity_analysis/README.md) | Propensity models, robustness radii, timing, sample size, and correlated covariates |

The simulation settings follow `manuscript.tex` at Overleaf commit `53ca927`.
The [high-dimensional guide](high_dim/README.md) describes the revised HD2
and HD3 shift norm of 2.0 and the commands to reproduce the tables.
[The setting catalog](settings.json) records the original source
paths. Main Setting 4 uses the original `setting4_large_sample` generator; the
older 500/200 version is under `sensitivity_analysis/setting4_small_sample`.
The correlated Setting 3 appendix uses the original `setting8` generator under
`sensitivity_analysis/correlated_covariates`.

## Generate and run simulations

```bash
python experiments/run_simulation.py --list-settings
python experiments/run_simulation.py --setting low_dim/setting2 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/low2
python experiments/run_simulation.py --setting high_dim/setting2 \
  --n-reps 3 --output /tmp/high2
```

Omitting `--methods` runs all eight methods. `core` means DRP/WCP/SCP. Use
`--n-reps 500` for the original simulation repetition count. Seeds start at 42;
`--seed` changes the first seed. The default robust radius grid is
`0.005 0.01 0.015 0.02 0.025 0.05`; `--rhos` selects another grid. High-dimensional
simulations use the paper’s setting-specific adaptive entropy-balancing grids.
Setting 4 uses scaled exact entropy balancing with validation on both original
and transformed moment scales.
Full CPCG runs can take substantially longer than the other methods.

`settings.json` lists nine generators: four main low-dimensional designs,
three high-dimensional designs, and two appendix variants. The common runner
uses the packaged manuscript benchmark protocols. The real-data and sensitivity
guides specify their separate preparation and analysis commands.

## Generate data for downstream analyses

```bash
python experiments/run_simulation.py --setting low_dim/setting3 \
  --n-reps 3 --generate-only --output /tmp/setting3-data
python experiments/run_simulation.py --data-dir /tmp/setting3-data/data \
  --n-reps 3 --methods core wrcp iso_drl --write-legacy --output /tmp/setting3-base
```

`--generate-only` writes `data/simulation_datasets.pkl` and `data/metadata.pkl`
using the setting's current generator. `--write-legacy` additionally writes
method dictionaries under `res/`, as expected by the sensitivity, plotting, and
summary scripts. Without that option, results are numeric/string NPZ arrays and
JSON metadata. Pickle/NumPy object archives should come from your own runs or a
trusted source. Existing output files require an explicit `--overwrite`.

For a fresh baseline including both data and results, use `--setting` together
with `--write-legacy`. For prepared real-data inputs, supply `--data-dir`;
`--entropy-mode fixed|adaptive|scaled` selects entropy behavior explicitly.
Data saved by this runner retain their setting identifier, so later runs select
the same entropy configuration automatically. Communities and Crime uses a
separate tolerance-grid runner and a seven-value radius grid; follow its guide.

`run_cpcg_distributed.py` preserves resumable CPCG batching and checkpoint
assembly. Run it with `--help` for worker and batch controls. It imports the
installed package and accepts explicit data/result directories. Site-specific
scheduler partitions, email addresses, job IDs, raw datasets, trained models,
and previously generated result files are not required by these source files.

## Validation scope

`SOURCE_MANIFEST.json` records the origin and hashes of migrated sources.
The seed-42 checks use the original research implementations with the paper's
parameters, including explicit `gamma=2.0` for HD2 and HD3. Reference values in
`tests/experiment_reference.json` exercise each design in portable tests.
See [validation scope](../reproducibility/VALIDATION.md) for package checks and
archived-result comparisons. These checks do not constitute a full rerun of
every 500-replication simulation or 1,000-repetition real-data experiment.
