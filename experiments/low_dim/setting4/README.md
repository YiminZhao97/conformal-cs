# Low-dimensional Setting 4

Generate paper Setting 4 with 3,000 source and 2,000 target observations.
The common runner automatically uses the paper’s validated scaled exact EB
procedure.

The data generator comes from `experiments/simulations/low_dim/setting4_large_sample/data/data_generator.py` in the research project.

From the repository root:

```bash
python experiments/run_simulation.py --setting low_dim/setting4 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/conformal-run
```

Omit `--methods` to include CPCG. Use `--n-reps 500` for the full simulation
count, `--generate-only` to save data without fitting methods, or
`--write-legacy` to save data and the result dictionaries used by the analysis
scripts. See the experiment guide for radius and output options.
