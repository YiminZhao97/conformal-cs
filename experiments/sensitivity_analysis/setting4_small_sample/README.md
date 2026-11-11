# DRP sample-size comparison in Setting 4

The appendix compares the earlier 500-source / 200-target Setting 4 with the
main paper’s 3,000-source / 2,000-target version. Both use the same uniform
covariate distributions and conditional outcome model, with 500 replications.

```bash
python experiments/run_simulation.py --setting sensitivity_analysis/setting4_small_sample \
  --n-reps 500 --methods core --output /tmp/setting4-small
python experiments/run_simulation.py --setting low_dim/setting4 \
  --n-reps 500 --methods core --output /tmp/setting4-main
```

`core` runs DRP, WCP, and SCP. Compare the `drp_coverage`, `drp_widths_all`,
and fallback diagnostics in the two `core.npz` files. Use `--n-reps 3` for a
short run. The small-sample generator comes from the research project’s
`experiments/simulations/low_dim/setting4/data/data_generator.py`.
