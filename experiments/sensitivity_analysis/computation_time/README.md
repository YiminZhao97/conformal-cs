# Computation time on Setting 3

```bash
python experiments/run_simulation.py --setting low_dim/setting3 \
  --n-reps 10 --generate-only --output /tmp/timing-data
python experiments/sensitivity_analysis/computation_time/run_timing.py \
  --method scp --n_reps 10 --workers 4 --data_dir /tmp/timing-data/data \
  --result_dir /tmp/timing-results/scp
python experiments/sensitivity_analysis/computation_time/aggregate_results.py \
  --result_dir /tmp/timing-results
python experiments/sensitivity_analysis/computation_time/plot_computation_time.py \
  --result-dir /tmp/timing-results --output-prefix /tmp/timing-results/comparison
```

Repeat the timing command for the method names listed by `--help`. The original
selected radii, split conventions, worker controls, and timing summaries are
preserved. Record hardware, dependency versions, and worker counts alongside
results when comparing timings across machines.
