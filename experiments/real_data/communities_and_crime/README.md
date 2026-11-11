# Communities and Crime

The original preparation pipeline downloads the UCI archive, drops its five
identifier columns, imputes predictor medians, and preserves the normalized
`ViolentCrimesPerPop` outcome. The benchmark has 1,994 observations and 122
predictors. Each domain split uses the median of one of `racepctblack`,
`racePctWhite`, `racePctHisp`, and `racePctAsian`.

```bash
python experiments/real_data/communities_and_crime/data/prepare_data.py
python experiments/real_data/communities_and_crime/data/generate_benchmark_data.py \
  --n-repetitions 1000
python experiments/run_simulation.py \
  --data-dir experiments/real_data/communities_and_crime/data/racepctblack \
  --n-reps 3 --methods core cpcg dro_cp iso_drl wrcp --write-legacy \
  --rhos 0.005 0.01 0.015 0.02 0.025 0.05 0.1 \
  --output /tmp/crime-racepctblack
```

Run entropy balancing separately using the paper’s tolerance grid:

```bash
python experiments/real_data/communities_and_crime/run_entropy_balancing_grid.py \
  --data-dir experiments/real_data/communities_and_crime/data/racepctblack \
  --result-dir /tmp/crime-racepctblack/res --n-reps 3
```

Repeat for `racepctwhite`, `racepcthisp`, and `racepctasian`. Use `--n-reps 1000`
in both commands for the complete design. EB selects the smallest tolerance
with valid fits in all repetitions; the paper’s grid is
`0.16 0.18 0.20 0.22 0.24 0.26 0.28 0.30 0.32 0.34`.
A three-repetition check does not reproduce that full-data selection.
`summarize_results.py` validates and summarizes the four completed result sets.
The summary expects a single experiment directory containing
`data/<partition>/metadata.pkl` and `res/<partition>/*_results.npy` for all four
partitions, with the full repetition count. Its `--experiment-dir` argument
selects that directory.

The source/target median split creates non-overlapping support on the selected
coordinate; predictors, outcomes, and interval widths retain the original
conventions. Preparation and generated datasets are local outputs.
