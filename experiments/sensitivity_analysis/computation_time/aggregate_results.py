"""Aggregate per-method computation-time summaries."""

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


import argparse
import csv
import json
import math
import os


THIS_DIR = str(_REPOSITORY_ROOT / 'experiments/sensitivity_analysis/computation_time')
DEFAULT_RESULT_DIR = os.path.join(THIS_DIR, "res")


SUMMARY_COLUMNS = [
    "method",
    "method_label",
    "radius",
    "n_reps_requested",
    "n_reps_completed",
    "workers",
    "total_wall_seconds",
    "avg_wall_seconds_per_trial",
    "mean_worker_trial_seconds",
    "coverage_mean",
    "finite_width_mean",
    "infinite_interval_pct_mean",
    "all_status_ok",
]


def fmt(value, digits=3):
    if isinstance(value, bool):
        return str(value)
    if value in ("", None):
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def load_summaries(result_dir):
    rows = []
    for name in sorted(os.listdir(result_dir)):
        path = os.path.join(result_dir, name, "summary.json")
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            rows.append(json.load(handle))
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in SUMMARY_COLUMNS})


def write_markdown(path, rows):
    with open(path, "w") as handle:
        handle.write("# Computation Time Summary\n\n")
        handle.write(
            "Average wall time per trial is the timed method wall time divided "
            "by the number of requested replications, excluding Python startup, "
            "module imports, and data loading. All jobs use 4 CPUs, 120G memory, "
            "and a 4-day time limit.\n\n"
        )
        handle.write(
            "| Method | Radius | Reps | Workers | Total wall (s) | Avg wall/trial (s) | "
            "Mean worker trial (s) | Coverage | Finite width | Infinite intervals (%) |\n"
        )
        handle.write(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        )
        for row in rows:
            handle.write(
                f"| {row.get('method_label', row.get('method', ''))} "
                f"| {row.get('radius', '')} "
                f"| {row.get('n_reps_completed', '')}/{row.get('n_reps_requested', '')} "
                f"| {row.get('workers', '')} "
                f"| {fmt(row.get('total_wall_seconds'))} "
                f"| {fmt(row.get('avg_wall_seconds_per_trial'))} "
                f"| {fmt(row.get('mean_worker_trial_seconds'))} "
                f"| {fmt(row.get('coverage_mean'))} "
                f"| {fmt(row.get('finite_width_mean'))} "
                f"| {fmt(row.get('infinite_interval_pct_mean'))} |\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", default=DEFAULT_RESULT_DIR)
    args = parser.parse_args()
    rows = load_summaries(args.result_dir)
    rows.sort(key=lambda row: row.get("method_label", row.get("method", "")))
    os.makedirs(args.result_dir, exist_ok=True)
    write_csv(os.path.join(args.result_dir, "computation_time_summary.csv"), rows)
    write_markdown(os.path.join(args.result_dir, "COMPUTATION_TIME_SUMMARY.md"), rows)
    print(f"Aggregated {len(rows)} method summaries under {args.result_dir}")


if __name__ == "__main__":
    main()
