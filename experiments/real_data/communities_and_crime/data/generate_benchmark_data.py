"""Create reusable benchmark inputs for the four median-based domain shifts."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


TARGET_COLUMN = "ViolentCrimesPerPop"
SHIFT_SPECS = (
    ("racepctblack", "racepctblack"),
    ("racePctWhite", "racepctwhite"),
    ("racePctHisp", "racepcthisp"),
    ("racePctAsian", "racepctasian"),
)


def _save_pickle(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def generate(
    data_path: Path,
    output_root: Path,
    n_repetitions: int,
    seed_start: int,
    alpha: float,
    selected_slugs: set[str] | None,
) -> None:
    frame = pd.read_csv(data_path)
    if TARGET_COLUMN not in frame:
        raise KeyError(f"Missing target column {TARGET_COLUMN}")

    feature_names = [column for column in frame.columns if column != TARGET_COLUMN]
    if len(frame) != 1994 or len(feature_names) != 122:
        raise ValueError(
            f"Expected 1,994 rows and 122 predictors; found "
            f"{len(frame)} rows and {len(feature_names)} predictors"
        )

    x_all = frame[feature_names].to_numpy(dtype=float)
    y_all = frame[TARGET_COLUMN].to_numpy(dtype=float)
    if not np.isfinite(x_all).all() or not np.isfinite(y_all).all():
        raise ValueError("Benchmark data contain non-finite values")

    seeds = list(range(seed_start, seed_start + n_repetitions))
    for shift_feature, slug in SHIFT_SPECS:
        if selected_slugs is not None and slug not in selected_slugs:
            continue
        shift_index = feature_names.index(shift_feature)
        median = float(np.median(x_all[:, shift_index]))
        source_mask = x_all[:, shift_index] <= median
        target_mask = ~source_mask

        x_source = np.ascontiguousarray(x_all[source_mask])
        y_source = np.ascontiguousarray(y_all[source_mask])
        x_target = np.ascontiguousarray(x_all[target_mask])
        y_target = np.ascontiguousarray(y_all[target_mask])

        # Arrays are deliberately shared by every dictionary. Pickle memoization
        # stores each fixed domain only once while seeds define the random splits.
        datasets = [
            {
                "x": x_source,
                "y": y_source,
                "x00": x_target,
                "y00": y_target,
                "seed": seed,
                "shift_feature": shift_feature,
            }
            for seed in seeds
        ]
        metadata = {
            "experiment": "communities_and_crime",
            "alpha": float(alpha),
            "prop_train": 0.5,
            "n_simulations": n_repetitions,
            "seed_start": seed_start,
            "shift_feature": shift_feature,
            "shift_slug": slug,
            "shift_feature_index": shift_index,
            "shift_median": median,
            "n_rows": len(frame),
            "n_features": len(feature_names),
            "n_source": len(x_source),
            "n_target": len(x_target),
            "feature_names": feature_names,
            "target_column": TARGET_COLUMN,
            "target_support": [0.0, 1.0],
            "source_rule": f"{shift_feature} <= {median:g}",
            "target_rule": f"{shift_feature} > {median:g}",
        }

        split_dir = output_root / slug
        _save_pickle(split_dir / "simulation_datasets.pkl", datasets)
        _save_pickle(split_dir / "metadata.pkl", metadata)
        print(
            f"{slug}: median={median:g}, source={len(x_source)}, "
            f"target={len(x_target)}, replications={n_repetitions}"
        )


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=data_dir / "communities_processed.csv",
    )
    parser.add_argument("--output-root", type=Path, default=data_dir)
    parser.add_argument("--n-repetitions", type=int, default=1000)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--shifts",
        nargs="*",
        choices=[slug for _, slug in SHIFT_SPECS],
        default=None,
    )
    args = parser.parse_args()
    if args.n_repetitions <= 0:
        parser.error("--n-repetitions must be positive")
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must lie strictly between 0 and 1")
    selected = set(args.shifts) if args.shifts else None
    generate(
        args.data_path.resolve(),
        args.output_root.resolve(),
        args.n_repetitions,
        args.seed_start,
        args.alpha,
        selected,
    )


if __name__ == "__main__":
    main()

