"""Run a resumable entropy-balancing tolerance grid for one domain shift."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
from conformal_cs.benchmarks.run_entropy_balancing_benchmark import run_benchmark  # noqa: E402
from conformal_cs._legacy.entropy_balancing import QUANTILE_METHOD


BALANCE_TOL_GRID = tuple(0.16 + 0.02 * index for index in range(10))
OUTPUT_FILENAME = "entropy_balancing_tolerance_grid_results.npy"


def _prefix(tolerance: float) -> str:
    return f"entropy_balancing_tol{tolerance:g}"


def _atomic_save(path: Path, value: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("wb") as handle:
            np.save(handle, value)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _selected_prefix(results: dict, expected: int) -> tuple[float, str] | None:
    for tolerance in results["balance_tol_grid"]:
        prefix = _prefix(tolerance)
        fallback_key = f"{prefix}_fallback_used"
        status_key = f"{prefix}_solver_status"
        if fallback_key not in results or status_key not in results:
            continue
        fallbacks = np.asarray(results[fallback_key], dtype=bool)
        statuses = np.asarray(results[status_key], dtype=str)
        if (
            len(fallbacks) == expected
            and not np.any(fallbacks)
            and np.all(np.isin(statuses, ["optimal", "optimal_inaccurate"]))
        ):
            return float(tolerance), prefix
    return None


def run_grid(
    data_dir: Path,
    result_dir: Path,
    n_jobs: int,
    tolerances: tuple[float, ...],
    n_reps: int | None,
) -> Path:
    with (data_dir / "simulation_datasets.pkl").open("rb") as handle:
        datasets = pickle.load(handle)
    with (data_dir / "metadata.pkl").open("rb") as handle:
        metadata = pickle.load(handle)
    if n_reps is not None:
        datasets = datasets[:n_reps]

    result_dir.mkdir(parents=True, exist_ok=True)
    output_path = result_dir / OUTPUT_FILENAME
    if output_path.exists():
        results = np.load(output_path, allow_pickle=True).item()
        if results.get("quantile_method") != QUANTILE_METHOD:
            raise ValueError("Saved EB results use a different quantile convention; choose a new result directory")
        saved_grid = tuple(float(value) for value in results["balance_tol_grid"])
        if saved_grid != tolerances:
            raise ValueError(
                f"Saved tolerance grid {saved_grid} does not match {tolerances}"
            )
    else:
        results = {}

    expected = len(datasets)
    results.update(
        {
            "alpha": float(metadata["alpha"]),
            "moment": "both",
            "quantile_method": QUANTILE_METHOD,
            "balance_tol_grid": list(tolerances),
            "selection_rule": (
                "smallest grid tolerance with optimal solver status and zero "
                "fallbacks across all replications"
            ),
            "n_replications": expected,
        }
    )

    for tolerance in tolerances:
        prefix = _prefix(tolerance)
        coverage_key = f"{prefix}_coverage"
        if coverage_key in results and len(results[coverage_key]) == expected:
            print(f"Skipping completed tolerance {tolerance:g}", flush=True)
            continue

        print(f"Running tolerance {tolerance:g}", flush=True)
        tolerance_results = run_benchmark(
            datasets,
            alpha=float(metadata["alpha"]),
            prop_train=0.5,
            moment="both",
            balance_tol=float(tolerance),
            n_jobs=n_jobs,
            method_key=prefix,
        )
        for key, value in tolerance_results.items():
            if key.startswith(f"{prefix}_"):
                results[key] = value

        selected = _selected_prefix(results, expected)
        if selected is not None:
            selected_tolerance, selected_key = selected
            results["selected_balance_tol"] = selected_tolerance
            results["method_key"] = selected_key
            results["method_label"] = (
                f"Entropy Balancing (tol={selected_tolerance:g})"
            )
        _atomic_save(output_path, results)

        coverage = np.asarray(results[coverage_key], dtype=float)
        fallbacks = np.asarray(results[f"{prefix}_fallback_used"], dtype=bool)
        ess = np.asarray(
            results[f"{prefix}_effective_sample_size"], dtype=float
        )
        print(
            f"tol={tolerance:g}: coverage={coverage.mean():.4f}; "
            f"fallbacks={fallbacks.sum()}/{expected}; "
            f"mean ESS={ess.mean():.1f}",
            flush=True,
        )

    selected = _selected_prefix(results, expected)
    if selected is None:
        raise RuntimeError("No tolerance was feasible in every replication")
    selected_tolerance, selected_key = selected
    results["selected_balance_tol"] = selected_tolerance
    results["method_key"] = selected_key
    results["method_label"] = f"Entropy Balancing (tol={selected_tolerance:g})"
    _atomic_save(output_path, results)
    print(f"Selected tolerance {selected_tolerance:g}", flush=True)
    print(f"Saved {output_path}", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
    )
    parser.add_argument("--n-reps", type=int, default=None)
    parser.add_argument(
        "--tolerances",
        type=float,
        nargs="+",
        default=list(BALANCE_TOL_GRID),
    )
    args = parser.parse_args()
    tolerances = tuple(round(float(value), 10) for value in args.tolerances)
    if len(tolerances) != len(set(tolerances)):
        parser.error("--tolerances must not contain duplicates")
    if any(value < 0.0 for value in tolerances):
        parser.error("--tolerances must be nonnegative")
    if tuple(sorted(tolerances)) != tolerances:
        parser.error("--tolerances must be strictly increasing")
    if args.n_reps is not None and args.n_reps <= 0:
        parser.error("--n-reps must be positive")
    run_grid(
        args.data_dir.resolve(),
        args.result_dir.resolve(),
        max(1, int(args.n_jobs)),
        tolerances,
        args.n_reps,
    )


if __name__ == "__main__":
    main()
