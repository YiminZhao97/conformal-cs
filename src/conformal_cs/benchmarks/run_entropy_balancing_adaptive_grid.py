"""Run adaptive-tolerance entropy balancing for one simulation setting.

For each replication, this runner balances all covariates and selects the
smallest tolerance on a common grid that yields a valid entropy-balancing
solution.  Feasibility depends only on calibration and target covariates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pickle
import sys

import cvxpy as cp
import numpy as np
from sklearn.linear_model import Ridge




from .._legacy.entropy_balancing import (  # noqa: E402
    entropy_balancing_weights,
    knn_test_masses,
    moment_features,
    weighted_quantile_with_infinity,
)


PROP_TRAIN = 0.5
MOMENT = "both"
K_NEIGHBORS = 10
METHOD_KEY = "entropy_balancing_adaptive"
OUTPUT_FILENAME = "entropy_balancing_tolerance_grid_results.npy"
BALANCE_TOL_GRID = (
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
    1.20,
    1.50,
    2.00,
    2.50,
    3.00,
    3.30,
)


def _atomic_save(path: Path, value: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("wb") as handle:
            np.save(handle, value)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _true_coef_info(dataset: dict, p: int) -> tuple[np.ndarray, float]:
    if "true_coef" in dataset:
        return (
            np.asarray(dataset["true_coef"], dtype=float),
            float(dataset["true_intercept"]),
        )
    if p == 4:
        return np.array([27.4, 13.7, 13.7, 13.7]), 210.0
    return np.ones(p), 0.0


def _solve_minimum_tolerance(phi_cal: np.ndarray, target: np.ndarray):
    """Find the minimum scalar tolerance over the probability simplex."""
    weights = cp.Variable(phi_cal.shape[0])
    tolerance = cp.Variable(nonneg=True)
    residual = weights @ phi_cal - target
    problem = cp.Problem(
        cp.Minimize(tolerance),
        [
            cp.sum(weights) == 1.0,
            weights >= 0.0,
            residual <= tolerance,
            residual >= -tolerance,
        ],
    )

    installed = set(cp.installed_solvers())
    for solver in (cp.CLARABEL, cp.ECOS, cp.SCS):
        if solver not in installed:
            continue
        try:
            kwargs = {"solver": solver}
            if solver == cp.SCS:
                kwargs["max_iters"] = 5000
            problem.solve(**kwargs)
            if problem.status in {"optimal", "optimal_inaccurate"}:
                return float(problem.value), str(problem.status)
        except Exception:
            continue
    return float("nan"), str(problem.status or "not_solved")


def _select_grid_weights(
    x_cal: np.ndarray,
    x_test: np.ndarray,
    tolerances: tuple[float, ...],
):
    phi_cal = moment_features(x_cal, moment=MOMENT)
    target = moment_features(x_test, moment=MOMENT).mean(axis=0)
    minimum_tolerance, minimum_status = _solve_minimum_tolerance(phi_cal, target)

    if np.isfinite(minimum_tolerance):
        start = int(np.searchsorted(tolerances, minimum_tolerance - 1e-9))
    else:
        start = 0
    attempts = []
    for tolerance in tolerances[start:]:
        weights, info = entropy_balancing_weights(
            x_cal,
            x_test,
            moment=MOMENT,
            balance_tol=tolerance,
            return_info=True,
        )
        attempts.append((float(tolerance), str(info.status)))
        if not info.fallback_used:
            return {
                "weights": weights,
                "selected_tolerance": float(tolerance),
                "solver_status": str(info.status),
                "fallback_used": False,
                "minimum_tolerance": minimum_tolerance,
                "minimum_tolerance_status": minimum_status,
                "grid_attempts": attempts,
                "phi_cal": phi_cal,
                "target": target,
            }

    weights = np.full(x_cal.shape[0], 1.0 / x_cal.shape[0])
    return {
        "weights": weights,
        "selected_tolerance": float("nan"),
        "solver_status": "no_feasible_grid_tolerance",
        "fallback_used": True,
        "minimum_tolerance": minimum_tolerance,
        "minimum_tolerance_status": minimum_status,
        "grid_attempts": attempts,
        "phi_cal": phi_cal,
        "target": target,
    }


def _benchmark_single(args):
    dataset, alpha, tolerances = args
    seed = int(dataset["seed"])
    x = np.asarray(dataset["x"], dtype=float)
    y = np.asarray(dataset["y"], dtype=float)
    x_test = np.asarray(dataset["x00"], dtype=float)
    y_test = np.asarray(dataset["y00"], dtype=float)

    np.random.seed(seed)
    n_train = int(len(x) * PROP_TRAIN)
    train_indices = np.random.choice(len(x), n_train, replace=False)
    calibration_mask = np.ones(len(x), dtype=bool)
    calibration_mask[train_indices] = False
    x_train = x[train_indices]
    y_train = y[train_indices]
    x_cal = x[calibration_mask]
    y_cal = y[calibration_mask]

    model = Ridge(alpha=1.0).fit(x_train, y_train)
    selection = _select_grid_weights(x_cal, x_test, tolerances)
    weights = np.asarray(selection["weights"], dtype=float)

    calibration_scores = np.abs(y_cal - model.predict(x_cal))
    test_masses = knn_test_masses(x_cal, x_test, weights, K=K_NEIGHBORS)
    augmented_scores = np.append(calibration_scores, np.inf)
    cutoffs = np.asarray(
        [
            weighted_quantile_with_infinity(
                augmented_scores,
                np.append(weights, test_mass),
                alpha,
            )
            for test_mass in test_masses
        ],
        dtype=float,
    )
    predictions = np.asarray(model.predict(x_test), dtype=float)
    lower = predictions - cutoffs
    upper = predictions + cutoffs
    widths = upper - lower

    imbalance = np.abs(
        weights @ selection["phi_cal"] - selection["target"]
    )
    fitted_coef = np.asarray(model.coef_, dtype=float)
    fitted_intercept = float(model.intercept_)
    true_coef, true_intercept = _true_coef_info(dataset, fitted_coef.shape[0])
    ridge_l2_norm = np.linalg.norm(
        np.concatenate([[fitted_intercept], fitted_coef])
        - np.concatenate([[true_intercept], true_coef])
    )

    return {
        "coverage": float(np.mean((lower <= y_test) & (y_test <= upper))),
        "width": float(np.median(widths)),
        "widths_all": widths,
        "fallback_used": bool(selection["fallback_used"]),
        "solver_status": selection["solver_status"],
        "selected_balance_tol": selection["selected_tolerance"],
        "minimum_balance_tol": selection["minimum_tolerance"],
        "minimum_balance_tol_status": selection["minimum_tolerance_status"],
        "grid_attempts": selection["grid_attempts"],
        "effective_sample_size": float(1.0 / np.sum(weights**2)),
        "max_weight": float(np.max(weights)),
        "max_moment_imbalance": float(np.max(imbalance)),
        "mean_moment_imbalance": float(np.mean(imbalance)),
        "ridge_coef": fitted_coef,
        "ridge_intercept": fitted_intercept,
        "ridge_l2_norm": float(ridge_l2_norm),
    }


def _empty_results(metadata: dict, tolerances: tuple[float, ...], expected: int):
    prefix = METHOD_KEY
    return {
        f"{prefix}_coverage": [],
        f"{prefix}_width": [],
        f"{prefix}_widths_all": [],
        f"{prefix}_fallback_used": [],
        f"{prefix}_solver_status": [],
        f"{prefix}_selected_balance_tol": [],
        f"{prefix}_minimum_balance_tol": [],
        f"{prefix}_minimum_balance_tol_status": [],
        f"{prefix}_grid_attempts": [],
        f"{prefix}_effective_sample_size": [],
        f"{prefix}_max_weight": [],
        f"{prefix}_max_moment_imbalance": [],
        f"{prefix}_mean_moment_imbalance": [],
        "ridge_coef": [],
        "ridge_intercept": [],
        "ridge_l2_norm": [],
        "alpha": float(metadata["alpha"]),
        "moment": MOMENT,
        "K": K_NEIGHBORS,
        "balance_tol_grid": list(tolerances),
        "selection_rule": (
            "smallest grid tolerance with a valid entropy-balancing solution, "
            "selected separately in each replication using covariates only"
        ),
        "method_key": METHOD_KEY,
        "method_label": "EB (adaptive tol)",
        "oracle_shift_support": False,
        "balance_feature_indices": None,
        "n_replications": expected,
        "n_completed": 0,
    }


def _append_result(results: dict, value: dict) -> None:
    prefix = METHOD_KEY
    for name in (
        "coverage",
        "width",
        "fallback_used",
        "solver_status",
        "selected_balance_tol",
        "minimum_balance_tol",
        "minimum_balance_tol_status",
        "grid_attempts",
        "effective_sample_size",
        "max_weight",
        "max_moment_imbalance",
        "mean_moment_imbalance",
    ):
        results[f"{prefix}_{name}"].append(value[name])
    results[f"{prefix}_widths_all"].extend(value["widths_all"])
    for name in ("ridge_coef", "ridge_intercept", "ridge_l2_norm"):
        results[name].append(value[name])
    results["n_completed"] = len(results[f"{prefix}_coverage"])


def _print_summary(results: dict) -> None:
    prefix = METHOD_KEY
    coverage = np.asarray(results[f"{prefix}_coverage"], dtype=float)
    widths = np.asarray(results[f"{prefix}_widths_all"], dtype=float)
    fallback = np.asarray(results[f"{prefix}_fallback_used"], dtype=bool)
    selected = np.asarray(
        results[f"{prefix}_selected_balance_tol"], dtype=float
    )
    ess = np.asarray(results[f"{prefix}_effective_sample_size"], dtype=float)
    max_imbalance = np.asarray(
        results[f"{prefix}_max_moment_imbalance"], dtype=float
    )
    finite_widths = widths[np.isfinite(widths)]
    unique_tolerances, tolerance_counts = np.unique(
        selected[np.isfinite(selected)], return_counts=True
    )

    print("\nADAPTIVE ENTROPY BALANCING RESULTS")
    print(f"Replications: {len(coverage)}")
    print(f"Mean coverage: {coverage.mean():.4f}")
    print(f"Mean finite width: {finite_widths.mean():.4f}")
    print(f"Infinite width rate: {np.mean(~np.isfinite(widths)):.4%}")
    print(f"Fallbacks: {fallback.sum()}/{len(fallback)}")
    print(f"Mean ESS: {ess.mean():.2f}")
    print(f"Mean maximum moment imbalance: {max_imbalance.mean():.4f}")
    print("Selected tolerance counts:")
    for tolerance, count in zip(unique_tolerances, tolerance_counts):
        print(f"  {tolerance:g}: {count}")


def run(
    data_dir: Path,
    result_dir: Path,
    tolerances: tuple[float, ...],
    n_jobs: int,
    n_reps: int | None,
    checkpoint_every: int,
) -> Path:
    with (data_dir / "simulation_datasets.pkl").open("rb") as handle:
        datasets = pickle.load(handle)
    with (data_dir / "metadata.pkl").open("rb") as handle:
        metadata = pickle.load(handle)
    if n_reps is not None:
        datasets = datasets[:n_reps]

    expected = len(datasets)
    result_dir.mkdir(parents=True, exist_ok=True)
    output_path = result_dir / OUTPUT_FILENAME
    if output_path.exists():
        results = np.load(output_path, allow_pickle=True).item()
        saved_grid = tuple(float(value) for value in results["balance_tol_grid"])
        if saved_grid != tolerances:
            raise ValueError(
                f"Saved tolerance grid {saved_grid} does not match {tolerances}"
            )
        if int(results["n_replications"]) != expected:
            raise ValueError(
                f"Saved run expects {results['n_replications']} replications, "
                f"not {expected}"
            )
    else:
        results = _empty_results(metadata, tolerances, expected)

    completed = len(results[f"{METHOD_KEY}_coverage"])
    if completed > expected:
        raise ValueError(f"Saved run has {completed} results; expected {expected}")
    print(
        f"Adaptive entropy balancing: {completed}/{expected} complete, "
        f"workers={n_jobs}",
        flush=True,
    )

    remaining_args = [
        (dataset, float(metadata["alpha"]), tolerances)
        for dataset in datasets[completed:]
    ]
    if n_jobs > 1 and remaining_args:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            iterator = pool.map(_benchmark_single, remaining_args, chunksize=1)
            for value in iterator:
                _append_result(results, value)
                if (
                    results["n_completed"] % checkpoint_every == 0
                    or results["n_completed"] == expected
                ):
                    _atomic_save(output_path, results)
                    print(
                        f"Completed {results['n_completed']}/{expected}",
                        flush=True,
                    )
    else:
        for args in remaining_args:
            _append_result(results, _benchmark_single(args))
            if (
                results["n_completed"] % checkpoint_every == 0
                or results["n_completed"] == expected
            ):
                _atomic_save(output_path, results)
                print(f"Completed {results['n_completed']}/{expected}", flush=True)

    _atomic_save(output_path, results)
    _print_summary(results)
    fallback_count = int(np.sum(results[f"{METHOD_KEY}_fallback_used"]))
    if fallback_count:
        raise RuntimeError(
            f"{fallback_count} replications had no valid grid tolerance; "
            f"partial diagnostics were saved to {output_path}"
        )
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
    parser.add_argument("--checkpoint-every", type=int, default=25)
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
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint-every must be positive")

    run(
        args.data_dir.resolve(),
        args.result_dir.resolve(),
        tolerances,
        max(1, int(args.n_jobs)),
        args.n_reps,
        args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
