"""Rerun Setting 4 large-sample EB with equivalent scaled moment features.

The affine transform improves numerical conditioning while preserving exact
balance of the span {1, X, X^2} and all Euclidean K-NN rankings. Optimization
uses equality constraints (``balance_tol=0``). A result is published only when
the normalized weights achieve both transformed and original moments within
``FINAL_MOMENT_TOL`` in every one of the 500 replications.
"""

from __future__ import annotations

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pickle
import shutil
import sys

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import Ridge


ROOT = Path(str(_REPOSITORY_ROOT))
from conformal_cs._legacy.entropy_balancing import (  # noqa: E402
    entropy_balancing_weights,
    knn_test_masses,
    moment_features,
    weighted_quantile_with_infinity,
)


CENTER = 10.5
SCALE = 9.5
FINAL_MOMENT_TOL = 1e-6
PROP_TRAIN = 0.5
MOMENT = "both"
K = 10
ALPHA = 0.1
METHOD_KEY = "entropy_balancing_both"


def _moment_error(weights, x_cal, x_test):
    phi_cal = moment_features(x_cal, moment=MOMENT)
    target = np.asarray(moment_features(x_test, moment=MOMENT).mean(axis=0))
    error = np.abs(np.asarray(weights @ phi_cal).reshape(-1) - target.reshape(-1))
    return float(np.max(error)), float(np.mean(error))


def _solve_entropy_dual(x_cal_scaled, x_test_scaled):
    """Solve the same maximum-entropy problem through its smooth dual."""
    phi = np.asarray(moment_features(x_cal_scaled, moment=MOMENT), dtype=float)
    target = np.asarray(
        moment_features(x_test_scaled, moment=MOMENT).mean(axis=0), dtype=float
    )

    def value_gradient(parameter):
        logits = phi @ parameter
        normalizer = logsumexp(logits)
        weights = np.exp(logits - normalizer)
        value = normalizer - target @ parameter
        gradient = weights @ phi - target
        return float(value), gradient

    result = minimize(
        value_gradient,
        np.zeros(phi.shape[1]),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-12, "maxiter": 5000},
    )
    logits = phi @ result.x
    weights = np.exp(logits - logsumexp(logits))
    return weights, result


def _solve_exact_weights(x_cal_scaled, x_test_scaled, x_cal_raw, x_test_raw):
    attempts = []
    accepted = None
    installed = set(cp.installed_solvers())
    solver_specs = [("automatic", None)]
    solver_specs.extend(
        (name, solver)
        for name, solver in (("CLARABEL", cp.CLARABEL), ("SCS", cp.SCS))
        if solver in installed
    )

    for solver_name, solver in solver_specs:
        weights, info = entropy_balancing_weights(
            x_cal_scaled,
            x_test_scaled,
            moment=MOMENT,
            balance_tol=0.0,
            solver=solver,
            return_info=True,
        )
        scaled_max, scaled_mean = _moment_error(
            weights, x_cal_scaled, x_test_scaled
        )
        raw_max, raw_mean = _moment_error(weights, x_cal_raw, x_test_raw)
        valid = (
            not info.fallback_used
            and scaled_max <= FINAL_MOMENT_TOL
            and raw_max <= FINAL_MOMENT_TOL
        )
        attempts.append(
            {
                "solver": solver_name,
                "status": info.status,
                "solver_fallback": bool(info.fallback_used),
                "scaled_max_moment_error": scaled_max,
                "raw_max_moment_error": raw_max,
                "accepted": valid,
            }
        )
        if valid:
            accepted = {
                "weights": weights,
                "solver": solver_name,
                "status": info.status,
                "scaled_max": scaled_max,
                "scaled_mean": scaled_mean,
                "raw_max": raw_max,
                "raw_mean": raw_mean,
            }
            break

    if accepted is None:
        weights, dual = _solve_entropy_dual(x_cal_scaled, x_test_scaled)
        scaled_max, scaled_mean = _moment_error(
            weights, x_cal_scaled, x_test_scaled
        )
        raw_max, raw_mean = _moment_error(weights, x_cal_raw, x_test_raw)
        valid = (
            np.all(np.isfinite(weights))
            and scaled_max <= FINAL_MOMENT_TOL
            and raw_max <= FINAL_MOMENT_TOL
        )
        attempts.append(
            {
                "solver": "scipy_BFGS_dual",
                "status": str(dual.message),
                "solver_fallback": False,
                "scaled_max_moment_error": scaled_max,
                "raw_max_moment_error": raw_max,
                "accepted": bool(valid),
            }
        )
        if valid:
            accepted = {
                "weights": weights,
                "solver": "scipy_BFGS_dual",
                "status": "optimal_dual",
                "scaled_max": scaled_max,
                "scaled_mean": scaled_mean,
                "raw_max": raw_max,
                "raw_mean": raw_mean,
            }

    return accepted, attempts


def benchmark_one(dataset):
    seed = int(dataset["seed"])
    x = np.asarray(dataset["x"], dtype=float)
    y = np.asarray(dataset["y"], dtype=float)
    x_test = np.asarray(dataset["x00"], dtype=float)
    y_test = np.asarray(dataset["y00"], dtype=float)

    np.random.seed(seed)
    n_train = int(len(x) * PROP_TRAIN)
    train_index = np.random.choice(len(x), n_train, replace=False)
    calibration_mask = np.ones(len(x), dtype=bool)
    calibration_mask[train_index] = False

    x_train = x[train_index]
    y_train = y[train_index]
    x_cal = x[calibration_mask]
    y_cal = y[calibration_mask]

    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    scores = np.abs(y_cal - model.predict(x_cal))

    x_cal_scaled = (x_cal - CENTER) / SCALE
    x_test_scaled = (x_test - CENTER) / SCALE
    solution, attempts = _solve_exact_weights(
        x_cal_scaled, x_test_scaled, x_cal, x_test
    )

    fallback_used = solution is None
    if fallback_used:
        weights = np.full(len(x_cal), 1.0 / len(x_cal))
        solver_name = "none"
        solver_status = "all_exact_attempts_failed_validation"
        scaled_max, scaled_mean = _moment_error(
            weights, x_cal_scaled, x_test_scaled
        )
        raw_max, raw_mean = _moment_error(weights, x_cal, x_test)
    else:
        weights = solution["weights"]
        solver_name = solution["solver"]
        solver_status = solution["status"]
        scaled_max = solution["scaled_max"]
        scaled_mean = solution["scaled_mean"]
        raw_max = solution["raw_max"]
        raw_mean = solution["raw_mean"]

    test_masses = knn_test_masses(x_cal_scaled, x_test_scaled, weights, K=K)
    augmented_scores = np.append(scores, np.inf)
    cutoffs = np.empty(len(x_test), dtype=float)
    for index, test_mass in enumerate(test_masses):
        cutoffs[index] = weighted_quantile_with_infinity(
            augmented_scores,
            np.append(weights, test_mass),
            ALPHA,
        )

    predictions = model.predict(x_test)
    lower = predictions - cutoffs
    upper = predictions + cutoffs
    widths = upper - lower

    return {
        "coverage": float(np.mean((lower <= y_test) & (y_test <= upper))),
        "width": float(np.median(widths)),
        "widths_all": widths,
        "fallback_used": fallback_used,
        "solver_status": solver_status,
        "solver_used": solver_name,
        "solver_attempts": attempts,
        "effective_sample_size": float(1.0 / np.sum(weights**2)),
        "max_weight": float(np.max(weights)),
        "scaled_max_moment_error": scaled_max,
        "scaled_mean_moment_error": scaled_mean,
        "raw_max_moment_error": raw_max,
        "raw_mean_moment_error": raw_mean,
        "ridge_coef": model.coef_,
        "ridge_intercept": float(model.intercept_),
    }


def _collect(rows, metadata):
    key = METHOD_KEY
    results = {
        f"{key}_coverage": [row["coverage"] for row in rows],
        f"{key}_width": [row["width"] for row in rows],
        f"{key}_widths_all": np.concatenate(
            [row["widths_all"] for row in rows]
        ).tolist(),
        f"{key}_fallback_used": [row["fallback_used"] for row in rows],
        f"{key}_solver_status": [row["solver_status"] for row in rows],
        f"{key}_solver_used": [row["solver_used"] for row in rows],
        f"{key}_solver_attempts": [row["solver_attempts"] for row in rows],
        f"{key}_effective_sample_size": [
            row["effective_sample_size"] for row in rows
        ],
        f"{key}_max_weight": [row["max_weight"] for row in rows],
        f"{key}_max_moment_imbalance": [
            row["raw_max_moment_error"] for row in rows
        ],
        f"{key}_mean_moment_imbalance": [
            row["raw_mean_moment_error"] for row in rows
        ],
        f"{key}_scaled_max_moment_error": [
            row["scaled_max_moment_error"] for row in rows
        ],
        f"{key}_scaled_mean_moment_error": [
            row["scaled_mean_moment_error"] for row in rows
        ],
        "ridge_coef": [row["ridge_coef"] for row in rows],
        "ridge_intercept": [row["ridge_intercept"] for row in rows],
        "alpha": float(metadata["alpha"]),
        "moment": MOMENT,
        "K": K,
        "balance_tol": 0.0,
        "final_moment_tolerance": FINAL_MOMENT_TOL,
        "balance_transform": {
            "formula": "(X - 10.5) / 9.5",
            "center": CENTER,
            "scale": SCALE,
            "reason": (
                "Equivalent preconditioning for exact first/second moments; "
                "preserves Euclidean K-NN rankings"
            ),
        },
        "method_key": key,
        "method_label": "Entropy Balancing (both; scaled exact)",
        "oracle_shift_support": False,
        "balance_feature_indices": None,
    }
    return results


def _print_summary(results):
    key = METHOD_KEY
    coverage = np.asarray(results[f"{key}_coverage"])
    width = np.asarray(results[f"{key}_width"])
    fallback = np.asarray(results[f"{key}_fallback_used"], dtype=bool)
    raw_error = np.asarray(results[f"{key}_max_moment_imbalance"])
    scaled_error = np.asarray(results[f"{key}_scaled_max_moment_error"])
    print("\nENTROPY BALANCING SCALED-EXACT RERUN", flush=True)
    print(f"Replications: {len(coverage)}", flush=True)
    print(f"Mean coverage: {coverage.mean():.6f}", flush=True)
    print(f"Mean median width: {width.mean():.6f}", flush=True)
    print(f"Fallbacks: {fallback.sum()}/{len(fallback)}", flush=True)
    print(f"Maximum scaled moment error: {scaled_error.max():.12g}", flush=True)
    print(f"Maximum original moment error: {raw_error.max():.12g}", flush=True)
    print(
        f"Solvers: {dict(Counter(results[f'{key}_solver_used']))}", flush=True
    )
    print(
        f"Statuses: {dict(Counter(results[f'{key}_solver_status']))}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    with (args.data_dir / "simulation_datasets.pkl").open("rb") as handle:
        datasets = pickle.load(handle)
    with (args.data_dir / "metadata.pkl").open("rb") as handle:
        metadata = pickle.load(handle)

    if len(datasets) != 500:
        raise ValueError(f"Expected 500 replications; found {len(datasets)}")
    if int(metadata["n_source"]) != 3000 or int(metadata["n_target"]) != 2000:
        raise ValueError("Expected the Setting 4 large-sample 3000/2000 design")
    if float(metadata["alpha"]) != ALPHA:
        raise ValueError(f"Expected alpha={ALPHA}; found {metadata['alpha']}")

    n_jobs = args.n_jobs
    if n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    n_jobs = max(1, int(n_jobs))
    print(f"Running 500 fixed datasets with {n_jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        rows = []
        for index, row in enumerate(pool.map(benchmark_one, datasets)):
            rows.append(row)
            if (index + 1) % 25 == 0:
                print(f"Completed {index + 1}/500", flush=True)

    results = _collect(rows, metadata)
    _print_summary(results)

    args.result_dir.mkdir(parents=True, exist_ok=True)
    candidate = args.result_dir / "entropy_balancing_scaled_exact_candidate.npy"
    np.save(candidate, results)

    fallback = np.asarray(
        results[f"{METHOD_KEY}_fallback_used"], dtype=bool
    )
    scaled_error = np.asarray(
        results[f"{METHOD_KEY}_scaled_max_moment_error"], dtype=float
    )
    raw_error = np.asarray(
        results[f"{METHOD_KEY}_max_moment_imbalance"], dtype=float
    )
    if fallback.any() or scaled_error.max() > FINAL_MOMENT_TOL or raw_error.max() > FINAL_MOMENT_TOL:
        raise RuntimeError(
            "Candidate failed final validation; standard EB result was not replaced"
        )

    destination = args.result_dir / "entropy_balancing_benchmark_results.npy"
    archive = args.result_dir / "entropy_balancing_benchmark_results_raw_unscaled.npy"
    if destination.exists() and not archive.exists():
        shutil.copy2(destination, archive)
    candidate.replace(destination)
    print(f"Validated result published to {destination}", flush=True)
    if archive.exists():
        print(f"Previous unscaled result archived at {archive}", flush=True)


if __name__ == "__main__":
    main()
