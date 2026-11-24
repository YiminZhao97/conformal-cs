"""
Benchmark entropy-balanced weighted split conformal prediction.

This script is shared by the Kang-Schafer settings and the heteroskedasticity
setting. It follows the same source-domain train/calibration split as
run_benchmark.py, then uses a calibration-only entropy-balanced quantile.
"""

import argparse
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np
from sklearn.linear_model import Ridge




from .._legacy.entropy_balancing import (
    QUANTILE_METHOD,
    entropy_balanced_split_conformal_intervals,
    moment_features,
)


PROP_TRAIN = 0.5
DATA_DIR = 'data'


def _true_coef_info(dataset, p: int):
    if "true_coef" in dataset:
        return np.asarray(dataset["true_coef"]), float(dataset["true_intercept"])
    if p == 4:
        return np.array([27.4, 13.7, 13.7, 13.7]), 210.0
    return np.ones(p), 0.0


def benchmark_single_dataset(
    dataset,
    alpha: float = 0.1,
    prop_train: float = 0.5,
    moment: str = "both",
    K: Optional[int] = None,
    balance_tol: float = 0.0,
    balance_feature_indices=None,
):
    seed = dataset["seed"]
    x = dataset["x"]
    y = dataset["y"]
    x00 = dataset["x00"]
    y00 = dataset["y00"]

    np.random.seed(seed)

    n_train0 = int(len(x) * prop_train)
    ind_train0 = np.random.choice(len(x), n_train0, replace=False)
    x_train0 = x[ind_train0]
    y_train0 = y[ind_train0]

    ind_val0 = np.array([i for i in range(len(x)) if i not in ind_train0])
    x_val0 = x[ind_val0]
    y_val0 = y[ind_val0]

    ridge_r = Ridge(alpha=1.0)
    ridge_r.fit(x_train0, y_train0)

    fitted_coef = ridge_r.coef_
    fitted_intercept = ridge_r.intercept_
    true_coef, true_intercept = _true_coef_info(dataset, fitted_coef.shape[0])
    ridge_l2_norm = np.linalg.norm(
        np.concatenate([[fitted_intercept], fitted_coef])
        - np.concatenate([[true_intercept], true_coef])
    )

    lower, upper, _, info = entropy_balanced_split_conformal_intervals(
        ridge_r,
        x_val0,
        y_val0,
        x00,
        alpha=alpha,
        K=K,
        moment=moment,
        balance_tol=balance_tol,
        balance_feature_indices=balance_feature_indices,
        return_info=True,
    )

    widths = upper - lower
    selected_x_val0 = x_val0
    selected_x00 = x00
    if balance_feature_indices is not None:
        selected_x_val0 = x_val0[:, balance_feature_indices]
        selected_x00 = x00[:, balance_feature_indices]
    balance_weights = np.asarray(info["global_weights"], dtype=float)
    phi_cal = moment_features(selected_x_val0, moment=moment)
    target_moments = moment_features(selected_x00, moment=moment).mean(axis=0)
    moment_imbalance = np.abs(balance_weights @ phi_cal - target_moments)
    effective_sample_size = 1.0 / np.sum(balance_weights**2)
    return {
        "coverage": np.mean((lower <= y00) & (y00 <= upper)),
        "width": np.median(widths),
        "lower": lower,
        "upper": upper,
        "fallback_used": info["entropy_balance"].fallback_used,
        "solver_status": info["entropy_balance"].status,
        "effective_sample_size": effective_sample_size,
        "max_weight": float(np.max(balance_weights)),
        "max_moment_imbalance": float(np.max(moment_imbalance)),
        "mean_moment_imbalance": float(np.mean(moment_imbalance)),
        "ridge_coef": fitted_coef,
        "ridge_intercept": fitted_intercept,
        "ridge_l2_norm": ridge_l2_norm,
    }


def _benchmark_worker(args):
    (dataset, alpha, prop_train, moment, K, balance_tol,
     balance_feature_indices) = args
    return benchmark_single_dataset(
        dataset,
        alpha=alpha,
        prop_train=prop_train,
        moment=moment,
        K=K,
        balance_tol=balance_tol,
        balance_feature_indices=balance_feature_indices,
    )


def _method_key(moment: str) -> str:
    return f"entropy_balancing_{moment}"


def run_benchmark(
    datasets,
    alpha: float = 0.1,
    prop_train: float = 0.5,
    moment: str = "both",
    K: Optional[int] = None,
    balance_tol: float = 0.0,
    n_jobs: int = 1,
    balance_feature_indices=None,
    method_key: Optional[str] = None,
):
    n_simulations = len(datasets)
    key = method_key or _method_key(moment)

    results = {
        "quantile_method": QUANTILE_METHOD,
        f"{key}_coverage": [],
        f"{key}_width": [],
        f"{key}_widths_all": [],
        f"{key}_fallback_used": [],
        f"{key}_solver_status": [],
        f"{key}_effective_sample_size": [],
        f"{key}_max_weight": [],
        f"{key}_max_moment_imbalance": [],
        f"{key}_mean_moment_imbalance": [],
        "ridge_coef": [],
        "ridge_intercept": [],
        "ridge_l2_norm": [],
    }

    print(f"Running entropy balancing benchmark on {n_simulations} datasets...")
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Moment constraint: {moment}")
    print("Quantile: calibration scores only (no test-point mass)")
    print(f"Balance tolerance: {balance_tol}")
    if balance_feature_indices is None:
        print("Balance covariates: all")
    else:
        print(f"Balance covariates: {len(balance_feature_indices)} oracle-selected")
    print(f"Parallel workers: {n_jobs}")
    print("-" * 72)

    worker_args = [
        (dataset, alpha, prop_train, moment, K, balance_tol,
         balance_feature_indices)
        for dataset in datasets
    ]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            iterator = pool.map(_benchmark_worker, worker_args)
            for i, sim in enumerate(iterator):
                _append_result(results, key, sim)
                if (i + 1) % 25 == 0 or (i + 1) == n_simulations:
                    print(f"Completed {i+1}/{n_simulations}", flush=True)
    else:
        for i, args in enumerate(worker_args):
            sim = _benchmark_worker(args)
            _append_result(results, key, sim)
            if (i + 1) % 25 == 0 or (i + 1) == n_simulations:
                print(f"Completed {i+1}/{n_simulations}", flush=True)

    return results


def _append_result(results, key: str, sim):
    results[f"{key}_coverage"].append(sim["coverage"])
    results[f"{key}_width"].append(sim["width"])
    results[f"{key}_widths_all"].extend(sim["upper"] - sim["lower"])
    results[f"{key}_fallback_used"].append(sim["fallback_used"])
    results[f"{key}_solver_status"].append(sim["solver_status"])
    results[f"{key}_effective_sample_size"].append(
        sim["effective_sample_size"]
    )
    results[f"{key}_max_weight"].append(sim["max_weight"])
    results[f"{key}_max_moment_imbalance"].append(
        sim["max_moment_imbalance"]
    )
    results[f"{key}_mean_moment_imbalance"].append(
        sim["mean_moment_imbalance"]
    )
    results["ridge_coef"].append(sim["ridge_coef"])
    results["ridge_intercept"].append(sim["ridge_intercept"])
    results["ridge_l2_norm"].append(sim["ridge_l2_norm"])


def print_summary(results, alpha: float = 0.1, moment: str = "both",
                  method_key: Optional[str] = None):
    key = method_key or _method_key(moment)
    cov = np.asarray(results[f"{key}_coverage"], dtype=float)
    wid = np.asarray(results[f"{key}_width"], dtype=float)
    fallback = np.asarray(results[f"{key}_fallback_used"], dtype=bool)
    ess = np.asarray(results[f"{key}_effective_sample_size"], dtype=float)
    max_imbalance = np.asarray(
        results[f"{key}_max_moment_imbalance"], dtype=float
    )
    statuses, counts = np.unique(results[f"{key}_solver_status"], return_counts=True)

    print("\n" + "=" * 72)
    print("ENTROPY BALANCING BENCHMARK RESULTS")
    print("=" * 72)
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Number of replications: {len(cov)}")
    print(f"Moment constraint: {moment}")
    print("-" * 72)
    print(f"Mean coverage: {np.mean(cov):.4f} (SD: {np.std(cov):.4f})")
    print(f"Mean width:    {np.mean(wid):.4f} (SD: {np.std(wid):.4f})")
    print(f"Fallback rate: {np.mean(fallback):.4%}")
    print(f"Mean effective sample size: {np.mean(ess):.2f}")
    print(f"Mean maximum moment imbalance: {np.mean(max_imbalance):.6f}")
    print("Solver statuses:")
    for status, count in zip(statuses, counts):
        print(f"  {status}: {count}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark entropy-balanced conformal prediction."
    )
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--result_dir", type=str, default=".")
    parser.add_argument("--moment", type=str, default="both",
                        choices=["mean", "second", "both"])
    parser.add_argument("--K", type=int, default=None, help="Deprecated and ignored")
    parser.add_argument("--balance_tol", type=float, default=0.0)
    parser.add_argument(
        "--oracle-shift-support",
        action="store_true",
        help=(
            "Balance only covariates with nonzero shift_eta in metadata and "
            "save entropy_balancing_oracle_benchmark_results.npy."
        ),
    )
    parser.add_argument("--n_reps", type=int, default=None,
                        help="If set, run only the first N datasets.")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Parallel worker count. Defaults to SLURM_CPUS_PER_TASK or 1.")
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)

    datasets_path = os.path.join(args.data_dir, "simulation_datasets.pkl")
    metadata_path = os.path.join(args.data_dir, "metadata.pkl")

    if not os.path.exists(datasets_path):
        print(f"ERROR: Datasets not found at {datasets_path}")
        sys.exit(1)

    print("Loading datasets...")
    with open(datasets_path, "rb") as f:
        datasets = pickle.load(f)
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    if args.n_reps is not None:
        datasets = datasets[:args.n_reps]

    n_jobs = args.n_jobs
    if n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    n_jobs = max(1, int(n_jobs))

    balance_feature_indices = None
    method_key = None
    method_label = f"Entropy Balancing ({args.moment})"
    output_filename = "entropy_balancing_benchmark_results.npy"
    if args.oracle_shift_support:
        if "shift_eta" not in metadata:
            raise KeyError(
                "--oracle-shift-support requires shift_eta in metadata.pkl"
            )
        shift_eta = np.asarray(metadata["shift_eta"], dtype=float).reshape(-1)
        balance_feature_indices = np.flatnonzero(shift_eta != 0.0)
        if balance_feature_indices.size == 0:
            raise ValueError("shift_eta has no nonzero covariates to balance")
        if balance_feature_indices.max() >= datasets[0]["x"].shape[1]:
            raise ValueError("shift_eta is incompatible with dataset covariates")
        method_key = "entropy_balancing_oracle"
        method_label = "EB (oracle)"
        output_filename = "entropy_balancing_oracle_benchmark_results.npy"

    print(f"Loaded {len(datasets)} datasets")
    print(f"Metadata: {metadata}")
    print()

    results = run_benchmark(
        datasets,
        alpha=metadata["alpha"],
        prop_train=PROP_TRAIN,
        moment=args.moment,
        K=args.K,
        balance_tol=args.balance_tol,
        n_jobs=n_jobs,
        balance_feature_indices=balance_feature_indices,
        method_key=method_key,
    )

    print_summary(
        results,
        alpha=metadata["alpha"],
        moment=args.moment,
        method_key=method_key,
    )

    results["alpha"] = metadata["alpha"]
    results["moment"] = args.moment
    results["quantile_method"] = QUANTILE_METHOD
    results["balance_tol"] = args.balance_tol
    results["method_key"] = method_key or _method_key(args.moment)
    results["method_label"] = method_label
    results["oracle_shift_support"] = args.oracle_shift_support
    results["balance_feature_indices"] = balance_feature_indices
    results_path = os.path.join(args.result_dir, output_filename)
    np.save(results_path, results)
    print(f"\nResults saved to: {results_path}")
