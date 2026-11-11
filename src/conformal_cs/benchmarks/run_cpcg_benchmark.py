"""
Benchmark CPCG (agnostic mode) on Synthetic Data.
Runs conditional conformal prediction with RKHS kernel on pre-generated datasets.
"""

import argparse
import numpy as np
import pickle
import sys
import os
import warnings
from sklearn.linear_model import Ridge
from .._cpcg_backend import backend as _condconf_backend



# Add path to import benchmark algorithms

from .._legacy.cpcg_utils import get_cpcg_config
CondConf = _condconf_backend.CondConf


# ``conditionalconformal.condconf.finish_dual_setup`` asks for the same
# calibration-only kernel matrix at every binary-search step for every target
# point.  The package helper recomputes both the matrix and its Cholesky factor
# each time, even though the calibration array is unchanged.  Keep one result
# per worker process and reuse it while a replication is being evaluated.  The
# identity check prevents a stale entry from being used if Python later reuses
# an object id; limiting the cache to one entry also bounds its memory use.
_ORIGINAL_GET_KERNEL_MATRIX = _condconf_backend._get_kernel_matrix
_KERNEL_MATRIX_CACHE = None
_ORIGINAL_FINISH_DUAL_SETUP = _condconf_backend.finish_dual_setup
_DUAL_SETUP_CACHE = None


def _get_kernel_matrix_cached(x_calib, kernel, gamma):
    global _KERNEL_MATRIX_CACHE
    if _KERNEL_MATRIX_CACHE is not None:
        cached_x, cached_kernel, cached_gamma, cached_result = _KERNEL_MATRIX_CACHE
        if (
            cached_x is x_calib
            and cached_kernel == kernel
            and cached_gamma == gamma
        ):
            return cached_result

    result = _ORIGINAL_GET_KERNEL_MATRIX(x_calib, kernel, gamma)
    _KERNEL_MATRIX_CACHE = (x_calib, kernel, gamma, result)
    return result


def _finish_dual_setup_cached(
    problem,
    score,
    x_test,
    quantile,
    phi_test,
    x_calib,
    infinite_params=None,
):
    """Reuse test-point kernel parameters across binary-search iterations."""
    global _DUAL_SETUP_CACHE
    if infinite_params is None:
        infinite_params = {}

    if _DUAL_SETUP_CACHE is not None:
        cached_problem, cached_x_test = _DUAL_SETUP_CACHE
        if cached_problem is problem and cached_x_test is x_test:
            problem.param_dict['S_test'].value = np.asarray([[score]])
            problem.param_dict['Phi_test'].value = phi_test.reshape(1, -1)
            problem.param_dict['quantile'].value = quantile
            if 'radius' in problem.param_dict:
                problem.param_dict['radius'].value = 1 / infinite_params.get(
                    'lambda', _condconf_backend.FUNCTION_DEFAULTS['lambda']
                )
            return problem

    result = _ORIGINAL_FINISH_DUAL_SETUP(
        problem,
        score,
        x_test,
        quantile,
        phi_test,
        x_calib,
        infinite_params,
    )
    _DUAL_SETUP_CACHE = (problem, x_test)
    return result


_condconf_backend._get_kernel_matrix = _get_kernel_matrix_cached
_condconf_backend.finish_dual_setup = _finish_dual_setup_cached


# ==============================================================================
# CONFIGURATION
# ==============================================================================
PROP_TRAIN = 0.5
DATA_DIR = 'data'

# ==============================================================================
# BENCHMARK SINGLE DATASET
# ==============================================================================

def benchmark_single_dataset(
    dataset,
    alpha=0.1,
    prop_train=0.5,
    max_test_points=None,
    max_calib_points=None,
    fallback_on_error=False,
):
    """
    Run CPCG (agnostic) on a single dataset.

    Args:
        dataset: Dictionary containing x, y, x00, y00, seed
        alpha: Miscoverage level
        prop_train: Proportion for training

    Returns:
        Dictionary with coverage and width results
    """
    seed = dataset['seed']
    x = dataset['x']
    y = dataset['y']
    x00 = dataset['x00']
    y00 = dataset['y00']
    if max_test_points is not None:
        x00 = x00[:max_test_points]
        y00 = y00[:max_test_points]

    np.random.seed(seed)

    # Split source data
    n_train0 = int(len(x) * prop_train)
    ind_train0 = np.random.choice(len(x), n_train0, replace=False)

    x_train0 = x[ind_train0]
    y_train0 = y[ind_train0]

    ind_val0 = np.array([i for i in range(len(x)) if i not in ind_train0])
    x_val0 = x[ind_val0]
    y_val0 = y[ind_val0]
    if max_calib_points is not None and len(x_val0) > max_calib_points:
        calib_rng = np.random.default_rng(seed)
        calib_idx = calib_rng.choice(len(x_val0), max_calib_points, replace=False)
        x_val0 = x_val0[calib_idx]
        y_val0 = y_val0[calib_idx]

    # -------------------------------------------------------------------------
    # Fit outcome model
    # -------------------------------------------------------------------------
    ridge_r = Ridge(alpha=1.0)
    ridge_r.fit(x_train0, y_train0)

    fitted_coef = ridge_r.coef_
    fitted_intercept = ridge_r.intercept_

    p = fitted_coef.shape[0]
    if 'true_coef' in dataset:
        true_coef = dataset['true_coef']
        true_intercept = dataset['true_intercept']
    elif p == 4:
        true_coef = np.array([27.4, 13.7, 13.7, 13.7])
        true_intercept = 210.0
    else:
        true_coef = np.ones(p)
        true_intercept = 0.0
    ridge_l2_norm = np.linalg.norm(
        np.concatenate([[fitted_intercept], fitted_coef]) -
        np.concatenate([[true_intercept], true_coef])
    )

    pred_test = ridge_r.predict(x00)

    # -------------------------------------------------------------------------
    # CPCG (agnostic mode with RKHS kernel)
    # -------------------------------------------------------------------------
    phi_fn, infinite_params = get_cpcg_config('agnostic')

    score_fn = lambda x, y: np.abs(y - ridge_r.predict(x))

    cond_conf = CondConf(score_fn, phi_fn, infinite_params=infinite_params)
    cond_conf.setup_problem(x_val0, y_val0)
    residuals_cal = np.abs(y_val0 - ridge_r.predict(x_val0))
    score_upper = max(float(np.max(residuals_cal)), 1e-8)

    try:
        cpcg_lower_list = []
        cpcg_upper_list = []
        fallback_used = False
        failure_message = None

        for i in range(len(x00)):
            x_test_point = x00[i:i+1]
            pred_point = pred_test[i]

            def score_inv_fn(threshold, x, pred=pred_point):
                return np.array([pred - threshold, pred + threshold])

            interval = cond_conf.predict(
                quantile=1 - alpha,
                x_test=x_test_point,
                score_inv_fn=score_inv_fn,
                S_min=0,
                S_max=score_upper,
                exact=False
            )

            cpcg_lower_list.append(interval[0])
            cpcg_upper_list.append(interval[1])

        cpcg_lower = np.array(cpcg_lower_list).flatten()
        cpcg_upper = np.array(cpcg_upper_list).flatten()

    except Exception as e:
        if not fallback_on_error:
            raise RuntimeError("RKHS CPCG failed; no SCP fallback was used.") from e

        warnings.warn(f"CPCG failed, using split conformal fallback: {e}")
        fallback_used = True
        failure_message = str(e)
        residuals = residuals_cal
        threshold = np.quantile(residuals, np.ceil((len(residuals) + 1) * (1 - alpha)) / len(residuals))
        cpcg_lower = pred_test - threshold
        cpcg_upper = pred_test + threshold

    cpcg_coverage = np.mean((cpcg_lower <= y00) & (y00 <= cpcg_upper))
    cpcg_width = np.median(cpcg_upper - cpcg_lower)

    return {
        'cpcg_coverage': cpcg_coverage,
        'cpcg_width': cpcg_width,
        'cpcg_lower': cpcg_lower,
        'cpcg_upper': cpcg_upper,
        'y_test': y00,
        'ridge_coef': fitted_coef,
        'ridge_intercept': fitted_intercept,
        'ridge_l2_norm': ridge_l2_norm,
        'cpcg_fallback_used': fallback_used,
        'cpcg_failure_message': failure_message,
    }


# ==============================================================================
# RUN FULL BENCHMARK
# ==============================================================================

def run_benchmark(
    datasets,
    alpha=0.1,
    prop_train=0.5,
    max_test_points=None,
    max_calib_points=None,
    fallback_on_error=False,
):
    """Run CPCG benchmark on all datasets."""

    n_simulations = len(datasets)

    results = {
        'cpcg_coverage': [],
        'cpcg_width': [],
        'cpcg_widths_all': [],
        'ridge_coef': [],
        'ridge_intercept': [],
        'ridge_l2_norm': [],
        'cpcg_fallback_used': [],
        'cpcg_failure_message': [],
    }

    print(f"Running CPCG (agnostic) benchmark on {n_simulations} datasets...")
    print(f"Target coverage: {1-alpha:.1%}")
    print("-" * 60)

    for i, dataset in enumerate(datasets):
        sim_result = benchmark_single_dataset(
            dataset,
            alpha=alpha,
            prop_train=prop_train,
            max_test_points=max_test_points,
            max_calib_points=max_calib_points,
            fallback_on_error=fallback_on_error,
        )

        results['cpcg_coverage'].append(sim_result['cpcg_coverage'])
        results['cpcg_width'].append(sim_result['cpcg_width'])

        results['ridge_coef'].append(sim_result['ridge_coef'])
        results['ridge_intercept'].append(sim_result['ridge_intercept'])
        results['ridge_l2_norm'].append(sim_result['ridge_l2_norm'])
        results['cpcg_fallback_used'].append(sim_result['cpcg_fallback_used'])
        results['cpcg_failure_message'].append(sim_result['cpcg_failure_message'])

        cpcg_widths = sim_result['cpcg_upper'] - sim_result['cpcg_lower']
        results['cpcg_widths_all'].extend(cpcg_widths)

        if (i + 1) % 50 == 0 or (i + 1) == n_simulations:
            print(f"Completed {i+1}/{n_simulations}")

    return results


def print_summary(results, alpha=0.1):
    """Print summary statistics."""

    cpcg_cov = np.array(results['cpcg_coverage'])
    cpcg_width = np.array(results['cpcg_width'])

    print("\n" + "=" * 60)
    print("CPCG (AGNOSTIC) BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Number of replications: {len(cpcg_cov)}")
    print("-" * 60)

    print("\nCPCG (Agnostic - RKHS kernel):")
    print(f"  Mean coverage: {np.mean(cpcg_cov):.4f} (SD: {np.std(cpcg_cov):.4f})")
    print(f"  Mean width:    {np.mean(cpcg_width):.4f} (SD: {np.std(cpcg_width):.4f})")

    ridge_l2 = np.array(results['ridge_l2_norm'])
    print(f"\nRidge Regression Coefficient Recovery (L2 norm vs. true):")
    print(f"  Mean L2 norm: {np.mean(ridge_l2):.4f} (SD: {np.std(ridge_l2):.4f})")

    print("=" * 60)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Benchmark CPCG (agnostic) on simulation data.')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR,
                        help='Directory containing simulation_datasets.pkl and metadata.pkl')
    parser.add_argument('--result_dir', type=str, default='.',
                        help='Directory to save results')
    parser.add_argument('--n_reps', type=int, default=None,
                        help='Optional number of replications to run')
    parser.add_argument('--max_test_points', type=int, default=None,
                        help='Optional number of target points per replication for smoke tests')
    parser.add_argument('--max_calib_points', type=int, default=None,
                        help='Optional number of calibration points per replication for smoke tests')
    parser.add_argument('--fallback_on_error', action='store_true',
                        help='Use split conformal fallback if RKHS CPCG fails')
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)

    # Load datasets
    datasets_path = os.path.join(args.data_dir, 'simulation_datasets.pkl')
    metadata_path = os.path.join(args.data_dir, 'metadata.pkl')

    if not os.path.exists(datasets_path):
        print(f"ERROR: Datasets not found at {datasets_path}")
        print("Please run data_generator.py first to generate datasets.")
        sys.exit(1)

    print("Loading datasets...")
    with open(datasets_path, 'rb') as f:
        datasets = pickle.load(f)
    if args.n_reps is not None:
        datasets = datasets[:args.n_reps]

    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)

    print(f"Loaded {len(datasets)} datasets")
    print(f"Metadata: {metadata}")
    print()

    # Run benchmark
    results = run_benchmark(
        datasets,
        alpha=metadata['alpha'],
        prop_train=PROP_TRAIN,
        max_test_points=args.max_test_points,
        max_calib_points=args.max_calib_points,
        fallback_on_error=args.fallback_on_error,
    )

    # Print summary
    print_summary(results, alpha=metadata['alpha'])

    # Save results
    results['alpha'] = metadata['alpha']
    results_path = os.path.join(args.result_dir, 'cpcg_benchmark_results.npy')
    np.save(results_path, results)
    print(f"\nResults saved to: {results_path}")
