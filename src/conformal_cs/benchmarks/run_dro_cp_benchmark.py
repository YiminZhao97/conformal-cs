"""
Benchmark DRO-CP (Cauchois et al., 2020) on Kang-Schafer synthetic data.

Shared across every `*_setting/` directory under `kang_schafer/`; the
setting is selected by passing `--data_dir` (and `--result_dir`) to point
at the appropriate subdirectory.

Three variants are evaluated per replication:

  - DRO-CP (fixed rho sweep): chi^2 ball on the shared robust-method grid
  - DRO-CP-OLS:               rho chosen data-driven via Strategy 2 (OLS)
  - DRO-CP-SVM:               rho chosen data-driven via Strategy 3 (SVM)

See algorithms/DRO_CP.py and algorithms/DRO_CP_notes.md for details.
"""

import argparse
import numpy as np
import pickle
import sys
import os
import warnings
from sklearn.linear_model import Ridge



# Add path to import benchmark algorithms

from .._legacy.DRO_CP import (
    dro_split_conformal_inference,
    dro_split_conformal_inference_ols,
    dro_split_conformal_inference_svm,
)
from .robust_radius_grid import SHARED_ROBUST_RHOS


# ==============================================================================
# CONFIGURATION
# ==============================================================================
PROP_TRAIN = 0.5
DATA_DIR = 'data'

# chi^2 is the paper's default for regression; closed form, no cvxpy needed.
DIVERGENCE = "chi2"

# Common numeric grid used by DRO-CP, iso-DRL, and WRCP. The data-driven
# OLS/SVM variants estimate their own rho and are reported separately.
FIXED_RHOS = list(SHARED_ROBUST_RHOS)

# delta = minimum slab mass for the Strategy 2/3 rho-estimators.
DELTA = 0.2


# ==============================================================================
# BENCHMARK SINGLE DATASET
# ==============================================================================

def benchmark_single_dataset(
    dataset,
    alpha=0.1,
    prop_train=0.5,
    rhos=None,
    include_data_driven=True,
):
    """Run DRO-CP (fixed-rho sweep + OLS + SVM) on a single dataset."""
    rhos = FIXED_RHOS if rhos is None else list(rhos)
    seed = dataset['seed']
    x = dataset['x']
    y = dataset['y']
    x00 = dataset['x00']
    y00 = dataset['y00']

    np.random.seed(seed)

    # Split source data into train / calibration
    n_train0 = int(len(x) * prop_train)
    ind_train0 = np.random.choice(len(x), n_train0, replace=False)
    x_train0 = x[ind_train0]
    y_train0 = y[ind_train0]

    ind_val0 = np.array([i for i in range(len(x)) if i not in ind_train0])
    x_val0 = x[ind_val0]
    y_val0 = y[ind_val0]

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
    elif p == 4:  # Kang & Schafer defaults used across these settings
        true_coef = np.array([27.4, 13.7, 13.7, 13.7])
        true_intercept = 210.0
    else:
        true_coef = np.ones(p)
        true_intercept = 0.0
    ridge_l2_norm = np.linalg.norm(
        np.concatenate([[fitted_intercept], fitted_coef]) -
        np.concatenate([[true_intercept], true_coef])
    )

    out = {
        'y_test': y00,
        'ridge_coef': fitted_coef,
        'ridge_intercept': fitted_intercept,
        'ridge_l2_norm': ridge_l2_norm,
    }

    # -------------------------------------------------------------------------
    # DRO-CP with fixed rho sweep
    # -------------------------------------------------------------------------
    for rho in rhos:
        lo, hi, _ = dro_split_conformal_inference(
            ridge_r, x_val0, y_val0, x00,
            alpha=alpha, rho=rho, divergence=DIVERGENCE,
        )
        key = f'drocp_rho{rho}'
        out[f'{key}_coverage'] = np.mean((lo <= y00) & (y00 <= hi))
        out[f'{key}_width'] = np.median(hi - lo)
        out[f'{key}_lower'] = lo
        out[f'{key}_upper'] = hi

    # -------------------------------------------------------------------------
    # DRO-CP with data-driven rho (Strategy 2, OLS regression)
    # -------------------------------------------------------------------------
    if include_data_driven:
        try:
            lo, hi, _ = dro_split_conformal_inference_ols(
                ridge_r, x_val0, y_val0, x00,
                alpha=alpha, delta=DELTA, divergence=DIVERGENCE,
                random_state=seed,
            )
        except Exception as e:
            warnings.warn(f"DRO-CP-OLS failed (seed={seed}): {e}")
            lo, hi = _scp_fallback(ridge_r, x_val0, y_val0, x00, alpha)
        out['drocp_ols_coverage'] = np.mean((lo <= y00) & (y00 <= hi))
        out['drocp_ols_width'] = np.median(hi - lo)
        out['drocp_ols_lower'] = lo
        out['drocp_ols_upper'] = hi

    # -------------------------------------------------------------------------
    # DRO-CP with data-driven rho (Strategy 3, SVM classification)
    # -------------------------------------------------------------------------
    if include_data_driven:
        try:
            lo, hi, _ = dro_split_conformal_inference_svm(
                ridge_r, x_val0, y_val0, x00,
                alpha=alpha, delta=DELTA, divergence=DIVERGENCE,
                random_state=seed,
            )
        except Exception as e:
            warnings.warn(f"DRO-CP-SVM failed (seed={seed}): {e}")
            lo, hi = _scp_fallback(ridge_r, x_val0, y_val0, x00, alpha)
        out['drocp_svm_coverage'] = np.mean((lo <= y00) & (y00 <= hi))
        out['drocp_svm_width'] = np.median(hi - lo)
        out['drocp_svm_lower'] = lo
        out['drocp_svm_upper'] = hi

    return out


def _scp_fallback(model, x_val, y_val, x_test, alpha):
    """Standard split-conformal fallback if a rho-estimator fails."""
    residuals = np.abs(y_val - model.predict(x_val))
    n = len(residuals)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q = np.quantile(residuals, q_level)
    pred = model.predict(x_test)
    return pred - q, pred + q


# ==============================================================================
# RUN FULL BENCHMARK
# ==============================================================================

def _method_keys(rhos=None, include_data_driven=True):
    rhos = FIXED_RHOS if rhos is None else list(rhos)
    keys = [f'drocp_rho{r}' for r in rhos]
    if include_data_driven:
        keys += ['drocp_ols', 'drocp_svm']
    return keys


def run_benchmark(
    datasets,
    alpha=0.1,
    prop_train=0.5,
    rhos=None,
    include_data_driven=True,
):
    """Run DRO-CP benchmark on all datasets."""
    n_simulations = len(datasets)
    rhos = FIXED_RHOS if rhos is None else list(rhos)

    method_keys = _method_keys(rhos, include_data_driven=include_data_driven)
    results = {'ridge_coef': [], 'ridge_intercept': [], 'ridge_l2_norm': []}
    for k in method_keys:
        results[f'{k}_coverage'] = []
        results[f'{k}_width'] = []
        results[f'{k}_widths_all'] = []

    print(f"Running DRO-CP ({DIVERGENCE}) benchmark on {n_simulations} datasets...")
    print(f"Target coverage: {1-alpha:.1%}")
    data_driven_label = ", plus OLS (Strategy 2) and SVM (Strategy 3)" if include_data_driven else ""
    print(f"Methods: fixed rho sweep {rhos}{data_driven_label}.")
    print("-" * 60)

    for i, dataset in enumerate(datasets):
        if (i + 1) % 50 == 0 or (i + 1) == n_simulations:
            print(f"Completed {i+1}/{n_simulations}")

        sim = benchmark_single_dataset(
            dataset,
            alpha=alpha,
            prop_train=prop_train,
            rhos=rhos,
            include_data_driven=include_data_driven,
        )

        results['ridge_coef'].append(sim['ridge_coef'])
        results['ridge_intercept'].append(sim['ridge_intercept'])
        results['ridge_l2_norm'].append(sim['ridge_l2_norm'])

        for k in method_keys:
            results[f'{k}_coverage'].append(sim[f'{k}_coverage'])
            results[f'{k}_width'].append(sim[f'{k}_width'])
            widths = sim[f'{k}_upper'] - sim[f'{k}_lower']
            results[f'{k}_widths_all'].extend(widths)

    return results


def print_summary(results, alpha=0.1):
    """Print summary statistics across replications."""
    print("\n" + "=" * 72)
    print(f"DRO-CP BENCHMARK RESULTS  ({DIVERGENCE} divergence)")
    print("=" * 72)
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Number of replications: {len(results['ridge_l2_norm'])}")
    print("-" * 72)
    print(f"{'Method':<28}  {'Coverage (SD)':<18}  {'Width (SD)':<18}")
    print("-" * 72)

    for k in _method_keys():
        cov = np.array(results[f'{k}_coverage'])
        wid = np.array(results[f'{k}_width'])
        label = (
            f"DRO-CP rho={k.split('rho')[-1]}"    if k.startswith('drocp_rho') else
            "DRO-CP-OLS (Strategy 2)"              if k == 'drocp_ols' else
            "DRO-CP-SVM (Strategy 3)"              if k == 'drocp_svm' else
            k
        )
        print(f"{label:<28}  "
              f"{np.mean(cov):.4f} ({np.std(cov):.4f})   "
              f"{np.mean(wid):.4f} ({np.std(wid):.4f})")

    ridge_l2 = np.array(results['ridge_l2_norm'])
    print("-" * 72)
    print(f"Ridge L2 norm (fitted vs. true):  "
          f"{np.mean(ridge_l2):.4f} (SD: {np.std(ridge_l2):.4f})")
    print("=" * 72)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Benchmark DRO-CP (Cauchois et al., 2020) on Kang-Schafer settings.'
    )
    parser.add_argument('--data_dir', type=str, default=DATA_DIR,
                        help='Directory containing simulation_datasets.pkl and metadata.pkl')
    parser.add_argument('--result_dir', type=str, default='.',
                        help='Directory to save results')
    parser.add_argument('--n_reps', type=int, default=None,
                        help='If set, run only the first N datasets (smoke testing).')
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)

    datasets_path = os.path.join(args.data_dir, 'simulation_datasets.pkl')
    metadata_path = os.path.join(args.data_dir, 'metadata.pkl')

    if not os.path.exists(datasets_path):
        print(f"ERROR: Datasets not found at {datasets_path}")
        print("Please run data_generator.py first to generate datasets.")
        sys.exit(1)

    print("Loading datasets...")
    with open(datasets_path, 'rb') as f:
        datasets = pickle.load(f)
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)

    if args.n_reps is not None:
        datasets = datasets[:args.n_reps]

    print(f"Loaded {len(datasets)} datasets")
    print(f"Metadata: {metadata}")
    print()

    results = run_benchmark(
        datasets,
        alpha=metadata['alpha'],
        prop_train=PROP_TRAIN,
    )

    print_summary(results, alpha=metadata['alpha'])

    results['alpha'] = metadata['alpha']
    results['divergence'] = DIVERGENCE
    results['fixed_rhos'] = FIXED_RHOS
    results['delta'] = DELTA
    results_path = os.path.join(args.result_dir, 'dro_cp_benchmark_results.npy')
    np.save(results_path, results)
    print(f"\nResults saved to: {results_path}")
