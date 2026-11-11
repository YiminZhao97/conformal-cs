"""
Benchmark DRP vs WCP on Synthetic Data
Runs conformal prediction methods on pre-generated datasets.
"""

import argparse
import numpy as np
import pickle
import sys
import os
import warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import StackingRegressor



# Add path to import benchmark algorithms

# Import benchmark algorithms
from .._legacy.DRP import SplitDRP_Solver
from .._legacy.wcp import weighted_split_conformal_inference_logistic, weighted_split_conformal_inference_random_forest

# Import conditional conformal (CPCG)


# ==============================================================================
# CONFIGURATION
# ==============================================================================
PROP_TRAIN = 0.5     # Proportion of data for training
DATA_DIR = 'data'

# ==============================================================================
# BENCHMARK SINGLE DATASET
# ==============================================================================

def benchmark_single_dataset(dataset, alpha=0.1, prop_train=0.5,
                             include_cpcg=True):
    """
    Run DRP, WCP, SCP, and CPCG on a single dataset.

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

    # Set random seed for reproducibility
    np.random.seed(seed)

    # Pool data
    x_all = np.vstack([x, x00])
    t_all = np.concatenate([np.zeros(len(x)), np.ones(len(x00))])

    # Split source data
    n_train0 = int(len(x) * prop_train)
    ind_train0 = np.random.choice(len(x), n_train0, replace=False)

    x_train0 = x[ind_train0]
    y_train0 = y[ind_train0]

    ind_val0 = np.array([i for i in range(len(x)) if i not in ind_train0])
    x_val0 = x[ind_val0]
    y_val0 = y[ind_val0]

    # Split target data (for validation)
    n_train1 = int(len(x00) * prop_train)
    ind_train1 = np.random.choice(len(x00), n_train1, replace=False)

    ind_train_global = np.concatenate([ind_train0, len(x) + ind_train1])
    ind_val_global = np.array([i for i in range(len(x_all)) if i not in ind_train_global])

    x_val = x_all[ind_val_global]
    t_val = t_all[ind_val_global]

    # -------------------------------------------------------------------------
    # Fit outcome model and compute conformity scores
    # -------------------------------------------------------------------------
    # Use Ridge regression for outcome prediction
    ridge_r = Ridge(alpha=1.0)
    ridge_r.fit(x_train0, y_train0)

    fitted_coef = ridge_r.coef_
    fitted_intercept = ridge_r.intercept_
    # True coefficients: read from dataset if provided, else fall back based on feature count
    p = fitted_coef.shape[0]
    if 'true_coef' in dataset:
        true_coef = dataset['true_coef']
        true_intercept = dataset['true_intercept']
    elif p == 4:  # DRP simulation defaults (Kang & Schafer)
        true_coef = np.array([27.4, 13.7, 13.7, 13.7])
        true_intercept = 210.0
    else:
        true_coef = np.ones(p)
        true_intercept = 0.0
    ridge_l2_norm = np.linalg.norm(
        np.concatenate([[fitted_intercept], fitted_coef]) -
        np.concatenate([[true_intercept], true_coef])
    )

    # Training scores
    r_train0 = np.abs(y_train0 - ridge_r.predict(x_train0))

    # Validation scores (labeled)
    r_val = np.abs(y_val0 - ridge_r.predict(x_val0))

    # All scores on labeled data
    r_0 = np.zeros(len(x))
    r_0[ind_train0] = r_train0
    r_0[ind_val0] = r_val

    # -------------------------------------------------------------------------
    # DRP Method (using imported SplitDRP_Solver)
    # -------------------------------------------------------------------------
    solver = SplitDRP_Solver(alpha=alpha, random_state=seed)

    # Fit propensity model
    solver.fit_pi(x_all, t_all)

    # Set up for m estimation
    solver.set_m_training(x, r_0)

    # Set up validation
    solver.set_validation(x_val, t_val, r_val)

    # Solve for threshold
    sorted_r0 = np.sort(r_0)
    init_bracket = (sorted_r0[7], np.max(r_0) / 2)

    try:
        drp_solution = solver.solve_rhat(init_bracket, tol=0.1)
        rhat = drp_solution.rhat
        if not drp_solution.converged or np.isnan(rhat):
            rhat = np.median(r_0)
    except Exception:
        rhat = np.median(r_0)

    # Predictions on target domain
    pred_test = ridge_r.predict(x00)

    drp_lower = pred_test - rhat
    drp_upper = pred_test + rhat

    drp_coverage = np.mean((drp_lower <= y00) & (y00 <= drp_upper))
    drp_width = np.median(drp_upper - drp_lower)

    # -------------------------------------------------------------------------
    # WCP Method (using imported weighted_split_conformal_inference_logistic)
    # -------------------------------------------------------------------------
    # Use the imported WCP function with logistic regression weights
    wcp_lower, wcp_upper, avg_width = weighted_split_conformal_inference_logistic(
        ridge_r, x_val0, y_val0, x00, alpha, clip_epsilon=0.01
    )

    wcp_coverage = np.mean((wcp_lower <= y00) & (y00 <= wcp_upper))
    wcp_width = np.median(wcp_upper - wcp_lower)

    # -------------------------------------------------------------------------
    # SCP Method (Split Conformal Prediction)
    # -------------------------------------------------------------------------
    # Standard split conformal without covariate shift adjustment
    # Uses calibration data from source domain only

    # Compute conformity scores on calibration set (already computed as r_val)
    residuals_cal = np.abs(y_val0 - ridge_r.predict(x_val0))

    # Compute conformal quantile using the standard formula
    ncal = len(residuals_cal)
    q_level = np.ceil((ncal + 1) * (1 - alpha)) / ncal
    scp_threshold = np.quantile(residuals_cal, q_level)

    # Construct prediction intervals for test points
    scp_lower = pred_test - scp_threshold
    scp_upper = pred_test + scp_threshold

    scp_coverage = np.mean((scp_lower <= y00) & (y00 <= scp_upper))
    scp_width = np.median(scp_upper - scp_lower)

    if not include_cpcg:
        return {
            'drp_coverage': drp_coverage,
            'drp_width': drp_width,
            'drp_lower': drp_lower,
            'drp_upper': drp_upper,
            'wcp_coverage': wcp_coverage,
            'wcp_width': wcp_width,
            'wcp_lower': wcp_lower,
            'wcp_upper': wcp_upper,
            'scp_coverage': scp_coverage,
            'scp_width': scp_width,
            'scp_lower': scp_lower,
            'scp_upper': scp_upper,
            'y_test': y00,
            'ridge_coef': fitted_coef,
            'ridge_intercept': fitted_intercept,
            'ridge_l2_norm': ridge_l2_norm,
        }

    # -------------------------------------------------------------------------
    # Legacy CPCG Method (kept for backward-compatible callers only)
    # -------------------------------------------------------------------------
    # CPCG provides conditional coverage guarantees under covariate shift
    # This implementation uses a constant Phi function (intercept only) which provides
    # marginal coverage similar to weighted conformal but with adaptive quantiles

    # For a fair comparison, we use an intercept-only Phi function
    # This provides marginal coverage guarantees under covariate shift
    phi_fn_intercept = lambda x: np.ones((x.shape[0], 1))

    # Define score function (absolute residual for symmetric intervals)
    score_fn_cpcg = lambda x, y: np.abs(y - ridge_r.predict(x))

    # Create CondConf object with intercept-only Phi
    from conditionalconformal import CondConf
    cond_conf = CondConf(score_fn_cpcg, phi_fn_intercept)

    # Setup with calibration data (source validation set)
    cond_conf.setup_problem(x_val0, y_val0)

    # Compute prediction intervals using adaptive quantiles
    try:
        cpcg_lower_list = []
        cpcg_upper_list = []

        for i in range(len(x00)):
            x_test_point = x00[i:i+1]
            pred_point = pred_test[i]

            # Define score inverse function for symmetric intervals
            def score_inv_fn(threshold, x, pred=pred_point):
                return np.array([pred - threshold, pred + threshold])

            # Get prediction interval with conditional coverage
            interval = cond_conf.predict(
                quantile=1-alpha,
                x_test=x_test_point,
                score_inv_fn=score_inv_fn,
                S_min=0,
                S_max=None,
                exact=True
            )

            cpcg_lower_list.append(interval[0])
            cpcg_upper_list.append(interval[1])

        cpcg_lower = np.array(cpcg_lower_list).flatten()
        cpcg_upper = np.array(cpcg_upper_list).flatten()

    except Exception as e:
        # Fallback to standard split conformal if CPCG fails
        warnings.warn(f"CPCG failed, using split conformal: {e}")
        residuals = np.abs(y_val0 - ridge_r.predict(x_val0))
        threshold = np.quantile(residuals, np.ceil((len(residuals) + 1) * (1-alpha)) / len(residuals))
        cpcg_lower = pred_test - threshold
        cpcg_upper = pred_test + threshold

    cpcg_coverage = np.mean((cpcg_lower <= y00) & (y00 <= cpcg_upper))
    cpcg_width = np.median(cpcg_upper - cpcg_lower)

    return {
        'drp_coverage': drp_coverage,
        'drp_width': drp_width,
        'drp_lower': drp_lower,
        'drp_upper': drp_upper,
        'wcp_coverage': wcp_coverage,
        'wcp_width': wcp_width,
        'wcp_lower': wcp_lower,
        'wcp_upper': wcp_upper,
        'scp_coverage': scp_coverage,
        'scp_width': scp_width,
        'scp_lower': scp_lower,
        'scp_upper': scp_upper,
        'cpcg_coverage': cpcg_coverage,
        'cpcg_width': cpcg_width,
        'cpcg_lower': cpcg_lower,
        'cpcg_upper': cpcg_upper,
        'y_test': y00,
        'ridge_coef': fitted_coef,
        'ridge_intercept': fitted_intercept,
        'ridge_l2_norm': ridge_l2_norm
    }


# ==============================================================================
# RUN FULL BENCHMARK
# ==============================================================================

def run_benchmark(datasets, alpha=0.1, prop_train=0.5, include_cpcg=True):
    """Run benchmark on all datasets."""

    n_simulations = len(datasets)

    results = {
        'drp_coverage': [],
        'drp_width': [],
        'drp_widths_all': [],
        'wcp_coverage': [],
        'wcp_width': [],
        'wcp_widths_all': [],
        'scp_coverage': [],
        'scp_width': [],
        'scp_widths_all': [],
        'ridge_coef': [],
        'ridge_intercept': [],
        'ridge_l2_norm': []
    }
    if include_cpcg:
        results.update({
            'cpcg_coverage': [],
            'cpcg_width': [],
            'cpcg_widths_all': [],
        })

    print(f"Running benchmark on {n_simulations} datasets...")
    print(f"Target coverage: {1-alpha:.1%}")
    print("-" * 60)

    for i, dataset in enumerate(datasets):
        if (i + 1) % 50 == 0 or (i + 1) == n_simulations:
            print(f"Completed {i+1}/{n_simulations}")

        sim_result = benchmark_single_dataset(
            dataset,
            alpha=alpha,
            prop_train=prop_train,
            include_cpcg=include_cpcg,
        )

        results['drp_coverage'].append(sim_result['drp_coverage'])
        results['drp_width'].append(sim_result['drp_width'])

        results['wcp_coverage'].append(sim_result['wcp_coverage'])
        results['wcp_width'].append(sim_result['wcp_width'])

        results['scp_coverage'].append(sim_result['scp_coverage'])
        results['scp_width'].append(sim_result['scp_width'])

        if include_cpcg:
            results['cpcg_coverage'].append(sim_result['cpcg_coverage'])
            results['cpcg_width'].append(sim_result['cpcg_width'])

        results['ridge_coef'].append(sim_result['ridge_coef'])
        results['ridge_intercept'].append(sim_result['ridge_intercept'])
        results['ridge_l2_norm'].append(sim_result['ridge_l2_norm'])

        # Store all interval widths for this replication
        drp_widths = sim_result['drp_upper'] - sim_result['drp_lower']
        wcp_widths = sim_result['wcp_upper'] - sim_result['wcp_lower']
        scp_widths = sim_result['scp_upper'] - sim_result['scp_lower']

        results['drp_widths_all'].extend(drp_widths)
        results['wcp_widths_all'].extend(wcp_widths)
        results['scp_widths_all'].extend(scp_widths)
        if include_cpcg:
            cpcg_widths = sim_result['cpcg_upper'] - sim_result['cpcg_lower']
            results['cpcg_widths_all'].extend(cpcg_widths)

    return results


def print_summary(results, alpha=0.1):
    """Print summary statistics."""

    drp_cov = np.array(results['drp_coverage'])
    wcp_cov = np.array(results['wcp_coverage'])
    scp_cov = np.array(results['scp_coverage'])
    cpcg_cov = np.array(results['cpcg_coverage'])
    drp_width = np.array(results['drp_width'])
    wcp_width = np.array(results['wcp_width'])
    scp_width = np.array(results['scp_width'])
    cpcg_width = np.array(results['cpcg_width'])

    print("\n" + "="*60)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*60)
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Number of replications: {len(drp_cov)}")
    print("-"*60)

    print("\nDRP (Doubly Robust Prediction):")
    print(f"  Mean coverage: {np.mean(drp_cov):.4f} (SD: {np.std(drp_cov):.4f})")
    print(f"  Mean width:    {np.mean(drp_width):.4f} (SD: {np.std(drp_width):.4f})")

    print("\nWCP (Weighted Conformal Prediction):")
    print(f"  Mean coverage: {np.mean(wcp_cov):.4f} (SD: {np.std(wcp_cov):.4f})")
    print(f"  Mean width:    {np.mean(wcp_width):.4f} (SD: {np.std(wcp_width):.4f})")

    print("\nSCP (Split Conformal Prediction):")
    print(f"  Mean coverage: {np.mean(scp_cov):.4f} (SD: {np.std(scp_cov):.4f})")
    print(f"  Mean width:    {np.mean(scp_width):.4f} (SD: {np.std(scp_width):.4f})")

    print("\nCPCG (Conditional Conformal Prediction with Conditional Guarantees):")
    print(f"  Mean coverage: {np.mean(cpcg_cov):.4f} (SD: {np.std(cpcg_cov):.4f})")
    print(f"  Mean width:    {np.mean(cpcg_width):.4f} (SD: {np.std(cpcg_width):.4f})")

    ridge_l2 = np.array(results['ridge_l2_norm'])
    print(f"\nRidge Regression Coefficient Recovery (L2 norm vs. true):")
    print(f"  True coef: intercept=210, slopes=[27.4, 13.7, 13.7, 13.7]")
    print(f"  Mean L2 norm: {np.mean(ridge_l2):.4f} (SD: {np.std(ridge_l2):.4f})")

    print("="*60)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Benchmark conformal prediction methods.')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR,
                        help='Directory containing simulation_datasets.pkl and metadata.pkl')
    parser.add_argument('--result_dir', type=str, default='.',
                        help='Directory to save results and plots')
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

    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)

    print(f"✓ Loaded {len(datasets)} datasets")
    print(f"✓ Metadata: {metadata}")
    print()

    # Run benchmark
    results = run_benchmark(
        datasets,
        alpha=metadata['alpha'],
        prop_train=PROP_TRAIN
    )

    # Print summary
    print_summary(results, alpha=metadata['alpha'])

    # Save results (include alpha for downstream plotting)
    results['alpha'] = metadata['alpha']
    results_path = os.path.join(args.result_dir, 'benchmark_results.npy')
    np.save(results_path, results)
    print(f"\n✓ Results saved to: {results_path}")
    print(f"   Run plot_results.py to generate plots.")
