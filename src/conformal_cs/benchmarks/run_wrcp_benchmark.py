"""
Benchmark WRCP (Ai & Ren, 2024) on Kang-Schafer synthetic data.

Shared across every `*_setting/` directory under `kang_schafer/`; the
setting is selected via `--data_dir` / `--result_dir`.

Method: weighted robust conformal prediction with KL-divergence ball
(type 3 in the WRCP paper's simulation.py). Implemented in
algorithms/wrcp.py; vendored from
`original repo/finegrained-conformal-paper/scripts/utils.py`.

Per replication we sweep the shared robust-method rho grid.
"""

import argparse
import numpy as np
import pickle
import sys
import os
import warnings
from sklearn.linear_model import Ridge




from .._legacy.wrcp import wrcp_intervals
from .robust_radius_grid import SHARED_ROBUST_RHOS


# ==============================================================================
# CONFIGURATION
# ==============================================================================
PROP_TRAIN = 0.5
DATA_DIR = 'data'

# Common numeric grid used by DRO-CP, iso-DRL, and WRCP.
FIXED_RHOS = list(SHARED_ROBUST_RHOS)


# ==============================================================================
# BENCHMARK SINGLE DATASET
# ==============================================================================

def benchmark_single_dataset(dataset, alpha=0.1, prop_train=0.5, rhos=None):
    """Run WRCP at each rho in FIXED_RHOS on a single dataset."""
    rhos = FIXED_RHOS if rhos is None else list(rhos)
    seed = dataset['seed']
    x = dataset['x']
    y = dataset['y']
    x00 = dataset['x00']
    y00 = dataset['y00']

    np.random.seed(seed)

    # Source-domain train/calibration split (matches run_benchmark.py / run_dro_cp_benchmark.py).
    n_train0 = int(len(x) * prop_train)
    ind_train0 = np.random.choice(len(x), n_train0, replace=False)
    x_train0 = x[ind_train0]
    y_train0 = y[ind_train0]

    ind_val0 = np.array([i for i in range(len(x)) if i not in ind_train0])
    x_val0 = x[ind_val0]
    y_val0 = y[ind_val0]

    # Outcome model: Ridge, same as run_benchmark.py / run_dro_cp_benchmark.py.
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

    out = {
        'y_test': y00,
        'ridge_coef': fitted_coef,
        'ridge_intercept': fitted_intercept,
        'ridge_l2_norm': ridge_l2_norm,
    }

    for rho in rhos:
        lo, hi, _ = wrcp_intervals(
            ridge_r, x_val0, y_val0, x00,
            alpha=alpha, rho=rho,
        )
        key = f'wrcp_rho{rho}'
        out[f'{key}_coverage'] = np.mean((lo <= y00) & (y00 <= hi))
        out[f'{key}_width'] = np.median(hi - lo)
        out[f'{key}_lower'] = lo
        out[f'{key}_upper'] = hi

    return out


# ==============================================================================
# RUN FULL BENCHMARK
# ==============================================================================

def _method_keys(rhos=None):
    rhos = FIXED_RHOS if rhos is None else list(rhos)
    return [f'wrcp_rho{r}' for r in rhos]


def run_benchmark(datasets, alpha=0.1, prop_train=0.5, rhos=None):
    n_simulations = len(datasets)
    rhos = FIXED_RHOS if rhos is None else list(rhos)

    method_keys = _method_keys(rhos)
    results = {'ridge_coef': [], 'ridge_intercept': [], 'ridge_l2_norm': []}
    for k in method_keys:
        results[f'{k}_coverage'] = []
        results[f'{k}_width'] = []
        results[f'{k}_widths_all'] = []

    print(f"Running WRCP (KL divergence) benchmark on {n_simulations} datasets...")
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Rho grid: {rhos}")
    print("-" * 60)

    for i, dataset in enumerate(datasets):
        if (i + 1) % 50 == 0 or (i + 1) == n_simulations:
            print(f"Completed {i+1}/{n_simulations}")

        sim = benchmark_single_dataset(
            dataset, alpha=alpha, prop_train=prop_train, rhos=rhos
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
    print("\n" + "=" * 72)
    print("WRCP BENCHMARK RESULTS  (KL divergence)")
    print("=" * 72)
    print(f"Target coverage: {1-alpha:.1%}")
    print(f"Number of replications: {len(results['ridge_l2_norm'])}")
    print("-" * 72)
    print(f"{'Method':<28}  {'Coverage (SD)':<18}  {'Width (SD)':<18}")
    print("-" * 72)

    for k in _method_keys():
        cov = np.array(results[f'{k}_coverage'])
        wid = np.array(results[f'{k}_width'])
        label = f"WRCP rho={k.split('rho')[-1]}"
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
        description='Benchmark WRCP (Ai & Ren, 2024) on Kang-Schafer settings.'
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
    results['divergence'] = 'kl'
    results['fixed_rhos'] = FIXED_RHOS
    results_path = os.path.join(args.result_dir, 'wrcp_benchmark_results.npy')
    np.save(results_path, results)
    print(f"\nResults saved to: {results_path}")
