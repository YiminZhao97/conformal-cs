"""
Data generation for the Kang-Schafer conditional-model-correct simulation.

This setting matches nonlinear setting 2 except the x3 term is linear instead
of quadratic:

    y = 21 + 2.74*x1 + 1.37*x2 + 1.37*x3 + 1.37*x4 + eps,
    eps ~ N(0, 1).

Covariate shift uses the same airfoil-style weighted target resampling as
Settings 2 and 3:

    w(x) = exp(x^T alpha),
    alpha = (-1, 0.5, -0.25, -0.1).
"""

import os
import pickle

import numpy as np


# ==============================================================================
# SIMULATION PARAMETERS
# ==============================================================================
ALPHA = 0.1
N_TOTAL = 5000
N_LABELED = 3000
N_TEST = 2000
P = 4
N_SIMULATIONS = 500
BASE_SEED = 42

TRUE_INTERCEPT = 21.0
TRUE_COEF = np.array([2.74, 1.37, 1.37, 1.37])
SHIFT_ALPHA = np.array([-1.0, 0.5, -0.25, -0.1])
NOISE_SD = 1.0


# ==============================================================================
# DATA GENERATION FUNCTIONS
# ==============================================================================

def propensity_weight(x):
    """Exponential tilt weights w(x)=exp(x @ alpha)."""
    return np.exp(x @ SHIFT_ALPHA)


def weighted_sample(weights, target_size, rng):
    """Airfoil-reference wsample: keep all max-normalized accepted indices."""
    weights = np.asarray(weights, dtype=float)
    max_weight = np.max(weights)
    if not np.isfinite(max_weight) or max_weight <= 0:
        raise ValueError("weights must be finite and positive")

    indices = []
    rounds = 0
    accept_prob = weights / max_weight
    while len(indices) < target_size:
        accepted = np.flatnonzero(rng.random(weights.size) <= accept_prob)
        if accepted.size:
            indices.extend(accepted.tolist())
        rounds += 1

    return np.asarray(indices[:target_size], dtype=int), rounds


def generate_single_dataset(n_total, n_labeled, p=4, n_test=None,
                            random_state=None):
    """
    Generate one source/target split with conditional model correctly specified
    by the linear Ridge outcome model used in the benchmarks.
    """
    if not 0 < n_labeled < n_total:
        raise ValueError("n_labeled must be strictly between 0 and n_total")
    if p != P:
        raise ValueError(f"Setting 1 requires p={P}; received p={p}")
    target_pool_size = n_total - n_labeled
    if n_test is None:
        n_test = target_pool_size
    if n_test <= 0:
        raise ValueError("n_test must be positive")

    rng = np.random.default_rng(random_state)
    dat_x = rng.standard_normal((n_total, p))
    dat_y = TRUE_INTERCEPT + dat_x @ TRUE_COEF + NOISE_SD * rng.standard_normal(n_total)

    source_indices = rng.choice(n_total, n_labeled, replace=False)
    source_mask = np.zeros(n_total, dtype=bool)
    source_mask[source_indices] = True

    x = dat_x[source_mask]
    y = dat_y[source_mask]
    x0 = dat_x[~source_mask]
    y0 = dat_y[~source_mask]

    weights = propensity_weight(x0)
    target_indices, sample_rounds = weighted_sample(weights, n_test, rng)
    x00 = x0[target_indices]
    y00 = y0[target_indices]

    return {
        "x": x,
        "y": y,
        "x0": x0,
        "y0": y0,
        "x00": x00,
        "y00": y00,
        "seed": random_state,
        "n_target_pool": target_pool_size,
        "n_wsample_rounds": sample_rounds,
        "true_intercept": TRUE_INTERCEPT,
        "true_coef": TRUE_COEF.copy(),
    }


def generate_all_datasets(
    n_simulations,
    n_total,
    n_labeled,
    p=4,
    base_seed=42,
    save_dir="./data",
):
    """Generate and save all simulation replications."""
    os.makedirs(save_dir, exist_ok=True)

    datasets = []

    print(f"Generating {n_simulations} datasets...")
    print(f"N_TOTAL: {n_total}, N_LABELED: {n_labeled}, P: {p}")
    print(f"Base seed: {base_seed}")
    print("-" * 60)

    for i in range(n_simulations):
        seed = base_seed + i
        dataset = generate_single_dataset(
            n_total=n_total,
            n_labeled=n_labeled,
            p=p,
            random_state=seed,
        )
        datasets.append(dataset)

        if (i + 1) % 50 == 0:
            print(f"Generated {i+1}/{n_simulations} datasets")

    save_path = os.path.join(save_dir, "simulation_datasets.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(datasets, f)

    print(f"\nAll {n_simulations} datasets generated successfully")
    print(f"Saved to: {save_path}")

    metadata = {
        "n_simulations": n_simulations,
        "n_total": n_total,
        "n_labeled": n_labeled,
        "n_source": n_labeled,
        "n_target_pool": n_total - n_labeled,
        "n_target": N_TEST,
        "n_test": N_TEST,
        "p": p,
        "base_seed": base_seed,
        "alpha": ALPHA,
        "true_intercept": TRUE_INTERCEPT,
        "true_coef": TRUE_COEF,
        "shift_alpha": SHIFT_ALPHA,
        "noise_sd": NOISE_SD,
        "outcome_model": (
            "21 + 2.74*x1 + 1.37*x2 + 1.37*x3 + 1.37*x4 + eps"
        ),
        "mean_wsample_rounds": float(np.mean([
            dataset["n_wsample_rounds"] for dataset in datasets
        ])),
        "covariate_shift_sampler": (
            "airfoil-style weighted target resampling: split an N(0,I) pool "
            "into unweighted source and target pool; draw target indices by "
            "repeated max-normalized rejection thinning with weights exp(x@alpha)"
        ),
        "target_tilt": "p_target(x) proportional to p_pool(x) * exp(x@alpha)",
    }

    metadata_path = os.path.join(save_dir, "metadata.pkl")
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Metadata saved to: {metadata_path}")

    return datasets


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    datasets = generate_all_datasets(
        n_simulations=N_SIMULATIONS,
        n_total=N_TOTAL,
        n_labeled=N_LABELED,
        p=P,
        base_seed=BASE_SEED,
        save_dir=os.path.dirname(os.path.abspath(__file__)),
    )

    print("\n" + "=" * 60)
    print("SAMPLE DATASET STATISTICS (First Dataset)")
    print("=" * 60)
    sample = datasets[0]
    print("Source domain (labeled):")
    print(f"  X shape: {sample['x'].shape}")
    print(f"  Y shape: {sample['y'].shape}")
    print(f"  Y mean: {np.mean(sample['y']):.2f}, std: {np.std(sample['y']):.2f}")
    print("\nTarget domain (weighted resample):")
    print(f"  X shape: {sample['x00'].shape}")
    print(f"  Y shape: {sample['y00'].shape}")
    print(f"  Y mean: {np.mean(sample['y00']):.2f}, std: {np.std(sample['y00']):.2f}")
    print("=" * 60)
