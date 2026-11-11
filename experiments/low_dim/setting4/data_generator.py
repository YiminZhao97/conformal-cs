"""Generate paper Setting 4 with the sample sizes used in Settings 1--3."""

import argparse
import os
import pickle

import numpy as np


ALPHA = 0.1
D = 5
N_SOURCE = 3000
N_TEST = 2000
N_SIMULATIONS = 500
BASE_SEED = 42
DESIGN_ID = "paper_setting4_large_sample_v1"

SOURCE_LEFT = 1.0
SOURCE_RIGHT = 20.0
TARGET_LEFT = 10.0
TARGET_RIGHT = 20.0

INTERCEPT = 0.0
TRUE_COEF = np.ones(D)
SOURCE_BLP_INTERCEPT = INTERCEPT
SOURCE_BLP_COEF = TRUE_COEF.copy()


def conditional_mean(x):
    """Paper Setting 4 conditional mean."""
    return INTERCEPT + x @ TRUE_COEF


def noise_scale(x):
    """Conditional standard deviation; Var(Y|X) = 2 + X1^2."""
    return np.sqrt(2.0 + x[:, 0] ** 2)


def generate_data(n, d, left, right):
    """Generate paper Setting 4 data by direct uniform sampling."""
    if d != D:
        raise ValueError(f"Revised Setting 4 requires d={D}; received d={d}")
    if np.ndim(left) == 0:
        lower = np.full(d, left)
    else:
        lower = np.asarray(left)

    x = np.random.uniform(lower, right, size=(n, d))
    y = conditional_mean(x) + noise_scale(x) * np.random.randn(n)
    return x, y


def generate_single_dataset(n_source=N_SOURCE, n_test=N_TEST, d=D,
                            random_state=None):
    """Generate one independent source/target pair using Setting 4's RNG flow."""
    if n_source <= 0 or n_test <= 0:
        raise ValueError("n_source and n_test must be positive")
    if random_state is not None:
        np.random.seed(random_state)

    x, y = generate_data(n_source, d, SOURCE_LEFT, SOURCE_RIGHT)
    x00, y00 = generate_data(n_test, d, TARGET_LEFT, TARGET_RIGHT)
    return {
        "x": x,
        "y": y,
        "x00": x00,
        "y00": y00,
        "seed": random_state,
        # Legacy runner fields: source-population best linear projection.
        "true_coef": SOURCE_BLP_COEF.copy(),
        "true_intercept": float(SOURCE_BLP_INTERCEPT),
    }


def generate_all_datasets(n_simulations=N_SIMULATIONS, n_source=N_SOURCE,
                          n_test=N_TEST, d=D, base_seed=BASE_SEED,
                          save_dir=None):
    """Generate seeded replications and save datasets plus metadata."""
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")
    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    datasets = []
    print(f"Generating {n_simulations} revised Setting 4 datasets")
    for i in range(n_simulations):
        datasets.append(generate_single_dataset(
            n_source=n_source,
            n_test=n_test,
            d=d,
            random_state=base_seed + i,
        ))
        if (i + 1) % 50 == 0 or i + 1 == n_simulations:
            print(f"Generated {i + 1}/{n_simulations}", flush=True)

    with open(os.path.join(save_dir, "simulation_datasets.pkl"), "wb") as handle:
        pickle.dump(datasets, handle)

    metadata = {
        "setting": "4_large_sample",
        "design_id": DESIGN_ID,
        "n_simulations": n_simulations,
        "n_source": n_source,
        "n_target": n_test,
        "n_test": n_test,
        "n_train": n_source // 2,
        "n_cal": n_source - n_source // 2,
        "d": d,
        "p": d,
        "base_seed": base_seed,
        "alpha": ALPHA,
        "source_range": (SOURCE_LEFT, SOURCE_RIGHT),
        "target_range": (TARGET_LEFT, TARGET_RIGHT),
        "source_covariate_distribution": "independent Uniform(1, 20) coordinates",
        "target_covariate_distribution": "independent Uniform(10, 20) coordinates",
        "covariate_shift_sampler": (
            "direct independent source and target uniform draws; no exponential "
            "tilt or target resampling"
        ),
        "outcome_model": (
            "x1 + x2 + x3 + x4 + x5 + sqrt(2+x1^2)*eps"
        ),
        "noise_model": "eps ~ N(0, 1); scale(x)=sqrt(2+x1^2)",
        "conditional_variance": "2+x1^2",
        "prediction_model": (
            "Ridge(alpha=1.0) on untransformed [x1,x2,x3,x4,x5]"
        ),
        "coefficient_reference_label": (
            "true paper Setting 4 linear conditional mean"
        ),
        "source_population_blp_intercept": float(SOURCE_BLP_INTERCEPT),
        "source_population_blp_coef": SOURCE_BLP_COEF.copy(),
        "legacy_runner_reference_fields": ["true_intercept", "true_coef"],
    }
    with open(os.path.join(save_dir, "metadata.pkl"), "wb") as handle:
        pickle.dump(metadata, handle)

    print(f"Saved datasets and metadata to {save_dir}")
    return datasets


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-simulations", type=int, default=N_SIMULATIONS)
    parser.add_argument("--n-source", type=int, default=N_SOURCE)
    parser.add_argument("--n-test", type=int, default=N_TEST)
    parser.add_argument("--base-seed", type=int, default=BASE_SEED)
    parser.add_argument("--save-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_all_datasets(
        n_simulations=args.n_simulations,
        n_source=args.n_source,
        n_test=args.n_test,
        base_seed=args.base_seed,
        save_dir=args.save_dir,
    )
