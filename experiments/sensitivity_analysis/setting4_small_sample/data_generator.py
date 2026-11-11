"""Destination-aware copy of the uniform heteroskedastic data generator."""

import argparse
import os
import pickle

import numpy as np


ALPHA = 0.1
D = 5
BETA = np.ones(D)
N_SOURCE = 500
N_TEST = 200
N_SIMULATIONS = 500
BASE_SEED = 42

SOURCE_LEFT = 1
SOURCE_RIGHT = 20
TARGET_LEFT = 10
TARGET_RIGHT = 20


def generate_data(n, d, left, right, beta):
    """Generate uniform covariates and heteroskedastic outcomes."""
    if np.ndim(left) == 0:
        lower = np.full(d, left)
    else:
        lower = left

    x = np.random.uniform(lower, right, size=(n, d))
    noise_sd = np.sqrt(2 + x[:, 0] ** 2)
    y = x @ beta + np.random.randn(n) * noise_sd
    return x, y


def generate_single_dataset(n_source=N_SOURCE, n_test=N_TEST, d=D, beta=None,
                            random_state=None):
    """Generate one source and target sample using the legacy RNG sequence."""
    if beta is None:
        beta = np.ones(d)
    if random_state is not None:
        np.random.seed(random_state)

    x, y = generate_data(n_source, d, SOURCE_LEFT, SOURCE_RIGHT, beta)
    x00, y00 = generate_data(n_test, d, TARGET_LEFT, TARGET_RIGHT, beta)
    return {
        "x": x,
        "y": y,
        "x00": x00,
        "y00": y00,
        "seed": random_state,
        "true_coef": beta.copy(),
        "true_intercept": 0.0,
    }


def generate_all_datasets(n_simulations=N_SIMULATIONS, n_source=N_SOURCE,
                          n_test=N_TEST, d=D, beta=None, base_seed=BASE_SEED,
                          save_dir=None):
    """Generate replications beneath this copied generator by default."""
    if beta is None:
        beta = np.ones(d)
    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    datasets = []
    print(f"Generating {n_simulations} Setting 4 datasets")
    for i in range(n_simulations):
        datasets.append(generate_single_dataset(
            n_source=n_source,
            n_test=n_test,
            d=d,
            beta=beta,
            random_state=base_seed + i,
        ))
        if (i + 1) % 50 == 0 or i + 1 == n_simulations:
            print(f"Generated {i + 1}/{n_simulations}", flush=True)

    with open(os.path.join(save_dir, "simulation_datasets.pkl"), "wb") as handle:
        pickle.dump(datasets, handle)

    metadata = {
        "n_simulations": n_simulations,
        "n_source": n_source,
        "n_test": n_test,
        "d": d,
        "base_seed": base_seed,
        "alpha": ALPHA,
        "source_range": (SOURCE_LEFT, SOURCE_RIGHT),
        "target_range": (TARGET_LEFT, TARGET_RIGHT),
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
