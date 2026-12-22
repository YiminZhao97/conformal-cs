"""Generate high-dimensional Setting 2 (nonlinear, homoskedastic) data.

The covariate-shift sampler matches the active low-dimensional Settings 1--3:
an unweighted source is selected from one finite Gaussian population and the
remaining target pool is resampled with exponential-tilt weights by the
airfoil-reference max-normalized rejection-thinning algorithm.
"""

import argparse
import os
import pickle

import numpy as np


ALPHA = 0.1
P = 400
FRAC_NONLINEAR = 0.25
P_NONLINEAR = int(round(P * FRAC_NONLINEAR))
S = 50
GAMMA = 2.0
N_TRAIN = 200
N_CAL = 200
N_TEST = 200
N_SOURCE = N_TRAIN + N_CAL
N_TOTAL = N_SOURCE + N_TEST
N_SIMULATIONS = 500
BASE_SEED = 42


def shift_direction(p=P, s=S, gamma=GAMMA):
    """Sparse exponential-tilt direction with Euclidean norm ``gamma``."""
    if not 0 < s <= p:
        raise ValueError("s must be between 1 and p")
    eta = np.zeros(p)
    eta[:s] = gamma / np.sqrt(s)
    return eta


def beta_vector(p=P):
    return np.full(p, 1.0 / np.sqrt(p))


def outcome_signal(x, beta, p_nonlinear=P_NONLINEAR):
    """Apply exp to the first coordinate block and linear terms elsewhere."""
    if not 0 <= p_nonlinear <= x.shape[1]:
        raise ValueError("p_nonlinear must be between 0 and the feature count")
    transformed = x.copy()
    transformed[:, :p_nonlinear] = np.exp(x[:, :p_nonlinear])
    return transformed @ beta


def propensity_weight(x, eta):
    """Exponential target-tilt weights ``w(x) = exp(x @ eta)``."""
    weights = np.exp(x @ eta)
    if not np.all(np.isfinite(weights)):
        raise ValueError("non-finite exponential-tilt weights")
    return weights


def weighted_sample(weights, target_size, rng):
    """Airfoil-reference wsample: keep all max-normalized accepted indices."""
    weights = np.asarray(weights, dtype=float)
    max_weight = np.max(weights)
    if not np.all(np.isfinite(weights)) or max_weight <= 0:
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


def generate_single_dataset(n_source=N_SOURCE, n_test=N_TEST, p=P, s=S,
                            gamma=GAMMA, p_nonlinear=None, random_state=None):
    """Generate one unweighted source sample and tilted target resample."""
    if n_source <= 0 or n_test <= 0:
        raise ValueError("n_source and n_test must be positive")
    if p_nonlinear is None:
        p_nonlinear = int(round(p * FRAC_NONLINEAR))

    rng = np.random.default_rng(random_state)
    n_total = n_source + n_test
    beta = beta_vector(p)
    eta = shift_direction(p, s, gamma)

    dat_x = rng.standard_normal((n_total, p))
    dat_y = (
        outcome_signal(dat_x, beta, p_nonlinear)
        + rng.standard_normal(n_total)
    )

    source_indices = rng.choice(n_total, n_source, replace=False)
    source_mask = np.zeros(n_total, dtype=bool)
    source_mask[source_indices] = True
    x = dat_x[source_mask]
    y = dat_y[source_mask]
    x0 = dat_x[~source_mask]
    y0 = dat_y[~source_mask]

    weights = propensity_weight(x0, eta)
    target_indices, sample_rounds = weighted_sample(weights, n_test, rng)
    x00 = x0[target_indices]
    y00 = y0[target_indices]
    target_pool_ess = float(weights.sum() ** 2 / np.square(weights).sum())

    return {
        "x": x,
        "y": y,
        "x0": x0,
        "y0": y0,
        "x00": x00,
        "y00": y00,
        "seed": random_state,
        "n_target_pool": len(x0),
        "n_wsample_rounds": sample_rounds,
        "n_unique_target_rows": int(np.unique(target_indices).size),
        "target_pool_ess": target_pool_ess,
        # Legacy runner fields: beta is only the coefficient vector before the
        # nonlinear feature map, not a linear conditional-mean coefficient.
        "true_coef": beta.copy(),
        "true_intercept": 0.0,
    }


def generate_all_datasets(n_simulations=N_SIMULATIONS, n_source=N_SOURCE,
                          n_test=N_TEST, p=P, s=S, gamma=GAMMA,
                          p_nonlinear=None, base_seed=BASE_SEED, save_dir=None):
    """Generate seeded replications and save datasets plus metadata."""
    if p_nonlinear is None:
        p_nonlinear = int(round(p * FRAC_NONLINEAR))
    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    datasets = []
    print("Generating high-dimensional Setting 2 datasets")
    print(
        f"p={p}, nonlinear={p_nonlinear}, s={s}, gamma={gamma}, "
        f"source={n_source}, target={n_test}"
    )
    for i in range(n_simulations):
        datasets.append(generate_single_dataset(
            n_source=n_source,
            n_test=n_test,
            p=p,
            s=s,
            gamma=gamma,
            p_nonlinear=p_nonlinear,
            random_state=base_seed + i,
        ))
        if (i + 1) % 50 == 0 or i + 1 == n_simulations:
            print(f"Generated {i + 1}/{n_simulations}", flush=True)

    with open(os.path.join(save_dir, "simulation_datasets.pkl"), "wb") as handle:
        pickle.dump(datasets, handle)

    metadata = {
        "setting": 2,
        "n_simulations": n_simulations,
        "n_total": n_source + n_test,
        "n_labeled": n_source,
        "n_source": n_source,
        "n_train": n_source // 2,
        "n_cal": n_source - n_source // 2,
        "n_target_pool": n_test,
        "n_target": n_test,
        "n_test": n_test,
        "p": p,
        "p_nonlinear": p_nonlinear,
        "s": s,
        "gamma": gamma,
        "shift_eta": shift_direction(p, s, gamma),
        "base_seed": base_seed,
        "alpha": ALPHA,
        "nonlinearity": "coordinatewise_exp",
        "mechanism": "airfoil_weighted_target_resampling",
        "covariate_shift_sampler": (
            "split one N(0,I) population into an unweighted source and target "
            "pool; resample target indices by repeated max-normalized rejection "
            "thinning with weights exp(x@eta)"
        ),
        "target_tilt": "p_target(x) proportional to p_pool(x) * exp(x@eta)",
        "mean_wsample_rounds": float(np.mean([
            dataset["n_wsample_rounds"] for dataset in datasets
        ])),
        "mean_unique_target_rows": float(np.mean([
            dataset["n_unique_target_rows"] for dataset in datasets
        ])),
        "mean_target_pool_ess": float(np.mean([
            dataset["target_pool_ess"] for dataset in datasets
        ])),
        "outcome_model": (
            "sum(beta_j*exp(x_j), j<=p_nonlinear) + "
            "sum(beta_j*x_j, j>p_nonlinear) + eps"
        ),
        "prediction_model": "Ridge(alpha=1.0) on untransformed covariates",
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
