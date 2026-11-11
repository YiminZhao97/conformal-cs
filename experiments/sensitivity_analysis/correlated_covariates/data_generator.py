"""Generate low-dimensional Setting 8 (correlated Setting 3) data."""

import argparse
import os
import pickle

import numpy as np


ALPHA = 0.1
N_TOTAL = 5000
N_LABELED = 3000
N_TEST = 2000
P = 4
N_SIMULATIONS = 500
BASE_SEED = 42

INTERCEPT = 21.0
LINEAR_COEF = np.array([0.0, 1.37, 0.0, 1.37])
EXP_COEF = 2.74
QUAD_COEF = 1.37
SHIFT_ALPHA = np.array([-1.0, 0.5, -0.25, -0.1])

COVARIATE_OFF_DIAGONAL = 0.2
COVARIATE_COVARIANCE = np.full((P, P), COVARIATE_OFF_DIAGONAL)
np.fill_diagonal(COVARIATE_COVARIANCE, 1.0)

# Correlation does not change the source-population BLP from Setting 3. All
# marginal variances remain one; Gaussian integration by parts gives the same
# exp(X1) linear projection, and centered Gaussian third moments are zero for
# the X3^2 term.
SOURCE_BLP_INTERCEPT = 26.887496281718352
SOURCE_BLP_COEF = np.array([4.51749628, 1.37, 0.0, 1.37])


def conditional_mean(x):
    """Nonlinear conditional mean E[Y | X=x]."""
    return (
        INTERCEPT
        + EXP_COEF * np.exp(x[:, 0])
        + x @ LINEAR_COEF
        + QUAD_COEF * x[:, 2] ** 2
    )


def noise_scale(x):
    """Conditional multiplier applied to standard-normal noise."""
    return 1.0 + 3.0 * x[:, 0] ** 2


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


def generate_single_dataset(n_total=N_TOTAL, n_labeled=N_LABELED, p=P,
                            random_state=None):
    """Generate one correlated source sample and tilted target resample."""
    if p != P:
        raise ValueError(f"Setting 8 requires p={P}; received p={p}")
    if not 0 < n_labeled < n_total:
        raise ValueError("n_labeled must be strictly between 0 and n_total")

    rng = np.random.default_rng(random_state)
    n_target_pool = n_total - n_labeled
    n_test = n_target_pool

    dat_x = rng.multivariate_normal(
        mean=np.zeros(p),
        cov=COVARIATE_COVARIANCE,
        size=n_total,
    )
    dat_y = conditional_mean(dat_x) + noise_scale(dat_x) * rng.standard_normal(n_total)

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
        "n_target_pool": n_target_pool,
        "n_wsample_rounds": sample_rounds,
        # Legacy runner field names. These values are the source-population BLP.
        "true_intercept": SOURCE_BLP_INTERCEPT,
        "true_coef": SOURCE_BLP_COEF.copy(),
    }


def generate_all_datasets(n_simulations=N_SIMULATIONS, n_total=N_TOTAL,
                          n_labeled=N_LABELED, p=P, base_seed=BASE_SEED,
                          save_dir=None):
    """Generate seeded replications and save datasets plus metadata."""
    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    datasets = []
    print(f"Generating {n_simulations} Setting 8 datasets")
    for i in range(n_simulations):
        datasets.append(generate_single_dataset(
            n_total=n_total,
            n_labeled=n_labeled,
            p=p,
            random_state=base_seed + i,
        ))
        if (i + 1) % 50 == 0 or i + 1 == n_simulations:
            print(f"Generated {i + 1}/{n_simulations}", flush=True)

    with open(os.path.join(save_dir, "simulation_datasets.pkl"), "wb") as handle:
        pickle.dump(datasets, handle)

    metadata = {
        "setting": 8,
        "n_simulations": n_simulations,
        "n_total": n_total,
        "n_labeled": n_labeled,
        "n_source": n_labeled,
        "n_target_pool": n_total - n_labeled,
        "n_target": n_total - n_labeled,
        "n_test": n_total - n_labeled,
        "n_train": n_labeled // 2,
        "n_cal": n_labeled - n_labeled // 2,
        "p": p,
        "base_seed": base_seed,
        "alpha": ALPHA,
        "shift_alpha": SHIFT_ALPHA.copy(),
        "covariate_mean": np.zeros(P),
        "covariate_covariance": COVARIATE_COVARIANCE.copy(),
        "covariate_off_diagonal": COVARIATE_OFF_DIAGONAL,
        "outcome_model": (
            "21 + 2.74*exp(x1) + 1.37*x2 + 1.37*x3^2 + 1.37*x4 "
            "+ (1 + 3*x1^2)*eps"
        ),
        "noise_model": "eps ~ N(0, 1); scale(x)=1+3*x1^2",
        "mean_wsample_rounds": float(np.mean([
            dataset["n_wsample_rounds"] for dataset in datasets
        ])),
        "covariate_shift_sampler": (
            "airfoil-style weighted target resampling: split an N(0,Sigma) "
            "pool into an unweighted source and target pool; draw target "
            "indices by repeated max-normalized rejection thinning with "
            "weights exp(x@alpha)"
        ),
        "target_tilt": "p_target(x) proportional to p_pool(x) * exp(x@alpha)",
        "prediction_model": "Ridge(alpha=1.0) on untransformed [x1,x2,x3,x4]",
        "coefficient_reference_label": (
            "source-population best linear projection under X~N(0,Sigma)"
        ),
        "source_population_blp_intercept": SOURCE_BLP_INTERCEPT,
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
    parser.add_argument("--n-total", type=int, default=N_TOTAL)
    parser.add_argument("--n-labeled", type=int, default=N_LABELED)
    parser.add_argument("--base-seed", type=int, default=BASE_SEED)
    parser.add_argument("--save-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_all_datasets(
        n_simulations=args.n_simulations,
        n_total=args.n_total,
        n_labeled=args.n_labeled,
        base_seed=args.base_seed,
        save_dir=args.save_dir,
    )
