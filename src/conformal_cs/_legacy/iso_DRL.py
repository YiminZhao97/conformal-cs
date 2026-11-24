"""
Isotonic Distributionally Robust Learning (iso-DRL) conformal intervals.

Self-contained extraction of the core routines from
``original repo/iso-DRL/codes`` with a benchmark-friendly API.

Public entry point:

    iso_drl_split_conformal_inference(
        model, X_cal, Y_cal, X_test, alpha=0.1, rho=0.1, f_div="kl",
        iso_mode="density_ratio",
    ) -> (lower, upper, avg_width)

The function assumes ``model`` is already fitted. It internally splits the
source calibration data into:

    1. interval calibration points, used to build residual quantiles;
    2. risk-audit points, used to estimate source coverage and the iso-DRL
       robustness correction.

If you already have a separate audit set, pass ``X_risk`` and ``Y_risk``.
"""

from typing import NamedTuple, Optional
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize
from scipy.special import logsumexp
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _feature_matrix(x):
    """Preserve sparse covariates while normalizing dense inputs to float arrays."""
    return sparse.csr_matrix(x, dtype=float) if sparse.issparse(x) else np.asarray(x, dtype=float)


def _stack_feature_matrices(matrices):
    matrices = list(matrices)
    if any(sparse.issparse(x) for x in matrices):
        return sparse.vstack([sparse.csr_matrix(x, dtype=float) for x in matrices], format="csr")
    return np.vstack([np.asarray(x, dtype=float) for x in matrices])


class IsoDRLInfo(NamedTuple):
    """Diagnostics for an iso-DRL interval run."""

    alpha: float
    alpha_effective: float
    rho: float
    f_div: str
    iso_mode: str
    delta: float
    source_risk_coverage: float
    projected_risk_coverage: float
    n_interval_cal: int
    n_risk: int


def weighted_quantile(values, prob: float, weights=None) -> float:
    """Weighted empirical quantile matching the original iso-DRL helper."""
    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.ones_like(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.ndim != 1 or weights.ndim != 1 or len(values) != len(weights):
        raise ValueError("values and weights must be one-dimensional arrays of equal length.")
    if not 0.0 <= prob <= 1.0:
        raise ValueError("prob must be in [0, 1].")
    if np.sum(weights) <= 0:
        raise ValueError("weights must have positive total mass.")

    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cutoff = np.cumsum(sorted_weights / np.sum(sorted_weights))
    idx = np.where(cutoff > prob)[0]
    if len(idx) == 0:
        return float("inf")
    return float(sorted_values[idx[0]])


def split_conformal_intervals(
    model,
    X_cal,
    Y_cal,
    X_test,
    alpha: float = 0.1,
    weights_cal=None,
    weights_test=None,
    clamp_infinite_quantile: bool = True,
    *,
    score_fn=None,
    interval_fn=None,
):
    """Residual split-conformal intervals for a fitted regression model.

    ``weights_cal`` and ``weights_test`` optionally enable weighted conformal
    quantiles. A ``+inf`` score is appended per test point, as in weighted CP.
    """
    X_cal = _feature_matrix(X_cal)
    Y_cal = np.asarray(Y_cal, dtype=float)
    X_test = _feature_matrix(X_test)

    if len(Y_cal) == 0:
        raise ValueError("X_cal/Y_cal must contain at least one calibration point.")

    from .._scores import RegressionScore
    score = RegressionScore(score_fn, interval_fn)
    scores = score.scores(model, X_cal, Y_cal)

    if weights_cal is None:
        q = weighted_quantile(scores, 1.0 - alpha, np.ones(len(scores)))
        lower, upper = score.intervals(model, X_test, q)
        width = float(2.0 * q) if score_fn is None else float(np.mean(upper - lower))
        return lower, upper, width

    weights_cal = np.asarray(weights_cal, dtype=float)
    if len(weights_cal) != len(scores):
        raise ValueError("weights_cal must have the same length as Y_cal.")
    if weights_test is None:
        weights_test = np.ones(X_test.shape[0])
    weights_test = np.asarray(weights_test, dtype=float)
    if len(weights_test) != X_test.shape[0]:
        raise ValueError("weights_test must have the same length as X_test.")

    scores_aug = np.concatenate([scores, [np.inf]])
    max_score = float(np.max(scores))
    q = np.empty(X_test.shape[0], dtype=float)
    for i, weight_new in enumerate(weights_test):
        weights_aug = np.concatenate([weights_cal, [weight_new]])
        qt = weighted_quantile(scores_aug, 1.0 - alpha, weights_aug)
        q[i] = min(qt, max_score) if clamp_infinite_quantile else qt

    lower, upper = score.intervals(model, X_test, q)
    return lower, upper, float(np.mean(upper - lower))


def _entr(w):
    """Elementwise KL generator x log x with the original near-zero behavior."""
    w = np.asarray(w, dtype=float)
    out = np.empty_like(w, dtype=float)
    near_zero = np.abs(w) <= 1e-4
    positive = w > 0
    out[near_zero] = 0.0
    out[positive & ~near_zero] = w[positive & ~near_zero] * np.log(w[positive & ~near_zero])
    out[~positive & ~near_zero] = np.inf
    return out


def iso_dro(K: int, p, r, rho: float, iso: bool = False, f_div: str = "kl"):
    """Primal f-divergence DRO correction from the original iso-DRL code."""
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    p_mean = np.mean(p)
    p_scaled = p / p_mean
    alpha_hat = np.sum(r * p_scaled)

    A = np.eye(K)
    for k in range(1, K):
        A[k, k - 1] = -1.0

    objective = lambda x: -np.sum(x * r * p_scaled) + alpha_hat
    mass_constraint = lambda x: np.sum(p_scaled * x)

    if f_div == "bounds":
        upper_bound = 1.0 + rho
        lower_bound = 1.0 / upper_bound
        t_star = (upper_bound - 1.0) / (upper_bound - lower_bound)
        w_star = lower_bound * np.ones(len(p))
        unique_r = np.unique(r)
        if len(unique_r) > 1:
            p_unique = np.array([np.mean(r == val) for val in unique_r])
            p_sum = 0.0
            k = 0
            while p_sum < t_star and k < len(p_unique):
                p_sum += p_unique[k]
                k += 1
            r_star = unique_r[k - 1]
            w_star[r > r_star] = upper_bound
            if p_sum > t_star:
                density = np.sum(p[r == r_star])
                eta = lower_bound + ((upper_bound - lower_bound) * p_sum - (upper_bound - 1.0)) / density
                w_star[r == r_star] = eta
        else:
            w_star = np.ones(len(p))
        delta = (np.sum(p_scaled * r * w_star) - alpha_hat) * p_mean
        return w_star, float(delta)

    if f_div == "chi-sq":
        div_constraint = lambda x: np.sum(p_scaled * (x - 1.0) ** 2)
    elif f_div == "kl":
        div_constraint = lambda x: np.sum(_entr(x) * p_scaled)
    else:
        raise ValueError("f_div must be one of {'kl', 'chi-sq', 'bounds'}.")

    constraints = [
        NonlinearConstraint(mass_constraint, 1.0 / p_mean, 1.0 / p_mean),
        NonlinearConstraint(div_constraint, -np.inf, rho / p_mean),
    ]
    if iso:
        constraints.append(LinearConstraint(A, np.zeros(K), np.inf * np.ones(K)))

    bounds = Bounds(np.zeros(K), 100.0 * np.ones(K))
    res = None
    for _ in range(10):
        x0 = np.random.uniform(0.2, 2.0, K)
        res = minimize(objective, x0, constraints=constraints, bounds=bounds, method="SLSQP", tol=1e-4)
        if res.status == 0:
            break

    if res is not None and res.status == 0:
        w_star = res.x
        delta = (np.sum(p_scaled * r * w_star) - alpha_hat) * p_mean
    else:
        w_star = np.full(K, np.inf)
        delta = np.inf
    return w_star, float(delta)


def iso_dual_kl(K: int, p, r, rho: float, random_state=None):
    """KL dual DRO correction from the original iso-DRL code."""
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    p_mean = np.mean(p)
    p_scaled = p / p_mean
    alpha_hat = np.sum(r * p_scaled)
    rng = np.random if random_state is None else np.random.RandomState(random_state)

    def objective(x):
        lam = float(np.atleast_1d(x)[0])
        if lam <= 0.0:
            return np.inf
        return lam * (rho + np.log(p_mean) + logsumexp(np.log(p_scaled) + r / lam))

    res = None
    for _ in range(10):
        x0 = rng.uniform(1e-4, 1.0, 1)
        res = minimize(objective, x0, bounds=Bounds([1e-12], [np.inf]), method="SLSQP", tol=1e-4)
        if res.status == 0:
            break

    if res is not None and res.status == 0:
        lam_star = np.atleast_1d(res.x)
        delta_star = -alpha_hat * p_mean + objective(lam_star)
    else:
        lam_star = np.array([np.inf])
        delta_star = np.inf
    return lam_star, float(delta_star)


def part_ord(a, b) -> int:
    """Partial order used by the paper: a <= b iff all coordinates are <=."""
    a = np.asarray(a)
    b = np.asarray(b)
    if np.all(a <= b):
        return 1
    if np.all(a > b):
        return -1
    return 0


def iso_proj(r, x, p=None):
    """Weighted isotonic projection under the coordinatewise partial order."""
    r = np.asarray(r, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(r)
    if p is None:
        p = np.ones(n)
    p = np.asarray(p, dtype=float)

    if n <= 1:
        return r.copy()

    objective = lambda y: np.sum(p * (y - r) ** 2)

    constraints_rows = []
    if x.ndim > 1:
        for i in range(n):
            for j in range(i + 1, n):
                order = part_ord(x[i], x[j])
                if order == 1:
                    row = np.zeros(n)
                    row[i] = -1.0
                    row[j] = 1.0
                    constraints_rows.append(row)
                elif order == -1:
                    row = np.zeros(n)
                    row[j] = -1.0
                    row[i] = 1.0
                    constraints_rows.append(row)
    else:
        rank = np.argsort(x)
        for k in range(1, n):
            row = np.zeros(n)
            row[rank[k - 1]] = -1.0
            row[rank[k]] = 1.0
            constraints_rows.append(row)

    if not constraints_rows:
        return r.copy()

    A = np.asarray(constraints_rows)
    linear_constraint = LinearConstraint(A, np.zeros(len(A)), np.inf * np.ones(len(A)))

    res = None
    for _ in range(10):
        y0 = r + np.random.uniform(-1.0, 1.0, n)
        res = minimize(objective, y0, constraints=(linear_constraint,), method="SLSQP", options={"gtol": 1e-6})
        if res.status == 0:
            break

    if res is None or res.status != 0:
        warnings.warn("iso_proj did not converge; using unprojected risk values.", RuntimeWarning)
        return r.copy()
    return np.clip(res.x, 0.0, 1.0)


def fit_density_ratio_classifier(
    X_source,
    X_target,
    random_state: Optional[int] = None,
    clip_epsilon: float = 1e-6,
    propensity_model: str = "logistic",
):
    """Fit a source-vs-target logistic classifier for density-ratio estimates."""
    X_source = _feature_matrix(X_source)
    X_target = _feature_matrix(X_target)

    X = _stack_feature_matrices([X_source, X_target])
    labels = np.concatenate([np.zeros(X_source.shape[0]), np.ones(X_target.shape[0])])
    if propensity_model == "logistic":
        clf = LogisticRegression(solver="liblinear", max_iter=1000, random_state=random_state)
    elif propensity_model == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError("propensity_model must be one of {'logistic', 'random_forest'}.")

    clf.fit(X, labels)

    def ratio_fn(x):
        prob_target = clf.predict_proba(_feature_matrix(x))[:, 1]
        prob_target = np.clip(prob_target, clip_epsilon, 1.0 - clip_epsilon)
        prior_correction = X_source.shape[0] / max(X_target.shape[0], 1)
        return prior_correction * prob_target / (1.0 - prob_target)

    return clf, ratio_fn


def _split_interval_and_risk_sets(X_cal, Y_cal, risk_fraction: float, random_state):
    X_cal = _feature_matrix(X_cal)
    Y_cal = np.asarray(Y_cal, dtype=float)
    if not 0.0 < risk_fraction < 1.0:
        raise ValueError("risk_fraction must be in (0, 1).")
    if len(Y_cal) < 4:
        raise ValueError("Need at least four calibration points to split interval/risk sets.")

    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(Y_cal))
    n_risk = int(round(risk_fraction * len(Y_cal)))
    n_risk = min(max(n_risk, 1), len(Y_cal) - 1)
    risk_idx = perm[:n_risk]
    interval_idx = perm[n_risk:]
    return X_cal[interval_idx], Y_cal[interval_idx], X_cal[risk_idx], Y_cal[risk_idx]


def _project_risk(
    r,
    X_risk,
    X_density_source,
    X_test,
    iso_mode: str,
    random_state,
    clip_epsilon: float,
    propensity_model: str = "logistic",
):
    r = np.asarray(r, dtype=float)
    if iso_mode == "none":
        return r
    if iso_mode == "partial_order":
        return iso_proj(r, X_risk, np.ones(len(r)))
    if iso_mode == "density_ratio":
        _, ratio_fn = fit_density_ratio_classifier(
            X_density_source,
            X_test,
            random_state=random_state,
            clip_epsilon=clip_epsilon,
            propensity_model=propensity_model,
        )
        log_ratio = np.log(np.maximum(ratio_fn(X_risk), clip_epsilon))
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(log_ratio, r)
        return np.clip(iso.predict(log_ratio), 0.0, 1.0)
    raise ValueError("iso_mode must be one of {'density_ratio', 'partial_order', 'none'}.")


def _dro_delta(r, rho: float, f_div: str, random_state=None):
    r = np.asarray(r, dtype=float)
    p = np.ones(len(r)) / len(r)
    if f_div == "kl":
        _, delta = iso_dual_kl(len(r), p, r, rho, random_state=random_state)
    else:
        _, delta = iso_dro(len(r), p, r, rho, iso=False, f_div=f_div)
    return float(delta)


def iso_drl_split_conformal_inference(
    model,
    X_cal,
    Y_cal,
    X_test,
    alpha: float = 0.1,
    rho: float = 0.1,
    f_div: str = "kl",
    iso_mode: str = "density_ratio",
    risk_fraction: float = 0.5,
    X_risk=None,
    Y_risk=None,
    X_density_source=None,
    random_state: Optional[int] = None,
    clip_epsilon: float = 1e-6,
    propensity_model: str = "logistic",
    return_info: bool = False,
    optimizer_random_state=None,
    *,
    score_fn=None,
    interval_fn=None,
):
    """iso-DRL split conformal intervals for a fitted regression model.

    Parameters
    ----------
    model
        Fitted regressor exposing ``predict(X)``.
    X_cal, Y_cal
        Source-domain calibration data. If ``X_risk``/``Y_risk`` are not
        supplied, these points are split into interval-calibration and risk
        audit sets.
    X_test
        Target-domain covariates where intervals are required. Labels are not
        used by the method.
    alpha
        Target miscoverage level.
    rho
        f-divergence radius for the DRO correction.
    f_div
        One of ``"kl"``, ``"chi-sq"``, or ``"bounds"``.
    iso_mode
        ``"density_ratio"`` for 1D isotonic regression over estimated
        target/source density ratios, ``"partial_order"`` for coordinatewise
        isotonic projection, or ``"none"`` for non-isotonic DRL.
    risk_fraction
        Fraction of ``X_cal`` used as the risk-audit set when no explicit
        ``X_risk``/``Y_risk`` is provided.
    X_risk, Y_risk
        Optional separate source-domain audit set.
    X_density_source
        Optional source covariates for fitting the density-ratio classifier.
        Defaults to all available source covariates used by this run.
    random_state
        Seed controlling the internal split and logistic classifier.
    clip_epsilon
        Probability/rate clipping used in the density-ratio classifier.
    propensity_model
        Density-ratio classifier for ``iso_mode="density_ratio"``. Use
        ``"logistic"`` for the correctly specified propensity model and
        ``"random_forest"`` for the misspecified sensitivity analysis.
    return_info
        If True, return ``(lower, upper, avg_width, IsoDRLInfo)``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1].")
    if rho < 0.0:
        raise ValueError("rho must be nonnegative.")

    X_cal = _feature_matrix(X_cal)
    Y_cal = np.asarray(Y_cal, dtype=float)
    X_test = _feature_matrix(X_test)

    if (X_risk is None) != (Y_risk is None):
        raise ValueError("X_risk and Y_risk must be supplied together.")

    if X_risk is None:
        X_interval, Y_interval, X_risk, Y_risk = _split_interval_and_risk_sets(
            X_cal, Y_cal, risk_fraction=risk_fraction, random_state=random_state
        )
        source_for_density = X_cal
    else:
        X_interval, Y_interval = X_cal, Y_cal
        X_risk = _feature_matrix(X_risk)
        Y_risk = np.asarray(Y_risk, dtype=float)
        source_for_density = _stack_feature_matrices([X_cal, X_risk])

    if X_density_source is not None:
        source_for_density = _feature_matrix(X_density_source)

    risk_lower, risk_upper, _ = split_conformal_intervals(
        model, X_interval, Y_interval, X_risk, alpha=alpha,
        score_fn=score_fn, interval_fn=interval_fn,
    )
    source_coverage = ((risk_lower <= Y_risk) & (Y_risk <= risk_upper)).astype(float)
    source_miscoverage = 1.0 - source_coverage

    # The DRO correction is a correction for risk, i.e. miscoverage.  Projecting
    # coverage and then subtracting its DRO increase from alpha is not coherent
    # and can leave the final intervals much too narrow under target shift.
    projected_miscoverage = _project_risk(
        source_miscoverage,
        X_risk,
        source_for_density,
        X_test,
        iso_mode=iso_mode,
        random_state=random_state,
        clip_epsilon=clip_epsilon,
        propensity_model=propensity_model,
    )

    delta = _dro_delta(projected_miscoverage, rho=rho, f_div=f_div,
                       random_state=optimizer_random_state)
    alpha_effective = max(float(alpha) - delta, 0.0)
    if not np.isfinite(alpha_effective):
        alpha_effective = 0.0

    lower, upper, avg_width = split_conformal_intervals(
        model, X_interval, Y_interval, X_test, alpha=alpha_effective,
        score_fn=score_fn, interval_fn=interval_fn,
    )

    if return_info:
        info = IsoDRLInfo(
            alpha=float(alpha),
            alpha_effective=float(alpha_effective),
            rho=float(rho),
            f_div=str(f_div),
            iso_mode=str(iso_mode),
            delta=float(delta),
            source_risk_coverage=float(np.mean(source_coverage)),
            projected_risk_coverage=float(1.0 - np.mean(projected_miscoverage)),
            n_interval_cal=int(len(Y_interval)),
            n_risk=int(len(Y_risk)),
        )
        return lower, upper, avg_width, info
    return lower, upper, avg_width


def iso_drl_intervals(*args, **kwargs):
    """Alias returning per-point widths instead of average width."""
    return_info = kwargs.pop("return_info", False)
    result = iso_drl_split_conformal_inference(*args, return_info=return_info, **kwargs)
    if return_info:
        lower, upper, _, info = result
        return lower, upper, upper - lower, info
    lower, upper, _ = result
    return lower, upper, upper - lower
