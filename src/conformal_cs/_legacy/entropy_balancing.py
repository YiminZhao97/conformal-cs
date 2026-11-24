"""
Entropy-balanced weighted split conformal prediction.

This module implements calibration-only entropy balancing:

1. Fit one global entropy-balancing weight vector on the calibration covariates
   so weighted calibration moments match test-set moments.
2. Compute one weighted empirical quantile of the calibration scores.
3. Use this common cutoff for all target observations, without a test-point
   mass or an appended infinite score.

The main public entry point is:

    entropy_balanced_conformal_quantiles(...)
        -> q_hat

    entropy_balanced_split_conformal_intervals(...)
        -> (lower, upper, avg_width)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import warnings

import cvxpy as cp
import numpy as np
from scipy import sparse


Moment = Literal["mean", "second", "both"]
QUANTILE_METHOD = "calibration_only"


@dataclass(frozen=True)
class EntropyBalanceInfo:
    """Diagnostics from the global entropy-balancing solve."""

    status: str
    objective_value: float | None
    fallback_used: bool
    moment: str
    balance_tol: float
    max_constraint_violation: float | None


def _as_2d_float_array(x, name: str) -> np.ndarray:
    if sparse.issparse(x):
        arr = sparse.csr_matrix(x, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 1D or 2D array.")
        if arr.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one row.")
        return arr
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D array.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one row.")
    return arr


def moment_features(X, moment: Moment = "mean") -> np.ndarray:
    """Build the covariate functions f(X) used in entropy balancing.

    Parameters
    ----------
    X
        Covariate matrix of shape (n, d).
    moment
        "mean" balances first moments X.
        "second" balances raw second moments X**2.
        "both" balances [X, X**2].
    """
    X = _as_2d_float_array(X, "X")

    if moment == "mean":
        return X
    if moment == "second":
        return X.multiply(X) if sparse.issparse(X) else X**2
    if moment == "both":
        if sparse.issparse(X):
            return sparse.hstack([X, X.multiply(X)], format="csr")
        return np.hstack([X, X**2])
    raise ValueError("moment must be one of {'mean', 'second', 'both'}.")


def _solve_with_fallbacks(problem: cp.Problem, solver=None, verbose: bool = False):
    if solver is not None:
        problem.solve(solver=solver, verbose=verbose)
        return

    installed = set(cp.installed_solvers())
    for candidate in (cp.ECOS, cp.CLARABEL, cp.SCS):
        if candidate not in installed:
            continue
        try:
            kwargs = {"solver": candidate, "verbose": verbose}
            if candidate == cp.ECOS:
                kwargs["max_iters"] = 1000
            elif candidate == cp.SCS:
                kwargs["max_iters"] = 5000
            problem.solve(**kwargs)
            if problem.status in {"optimal", "optimal_inaccurate"}:
                return
        except Exception:
            continue


def entropy_balancing_weights(
    X_cal,
    X_test,
    moment: Moment = "mean",
    balance_tol: float | np.ndarray = 0.0,
    min_weight: float = 0.0,
    solver=None,
    verbose: bool = False,
    return_info: bool = False,
):
    """Compute global calibration weights by entropy balancing.

    The optimization solves

        maximize_w sum_i -w_i log(w_i)
        subject to sum_i w_i = 1,
                   sum_i w_i f(X_cal_i) = mean_j f(X_test_j),
                   w_i >= min_weight.

    If ``balance_tol`` is positive, each moment equality is relaxed to a two-sided
    interval around the target. If the problem is infeasible or a solver fails,
    the function falls back to uniform weights.
    """
    X_cal = _as_2d_float_array(X_cal, "X_cal")
    X_test = _as_2d_float_array(X_test, "X_test")
    if X_cal.shape[1] != X_test.shape[1]:
        raise ValueError("X_cal and X_test must have the same number of columns.")

    Phi_cal = moment_features(X_cal, moment)
    target = np.asarray(moment_features(X_test, moment).mean(axis=0)).reshape(-1)
    n_cal = X_cal.shape[0]

    tol = np.asarray(balance_tol, dtype=float)
    if np.any(tol < 0):
        raise ValueError("balance_tol must be nonnegative.")
    try:
        tolerance = np.broadcast_to(tol, target.shape)
    except ValueError as exc:
        raise ValueError(
            "balance_tol must be scalar or match the number of moment features."
        ) from exc

    # A nonnegative weighted average must lie within each calibration feature's
    # observed range. Reject impossible tolerances before invoking a conic solver;
    # some solvers otherwise return numerically invalid ``optimal_inaccurate``
    # solutions for these deliberately non-overlapping domain splits.
    if sparse.issparse(Phi_cal):
        feature_min = np.asarray(Phi_cal.min(axis=0).toarray()).reshape(-1)
        feature_max = np.asarray(Phi_cal.max(axis=0).toarray()).reshape(-1)
    else:
        feature_min = Phi_cal.min(axis=0)
        feature_max = Phi_cal.max(axis=0)
    required_tolerance = np.maximum.reduce(
        [
            feature_min - target,
            target - feature_max,
            np.zeros_like(target),
        ]
    )
    if np.any(required_tolerance > tolerance + 1e-12):
        weights = np.full(n_cal, 1.0 / n_cal)
        info = EntropyBalanceInfo(
            status="infeasible_by_moment_range",
            objective_value=None,
            fallback_used=True,
            moment=moment,
            balance_tol=float(np.max(tol)) if tol.ndim else float(tol),
            max_constraint_violation=None,
        )
        if return_info:
            return weights, info
        return weights

    w = cp.Variable(n_cal)
    constraints = [cp.sum(w) == 1.0, w >= float(min_weight)]

    weighted_moments = cp.Constant(Phi_cal.T) @ w
    if tol.ndim == 0 and float(tol) == 0.0:
        constraints.append(weighted_moments == target)
    else:
        constraints.extend(
            [weighted_moments <= target + tol, weighted_moments >= target - tol]
        )

    problem = cp.Problem(cp.Maximize(cp.sum(cp.entr(w))), constraints)
    status = "not_solved"
    objective_value = None

    try:
        _solve_with_fallbacks(problem, solver=solver, verbose=verbose)
        status = problem.status
        objective_value = None if problem.value is None else float(problem.value)
    except Exception as exc:
        status = f"solver_error: {exc}"

    fallback_used = w.value is None or status not in {"optimal", "optimal_inaccurate"}
    max_constraint_violation = None
    if fallback_used:
        weights = np.full(n_cal, 1.0 / n_cal)
    else:
        weights = np.maximum(np.asarray(w.value, dtype=float), 0.0)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            fallback_used = True
            weights = np.full(n_cal, 1.0 / n_cal)
        else:
            weights = weights / total
            tolerance = np.broadcast_to(tol, target.shape)
            achieved = np.asarray(weights @ Phi_cal).reshape(-1)
            residual = np.abs(achieved - target) - tolerance
            max_constraint_violation = float(np.max(residual))
            if max_constraint_violation > 1e-6:
                status = f"{status}_constraint_violation"
                fallback_used = True
                weights = np.full(n_cal, 1.0 / n_cal)

    info = EntropyBalanceInfo(
        status=status,
        objective_value=objective_value,
        fallback_used=fallback_used,
        moment=moment,
        balance_tol=float(np.max(tol)) if tol.ndim else float(tol),
        max_constraint_violation=max_constraint_violation,
    )
    if return_info:
        return weights, info
    return weights


def weighted_quantile(scores, weights, alpha: float) -> float:
    """Smallest supplied score whose normalized cumulative weight is >= 1-alpha.

    No additional score or mass is appended, and the quantile level is not
    adjusted for calibration sample size.
    """
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if scores.ndim != 1 or weights.ndim != 1:
        raise ValueError("scores and weights must be 1D arrays.")
    if len(scores) != len(weights):
        raise ValueError("scores and weights must have the same length.")
    if len(scores) == 0:
        raise ValueError("scores and weights must be nonempty.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")

    weights = np.maximum(weights, 0.0)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("weights must have positive finite sum.")
    weights = weights / total

    order = np.argsort(scores)
    sorted_scores = scores[order]
    cum_weights = np.cumsum(weights[order])
    idx = np.searchsorted(cum_weights, 1.0 - alpha, side="left")
    idx = min(idx, len(sorted_scores) - 1)
    return float(sorted_scores[idx])


def weighted_quantile_with_infinity(scores, weights, alpha: float) -> float:
    """Historical helper name; any infinity atom must be supplied by the caller.

    Retained for replaying the earlier kNN results. Current EB uses
    ``weighted_quantile`` on calibration scores alone.
    """
    return weighted_quantile(scores, weights, alpha)


def knn_test_masses(X_cal, X_test, global_weights, K: int = 10) -> np.ndarray:
    """Historical replay helper, unused by the current EB implementation."""
    from sklearn.neighbors import NearestNeighbors
    X_cal = _as_2d_float_array(X_cal, "X_cal")
    X_test = _as_2d_float_array(X_test, "X_test")
    global_weights = np.asarray(global_weights, dtype=float)

    if global_weights.shape != (X_cal.shape[0],):
        raise ValueError("global_weights must have shape (n_cal,).")
    if K <= 0:
        raise ValueError("K must be positive.")

    n_neighbors = min(int(K), X_cal.shape[0])
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(X_cal)
    _, neighbor_idx = knn.kneighbors(X_test)
    return global_weights[neighbor_idx].mean(axis=1)


def entropy_balanced_conformal_quantiles(
    scores_cal,
    X_cal,
    X_test,
    alpha: float = 0.1,
    K: int | None = None,
    moment: Moment = "mean",
    balance_tol: float | np.ndarray = 0.0,
    solver=None,
    verbose: bool = False,
    return_info: bool = False,
):
    """A common entropy-balanced cutoff, repeated for all target observations.

    Solve one global entropy-balancing problem, then take the weighted
    empirical quantile of calibration scores alone. ``K`` is deprecated and
    ignored; it does not enable the historical kNN procedure.
    """
    if K is not None:
        warnings.warn(
            "K is deprecated and ignored: EB now uses a calibration-only "
            "weighted quantile without kNN or test-point mass.",
            DeprecationWarning,
            stacklevel=2,
        )
    X_cal = _as_2d_float_array(X_cal, "X_cal")
    X_test = _as_2d_float_array(X_test, "X_test")
    scores_cal = np.asarray(scores_cal, dtype=float).reshape(-1)
    if len(scores_cal) != X_cal.shape[0]:
        raise ValueError("scores_cal must have length n_cal.")

    global_weights, eb_info = entropy_balancing_weights(
        X_cal,
        X_test,
        moment=moment,
        balance_tol=balance_tol,
        solver=solver,
        verbose=verbose,
        return_info=True,
    )
    cutoff = weighted_quantile(scores_cal, global_weights, alpha)
    cutoffs = np.full(X_test.shape[0], cutoff, dtype=float)

    if return_info:
        info = {
            "entropy_balance": eb_info,
            "global_weights": global_weights,
            "test_masses": np.zeros(X_test.shape[0], dtype=float),
            "cutoff": cutoff,
            "quantile_method": QUANTILE_METHOD,
        }
        return cutoffs, info
    return cutoffs


def entropy_balanced_split_conformal_intervals(
    model,
    X_cal,
    Y_cal,
    X_test,
    alpha: float = 0.1,
    K: int | None = None,
    moment: Moment = "mean",
    balance_tol: float | np.ndarray = 0.0,
    balance_feature_indices=None,
    solver=None,
    verbose: bool = False,
    return_info: bool = False,
    *,
    score_fn=None,
    interval_fn=None,
):
    """Entropy-balanced intervals using a calibration-only weighted quantile.

    Parameters
    ----------
    model
        Fitted model exposing ``predict(X)``.
    X_cal, Y_cal
        Calibration covariates and outcomes.
    X_test
        Test covariates.
    alpha
        Miscoverage level.
    K
        Deprecated and ignored. No nearest-neighbor mass is computed.
    moment
        Which covariate moments to balance: "mean", "second", or "both".
    balance_tol
        Nonnegative equality relaxation for moment constraints.
    balance_feature_indices
        Optional one-dimensional indices selecting the covariates used for
        entropy balancing. Predictions
        continue to use all columns in ``X_cal`` and ``X_test``. This supports
        oracle experiments in which the shifted covariates are known.
    solver
        Optional CVXPY solver, for example ``cp.ECOS``.
    return_info
        If True, also return a diagnostics dictionary.

    Returns
    -------
    lower, upper, avg_width
        Prediction interval endpoints and average interval width.
    """
    X_cal = _as_2d_float_array(X_cal, "X_cal")
    X_test = _as_2d_float_array(X_test, "X_test")
    Y_cal = np.asarray(Y_cal, dtype=float).reshape(-1)
    if len(Y_cal) != X_cal.shape[0]:
        raise ValueError("Y_cal must have length n_cal.")

    X_cal_balance = X_cal
    X_test_balance = X_test
    selected_features = None
    if balance_feature_indices is not None:
        selected_features = np.asarray(balance_feature_indices)
        if selected_features.ndim != 1 or selected_features.size == 0:
            raise ValueError("balance_feature_indices must be a nonempty 1D array.")
        if not np.issubdtype(selected_features.dtype, np.integer):
            raise ValueError("balance_feature_indices must contain integer indices.")
        selected_features = selected_features.astype(int, copy=False)
        if np.any(selected_features < 0) or np.any(selected_features >= X_cal.shape[1]):
            raise ValueError("balance_feature_indices contains an out-of-range index.")
        if np.unique(selected_features).size != selected_features.size:
            raise ValueError("balance_feature_indices must not contain duplicates.")
        X_cal_balance = X_cal[:, selected_features]
        X_test_balance = X_test[:, selected_features]

    from .._scores import RegressionScore
    score = RegressionScore(score_fn, interval_fn)
    scores = score.scores(model, X_cal, Y_cal)

    cutoffs, cutoff_info = entropy_balanced_conformal_quantiles(
        scores,
        X_cal_balance,
        X_test_balance,
        alpha=alpha,
        K=K,
        moment=moment,
        balance_tol=balance_tol,
        solver=solver,
        verbose=verbose,
        return_info=True,
    )

    lower, upper = score.intervals(model, X_test, cutoffs)
    widths = 2.0 * cutoffs if score_fn is None else upper - lower

    avg_width = float(np.mean(widths))
    if return_info:
        info = {
            **cutoff_info,
            "widths": widths,
            "balance_feature_indices": selected_features,
        }
        return lower, upper, avg_width, info
    return lower, upper, avg_width


def weighted_split_conformal_inference_entropy_fast(*args, **kwargs):
    """Backward-compatible alias with the naming style used in simulations."""
    return entropy_balanced_split_conformal_intervals(*args, **kwargs)


if __name__ == "__main__":
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(2026)
    n_train, n_cal, n_test, d = 300, 200, 100, 5
    beta = np.ones(d)

    X_train = rng.normal(size=(n_train, d))
    Y_train = X_train @ beta + rng.normal(size=n_train)
    X_cal = rng.normal(size=(n_cal, d))
    Y_cal = X_cal @ beta + rng.normal(size=n_cal)
    X_test = rng.normal(loc=0.5, size=(n_test, d))

    reg = LinearRegression().fit(X_train, Y_train)
    lo, hi, width, diagnostics = entropy_balanced_split_conformal_intervals(
        reg,
        X_cal,
        Y_cal,
        X_test,
        alpha=0.1,
        moment="both",
        balance_tol=1e-3,
        return_info=True,
    )
    print(f"Average width: {width:.3f}")
    print(f"First interval: [{lo[0]:.3f}, {hi[0]:.3f}]")
    print(diagnostics["entropy_balance"])
