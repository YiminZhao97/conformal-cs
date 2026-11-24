"""Small public adapters; preserved numerical implementations live in _legacy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
from ._scores import RegressionScore, regression_intervals


@dataclass(frozen=True)
class IntervalResult:
    """Endpoints and diagnostics. Infinite endpoints are valid outputs."""

    lower: np.ndarray
    upper: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def widths(self):
        return self.upper - self.lower

    @property
    def mean_width(self):
        return float(np.mean(self.widths))

    def coverage(self, y):
        """Empirical coverage, for evaluation after prediction only."""
        y = np.asarray(y)
        if y.shape != self.lower.shape:
            raise ValueError("y must have the same shape as the interval endpoints")
        return float(np.mean((self.lower <= y) & (y <= self.upper)))


def _validate(X_cal, y_cal, X_test, alpha):
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if len(X_cal.shape) != 2 or len(X_test.shape) != 2:
        raise ValueError("X_cal and X_test must be two-dimensional arrays")
    if X_cal.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError("calibration and test arrays must be nonempty")
    if X_cal.shape[1] != X_test.shape[1]:
        raise ValueError("calibration and test arrays must have the same features")
    if np.shape(y_cal) != (X_cal.shape[0],):
        raise ValueError("y_cal must have shape (n_cal,)")


def _radius(rho):
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")


def _result(raw, diagnostics=None):
    return IntervalResult(np.asarray(raw[0]), np.asarray(raw[1]), diagnostics or {})


def scp_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1,
                  quantile_method="benchmark", score_fn=None, interval_fn=None):
    """Split conformal intervals using a fitted regression model.

    ``benchmark`` preserves the manuscript's NumPy linear interpolation at
    ceil((n+1)*(1-alpha))/n. ``order_statistic`` selects the finite-sample
    conformal order statistic instead. These are deliberately distinct modes.
    Both return infinite intervals when the requested rank exceeds n.
    Optional ``score_fn(model, X, y)`` and ``interval_fn(model, X, threshold)``
    must be supplied together; the default is absolute residuals.
    """
    _validate(X_cal, y_cal, X_test, alpha)
    if quantile_method not in {"benchmark", "order_statistic"}:
        raise ValueError("quantile_method must be benchmark or order_statistic")
    score = RegressionScore(score_fn, interval_fn)
    scores = score.scores(model, X_cal, y_cal)
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        q = np.inf
    elif quantile_method == "benchmark":
        q = np.quantile(scores, rank / n)
    else:
        q = np.partition(scores, rank - 1)[rank - 1]
    lower, upper = score.intervals(model, X_test, q)
    return IntervalResult(lower, upper,
                          {"quantile_method": quantile_method, "threshold": float(q)})


def wcp_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1,
                  propensity_model="logistic", score_fn=None, interval_fn=None, **kwargs):
    """Weighted split conformal; weights are estimated using target covariates."""
    from ._legacy.wcp import (
        weighted_split_conformal_inference_logistic,
        weighted_split_conformal_inference_random_forest,
    )
    _validate(X_cal, y_cal, X_test, alpha)
    RegressionScore(score_fn, interval_fn)
    functions = {"logistic": weighted_split_conformal_inference_logistic,
                 "random_forest": weighted_split_conformal_inference_random_forest}
    if propensity_model not in functions:
        raise ValueError("propensity_model must be logistic or random_forest")
    return _result(functions[propensity_model](model, X_cal, y_cal, X_test,
                                              alpha, score_fn=score_fn,
                                              interval_fn=interval_fn, **kwargs))


def dro_cp_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1, rho=0.01,
                     divergence="chi2", score_fn=None, interval_fn=None, **kwargs):
    """DRO-CP at a fixed radius; chi-squared divergence is the paper default."""
    from ._legacy.DRO_CP import dro_split_conformal_inference
    _validate(X_cal, y_cal, X_test, alpha)
    _radius(rho)
    RegressionScore(score_fn, interval_fn)
    return _result(dro_split_conformal_inference(
        model, X_cal, y_cal, X_test, alpha=alpha, rho=rho,
        divergence=divergence, score_fn=score_fn, interval_fn=interval_fn, **kwargs))


def iso_drl_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1, rho=0.01,
                      random_state=0, optimizer_random_state=0,
                      score_fn=None, interval_fn=None, **kwargs):
    """iso-DRL with a separate internal risk split; diagnostics are retained."""
    from ._legacy.iso_DRL import iso_drl_split_conformal_inference
    _validate(X_cal, y_cal, X_test, alpha)
    _radius(rho)
    RegressionScore(score_fn, interval_fn)
    raw = iso_drl_split_conformal_inference(
        model, X_cal, y_cal, X_test, alpha=alpha, rho=rho,
        random_state=random_state, optimizer_random_state=optimizer_random_state,
        return_info=True, score_fn=score_fn, interval_fn=interval_fn, **kwargs)
    return _result(raw, raw[3]._asdict())


def wrcp_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1, rho=0.01,
                   random_state=0, score_fn=None, interval_fn=None, **kwargs):
    """Weighted robust conformal with a KL divergence radius."""
    from ._legacy.wrcp import wrcp_intervals as implementation
    _validate(X_cal, y_cal, X_test, alpha)
    _radius(rho)
    RegressionScore(score_fn, interval_fn)
    return _result(implementation(model, X_cal, y_cal, X_test, alpha=alpha,
                                  rho=rho, random_state=random_state,
                                  score_fn=score_fn, interval_fn=interval_fn, **kwargs))


def entropy_balancing_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1,
                                moment="both", K=None, score_fn=None,
                                interval_fn=None, **kwargs):
    """EB with one calibration-only weighted quantile for all target points.

    ``K`` is deprecated and ignored. No test-point mass or infinite score is
    added. Diagnostics include the common cutoff and solved global weights.
    Supply both ``score_fn(model, X, y)`` and
    ``interval_fn(model, X, threshold)`` for custom regression scores.
    """
    from ._legacy.entropy_balancing import entropy_balanced_split_conformal_intervals
    _validate(X_cal, y_cal, X_test, alpha)
    RegressionScore(score_fn, interval_fn)
    raw = entropy_balanced_split_conformal_intervals(
        model, X_cal, y_cal, X_test, alpha=alpha, moment=moment, K=K,
        return_info=True, score_fn=score_fn, interval_fn=interval_fn, **kwargs)
    return _result(raw, raw[3])


def drp_intervals(model, X_test, *, solver, init_bracket, tol=0.1, interval_fn=None):
    """DRP intervals from an explicitly configured SplitDRP_Solver.

    First call solver.fit_pi, set_m_training, and set_validation with the
    appropriate source/target splits. This adapter raises on nonconvergence;
    the separate manuscript runner preserves its historical median fallback.
    No target outcomes are needed. See examples/drp.py.

    For a custom score, supply its precomputed values to both solver data
    splits and pass the matching ``interval_fn(model, X, threshold)`` here.
    Configure ``SplitDRP_Solver(score_lower_bound=None)`` for signed scores.
    """
    if interval_fn is not None and not callable(interval_fn):
        raise TypeError("interval_fn must be callable")
    if len(X_test.shape) != 2 or X_test.shape[0] == 0:
        raise ValueError("X_test must be a nonempty two-dimensional array")
    solution = solver.solve_rhat(init_bracket, tol=tol)
    if not solution.converged or not np.isfinite(solution.rhat):
        raise RuntimeError("DRP threshold did not converge to a finite value")
    if interval_fn is None and solution.rhat < 0:
        raise RuntimeError("DRP absolute-residual threshold must be nonnegative")
    lower, upper = regression_intervals(model, X_test, solution.rhat, interval_fn)
    return IntervalResult(lower, upper,
                          {"solution": solution, "fallback_used": False})


def cpcg_intervals(model, X_cal, y_cal, X_test, *, alpha=0.1,
                   experiment="agnostic", score_fn=None, interval_fn=None,
                   score_bounds=None, **config):
    """CPCG with the manuscript's approximate RKHS inversion and no fallback.

    Defaults: RBF kernel, gamma=12.5, lambda=0.005. Requires the cpcg extra.
    Calls are serialized because the preserved backend has mutable caches.
    ``score_bounds=(lower, upper)`` overrides the approximate search bracket
    in score units. Custom score/inverse callbacks must be supplied together.
    """
    from .benchmarks import run_cpcg_benchmark as runner
    from ._legacy.cpcg_utils import get_cpcg_config
    _validate(X_cal, y_cal, X_test, alpha)
    score = RegressionScore(score_fn, interval_fn)
    scores = score.scores(model, X_cal, y_cal)
    if score_bounds is None:
        if score_fn is None:
            bounds = (0.0, 2 * max(float(np.max(scores)), 1e-8))
        else:
            # A padded range also works when all calibration scores are negative.
            padding = max(float(np.ptp(scores)), abs(float(np.max(scores))), 1e-8)
            bounds = (min(0.0, float(np.min(scores))), float(np.max(scores)) + padding)
    else:
        bounds = np.asarray(score_bounds, dtype=float)
        if bounds.shape != (2,):
            raise ValueError("score_bounds must be a (lower, upper) pair")
    if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("score_bounds must be finite and satisfy lower < upper")
    phi, params = get_cpcg_config(experiment, **config)
    with _CPCG_LOCK:
        cc = runner.CondConf(lambda x, y: score.scores(model, x, y), phi,
                             infinite_params=params)
        try:
            cc.setup_problem(X_cal, y_cal)
            intervals = []
            for i in range(X_test.shape[0]):
                row = X_test[i:i+1]
                # The upstream inverse receives a transposed feature column;
                # retain the original (1, n_features) row for user callbacks.
                def invert(threshold, _x):
                    lo, hi = score.intervals(model, row, threshold)
                    return np.array([lo[0], hi[0]])
                interval = cc.predict(
                    quantile=1-alpha, x_test=row, score_inv_fn=invert,
                    # conditionalconformal 0.0.5 doubles S_max internally.
                    S_min=bounds[0], S_max=bounds[1] / 2, exact=False)
                intervals.append(np.asarray(interval).reshape(2))
            intervals = np.asarray(intervals)
            return IntervalResult(intervals[:, 0], intervals[:, 1],
                                  {"fallback_used": False, "experiment": experiment})
        finally:
            runner._KERNEL_MATRIX_CACHE = None
            runner._DUAL_SETUP_CACHE = None


from threading import RLock
_CPCG_LOCK = RLock()
