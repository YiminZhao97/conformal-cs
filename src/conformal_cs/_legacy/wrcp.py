"""
Weighted Robust Conformal Prediction (WRCP).

Implementation of the "weighted robust CP" estimator (type 3 in the simulation of
Ai & Ren 2024, "Not all distributional shifts are equal: Fine-grained robust
conformal inference", arXiv:2402.13042).

Vendored from `original repo/finegrained-conformal-paper/scripts/utils.py` (the
`Conformal_Prediction` class) so we do not depend on the package's `qosa`
sub-module, which is required only by the DR variant (type 4) and has broken
imports.

Mathematical form (KL divergence ball of radius rho):

    quantile level beta*(rho) = g_{KL,rho}^{-1}(1 - alpha),    g_{f,rho}(beta) = inf{ z : beta * f(z/beta) + (1-beta) * f((1-z)/(1-beta)) <= rho }

    interval(x) = model(x) +/- WeightedQuantile_{beta*(rho)}(S_cal U {+inf}, w(x))

where w(.) is the source-vs-target density ratio estimated by a logistic
regression on the calibration features pooled with the test features.

Public entry point:

    wrcp_intervals(model, X_cal, Y_cal, X_test, alpha, rho)
        -> (lower, upper, widths)
"""

from __future__ import annotations

import numpy as np
from .._scores import RegressionScore
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV


# ---------------------------------------------------------------------------
# KL generator and inverse g_{KL,rho}
# ---------------------------------------------------------------------------

def _f_kl(t):
    return t * np.log(t)


def invg_kl(r: float, rho: float, eps: float = 1e-10) -> float:
    """Inverse of g_{KL,rho} at r in (0,1); bisection on beta in [r, 1]."""
    if r >= 1.0:
        return 1.0
    lo, hi = float(r), 1.0
    mid = 0.5 * (lo + hi)
    while hi - lo > eps:
        val = mid * _f_kl(r / mid) + (1.0 - mid) * _f_kl((1.0 - r) / (1.0 - mid))
        if val <= rho:
            lo = mid
        else:
            hi = mid
        mid = 0.5 * (lo + hi)
    return mid


# ---------------------------------------------------------------------------
# Weighted quantile (matches utils.py:quantile_weighted)
# ---------------------------------------------------------------------------

def _weighted_quantile(seq: np.ndarray, wseq: np.ndarray, beta: float) -> float:
    order = np.argsort(seq)
    s = seq[order]
    w = wseq[order]
    cw = np.cumsum(w)
    idx = np.searchsorted(cw, beta * cw[-1])
    idx = min(idx, len(s) - 1)
    return float(s[idx])


# ---------------------------------------------------------------------------
# WRCP intervals
# ---------------------------------------------------------------------------

def _fit_density_ratio_classifier(
    X_cal,
    X_test,
    propensity_model: str,
    random_state=None,
):
    P0 = X_cal.shape[0]
    P1 = X_test.shape[0]
    merged_X = np.concatenate([X_cal, X_test], axis=0)
    merged_y = np.concatenate([np.zeros(P0), np.ones(P1)])

    if propensity_model == "logistic_cv":
        clf = LogisticRegressionCV(penalty="l1", solver="liblinear", random_state=random_state)
    elif propensity_model == "logistic":
        clf = LogisticRegression(solver="liblinear", max_iter=2000, random_state=random_state)
    elif propensity_model == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(
            "propensity_model must be one of {'logistic_cv', 'logistic', 'random_forest'}."
        )

    clf.fit(merged_X, merged_y)
    return clf


def wrcp_intervals(
    model,
    X_cal,
    Y_cal,
    X_test,
    alpha: float,
    rho: float,
    propensity_model: str = "logistic_cv",
    random_state=None,
    *,
    score_fn=None,
    interval_fn=None,
):
    """Weighted robust CP intervals, using absolute residuals by default.

    Parameters
    ----------
    model
        Fitted outcome model with a ``predict(X)`` method.
    X_cal, Y_cal
        Calibration features and outcomes (from the source distribution P).
    X_test
        Test features (from the target distribution Q).
    alpha
        Miscoverage level (interval targets 1 - alpha coverage under shift).
    rho
        KL-divergence ball radius.

    Returns
    -------
    lower, upper, widths : np.ndarray of shape (n_test,)
        Lower and upper endpoints of the symmetric interval, and the per-test
        widths ``upper - lower``.
    """
    X_cal = np.asarray(X_cal, dtype=float)
    Y_cal = np.asarray(Y_cal, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    P0 = X_cal.shape[0]
    P1 = X_test.shape[0]

    # --- density-ratio classifier (source label 0, target label 1) ---
    clf = _fit_density_ratio_classifier(
        X_cal,
        X_test,
        propensity_model=propensity_model,
        random_state=random_state,
    )

    # --- calibration scores ---
    score = RegressionScore(score_fn, interval_fn)
    S = score.scores(model, X_cal, Y_cal)

    # --- robust quantile level under KL ball ---
    beta_star = invg_kl(1.0 - alpha, rho)

    # --- per-test interval ---
    cutoffs = np.empty(P1)

    # Weighted CP with absolute-residual scores: append +inf to scores and
    # weight; the predicted P(target | x) / P(source | x) ratio at each
    # calibration point is the weight (utils.py:96-104).
    p_cal = clf.predict_proba(X_cal)
    p_cal = np.maximum(p_cal, 1e-10)
    w_cal = (P0 / P1) * (p_cal[:, 1] / p_cal[:, 0])

    p_test = clf.predict_proba(X_test)
    p_test = np.maximum(p_test, 1e-10)
    w_test = (P0 / P1) * (p_test[:, 1] / p_test[:, 0])

    # For each test point, weights = [w_cal, w_test_i] and scores = [S, +inf]
    S_aug = np.concatenate([S, [np.inf]])

    for i in range(P1):
        w = np.concatenate([w_cal, [w_test[i]]])
        w_norm = w / np.sum(w)
        q = _weighted_quantile(S_aug, w_norm, beta_star)
        cutoffs[i] = q

    lower, upper = score.intervals(model, X_test, cutoffs)
    widths = upper - lower
    return lower, upper, widths
