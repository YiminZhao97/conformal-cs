"""
Worst-Case (DRO) Conformal Prediction under f-divergence covariate shift.

Implementation of Cauchois, Gupta, Ali, Duchi (2024) "Robust Validation:
Confident Predictions Even When Distributions Shift" (arXiv:2008.04267).

This file is a clean, self-contained port of the relevant pieces of the
authors' reference implementation (original repo/robust_val/backend/
np_backend/dro_conformal.py). Closed forms are used for chi^2 and TV
divergences so cvxpy is an *optional* dependency (only required if you
pass divergence="kl" or a custom callable).

Two public entry points mirror algorithms/wcp.py:

    dro_split_conformal_inference(model, X_cal, Y_cal, X_test, alpha, rho,
                                  divergence)
        -> (lower, upper, avg_width)

    # ρ-selection variants: estimate ρ from the calibration set, then run
    # the robust procedure.
    dro_split_conformal_inference_ols(...)   # Strategy 2 in the paper
    dro_split_conformal_inference_svm(...)   # Strategy 3 in the paper

Key mathematical identity (paper Prop. 1):
    WCQuantile_{f,ρ}(1-α; P̂_n) = Quantile(g_{f,ρ}^{-1}(1-α); P̂_n)
with closed form for chi^2 and TV:
    g_{chi2,ρ}(β) = (β - sqrt(2ρ β(1-β)))_+
    g_{tv,ρ}(β)   = (β - ρ/2)_+
and the inverse levels solved analytically below.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.linear_model import LinearRegression
from sklearn.svm import LinearSVC


# ---------------------------------------------------------------------------
# f-divergence generating functions (scalar form)
#   D_f(Q ‖ P) = E_P[f(dQ/dP)],  f convex, f(1)=0.
# Used for: the analytic upper bound on ρ, and identification.
# ---------------------------------------------------------------------------

def _f_chi2(t: float) -> float:
    return (float(t) - 1.0) ** 2

def _f_tv(t: float) -> float:
    return 0.5 * abs(float(t) - 1.0)

def _f_kl(t: float) -> float:
    t = float(t)
    if t <= 0.0:
        return 1.0  # limit of t log t − t + 1 as t→0⁺
    return t * np.log(t) - t + 1.0

_SCALAR_F = {"chi2": _f_chi2, "tv": _f_tv, "kl": _f_kl}


# ---------------------------------------------------------------------------
# Inverse of g_{f,ρ} at level τ = 1 − α.  Returns the "inflated" quantile
# level τ* ≥ τ we feed into np.quantile(scores, τ*, method="higher").
# ---------------------------------------------------------------------------

def _g_inv_chi2(tau: float, rho: float) -> float:
    """Closed form: solve β − sqrt(2ρβ(1−β)) = τ for β ≥ τ."""
    tau, rho = float(tau), float(rho)
    if rho <= 0.0:
        return tau
    # (β − τ)² = 2ρβ(1 − β)  ⇒  (1+2ρ)β² − 2(τ+ρ)β + τ² = 0
    disc = rho * (rho + 2.0 * tau * (1.0 - tau))   # always ≥ 0
    beta = (tau + rho + np.sqrt(max(disc, 0.0))) / (1.0 + 2.0 * rho)
    return float(min(1.0, max(tau, beta)))

def _g_inv_tv(tau: float, rho: float) -> float:
    """Closed form: g_tv(β) = (β − ρ/2)_+, so β ≤ τ + ρ/2."""
    return float(min(1.0, float(tau) + 0.5 * float(rho)))

def _g_inv_cvxpy(tau: float, rho: float, f_cvxpy, solver=None, tol: float = 1e-6) -> float:
    """Generic inverse via CVXPY + bisection on β. Only needed for KL / custom f."""
    import cvxpy as cp
    if solver is None:
        solver = cp.CLARABEL

    def g_of_beta(beta: float) -> float:
        if beta <= tau:
            return 0.0
        if beta >= 1.0:
            return 1.0
        z = cp.Variable(nonneg=True)
        cons = [z <= 1.0,
                beta * f_cvxpy(z / beta) + (1 - beta) * f_cvxpy((1 - z) / (1 - beta)) <= rho]
        cp.Problem(cp.Minimize(z), cons).solve(solver=solver)
        return 1.0 if z.value is None else float(z.value)

    lo, hi = float(tau), 1.0
    for _ in range(80):
        if hi - lo < tol:
            break
        mid = 0.5 * (lo + hi)
        if g_of_beta(mid) <= tau:
            lo = mid
        else:
            hi = mid
    return lo


def inflated_quantile_level(alpha: float, rho: float, divergence="chi2",
                            solver=None) -> float:
    """g_{f,ρ}^{-1}(1 − α).  Closed form for chi2/tv, CVXPY bisection for KL."""
    tau = 1.0 - float(alpha)
    if divergence == "chi2":
        return _g_inv_chi2(tau, rho)
    if divergence == "tv":
        return _g_inv_tv(tau, rho)
    if divergence == "kl":
        import cvxpy as cp
        f = lambda t: cp.rel_entr(t, 1.0)
        return _g_inv_cvxpy(tau, rho, f, solver=solver)
    if callable(divergence):
        return _g_inv_cvxpy(tau, rho, divergence, solver=solver)
    raise ValueError(f"Unknown divergence {divergence!r}")


# ---------------------------------------------------------------------------
# Robust conformal threshold  q_{α,ρ}
# ---------------------------------------------------------------------------

def _higher_quantile(scores: np.ndarray, q: float) -> float:
    try:
        return float(np.quantile(scores, q, method="higher"))
    except TypeError:  # numpy < 1.22
        return float(np.quantile(scores, q, interpolation="higher"))


def worst_case_quantile(scores, alpha: float = 0.1, rho: float = 0.1,
                        divergence="chi2", solver=None) -> float:
    """q such that {y: s(x,y) ≤ q} covers ≥ 1−α for every Q with D_f(Q‖P̂ₙ)≤ρ."""
    scores = np.asarray(scores, dtype=float)
    tau_star = inflated_quantile_level(alpha, rho, divergence, solver=solver)
    return _higher_quantile(scores, min(tau_star, 1.0))


# ---------------------------------------------------------------------------
# Main API  —  fixed-ρ robust split conformal
# ---------------------------------------------------------------------------

def dro_split_conformal_inference(
    model, X_cal, Y_cal, X_test,
    alpha: float = 0.1, rho: float = 0.1, divergence="chi2", solver=None,
    *, score_fn=None, interval_fn=None,
):
    """Split conformal prediction robustified against an f-divergence ball.

    Parameters
    ----------
    model       fitted regressor exposing ``.predict``.
    X_cal,Y_cal calibration set (scores computed as ``|Y_cal − model.predict(X_cal)|``).
    X_test      test covariates.
    alpha       target miscoverage (coverage = 1 − α).
    rho         f-divergence radius.
    divergence  ``"chi2"`` (default) | ``"tv"`` | ``"kl"`` | cvxpy-compatible callable.
    solver      cvxpy solver (only used when ``divergence="kl"`` or a callable).

    Returns
    -------
    (lower, upper, avg_width) : arrays of shape (n_test,), (n_test,), scalar.
    """
    from .._scores import RegressionScore
    score = RegressionScore(score_fn, interval_fn)
    scores = score.scores(model, X_cal, Y_cal)

    q = worst_case_quantile(scores, alpha=alpha, rho=rho,
                            divergence=divergence, solver=solver)

    lower, upper = score.intervals(model, X_test, q)
    avg_width = float(2.0 * q) if score_fn is None else float(np.mean(upper - lower))
    return lower, upper, avg_width


# ---------------------------------------------------------------------------
# ρ-selection helpers
#   δ  = minimum slab mass (allowed slab = contiguous window of ≥ δ·n points
#        after sorting by vᵀx).
#   q̂_δ = smallest threshold q such that every allowed slab covers ≥ 1 − α.
#   ρ̂  = bisect ρ so that  worst_case_quantile(α, ρ̂) = q̂_δ.
# ---------------------------------------------------------------------------

def _worst_slab_coverage(binary_coverage: np.ndarray, delta: float) -> float:
    """Minimum empirical coverage over all contiguous windows of size ≥ δ·n.

    Pure-numpy port of the ``use_cython=False`` branch at
    ``dro_conformal.py:181-199``.
    """
    b = np.asarray(binary_coverage, dtype=float)
    n = len(b)
    m = max(1, int(np.ceil(delta * n)))
    cum = np.concatenate([[0.0], np.cumsum(b)])
    worst = 1.0
    for i in range(n - m + 1):
        sums = cum[i + m:] - cum[i]
        sizes = m + np.arange(len(sums), dtype=float)
        cov = (sums / sizes).min()
        if cov < worst:
            worst = cov
            if worst == 0.0:
                break
    return float(worst)


def worst_slab_quantile(direction: np.ndarray, X: np.ndarray, scores: np.ndarray,
                        alpha: float = 0.1, delta: float = 0.2,
                        tol: float = 1e-4) -> float:
    """q̂_δ along ``direction``: bisect on q until worst-slab coverage ≥ 1 − α."""
    direction = np.asarray(direction, dtype=float)
    X = sparse.csr_matrix(X, dtype=float) if sparse.issparse(X) else np.asarray(X, dtype=float)
    scores = np.asarray(scores, dtype=float)

    proj = X @ direction
    order = np.argsort(proj)
    sorted_scores = scores[order]

    lo = float(sorted_scores.min())
    hi = float(sorted_scores.max())
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        cov_flags = (sorted_scores <= mid).astype(float)
        if _worst_slab_coverage(cov_flags, delta) >= 1.0 - alpha:
            hi = mid
        else:
            lo = mid
    return hi


def find_rho_for_quantile(scores, q_target: float, divergence="chi2",
                          alpha: float = 0.1, delta: float = 0.2,
                          tol: float = 1e-5, solver=None) -> float:
    """Bisect on ρ until ``worst_case_quantile(scores, α, ρ) == q_target``."""
    scores = np.asarray(scores, dtype=float)
    rho_lo = 0.0

    if isinstance(divergence, str) and divergence in _SCALAR_F:
        f = _SCALAR_F[divergence]
        rho_hi = f(1.0 / max(delta, 1e-12)) + delta * f(0.0)
    else:
        rho_hi = 10.0

    # In case even rho_hi isn't enough, grow it (rare).
    for _ in range(10):
        q_hi = worst_case_quantile(scores, alpha=alpha, rho=rho_hi,
                                   divergence=divergence, solver=solver)
        if q_hi >= q_target:
            break
        rho_hi *= 2.0

    while rho_hi - rho_lo > tol:
        rho_mid = 0.5 * (rho_lo + rho_hi)
        q_mid = worst_case_quantile(scores, alpha=alpha, rho=rho_mid,
                                    divergence=divergence, solver=solver)
        if q_mid >= q_target:
            rho_hi = rho_mid
        else:
            rho_lo = rho_mid
    return float(rho_hi)


def _learn_direction_and_quantile(
    X_cal, scores, alpha, delta, strategy, random_state,
):
    """Shared pipeline for Strategies 2 and 3: split → learn direction → q̂_δ."""
    X_cal = (
        sparse.csr_matrix(X_cal, dtype=float)
        if sparse.issparse(X_cal)
        else np.asarray(X_cal, dtype=float)
    )
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(random_state)
    n = len(scores)
    ix = rng.permutation(n)
    half = n // 2
    i1, i2 = ix[:half], ix[half:]

    if strategy == "ols":
        lr = LinearRegression().fit(X_cal[i1], scores[i1])
        direction = lr.coef_
    elif strategy == "svm":
        # Top-δ high-score vs. the rest (matches learnable_direction_quantile).
        thr = np.quantile(scores[i1], 1.0 - delta)
        y = np.where(scores[i1] >= thr, 1, -1)
        direction = LinearSVC(max_iter=5000).fit(X_cal[i1], y).coef_[0]
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")

    q_hat = worst_slab_quantile(direction, X_cal[i2], scores[i2],
                                alpha=alpha, delta=delta)
    return q_hat, direction


def estimate_rho_from_data(
    X_cal, Y_cal, model,
    alpha: float = 0.1, delta: float = 0.2,
    divergence="chi2", strategy: str = "ols",
    random_state: int = 0, solver=None,
) -> tuple:
    """Data-driven ρ selection (Algs. 4–5 in Cauchois et al., 2020).

    Procedure
    ---------
    1. Compute calibration scores ``S_i = |Y_i − model.predict(X_i)|``.
    2. Split calibration in half. On the first half, learn a direction
       ``v`` that tracks where scores grow:
         * ``strategy="ols"``: ``v = coefficients of OLS(S ~ X)``.
         * ``strategy="svm"``: ``v = coef of LinearSVC separating top-δ high
           scores from the rest``.
    3. On the second half, compute the worst-slab quantile
       ``q̂_δ = min q s.t. every allowed δ-slab has coverage ≥ 1 − α``.
    4. Bisect ρ so that ``WCQuantile_{f,ρ}(1−α) == q̂_δ``.

    Returns ``(rho_hat, q_hat, direction)``.
    """
    scores = np.abs(np.asarray(Y_cal, dtype=float) - model.predict(X_cal))
    q_hat, direction = _learn_direction_and_quantile(
        X_cal, scores, alpha, delta, strategy, random_state,
    )
    rho_hat = find_rho_for_quantile(
        scores, q_hat, divergence=divergence, alpha=alpha,
        delta=delta, solver=solver,
    )
    return rho_hat, q_hat, direction


def dro_split_conformal_inference_ols(
    model, X_cal, Y_cal, X_test,
    alpha: float = 0.1, delta: float = 0.2, divergence: str = "chi2",
    random_state: int = 0, solver=None,
):
    """Strategy 2 (OLS regression): estimate ρ from calibration, then predict."""
    rho_hat, _, _ = estimate_rho_from_data(
        X_cal, Y_cal, model, alpha=alpha, delta=delta,
        divergence=divergence, strategy="ols",
        random_state=random_state, solver=solver,
    )
    return dro_split_conformal_inference(
        model, X_cal, Y_cal, X_test,
        alpha=alpha, rho=rho_hat, divergence=divergence, solver=solver,
    )


def dro_split_conformal_inference_svm(
    model, X_cal, Y_cal, X_test,
    alpha: float = 0.1, delta: float = 0.2, divergence: str = "chi2",
    random_state: int = 0, solver=None,
):
    """Strategy 3 (SVM classification): estimate ρ from calibration, then predict."""
    rho_hat, _, _ = estimate_rho_from_data(
        X_cal, Y_cal, model, alpha=alpha, delta=delta,
        divergence=divergence, strategy="svm",
        random_state=random_state, solver=solver,
    )
    return dro_split_conformal_inference(
        model, X_cal, Y_cal, X_test,
        alpha=alpha, rho=rho_hat, divergence=divergence, solver=solver,
    )


# ---------------------------------------------------------------------------
# Demo — run `python algorithms/DRO_CP.py`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n_train, n_cal, n_test, d = 500, 500, 500, 3
    beta_true = rng.normal(size=d)

    def sample(n, shift=0.0):
        X = rng.normal(loc=shift, size=(n, d))
        y = X @ beta_true + rng.normal(scale=1.0, size=n)
        return X, y

    X_tr, y_tr = sample(n_train, 0.0)
    X_cal, y_cal = sample(n_cal, 0.0)
    X_te, y_te = sample(n_test, 1.0)  # covariate shift

    model = LinearRegression().fit(X_tr, y_tr)

    def report(lbl, lo, hi, w):
        cov = np.mean((lo <= y_te) & (y_te <= hi))
        print(f"  {lbl:<28}  coverage={cov:.3f}  width={w:.3f}")

    print("=== fixed rho ===")
    for rho in [0.0, 0.05, 0.1, 0.2]:
        for div in ["chi2", "tv"]:
            lo, hi, w = dro_split_conformal_inference(
                model, X_cal, y_cal, X_te,
                alpha=0.1, rho=rho, divergence=div,
            )
            report(f"rho={rho:<5} f={div}", lo, hi, w)

    print("\n=== data-driven rho (Strategy 2, OLS) ===")
    for div in ["chi2", "tv"]:
        rho_hat, q_hat, _ = estimate_rho_from_data(
            X_cal, y_cal, model, alpha=0.1, delta=0.2,
            divergence=div, strategy="ols",
        )
        lo, hi, w = dro_split_conformal_inference_ols(
            model, X_cal, y_cal, X_te, alpha=0.1, delta=0.2, divergence=div,
        )
        report(f"OLS f={div} rho_hat={rho_hat:.3f}", lo, hi, w)

    print("\n=== data-driven rho (Strategy 3, SVM) ===")
    for div in ["chi2", "tv"]:
        rho_hat, q_hat, _ = estimate_rho_from_data(
            X_cal, y_cal, model, alpha=0.1, delta=0.2,
            divergence=div, strategy="svm",
        )
        lo, hi, w = dro_split_conformal_inference_svm(
            model, X_cal, y_cal, X_te, alpha=0.1, delta=0.2, divergence=div,
        )
        report(f"SVM f={div} rho_hat={rho_hat:.3f}", lo, hi, w)
