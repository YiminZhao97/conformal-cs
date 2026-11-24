import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier

from scipy.optimize import root_scalar


# -----------------------------
# SuperLearner-like stacker
# -----------------------------
def make_superlearner_classifier(random_state: int = 0, sparse_input: bool = False):
    """
    Rough Python analog of SuperLearner(..., family=binomial()).
    You can swap/extend base learners.
    """
    base_learners = [
        ("lr", Pipeline([
            # Centering destroys sparsity. Scaling without centering preserves
            # the same learner family for high-dimensional peak matrices.
            ("scaler", StandardScaler(with_mean=not sparse_input)),
            ("clf", LogisticRegression(max_iter=2000))
        ])),
        ("rf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=random_state, n_jobs=-1
        )),
        ("gb", GradientBoostingClassifier(random_state=random_state)),
    ]

    # Final estimator is logistic regression on base predictions
    final = LogisticRegression(max_iter=2000)

    sl = StackingClassifier(
        estimators=base_learners,
        final_estimator=final,
        stack_method="predict_proba",
        passthrough=False,   # set True if you want to include original X in meta-model
        n_jobs=-1
    )
    return sl


def clip_prob(p, lo=0.1, hi=0.9):
    return np.clip(p, lo, hi)

# -----------------------------
# Main: nuisance fits + root solve
# -----------------------------
@dataclass
class DRPSolution:
    rhat: float
    bracket: Tuple[float, float]
    converged: bool


class SplitDRP_Solver:
    """
    Mirrors the R code:
      - pi_sl(x): fit domain classifier on (x_all, t_all) once; return odds
      - m_sl(theta, x): for each theta, fit classifier on labeled (x_train_labeled, 1{r0<=theta})
      - f(theta): empirical IF equation on validation split
      - solve with root finding (uniroot analog)
    """

    def __init__(
        self,
        alpha: float,
        sl_pi=None,
        sl_m=None,
        random_state: int = 0,
        prob_clip=(0.1, 0.9),
        sparse_input: bool = False,
        score_lower_bound: Optional[float] = 0.0,
        constant_cdf: bool = False,
    ):
        self.alpha = alpha
        self.random_state = random_state
        self.prob_clip = prob_clip
        if score_lower_bound is not None and not np.isfinite(score_lower_bound):
            raise ValueError("score_lower_bound must be finite or None")
        self.score_lower_bound = score_lower_bound
        self.constant_cdf = constant_cdf

        self.sl_pi = (
            sl_pi
            if sl_pi is not None
            else make_superlearner_classifier(random_state, sparse_input=sparse_input)
        )
        self.sl_m_template = (
            sl_m
            if sl_m is not None
            else make_superlearner_classifier(random_state, sparse_input=sparse_input)
        )

        self._pi_fitted = False
        self._X_all = None
        self._t_all = None

        # store labeled training for m
        self._x_train_lab = None
        self._r0_train = None

        # validation for f(theta)
        self._x_val = None
        self._t_val = None
        self._r_val_lab = None  # only used where t_val==0

    # ---- Fit pi nuisance once ----
    def fit_pi(self, x_all: np.ndarray, t_all: np.ndarray):
        """
        x_all: pooled covariates (labeled+unlabeled)
        t_all: domain indicator (0=labeled/source, 1=unlabeled/target)
        """
        self._X_all = x_all
        self._t_all = t_all.astype(int)
        self.sl_pi.fit(self._X_all, self._t_all)
        self._pi_fitted = True
        return self

    def pi_odds(self, x_new: np.ndarray) -> np.ndarray:
        """
        Return pi_hat(x) = p/(1-p) with clipping, matching R.
        """
        if not self._pi_fitted:
            raise RuntimeError("Call fit_pi first.")
        p = self.sl_pi.predict_proba(x_new)[:, 1]
        p = clip_prob(p, *self.prob_clip)
        return p / (1.0 - p)

    # ---- Store data for m nuisance and f(theta) ----
    def set_m_training(self, x_train_labeled: np.ndarray, r0_train: np.ndarray):
        """
        x_train_labeled: labeled covariates used to train m(theta,x)
        r0_train: conformal scores on those labeled points (e.g. abs residual)
        """
        self._x_train_lab = x_train_labeled
        self._r0_train = r0_train.astype(float)
        return self

    def set_validation(self, x_val: np.ndarray, t_val: np.ndarray, r_val_labeled: np.ndarray):
        """
        x_val: covariates in validation/calibration split (contains both labeled and unlabeled)
        t_val: domain indicator for x_val
        r_val_labeled: conformal scores for labeled points in x_val, in the SAME ORDER
                       as x_val[t_val==0]. (Only needed where t_val==0.)
        """
        self._x_val = x_val
        self._t_val = t_val.astype(int)
        self._r_val_lab = r_val_labeled.astype(float)
        return self

    # ---- m nuisance: fit for a given theta ----
    def m_hat(self, theta: float, x_new: np.ndarray) -> np.ndarray:
        """
        Fit SL on ytrain = 1{r0_train<=theta} vs x_train_labeled, then predict on x_new.
        This matches the R function m_sl(theta, xnew, ytrain, xtrain).
        """
        if self._x_train_lab is None or self._r0_train is None:
            raise RuntimeError("Call set_m_training first.")

        y_bin = (self._r0_train <= theta).astype(int)

        # Bracket expansion can move beyond the observed score range. In that
        # case the empirical CDF is constant and a two-class fit is undefined.
        # Opt in explicitly: the manuscript runners preserve classifier
        # failures here and their historical median-score fallback.
        if self.constant_cdf and y_bin.size and np.all(y_bin == y_bin[0]):
            return np.full(x_new.shape[0], float(y_bin[0]))

        # clone template each theta (like refitting SuperLearner each call)
        sl_m = clone(self.sl_m_template)
        sl_m.fit(self._x_train_lab, y_bin)

        pred = sl_m.predict_proba(x_new)[:, 1]
        return pred

    # ---- estimating equation f(theta) ----
    def f(self, theta: float) -> float:
        """
        Mirrors:
          mean( I(t_val==0)*pi(x_val)*( I(r_val<=theta) - m(theta,x_val) )
              + I(t_val==1)*( m(theta,x_val) - (1-alpha) ) )
        """
        if self._x_val is None:
            raise RuntimeError("Call set_validation first.")

        x_val = self._x_val
        t_val = self._t_val

        pi = self.pi_odds(x_val)  # odds weights, like R

        mval = self.m_hat(theta, x_val)

        out = np.zeros(x_val.shape[0], dtype=float)

        # labeled part (t=0): need I(r<=theta) for labeled val points only
        mask0 = (t_val == 0)
        if mask0.any():
            r_lab = self._r_val_lab
            # r_lab must align with x_val[mask0]
            if len(r_lab) != mask0.sum():
                raise ValueError("r_val_labeled must have length equal to sum(t_val==0).")

            ind = (r_lab <= theta).astype(float)
            out[mask0] = pi[mask0] * (ind - mval[mask0])

        # unlabeled part (t=1): uses only m(theta,x) and target level (1-alpha)
        mask1 = (t_val == 1)
        if mask1.any():
            out[mask1] = (mval[mask1] - (1.0 - self.alpha))

        return out.mean()

    # ---- root solve like uniroot(extendInt="yes") ----
    def solve_rhat(
        self,
        init_bracket: Tuple[float, float],
        tol: float = 0.1,
        max_expand: int = 25,
        expand_factor: float = 1.5,
    ) -> DRPSolution:
        """
        Finds root of f(theta)=0.
        If f(a) and f(b) don't bracket, expand interval outward (uniroot extendInt="yes" behavior).
        ``score_lower_bound`` defaults to zero for absolute residuals. Set it
        to None at construction to allow expansion over signed scores.
        """
        a, b = float(init_bracket[0]), float(init_bracket[1])
        if not np.isfinite([a, b]).all() or a >= b:
            raise ValueError("init_bracket must be finite and satisfy a < b")
        if self.score_lower_bound is not None and a < self.score_lower_bound:
            raise ValueError("init_bracket starts below score_lower_bound")

        fa, fb = self.f(a), self.f(b)

        # Expand until sign change or give up
        expand = 0
        while np.sign(fa) == np.sign(fb) and expand < max_expand:
            width = (b - a)
            a = a - (expand_factor - 1.0) * width
            if self.score_lower_bound is not None:
                a = max(self.score_lower_bound, a)
            b = b + (expand_factor - 1.0) * width
            fa, fb = self.f(a), self.f(b)
            expand += 1

        if np.sign(fa) == np.sign(fb):
            # no bracket found
            return DRPSolution(rhat=np.nan, bracket=(a, b), converged=False)

        sol = root_scalar(self.f, bracket=(a, b), method="brentq", xtol=tol)
        return DRPSolution(rhat=float(sol.root), bracket=(a, b), converged=bool(sol.converged))


# -----------------------------
# How you plug your variables in
# -----------------------------
"""
You need to supply these arrays (all numpy):

x_all: pooled X from both domains (shape N x d)
t_all: domain indicator for x_all (shape N,) 0=labeled, 1=unlabeled

x_train_lab: labeled X used to train score model + scores (subset of x_all where t=0 in D1)
r0_train: scores for x_train_lab (e.g., abs residual)

x_val: validation covariates (subset of x_all in D2, contains both t=0 and t=1)
t_val: domain indicator for x_val
r_val_labeled: scores for the labeled rows of x_val (i.e., x_val[t_val==0]), same order

Then:
  solver.fit_pi(x_all, t_all)
  solver.set_m_training(x_train_lab, r0_train)
  solver.set_validation(x_val, t_val, r_val_labeled)
  solver.solve_rhat(...)
"""
