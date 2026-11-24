"""Shared validation for regression scores and their interval inverses."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegressionScore:
    """A nonconformity score paired with its interval sublevel set."""

    score_fn: object = None
    interval_fn: object = None

    def __post_init__(self):
        if (self.score_fn is None) != (self.interval_fn is None):
            raise ValueError("score_fn and interval_fn must be supplied together")
        for name in ("score_fn", "interval_fn"):
            fn = getattr(self, name)
            if fn is not None and not callable(fn):
                raise TypeError(f"{name} must be callable")

    def scores(self, model, X, y):
        y = np.asarray(y, dtype=float)
        if y.shape != (X.shape[0],):
            raise ValueError("score outcomes must have shape (n_samples,)")
        if not np.isfinite(y).all():
            raise ValueError("score outcomes must be finite")
        if self.score_fn is None:
            prediction = _vector(model.predict(X), X.shape[0], "model.predict(X)")
            values = np.abs(y - prediction)
        else:
            values = self.score_fn(model, X, y)
        values = _vector(values, X.shape[0], "score_fn output")
        if not np.isfinite(values).all():
            raise ValueError("score_fn output must contain only finite scores")
        return values

    def intervals(self, model, X, threshold):
        return regression_intervals(model, X, threshold, self.interval_fn)


def _vector(value, n, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (n,):
        raise ValueError(f"{name} must have shape (n_samples,)")
    return value


def regression_intervals(model, X, threshold, interval_fn=None):
    """Validate an inverse without requiring scores (also used by DRP)."""
    if interval_fn is not None and not callable(interval_fn):
        raise TypeError("interval_fn must be callable")
    threshold = np.asarray(threshold, dtype=float)
    if threshold.ndim != 0 and threshold.shape != (X.shape[0],):
        raise ValueError("threshold must be scalar or have shape (n_samples,)")
    if np.isnan(threshold).any():
        raise ValueError("threshold must not contain NaN")
    if interval_fn is None:
        prediction = _vector(model.predict(X), X.shape[0], "model.predict(X)")
        if not np.isfinite(prediction).all():
            raise ValueError("model.predict(X) must contain only finite predictions")
        lower, upper = prediction - threshold, prediction + threshold
    else:
        endpoints = interval_fn(model, X, threshold)
        if not isinstance(endpoints, (tuple, list)) or len(endpoints) != 2:
            raise ValueError("interval_fn must return (lower, upper)")
        lower, upper = endpoints
    lower = _vector(lower, X.shape[0], "interval_fn lower endpoint")
    upper = _vector(upper, X.shape[0], "interval_fn upper endpoint")
    if np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError("interval_fn endpoints must not contain NaN")
    if np.any(lower > upper) or np.isposinf(lower).any() or np.isneginf(upper).any():
        raise ValueError("interval_fn must return nonempty intervals with lower <= upper")
    return lower, upper
