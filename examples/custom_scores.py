"""Fitted regression models with default, squared, and scaled residual scores.

Run after installing conformal-cs[optimization]. All model training precedes
calibration; target outcomes are used only for the final coverage calculation.
"""
import numpy as np
from sklearn.linear_model import Ridge

from conformal_cs import entropy_balancing_intervals


def squared_score(model, X, y):
    return (y - model.predict(X)) ** 2


def squared_interval(model, X, threshold):
    prediction = model.predict(X)
    radius = np.sqrt(threshold)
    return prediction - radius, prediction + radius


def main():
    rng = np.random.default_rng(42)
    X_train = rng.uniform(-2, 2, size=(500, 2))
    X_cal = rng.uniform(-2, 2, size=(300, 2))
    X_target = rng.uniform(-1, 2, size=(100, 2))

    def outcomes(X):
        return X[:, 0] + (0.4 + 0.3 * np.abs(X[:, 1])) * rng.normal(size=len(X))

    y_train, y_cal, y_target = [outcomes(X) for X in (X_train, X_cal, X_target)]
    # Separate outcome and scale fitting subsets, both outside calibration.
    model = Ridge().fit(X_train[:250], y_train[:250])
    scale_model = Ridge().fit(
        np.abs(X_train[250:]),
        np.abs(y_train[250:] - model.predict(X_train[250:])),
    )

    def scale(X):
        return np.maximum(scale_model.predict(np.abs(X)), 0.1)

    def scaled_score(model, X, y):
        return np.abs(y - model.predict(X)) / scale(X)

    def scaled_interval(model, X, threshold):
        prediction = model.predict(X)
        radius = threshold * scale(X)
        return prediction - radius, prediction + radius

    for name, options in [
        ("absolute (default)", {}),
        ("squared", {"score_fn": squared_score, "interval_fn": squared_interval}),
        ("scaled", {"score_fn": scaled_score, "interval_fn": scaled_interval}),
    ]:
        result = entropy_balancing_intervals(
            model, X_cal, y_cal, X_target, alpha=0.1, **options,
        )
        print(f"{name}: coverage={result.coverage(y_target):.3f}, "
              f"mean width={result.mean_width:.3f}")


if __name__ == "__main__":
    main()
