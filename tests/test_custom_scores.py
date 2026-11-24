"""End-to-end checks of score calibration, inversion, and internal risk use."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from conformal_cs import (
    SplitDRP_Solver, scp_intervals, wcp_intervals, dro_cp_intervals,
    iso_drl_intervals, wrcp_intervals, entropy_balancing_intervals,
    drp_intervals, cpcg_intervals,
)


METHODS = [scp_intervals, wcp_intervals, dro_cp_intervals,
           iso_drl_intervals, wrcp_intervals, entropy_balancing_intervals]


class ZeroModel:
    def predict(self, X):
        return np.zeros(X.shape[0])


def absolute_score(model, X, y):
    return np.abs(y - model.predict(X))


def absolute_interval(model, X, threshold):
    prediction = model.predict(X)
    return prediction - threshold, prediction + threshold


@pytest.fixture
def data():
    rng = np.random.default_rng(317)
    X = rng.normal(size=(120, 2))
    y = X[:, 0] + 0.5 * rng.normal(size=120)
    model = Ridge().fit(X[:40], y[:40])
    # Reusing covariates (not labels) makes exact EB moments feasible.
    return model, X[40:100], y[40:100], X[40:100:3].copy()


def require_optional(function):
    if function is entropy_balancing_intervals:
        pytest.importorskip("cvxpy")
    if function is cpcg_intervals:
        pytest.importorskip("conditionalconformal")


@pytest.mark.parametrize("function", METHODS + [cpcg_intervals])
def test_explicit_absolute_score_preserves_default(function, data):
    require_optional(function)
    if function is cpcg_intervals:
        data = (*data[:3], data[3][:2])
    default = function(*data)
    explicit = function(*data, score_fn=absolute_score, interval_fn=absolute_interval)
    np.testing.assert_allclose(explicit.lower, default.lower, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(explicit.upper, default.upper, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("function", METHODS)
def test_negative_scores_preserve_intervals_under_translation(function, data):
    require_optional(function)
    baseline = function(*data)
    def score(model, X, y):
        return absolute_score(model, X, y) - 20
    def inverse(model, X, threshold):
        return absolute_interval(model, X, threshold + 20)
    shifted = function(*data, score_fn=score, interval_fn=inverse)
    np.testing.assert_allclose(shifted.lower, baseline.lower, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(shifted.upper, baseline.upper, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("function", [scp_intervals, wcp_intervals, dro_cp_intervals,
                                    wrcp_intervals, entropy_balancing_intervals])
def test_asymmetric_scaled_intervals_use_score_units(function):
    require_optional(function)
    X = np.column_stack([np.zeros(30), np.linspace(0, 2, 30)])
    target = X[::3].copy()
    y = np.linspace(-4, 5, 30)
    def score(model, features, outcomes):
        scale = 1 + features[:, 1] ** 2
        residual = outcomes - model.predict(features)
        return np.maximum(-residual / scale, residual / (2 * scale))
    def inverse(model, features, threshold):
        radius = (1 + features[:, 1] ** 2) * threshold
        return model.predict(features) - radius, model.predict(features) + 2 * radius
    kwargs = {"balance_feature_indices": [0]} if function is entropy_balancing_intervals else {}
    # Independently calibrate the same score values as responses to a zero
    # model. This exercises the existing method-specific weights and quantiles.
    reference = function(ZeroModel(), X, score(ZeroModel(), X, y), target, **kwargs)
    actual = function(ZeroModel(), X, y, target,
                      score_fn=score, interval_fn=inverse, **kwargs)
    radius = (1 + target[:, 1] ** 2) * reference.upper
    np.testing.assert_allclose(actual.lower, -radius)
    np.testing.assert_allclose(actual.upper, 2 * radius)
    if function is entropy_balancing_intervals:
        np.testing.assert_allclose(actual.diagnostics["widths"], actual.widths)


def test_scp_squared_score_interpolates_before_inversion():
    X = np.zeros((4, 1))
    result = scp_intervals(
        ZeroModel(), X, np.arange(4.), X, alpha=0.4,
        score_fn=lambda model, X, y: (y - model.predict(X)) ** 2,
        interval_fn=lambda model, X, q: absolute_interval(model, X, np.sqrt(q)),
    )
    # Linear interpolation of [0, 1, 4, 9] at 3/4 gives 5.25 (not 2.25**2).
    np.testing.assert_allclose(result.upper, np.sqrt(5.25))


@pytest.mark.parametrize("function", [scp_intervals, wcp_intervals, wrcp_intervals])
def test_custom_inverse_receives_infinite_threshold(function):
    X = np.zeros((10, 1))
    seen = []
    def inverse(model, features, threshold):
        seen.append(np.asarray(threshold))
        return absolute_interval(model, features, np.sqrt(threshold))
    result = function(ZeroModel(), X, np.arange(10.), X[:2], alpha=0.001,
                      score_fn=lambda model, X, y: y ** 2, interval_fn=inverse)
    assert np.isposinf(seen[0]).all()
    assert np.isneginf(result.lower).all() and np.isposinf(result.upper).all()


def test_iso_drl_audits_the_custom_asymmetric_interval():
    X = np.column_stack([np.arange(10), np.zeros(10)])
    risk = np.array([[10., 0.], [11., 0.], [12., 0.]])
    target = np.array([[20., 0.], [21., 0.]])
    inverse_rows = []
    def score(model, features, y):
        return np.maximum(-y, y / 2)
    def inverse(model, features, q):
        inverse_rows.append(features.copy())
        return np.full(len(features), -q), np.full(len(features), 2 * q)
    result = iso_drl_intervals(
        ZeroModel(), X, np.arange(10.), target, alpha=0.2, rho=0,
        X_risk=risk, Y_risk=np.array([8., -3., 10.]), iso_mode="none",
        score_fn=score, interval_fn=inverse,
    )
    # Scores 0,.5,...,4.5: the strict > .8 quantile is 4, giving [-4,8].
    assert result.diagnostics["source_risk_coverage"] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(inverse_rows[0], risk)
    np.testing.assert_array_equal(inverse_rows[1], target)


@pytest.mark.parametrize("function", METHODS + [cpcg_intervals])
def test_callbacks_must_be_paired_and_callable(function, data):
    require_optional(function)
    with pytest.raises(ValueError, match="together"):
        function(*data, score_fn=absolute_score)
    with pytest.raises(ValueError, match="together"):
        function(*data, interval_fn=absolute_interval)
    with pytest.raises(TypeError, match="callable"):
        function(*data, score_fn="abs(y-pred)", interval_fn=absolute_interval)


@pytest.mark.parametrize("bad_score", [
    lambda model, X, y: 1.,
    lambda model, X, y: np.ones((len(y), 1)),
    lambda model, X, y: np.full(len(y), np.nan),
    lambda model, X, y: np.full(len(y), np.inf),
])
def test_invalid_score_outputs_are_rejected(bad_score, data):
    with pytest.raises(ValueError, match="score_fn"):
        scp_intervals(*data, score_fn=bad_score, interval_fn=absolute_interval)


@pytest.mark.parametrize("bad_inverse", [
    lambda model, X, q: (-q, q),
    lambda model, X, q: (np.zeros(len(X)), np.full(len(X), np.nan)),
    lambda model, X, q: (np.ones(len(X)), -np.ones(len(X))),
    lambda model, X, q: np.zeros((len(X), 2)),
])
def test_invalid_interval_outputs_are_rejected(bad_inverse, data):
    with pytest.raises(ValueError, match="interval_fn"):
        scp_intervals(*data, score_fn=absolute_score, interval_fn=bad_inverse)


def make_drp(source, target, scores, **kwargs):
    solver = SplitDRP_Solver(0.2, sl_pi=LogisticRegression(),
                             sl_m=LogisticRegression(), **kwargs)
    solver.fit_pi(np.vstack([source, target]), np.r_[np.zeros(len(source)), np.ones(len(target))])
    solver.set_m_training(source[:60], scores[:60])
    solver.set_validation(np.vstack([source[60:], target]),
                          np.r_[np.zeros(len(source) - 60), np.ones(len(target))], scores[60:])
    return solver


def test_drp_signed_score_end_to_end_and_bracket_expansion():
    rng = np.random.default_rng(29)
    source = rng.normal(size=(100, 2))
    target = rng.normal(loc=0.2, size=(50, 2))
    scores = np.abs(source[:, 0] + rng.normal(size=100))
    # Start below the root, requiring expansion; signed run must stay in its
    # own units rather than be truncated at zero.
    bracket = (0.5, 0.6)
    ordinary = make_drp(source, target, scores, constant_cdf=True)
    shifted = make_drp(source, target, scores - 20, score_lower_bound=None, constant_cdf=True)
    a = drp_intervals(ZeroModel(), target, solver=ordinary, init_bracket=bracket, tol=1e-5)
    b = drp_intervals(ZeroModel(), target, solver=shifted,
                      init_bracket=tuple(t - 20 for t in bracket), tol=1e-5,
                      interval_fn=lambda model, X, q: absolute_interval(model, X, q + 20))
    assert b.diagnostics["solution"].rhat < 0
    np.testing.assert_allclose(b.upper, a.upper, atol=5e-5, rtol=0)
    # Outside the training score range, the conditional CDF is constant.
    np.testing.assert_array_equal(shifted.m_hat(-100, target), np.zeros(len(target)))
    np.testing.assert_array_equal(shifted.m_hat(100, target), np.ones(len(target)))


def test_drp_default_preserves_one_class_failure():
    # The manuscript runner catches this failure and uses its archived
    # fallback. Custom-score support must not silently change that protocol.
    solver = SplitDRP_Solver(0.1, sl_m=LogisticRegression())
    solver.set_m_training(np.zeros((5, 1)), np.arange(5.))
    with pytest.raises(ValueError, match="at least 2 classes"):
        solver.m_hat(-1, np.zeros((2, 1)))


def test_cpcg_signed_score_and_inverse_feature_shape(data):
    pytest.importorskip("conditionalconformal")
    model, X, y, target = data
    target = target[:2]
    baseline = cpcg_intervals(model, X, y, target)
    maximum = float(np.max(absolute_score(model, X, y)))
    seen = []
    def inverse(model, features, threshold):
        assert features.shape == (1, X.shape[1])
        seen.append(features.copy())
        return absolute_interval(model, features, threshold + 20)
    shifted = cpcg_intervals(
        model, X, y, target,
        score_fn=lambda model, X, y: absolute_score(model, X, y) - 20,
        interval_fn=inverse, score_bounds=(-20, 2 * maximum - 20),
    )
    np.testing.assert_allclose(shifted.lower, baseline.lower, atol=2e-3, rtol=0)
    np.testing.assert_allclose(shifted.upper, baseline.upper, atol=2e-3, rtol=0)
    np.testing.assert_array_equal(np.vstack(seen), target)


@pytest.mark.parametrize("bounds", [(0, 0), (2, 1), (0, np.inf), (0,), (0, 1, 2)])
def test_cpcg_rejects_invalid_score_bounds(bounds, data):
    pytest.importorskip("conditionalconformal")
    with pytest.raises(ValueError, match="score_bounds"):
        cpcg_intervals(*data, score_bounds=bounds)
