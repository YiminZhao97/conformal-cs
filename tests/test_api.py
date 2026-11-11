import numpy as np
import pytest
from sklearn.linear_model import Ridge, LogisticRegression
from conformal_cs import (
    IntervalResult, SplitDRP_Solver, scp_intervals, wcp_intervals,
    drp_intervals, cpcg_intervals, dro_cp_intervals,
    iso_drl_intervals, wrcp_intervals, entropy_balancing_intervals,
)


class ZeroModel:
    def predict(self, x):
        return np.zeros(x.shape[0])


def test_scp_interpolation_is_explicit():
    x = np.zeros((4, 1))
    y = np.arange(4.)
    benchmark = scp_intervals(ZeroModel(), x, y, x, alpha=0.4)
    ordered = scp_intervals(ZeroModel(), x, y, x, alpha=0.4,
                            quantile_method="order_statistic")
    np.testing.assert_array_equal(benchmark.upper, np.full(4, 2.25))
    np.testing.assert_array_equal(ordered.upper, np.full(4, 2.0))


def test_infinite_intervals_are_preserved():
    x = np.zeros((4, 1))
    for function in [scp_intervals, wcp_intervals]:
        result = function(ZeroModel(), x, np.arange(4.), x, alpha=0.01)
        assert np.isposinf(result.upper).all()
        assert np.isneginf(result.lower).all()
        assert result.coverage(np.zeros(4)) == 1


def test_equal_weights_match_hand_computed_order_statistic():
    x = np.zeros((10, 1))
    result = wcp_intervals(ZeroModel(), x, np.arange(10.), x[:5], alpha=0.2)
    # Ten calibration scores and one equally weighted infinite test score:
    # the ninth of eleven order statistics is 8.
    np.testing.assert_array_equal(result.upper, np.full(5, 8.))


@pytest.fixture
def data():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(120, 2))
    y = x[:, 0] + rng.normal(size=120)
    model = Ridge().fit(x[:40], y[:40])
    return model, x[40:100], y[40:100], x[100:]


@pytest.mark.parametrize("function", [scp_intervals, wcp_intervals,
    dro_cp_intervals, iso_drl_intervals, wrcp_intervals, entropy_balancing_intervals])
def test_public_intervals_and_validation(function, data):
    if function is entropy_balancing_intervals:
        pytest.importorskip("cvxpy")
    result = function(*data)
    assert isinstance(result, IntervalResult)
    assert result.lower.shape == result.upper.shape == (20,)
    assert np.all(result.lower <= result.upper)
    assert not np.isnan(result.widths).any()
    with pytest.raises(ValueError, match="alpha"):
        function(*data, alpha=0)
    with pytest.raises(ValueError, match="y_cal"):
        function(data[0], data[1], data[2][:, None], data[3])


def test_cpcg_preserves_external_backend(data):
    upstream = pytest.importorskip("conditionalconformal.condconf")
    original = upstream._get_kernel_matrix
    result = cpcg_intervals(data[0], data[1], data[2], data[3][:2])
    assert upstream._get_kernel_matrix is original
    assert result.lower.shape == (2,)
    assert (result.upper >= result.lower).all()
    assert not result.diagnostics["fallback_used"]


def test_drp_solves_with_explicit_nuisance_models():
    rng = np.random.default_rng(29)
    source = rng.normal(size=(100, 2))
    target = rng.normal(loc=0.2, size=(50, 2))
    scores = np.abs(source[:, 0] + rng.normal(size=100))
    solver = SplitDRP_Solver(0.2, sl_pi=LogisticRegression(), sl_m=LogisticRegression())
    solver.fit_pi(np.vstack([source, target]), np.r_[np.zeros(100), np.ones(50)])
    solver.set_m_training(source[:60], scores[:60])
    solver.set_validation(np.vstack([source[60:], target]),
                          np.r_[np.zeros(40), np.ones(50)], scores[60:])
    result = drp_intervals(ZeroModel(), target, solver=solver,
                           init_bracket=(np.quantile(scores[:60], 0.1),
                                         np.quantile(scores[:60], 0.95)))
    assert result.lower.shape == (50,)
    assert result.diagnostics["solution"].converged
    assert np.all(result.widths >= 0)


def test_drp_nonconvergence_is_visible():
    from conformal_cs import DRPSolution
    class FailedSolver:
        def solve_rhat(self, *args, **kwargs):
            return DRPSolution(np.nan, (0., 1.), False)
    with pytest.raises(RuntimeError, match="converge"):
        drp_intervals(ZeroModel(), np.zeros((2, 1)), solver=FailedSolver(),
                      init_bracket=(0, 1))


def test_wrcp_explicit_seed_is_independent_of_global_rng(data):
    a = wrcp_intervals(*data, random_state=7)
    np.random.seed(12345)
    np.random.random(1000)
    b = wrcp_intervals(*data, random_state=7)
    np.testing.assert_array_equal(a.lower, b.lower)
    np.testing.assert_array_equal(a.upper, b.upper)


def test_iso_optimizer_seed_is_independent_of_global_rng(data):
    a = iso_drl_intervals(*data, random_state=7, optimizer_random_state=7)
    np.random.seed(12345)
    np.random.random(1000)
    b = iso_drl_intervals(*data, random_state=7, optimizer_random_state=7)
    np.testing.assert_array_equal(a.lower, b.lower)
    np.testing.assert_array_equal(a.upper, b.upper)
    assert a.diagnostics == b.diagnostics
