"""Calibration-only EB semantics and protection against mixing old results."""
import importlib.util
from pathlib import Path
import pickle

import numpy as np
import pytest

pytest.importorskip("cvxpy")
from conformal_cs import entropy_balancing_intervals
from conformal_cs._legacy import entropy_balancing as eb


class ZeroModel:
    def predict(self, x):
        return np.zeros(len(x))


def test_common_quantile_omits_test_mass_and_sample_size_correction(monkeypatch):
    # Deliberately unequal, exactly representable weights. Sorted score weights
    # are .5, .125, .25, .125, so the .75 quantile is score 3.
    weights = np.array([.125, .5, .25, .125])
    info = eb.EntropyBalanceInfo("optimal", None, False, "both", 0., 0.)
    monkeypatch.setattr(eb, "entropy_balancing_weights", lambda *a, **k: (weights, info))
    def forbidden(*a, **k):
        raise AssertionError("EB must not compute kNN masses")
    monkeypatch.setattr(eb, "knn_test_masses", forbidden)
    x = np.zeros((4, 1))
    target = np.array([[-100.], [0.], [100.]])
    scores = np.array([4., 1., 3., 2.])
    result = entropy_balancing_intervals(ZeroModel(), x, scores, target, alpha=.25)
    np.testing.assert_array_equal(result.lower, [-3., -3., -3.])
    np.testing.assert_array_equal(result.upper, [3., 3., 3.])
    assert result.diagnostics["cutoff"] == 3.
    assert result.diagnostics["quantile_method"] == "calibration_only"
    np.testing.assert_array_equal(result.diagnostics["test_masses"], np.zeros(3))
    # A level above the last finite augmented-CDF step must still be finite.
    high = entropy_balancing_intervals(ZeroModel(), x, scores, target, alpha=.01)
    np.testing.assert_array_equal(high.upper, [4., 4., 4.])
    with pytest.warns(DeprecationWarning, match="K is deprecated and ignored"):
        legacy_argument = entropy_balancing_intervals(ZeroModel(), x, scores, target, alpha=.25, K=10)
    np.testing.assert_array_equal(legacy_argument.upper, result.upper)


def test_eb_with_fewer_than_ten_calibration_points():
    x = np.zeros((4, 1))
    result = entropy_balancing_intervals(ZeroModel(), x, np.arange(1., 5.), x[:2], alpha=.3)
    np.testing.assert_array_equal(result.upper, [3., 3.])
    assert not result.diagnostics["entropy_balance"].fallback_used


@pytest.mark.parametrize("mode", ["adaptive", "real_data"])
def test_resume_rejects_historical_knn_results(mode, tmp_path):
    data = tmp_path/"data"
    result_dir = tmp_path/"res"
    data.mkdir()
    result_dir.mkdir()
    for filename, value in (("simulation_datasets.pkl", [{}]), ("metadata.pkl", {"alpha": .1})):
        with (data/filename).open("wb") as handle:
            pickle.dump(value, handle)
    target = result_dir/"entropy_balancing_tolerance_grid_results.npy"
    np.save(target, {"K": 10, "balance_tol_grid": [.3], "n_replications": 1})
    before = target.read_bytes()
    with pytest.raises(ValueError, match="different quantile convention"):
        if mode == "adaptive":
            from conformal_cs.benchmarks.run_entropy_balancing_adaptive_grid import run
            run(data, result_dir, (.3,), 1, 1, 1)
        else:
            path = Path(__file__).resolve().parents[1]/"experiments/real_data/communities_and_crime/run_entropy_balancing_grid.py"
            spec = importlib.util.spec_from_file_location("real_eb_grid", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.run_grid(data, result_dir, 1, (.3,), 1)
    assert target.read_bytes() == before
