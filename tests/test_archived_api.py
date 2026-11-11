"""Public adapters checked directly against archived, full-replication widths."""
import json
from pathlib import Path
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from conformal_cs import (scp_intervals, wcp_intervals, dro_cp_intervals,
                         iso_drl_intervals, wrcp_intervals, entropy_balancing_intervals)

DIRECTORY = Path(__file__).resolve().parents[1] / "reproducibility/fixtures/low_dim_setting1_rep0"


@pytest.fixture(scope="module")
def split():
    with np.load(DIRECTORY / "data.npz") as archive:
        data = dict(archive)
    np.random.seed(int(data["seed"]))
    train = np.random.choice(len(data["x"]), len(data["x"]) // 2, replace=False)
    calibration = np.ones(len(data["x"]), dtype=bool)
    calibration[train] = False
    model = Ridge(alpha=1.0).fit(data["x"][train], data["y"][train])
    return model, data["x"][calibration], data["y"][calibration], data["x00"], data["y00"]


@pytest.mark.parametrize("function,group,stem,kwargs", [
    (scp_intervals, "core", "scp", {}),
    (wcp_intervals, "core", "wcp", {}),
    (dro_cp_intervals, "dro_cp", "drocp_rho0.01", {"rho": 0.01}),
    (iso_drl_intervals, "iso_drl", "iso_drl_rho0.01", {"rho": 0.01, "random_state": 42, "optimizer_random_state": None}),
    (wrcp_intervals, "wrcp", "wrcp_rho0.01", {"rho": 0.01, "random_state": None}),
    (entropy_balancing_intervals, "entropy", "entropy_balancing_both", {"moment": "both", "K": 10}),
])
def test_adapter_matches_saved_intervals(split, function, group, stem, kwargs):
    if group == "entropy":
        pytest.importorskip("cvxpy")
    if group in {"wrcp", "iso_drl"}:
        # The archived runner refits CV propensity models in radius-grid order
        # with random_state=None. Reproduce that RNG sequence explicitly.
        np.random.seed(42)
        np.random.choice(3000, 1500, replace=False)
        prior_kwargs = dict(kwargs, rho=0.005)
        function(*split[:4], alpha=0.1, **prior_kwargs)
    result = function(*split[:4], alpha=0.1, **kwargs)
    with np.load(DIRECTORY / (group + ".npz")) as archive:
        expected = archive[stem + "_widths_all"]
        np.testing.assert_array_equal(np.isinf(result.widths), np.isinf(expected))
        np.testing.assert_allclose(result.widths, expected, rtol=1e-7, atol=1e-8)
        assert result.coverage(split[4]) == archive[stem + "_coverage"]
