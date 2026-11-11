"""Data generation is checked against saved inputs, not against itself."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "reproducibility/fixtures/manifest.json").read_text())


@pytest.mark.parametrize("case", MANIFEST["cases"], ids=lambda case: case["name"])
def test_regenerated_data_matches_archive(case):
    path = ROOT / "experiments" / case["setting"] / "data_generator.py"
    spec = importlib.util.spec_from_file_location("generator", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    kwargs = {"random_state": case["seed"]}
    if case["setting"] == "low_dim/setting1":
        kwargs.update(n_total=generator.N_TOTAL, n_labeled=generator.N_LABELED)
    generated = generator.generate_single_dataset(**kwargs)
    with np.load(ROOT / "reproducibility/fixtures" / case["name"] / "data.npz") as archived:
        for key in ["x", "y", "x00", "y00", "true_coef", "true_intercept"]:
            np.testing.assert_array_equal(generated[key], archived[key], err_msg=key)

