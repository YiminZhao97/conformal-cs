"""Portable experiment entry points and independent research-data references."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("experiment_runner", ROOT / "experiments/run_simulation.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
REFERENCE = json.loads((ROOT / "tests/experiment_reference.json").read_text())


@pytest.mark.parametrize("case", REFERENCE, ids=lambda case: case["setting"])
def test_generator_matches_original_research_values(case, tmp_path):
    # Values were extracted by running the original research source, before
    # comparison with the portable entry point. Exercise its persisted-data path
    # too: older generators have different required arguments and size defaults.
    datasets, metadata = RUNNER.generate_datasets(case["setting"], 1, case["seed"], tmp_path)
    assert len(datasets) == metadata["n_simulations"] == 1
    assert datasets[0]["seed"] == case["seed"]
    assert metadata["package_setting"] == case["setting"]
    for key, reference in case["fields"].items():
        values = np.asarray(datasets[0][key])
        assert list(values.shape) == reference["shape"]
        np.testing.assert_allclose(values.ravel()[reference["indices"]],
                                   reference["values"], rtol=1e-12, atol=1e-12)


def test_experiment_source_manifest():
    entries = json.loads((ROOT / "experiments/SOURCE_MANIFEST.json").read_text())
    for entry in entries:
        path = ROOT / entry["destination"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["packaged_sha256"], str(path)


def test_catalog_includes_all_main_settings_and_lists_from_another_directory(tmp_path):
    main = {f"low_dim/setting{i}" for i in range(1, 5)}
    main.update(f"high_dim/setting{i}" for i in range(1, 4))
    main.update({"sensitivity_analysis/setting4_small_sample",
                 "sensitivity_analysis/correlated_covariates"})
    assert main == set(RUNNER.SETTINGS)
    assert set(RUNNER.SETTINGS) == {case["setting"] for case in REFERENCE}
    completed = subprocess.run([sys.executable, str(ROOT / "experiments/run_simulation.py"),
                                "--list-settings"], cwd=tmp_path, check=True,
                               capture_output=True, text=True)
    assert set(completed.stdout.splitlines()) == set(RUNNER.SETTINGS)


def test_output_overwrite_requires_explicit_option(tmp_path):
    protected = tmp_path / "core.npz"
    protected.write_bytes(b"existing experiment result")
    completed = subprocess.run([sys.executable, str(ROOT / "experiments/run_simulation.py"),
                                "--setting", "low_dim/setting4", "--n-reps", "1",
                                "--methods", "core", "--output", str(tmp_path)],
                               cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 2
    assert "output already exists" in completed.stderr
    assert protected.read_bytes() == b"existing experiment result"


def test_paper_entropy_protocols():
    assert RUNNER.entropy_configuration("low_dim/setting4") == ("scaled", None)
    mode, grid = RUNNER.entropy_configuration("high_dim/setting1")
    assert mode == "adaptive" and grid[0] == 0.3 and grid[-1] == 3.3
    expected = [0.55, 0.80, 0.95, 1.20, 1.50, 2.00, 2.50, 3.50, 5.00, 7.50]
    for setting in ("high_dim/setting2", "high_dim/setting3"):
        assert RUNNER.entropy_configuration(setting) == ("adaptive", expected)
