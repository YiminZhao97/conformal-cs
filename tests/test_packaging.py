from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_preserved_source_hashes():
    manifest = json.loads((ROOT / "reproducibility/SOURCE_MANIFEST.json").read_text())
    for entry in manifest:
        assert hashlib.sha256((ROOT / entry["destination"]).read_bytes()).hexdigest() == entry["packaged_sha256"], entry["destination"]


def test_base_import_does_not_load_optional_packages():
    subprocess.run([sys.executable, "-c",
        "import sys, conformal_cs; "
        "assert 'cvxpy' not in sys.modules; "
        "assert 'conditionalconformal' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules"], cwd="/tmp", check=True)


def test_fixture_hashes_and_no_pickle():
    import numpy as np
    directory = ROOT / "reproducibility/fixtures"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert len(manifest["cases"]) > 0
    for case in manifest["cases"]:
        paths = {"data.npz": case["data_sha256"]}
        paths.update({group + ".npz": config["expected_sha256"] for group, config in case["groups"].items()})
        for name, digest in paths.items():
            path = directory / case["name"] / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            with np.load(path, allow_pickle=False) as archive:
                assert all(archive[key].dtype.kind != "O" for key in archive.files)

