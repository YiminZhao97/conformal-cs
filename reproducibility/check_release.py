"""Check built artifacts against the source tree and fixture manifest."""
import hashlib
import json
from email.parser import BytesParser
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    wheel = ROOT / "dist/conformal_cs-0.1.0-py3-none-any.whl"
    source = ROOT / "dist/conformal_cs-0.1.0.tar.gz"
    license_files = ["LICENSE", "THIRD_PARTY_NOTICES.md",
                     "licenses/conditionalconformal-MIT.txt", "licenses/WRCP-MIT.txt"]
    checked = 0
    with zipfile.ZipFile(wheel) as archive:
        for path in (ROOT / "src/conformal_cs").rglob("*.py"):
            name = str(path.relative_to(ROOT / "src"))
            assert archive.read(name) == path.read_bytes(), name
            checked += 1
        metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        assert len(metadata_names) == 1
        metadata = BytesParser().parsebytes(archive.read(metadata_names[0]))
        assert metadata["License-Expression"] == "MIT"
        assert set(metadata.get_all("License-File", [])) == set(license_files)
        for name in license_files:
            matches = [n for n in archive.namelist() if n.endswith("/licenses/" + name)]
            assert len(matches) == 1, name
            assert archive.read(matches[0]) == (ROOT / name).read_bytes()
    with tarfile.open(source) as archive:
        prefix = "conformal_cs-0.1.0/"
        assert not any(name.startswith(prefix + "reproducibility/reports/")
                       for name in archive.getnames()), "Local run reports found in source distribution"
        experiment_sources = {
            str(path.relative_to(ROOT)) for path in (ROOT / "experiments").rglob("*")
            if path.is_file() and path.suffix in {".py", ".md", ".json"}
            and "__pycache__" not in path.parts
        }
        packaged_experiments = {
            member.name[len(prefix):] for member in archive.getmembers()
            if member.isfile() and member.name.startswith(prefix + "experiments/")
        }
        assert packaged_experiments == experiment_sources, (
            "Experiment source distribution differs from the paper source tree",
            packaged_experiments ^ experiment_sources,
        )
        required = license_files + ["README.md", "METHODS.md",
                    "reproducibility/VALIDATION.md", "reproducibility/fixtures/manifest.json",
                    "reproducibility/verify_results.py", "reproducibility/constraints.txt"]
        required += [str(path.relative_to(ROOT)) for path in
                     (ROOT / "reproducibility/fixtures").rglob("*.npz")]
        required += ["experiments/README.md", "experiments/run_simulation.py",
                     "experiments/settings.json", "experiments/SOURCE_MANIFEST.json",
                     "tests/experiment_reference.json"]
        required += ["experiments/" + category + "/README.md" for category in
                     ("low_dim", "high_dim", "real_data", "sensitivity_analysis")]
        required += [entry["destination"] for entry in
                     json.loads((ROOT / "experiments/SOURCE_MANIFEST.json").read_text())]
        required += sorted(experiment_sources)
        for name in required:
            assert archive.extractfile(prefix + name).read() == (ROOT / name).read_bytes(), name
    result = {"passed": True, "python_modules_checked": checked,
              "wheel": {"filename": wheel.name, "sha256": digest(wheel), "bytes": wheel.stat().st_size},
              "sdist": {"filename": source.name, "sha256": digest(source), "bytes": source.stat().st_size},
              "source_files_match": True, "fixtures_match": True,
              "license_expression": "MIT", "license_files_match": True,
              "third_party_notices_present": True}
    report = ROOT / "reproducibility/reports/build-artifacts.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
