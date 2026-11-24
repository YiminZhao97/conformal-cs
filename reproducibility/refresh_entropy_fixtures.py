"""Import EB expectations from a completed, independently saved no-kNN rerun.

Weight diagnostics and fitted-model references are retained: the rerun changes
only the quantile. This utility never runs the package to generate expectations.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SETTINGS = {"low_dim/setting1": "ld1", "low_dim/setting3": "ld3", "high_dim/setting1": "hd1"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(fixtures, comparison_root):
    manifest_path = fixtures/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["description"] = (
        "Archived inputs and non-EB outputs. EB coverage and widths are imported "
        "from the completed calibration-only rerun; covariate-weight and model "
        "diagnostics retain their archived values. No package-generated expectations."
    )
    cache = {}
    for case in manifest["cases"]:
        groups = [g for g in case["groups"] if g.startswith("entropy")]
        if not groups:
            continue
        name = SETTINGS[case["setting"]]
        if name not in cache:
            folder = comparison_root/name
            summary = json.loads((folder/"summary.json").read_text())
            assert summary["replay_failed_count"] == summary["fallback_count"] == 0
            path = folder/"paired_results.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = {k:archive[k] for k in ("common_widths", "common_cutoff", "predictions", "y_test")}
            rows = json.loads((folder/"replications.json").read_text())
            provenance = json.loads((folder/"provenance.json").read_text())
            source = dict(path=f"{comparison_root.name}/{name}/paired_results.npz",
                          sha256=sha256(path), replications=summary["n_replications"],
                          role="calibration-only EB coverage and widths",
                          input_sha256=provenance["sha256"][provenance["config"]["data"]])
            manifest["sources"] = [s for s in manifest["sources"] if s["path"] != source["path"]]
            manifest["sources"].append(source)
            cache[name] = arrays, rows, source
        arrays, rows, source = cache[name]
        index = case["index"]
        assert rows[index]["seed"] == case["seed"]
        widths = arrays["common_widths"][index]
        q = arrays["common_cutoff"][index]
        prediction, outcome = arrays["predictions"][index], arrays["y_test"][index]
        coverage = np.mean((prediction-q <= outcome) & (outcome <= prediction+q))
        assert coverage == rows[index]["common_coverage"]
        assert len(widths) == case["n_test"]
        for group in groups:
            prefix = "entropy_balancing_adaptive" if group == "entropy_adaptive" else "entropy_balancing_both"
            target = fixtures/case["name"]/(group+".npz")
            with np.load(target, allow_pickle=False) as archive:
                expected = dict(archive)
            expected[prefix+"_coverage"] = np.asarray(coverage)
            expected[prefix+"_width"] = np.asarray(np.median(widths))
            expected[prefix+"_widths_all"] = widths
            np.savez_compressed(target, **expected)
            config = case["groups"][group]
            config.pop("K", None)
            config.update(expected_sha256=sha256(target), quantile_method="calibration_only",
                          interval_source=source["path"], interval_source_sha256=source["sha256"])
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).parent/"fixtures")
    args = parser.parse_args()
    refresh(args.fixtures, args.comparison_root)
