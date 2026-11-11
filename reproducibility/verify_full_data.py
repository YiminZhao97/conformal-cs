"""Check all saved simulation inputs against the bundled data generators."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = []
    for setting in ["low_dim/setting1", "low_dim/setting3", "high_dim/setting1"]:
        spec = importlib.util.spec_from_file_location("generator", root / "experiments" / setting / "data_generator.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with (args.original_root / "experiments/simulations" / setting / "data/simulation_datasets.pkl").open("rb") as handle:
            saved = pickle.load(handle)
        mismatches = []
        numerical_mismatches = []
        for index, reference in enumerate(saved):
            kwargs = {"random_state": int(reference["seed"])}
            if setting == "low_dim/setting1":
                kwargs.update(n_total=module.N_TOTAL, n_labeled=module.N_LABELED)
            actual = module.generate_single_dataset(**kwargs)
            for key in ["x", "y", "x00", "y00", "true_coef", "true_intercept"]:
                if not np.array_equal(actual[key], reference[key]):
                    a, b = np.asarray(actual[key]), np.asarray(reference[key])
                    difference = {"index": index, "key": key,
                                  "max_abs_error": float(np.max(np.abs(a-b))),
                                  "differing_elements": int(np.count_nonzero(a != b))}
                    mismatches.append(difference)
                    if not np.allclose(a, b, rtol=1e-12, atol=1e-12):
                        numerical_mismatches.append(difference)
        results.append({"setting": setting, "replications": len(saved),
                        "exact_passed": not mismatches, "passed": not numerical_mismatches,
                        "exact_mismatches": mismatches, "numerical_mismatches": numerical_mismatches})
        del saved
        print(setting, results[-1], flush=True)
    report = {"comparison": "Exact equality and numerical equality (rtol=atol=1e-12)", "results": results,
              "exact_passed": all(r["exact_passed"] for r in results),
              "passed": all(r["passed"] for r in results)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
