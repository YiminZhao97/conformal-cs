"""Replay selected archived replications using the installed package.

Defaults cover all bundled cases and all methods, with full target arrays.
Use --cpcg-points to limit ONLY CPCG evaluation, keeping its calibration intact.
All mismatches and execution errors produce a nonzero exit status.
"""
import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import warnings
import numpy as np
from threadpoolctl import threadpool_limits

MODULES = {
    "core": "run_benchmark", "cpcg": "run_cpcg_benchmark",
    "dro_cp": "run_dro_cp_benchmark", "iso_drl": "run_iso_drl_benchmark",
    "wrcp": "run_wrcp_benchmark", "entropy": "run_entropy_balancing_benchmark",
    "entropy_adaptive": "run_entropy_balancing_adaptive_grid",
}


def environment():
    names = ["numpy", "scipy", "scikit-learn", "cvxpy", "conditionalconformal",
             "ecos", "clarabel", "scs", "osqp", "joblib", "threadpoolctl", "conformal-cs"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions}


def load_runner(group, original_root=None):
    if original_root is None:
        return importlib.import_module("conformal_cs.benchmarks." + MODULES[group])
    directory = original_root / "experiments/simulations/kang_schafer"
    sys.path.insert(0, str(original_root / "algorithms"))
    sys.path.insert(0, str(directory))
    path = directory / (MODULES[group] + ".py")
    if group == "entropy_adaptive":
        path = original_root / "experiments/simulations/high_dim" / (MODULES[group] + ".py")
    name = "original_" + MODULES[group]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(group, dataset, config, cpcg_points=0, original_root=None):
    module = load_runner(group, original_root)
    kw = {"alpha": config["alpha"]}
    if group == "core":
        kw["include_cpcg"] = False
    elif group in {"dro_cp", "iso_drl", "wrcp"}:
        kw["rhos"] = config["fixed_rhos"]
    elif group == "cpcg":
        kw["max_test_points"] = cpcg_points or None
    elif group == "entropy":
        kw.update({k: config[k] for k in ("moment", "K", "balance_tol")})
    if group == "entropy_adaptive":
        raw = module._benchmark_single((dataset, config["alpha"], tuple(config["balance_tol_grid"])))
    else:
        raw = module.benchmark_single_dataset(dataset, **kw)
    normalized = {}
    if group.startswith("entropy"):
        prefix = "entropy_balancing_adaptive" if group == "entropy_adaptive" else "entropy_balancing_" + config["moment"]
        for key, value in raw.items():
            if key in {"lower", "upper"}:
                continue
            normalized[key if key.startswith("ridge_") else prefix + "_" + key] = value
        if "lower" in raw:
            normalized[prefix + "_widths_all"] = raw["upper"] - raw["lower"]
    else:
        normalized.update({k: v for k, v in raw.items()
                           if not k.endswith(("_lower", "_upper")) and k != "y_test"})
        for key, value in raw.items():
            if key.endswith("_lower"):
                stem = key[:-6]
                normalized[stem + "_widths_all"] = raw[stem + "_upper"] - value
    return normalized


def compare(actual, expected, *, exact=False):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        return {"passed": False, "reason": "shape mismatch", "actual_shape": list(a.shape), "expected_shape": list(b.shape)}
    if a.dtype.kind in "USb" or b.dtype.kind in "USb":
        return {"passed": bool(np.array_equal(a, b)), "max_abs_error": 0 if np.array_equal(a, b) else None}
    same_nonfinite = (np.array_equal(np.isnan(a), np.isnan(b))
                      and np.array_equal(np.isposinf(a), np.isposinf(b))
                      and np.array_equal(np.isneginf(a), np.isneginf(b)))
    finite = np.isfinite(a) & np.isfinite(b)
    error = float(np.max(np.abs(a[finite] - b[finite]))) if np.any(finite) else 0.0
    close = np.array_equal(a[finite], b[finite]) if exact else np.allclose(a[finite], b[finite], rtol=1e-7, atol=1e-8)
    return {"passed": bool(same_nonfinite and close), "max_abs_error": error,
            "nonfinite_masks_match": bool(same_nonfinite), "values": int(a.size),
            "actual_infinite": int(np.isinf(a).sum()), "expected_infinite": int(np.isinf(b).sum())}


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Fixture checksum mismatch: " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).parent / "fixtures")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--methods", nargs="+", choices=list(MODULES))
    parser.add_argument("--cpcg-points", type=int, default=0)
    parser.add_argument("--original-root", type=Path, help="Audit the original runners instead of the package")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.cpcg_points < 0:
        parser.error("--cpcg-points must be nonnegative")
    manifest = json.loads((args.fixtures / "manifest.json").read_text())
    known = {case["name"] for case in manifest["cases"]}
    if args.cases and set(args.cases) - known:
        parser.error("unknown case names: " + str(set(args.cases) - known))
    report = {"environment": environment(), "implementation": "original" if args.original_root else "package",
              "tolerances": {"rtol": 1e-7, "atol": 1e-8, "coverage": "exact", "nonfinite_masks": "exact"},
              "cpcg_points": args.cpcg_points, "results": [], "complete": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save()
    with threadpool_limits(limits=1):
        for case in manifest["cases"]:
            if args.cases and case["name"] not in args.cases:
                continue
            directory = args.fixtures / case["name"]
            check_hash(directory / "data.npz", case["data_sha256"])
            with np.load(directory / "data.npz", allow_pickle=False) as data:
                dataset = dict(data)
            dataset["seed"] = int(dataset["seed"])
            for group, config in case["groups"].items():
                if args.methods and group not in args.methods:
                    continue
                print("Running", case["name"], group, flush=True)
                start = time.monotonic()
                entry = {"case": case["name"], "group": group, "seed": case["seed"], "checks": {}}
                try:
                    check_hash(directory / (group + ".npz"), config["expected_sha256"])
                    with np.load(directory / (group + ".npz"), allow_pickle=False) as archive:
                        expected = dict(archive)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        actual = run(group, dataset, config, args.cpcg_points, args.original_root)
                    entry["warnings"] = sorted(set(str(w.message) for w in caught))
                    if group == "cpcg" and 0 < args.cpcg_points < case["n_test"]:
                        n = args.cpcg_points
                        widths = expected["cpcg_widths_all"][:n]
                        predictions = dataset["x00"][:n] @ expected["ridge_coef"] + expected["ridge_intercept"]
                        y = dataset["y00"][:n]
                        expected["cpcg_widths_all"] = widths
                        expected["cpcg_width"] = np.median(widths)
                        expected["cpcg_coverage"] = np.mean((predictions-widths/2 <= y) & (y <= predictions+widths/2))
                        entry["scope"] = f"First {n} target points; full calibration; coverage reconstructed from archived widths and Ridge coefficients"
                    else:
                        entry["scope"] = f"All {case['n_test']} target points"
                    for key, value in expected.items():
                        entry["checks"][key] = (compare(actual[key], value, exact=key.endswith("_coverage"))
                                                if key in actual else {"passed": False, "reason": "missing output"})
                    entry["passed"] = bool(entry["checks"]) and all(v["passed"] for v in entry["checks"].values())
                except Exception as exc:
                    import traceback
                    entry.update(passed=False, error=repr(exc), traceback=traceback.format_exc())
                entry["seconds"] = round(time.monotonic() - start, 3)
                report["results"].append(entry)
                save()
                print("PASS" if entry["passed"] else "FAIL", case["name"], group, entry["seconds"], flush=True)
    report["complete"] = True
    report["passed"] = bool(report["results"]) and all(e["passed"] for e in report["results"])
    save()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
