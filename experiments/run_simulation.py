"""Generate a registered simulation or run methods on prepared benchmark data.

Run ``python experiments/run_simulation.py --list-settings`` for all designs.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import argparse
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import pickle
import sys

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parent
CATALOG = {entry["name"]: entry for entry in
           json.loads((EXPERIMENTS / "settings.json").read_text())}
SETTINGS = sorted(CATALOG)
PAPER_RHOS = [0.005, 0.01, 0.015, 0.02, 0.025, 0.05]
METHODS = {
    "core": "run_benchmark", "cpcg": "run_cpcg_benchmark",
    "dro_cp": "run_dro_cp_benchmark", "iso_drl": "run_iso_drl_benchmark",
    "wrcp": "run_wrcp_benchmark", "entropy": "run_entropy_balancing_benchmark",
}
LEGACY_FILENAMES = {
    "core": "benchmark_results.npy", "cpcg": "cpcg_benchmark_results.npy",
    "dro_cp": "dro_cp_benchmark_results.npy", "iso_drl": "iso_drl_benchmark_results.npy",
    "wrcp": "wrcp_benchmark_results.npy", "entropy": "entropy_balancing_benchmark_results.npy",
}


def load_generator(setting):
    path = EXPERIMENTS / CATALOG[setting]["generator"]
    name = "_conformal_generator_" + setting.replace("/", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[name] = generator
    spec.loader.exec_module(generator)
    return generator


def generator_parameters(generator, function):
    """Use the experiment's declared sizes, including older required arguments."""
    constants = {"n_total": "N_TOTAL", "n_labeled": "N_LABELED",
                 "n_source": "N_SOURCE", "n_test": "N_TEST", "p": "P", "d": "D"}
    parameters = inspect.signature(function).parameters
    return {name: getattr(generator, constant) for name, constant in constants.items()
            if name in parameters and hasattr(generator, constant)}


def generate_datasets(setting, n_reps, seed, data_dir=None):
    generator = load_generator(setting)
    if data_dir is not None:
        kwargs = generator_parameters(generator, generator.generate_all_datasets)
        generator.generate_all_datasets(n_simulations=n_reps, base_seed=seed,
                                        save_dir=str(data_dir), **kwargs)
        datasets, metadata = load_datasets(data_dir, n_reps)
        metadata["package_setting"] = setting
        with (data_dir / "metadata.pkl").open("wb") as handle:
            pickle.dump(metadata, handle)
        return datasets, metadata
    kwargs = generator_parameters(generator, generator.generate_single_dataset)
    datasets = [generator.generate_single_dataset(random_state=seed + index, **kwargs)
                for index in range(n_reps)]
    metadata = {"alpha": 0.1, "setting": setting, "n_simulations": n_reps,
                "seed_start": seed}
    if hasattr(generator, "GAMMA"):
        metadata["gamma"] = generator.GAMMA
    return datasets, metadata


def load_datasets(data_dir, n_reps):
    """Read locally generated/trusted pickle archives used by the research scripts."""
    with (data_dir / "simulation_datasets.pkl").open("rb") as handle:
        datasets = pickle.load(handle)
    with (data_dir / "metadata.pkl").open("rb") as handle:
        metadata = pickle.load(handle)
    if len(datasets) < n_reps:
        raise ValueError(f"Requested {n_reps} replications; the input contains {len(datasets)}")
    return datasets[:n_reps], dict(metadata, n_simulations=n_reps)


def entropy_configuration(setting, mode="auto"):
    configuration = CATALOG.get(setting, {})
    resolved = configuration.get("entropy_mode", "fixed") if mode == "auto" else mode
    return resolved, configuration.get("entropy_tolerances")


def run_methods(datasets, methods, *, alpha=0.1, rhos=None, adaptive_entropy=False,
                scaled_entropy=False, entropy_tolerances=None):
    """Run the shared manuscript protocols on source/target dataset dictionaries."""
    rhos = PAPER_RHOS if rhos is None else rhos
    for method in methods:
        if method == "entropy" and scaled_entropy:
            if alpha != 0.1:
                raise ValueError("The paper's scaled Setting 4 protocol requires alpha=0.1")
            path = EXPERIMENTS / "low_dim/setting4/run_entropy_balancing_scaled.py"
            spec = importlib.util.spec_from_file_location("_scaled_entropy", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            rows = [module.benchmark_one(dataset) for dataset in datasets]
            if any(row["fallback_used"] or
                   row["scaled_max_moment_error"] > module.FINAL_MOMENT_TOL or
                   row["raw_max_moment_error"] > module.FINAL_MOMENT_TOL for row in rows):
                raise RuntimeError("Setting 4 entropy weights failed exact-moment validation")
            result = module._collect(rows, {"alpha": alpha})
        elif method == "entropy" and adaptive_entropy:
            module = importlib.import_module("conformal_cs.benchmarks.run_entropy_balancing_adaptive_grid")
            tolerances = tuple(entropy_tolerances) if entropy_tolerances is not None else module.BALANCE_TOL_GRID
            result = module._empty_results({"alpha": alpha}, tolerances, len(datasets))
            for dataset in datasets:
                module._append_result(result, module._benchmark_single((dataset, alpha, tolerances)))
        else:
            module = importlib.import_module("conformal_cs.benchmarks." + METHODS[method])
            kwargs = {"alpha": alpha}
            if method == "core":
                kwargs["include_cpcg"] = False
            elif method in {"dro_cp", "iso_drl", "wrcp"}:
                kwargs["rhos"] = rhos
            elif method == "entropy":
                kwargs.update(moment="both", balance_tol=0.0)
            result = module.run_benchmark(datasets, **kwargs)
        yield method, result


def save_result(output, method, result, metadata, write_legacy=False, adaptive_entropy=False):
    arrays, diagnostics = {}, {}
    for key, value in result.items():
        try:
            arr = np.asarray(value)
            if arr.dtype.kind in "biufUS":
                arrays[key] = arr
            else:
                diagnostics[key] = value
        except ValueError:
            diagnostics[key] = value
    np.savez_compressed(output / (method + ".npz"), **arrays)
    diagnostics.update(metadata)
    if method == "entropy":
        diagnostics["quantile_method"] = result["quantile_method"]
    (output / (method + ".json")).write_text(json.dumps(diagnostics, indent=2) + "\n")
    if write_legacy:
        directory = output / "res"
        directory.mkdir(parents=True, exist_ok=True)
        filename = LEGACY_FILENAMES[method]
        if method == "entropy" and adaptive_entropy:
            filename = "entropy_balancing_tolerance_grid_results.npy"
        np.save(directory / filename, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--setting", choices=SETTINGS)
    inputs.add_argument("--data-dir", type=Path, help="Prepared simulation_datasets.pkl and metadata.pkl")
    parser.add_argument("--list-settings", action="store_true")
    parser.add_argument("--n-reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42, help="First seed when generating data")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--rhos", nargs="+", type=float, default=PAPER_RHOS)
    parser.add_argument("--entropy-mode", choices=["auto", "fixed", "adaptive", "scaled"], default="auto")
    parser.add_argument("--generate-only", action="store_true", help="Save data/ archives without fitting methods")
    parser.add_argument("--write-legacy", action="store_true", help="Also save data/ and res/ archives for sensitivity/plotting scripts")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.list_settings:
        print("\n".join(SETTINGS))
        return
    if args.output is None:
        parser.error("--output is required unless using --list-settings")
    if args.n_reps <= 0:
        parser.error("--n-reps must be positive")
    if any(not np.isfinite(rho) or rho < 0 for rho in args.rhos):
        parser.error("--rhos must contain finite nonnegative values")
    if args.data_dir and args.generate_only:
        parser.error("--generate-only requires a simulation --setting")
    setting = args.setting or (None if args.data_dir else "low_dim/setting1")
    if args.data_dir:
        with (args.data_dir / "metadata.pkl").open("rb") as handle:
            setting = pickle.load(handle).get("package_setting")
    entropy_mode, entropy_tolerances = entropy_configuration(setting, args.entropy_mode)
    adaptive = entropy_mode == "adaptive"
    outputs = []
    if not args.generate_only:
        for method in args.methods:
            outputs.extend([args.output / (method + ".npz"), args.output / (method + ".json")])
            if args.write_legacy:
                name = "entropy_balancing_tolerance_grid_results.npy" if method == "entropy" and adaptive else LEGACY_FILENAMES[method]
                outputs.append(args.output / "res" / name)
    data_dir = args.output / "data" if (args.generate_only or args.write_legacy) and not args.data_dir else None
    if data_dir is not None:
        outputs.extend([data_dir / "simulation_datasets.pkl", data_dir / "metadata.pkl"])
    if not args.overwrite and any(path.exists() for path in outputs):
        parser.error("An output already exists; choose a new --output or pass --overwrite")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data_dir:
        datasets, metadata = load_datasets(args.data_dir, args.n_reps)
    else:
        datasets, metadata = generate_datasets(setting, args.n_reps, args.seed, data_dir)
    if args.generate_only:
        print("Saved data to", data_dir)
        return
    alpha = float(metadata.get("alpha", 0.1))
    if not 0 < alpha < 1:
        parser.error("Input metadata alpha must be between 0 and 1")
    provenance = {"setting": setting or metadata.get("experiment", "prepared_data"),
                  "seeds": [int(dataset["seed"]) for dataset in datasets],
                  "n_reps": len(datasets), "alpha": alpha, "fixed_rhos": args.rhos,
                  "entropy_mode": entropy_mode, "entropy_tolerances": entropy_tolerances}
    if "gamma" in metadata:
        provenance["gamma"] = metadata["gamma"]
    for method, result in run_methods(datasets, args.methods, alpha=alpha,
                                      rhos=args.rhos, adaptive_entropy=adaptive,
                                      scaled_entropy=entropy_mode == "scaled",
                                      entropy_tolerances=entropy_tolerances):
        save_result(args.output, method, result, provenance, args.write_legacy, adaptive)
        print("Saved", method, "to", args.output, flush=True)


if __name__ == "__main__":
    main()
