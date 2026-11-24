"""Extract small, non-pickle fixtures from trusted local manuscript artifacts.

This is the ONLY utility that needs the original workspace. It reads trusted
pickle/NumPy-object archives. Replay uses the extracted numeric NPZ files only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

FILES = {
    "core": "benchmark_results.npy",
    "cpcg": "cpcg_benchmark_results.npy",
    "dro_cp": "dro_cp_benchmark_results.npy",
    "iso_drl": "iso_drl_benchmark_results.npy",
    "wrcp": "wrcp_benchmark_results.npy",
    "entropy": "entropy_balancing_benchmark_results.npy",
    "entropy_adaptive": "entropy_balancing_tolerance_grid_results.npy",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--entropy-comparison-root", type=Path,
                        help="Completed calibration-only rerun supplying current EB expectations")
    parser.add_argument("--settings", nargs="+", default=[
        "low_dim/setting1", "low_dim/setting3", "high_dim/setting1"])
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "fixtures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"description": "Unmodified selected replications and archived outputs; no recomputed expectations.",
                "cases": [], "sources": []}
    for setting in args.settings:
        base = args.original_root / "experiments/simulations" / setting
        data_path = base / "data/simulation_datasets.pkl"
        with data_path.open("rb") as handle:
            datasets = pickle.load(handle)
        offsets = np.r_[0, np.cumsum([len(d["y00"]) for d in datasets])]
        manifest["sources"].append({"path": str(data_path.relative_to(args.original_root)),
                                     "sha256": sha256(data_path), "replications": len(datasets)})
        cases = []
        for index in args.indices:
            dataset = datasets[index]
            name = setting.replace("/", "_") + f"_rep{index}"
            directory = args.output / name
            directory.mkdir(exist_ok=True)
            numeric = {k: v for k, v in dataset.items()
                       if k in {"x", "y", "x00", "y00", "seed", "true_coef", "true_intercept"}}
            np.savez_compressed(directory / "data.npz", **numeric)
            cases.append({"name": name, "setting": setting, "index": index,
                          "seed": int(dataset["seed"]), "n_test": len(dataset["y00"]),
                          "data_sha256": sha256(directory / "data.npz"), "groups": {}})
        del datasets
        for group, filename in FILES.items():
            path = base / "res" / filename
            if not path.exists():
                continue
            archive = np.load(path, allow_pickle=True).item()
            manifest["sources"].append({"path": str(path.relative_to(args.original_root)),
                                         "sha256": sha256(path)})
            for case in cases:
                index = case["index"]
                expected = {}
                for key, value in archive.items():
                    if group == "core" and key.startswith("cpcg_"):
                        continue  # Dedicated RKHS CPCG is the manuscript method.
                    if not isinstance(value, (list, np.ndarray)):
                        continue
                    if key.endswith("_widths_all"):
                        selected = np.asarray(value[offsets[index]:offsets[index + 1]])
                    elif len(value) == len(offsets) - 1:
                        selected = np.asarray(value[index])
                    else:
                        continue
                    if selected.dtype.kind in "biufUS":
                        expected[key] = selected
                target = args.output / case["name"] / (group + ".npz")
                np.savez_compressed(target, **expected)
                config = {"alpha": float(archive.get("alpha", 0.1)),
                          "expected_sha256": sha256(target)}
                for key in ["fixed_rhos", "moment", "K", "balance_tol", "balance_tol_grid",
                            "divergence", "iso_mode", "risk_fraction", "delta"]:
                    if key in archive:
                        val = archive[key]
                        config[key] = val.tolist() if isinstance(val, np.ndarray) else val
                case["groups"][group] = config
            del archive
        manifest["cases"].extend(cases)
        print("Extracted", setting, flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.entropy_comparison_root is not None:
        from refresh_entropy_fixtures import refresh
        refresh(args.output, args.entropy_comparison_root)


if __name__ == "__main__":
    main()
