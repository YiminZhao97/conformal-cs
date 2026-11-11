"""
Radius sensitivity for DRO-style conformal methods on paper Setting 3
(nonlinear mean, heteroskedastic Gaussian covariate shift).

The analysis reuses the saved data from:
    experiments/low_dim/setting3/data

Methods and radii:
    DRO-CP  : chi^2 radius grid
    iso-DRL : KL radius grid
    WRCP    : KL radius grid

Outputs are written under sensitivity_analysis/radius/res by default:
    radius_sensitivity_results.npy
    radius_sensitivity_summary.csv
"""

from __future__ import annotations

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


import argparse
import csv
import os
import pickle
import sys
import warnings
from collections import defaultdict

import numpy as np
from sklearn.linear_model import Ridge


ROOT = str(_REPOSITORY_ROOT)
DATA_DIR = os.path.join(
    ROOT,
    "experiments/low_dim/setting3/data",
)
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "res")
RADIUS_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.05]
PROP_TRAIN = 0.5
DRO_DIVERGENCE = "chi2"
ROBUST_KL_DIVERGENCE = "kl"
ISO_MODE = "density_ratio"
RISK_FRACTION = 0.5

from conformal_cs._legacy.DRO_CP import dro_split_conformal_inference  # noqa: E402
from conformal_cs._legacy.iso_DRL import (  # noqa: E402
    _dro_delta,
    _project_risk,
    _split_interval_and_risk_sets,
    split_conformal_intervals,
)
from conformal_cs.benchmarks.run_wrcp_benchmark import benchmark_single_dataset as benchmark_wrcp


def _rho_label(rho: float) -> str:
    return f"{rho:g}"


def _init_method_result(radii):
    return {
        "coverage": {float(rho): [] for rho in radii},
        "finite_width_mean": {float(rho): [] for rho in radii},
        "finite_width_sum": {float(rho): [] for rho in radii},
        "finite_width_count": {float(rho): [] for rho in radii},
        "inf_percent": {float(rho): [] for rho in radii},
    }


def _append_metrics(store, rho, lower, upper, y_test):
    widths = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    finite = np.isfinite(widths)
    coverage = np.mean((lower <= y_test) & (y_test <= upper))

    store["coverage"][rho].append(float(coverage))
    store["finite_width_count"][rho].append(int(np.sum(finite)))
    store["finite_width_sum"][rho].append(float(np.sum(widths[finite])))
    if np.any(finite):
        store["finite_width_mean"][rho].append(float(np.mean(widths[finite])))
    else:
        store["finite_width_mean"][rho].append(float("nan"))
    store["inf_percent"][rho].append(float(100.0 * np.mean(~finite)))


def _source_split(dataset, prop_train=PROP_TRAIN):
    seed = dataset["seed"]
    x = dataset["x"]
    y = dataset["y"]

    np.random.seed(seed)
    n_train = int(len(x) * prop_train)
    train_idx = np.random.choice(len(x), n_train, replace=False)
    cal_idx = np.array([i for i in range(len(x)) if i not in train_idx])
    return x[train_idx], y[train_idx], x[cal_idx], y[cal_idx]


def _fit_outcome_model(x_train, y_train):
    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    return model


def _run_drocp(model, x_cal, y_cal, x_test, y_test, alpha, radii, result):
    for rho in radii:
        lower, upper, _ = dro_split_conformal_inference(
            model,
            x_cal,
            y_cal,
            x_test,
            alpha=alpha,
            rho=rho,
            divergence=DRO_DIVERGENCE,
        )
        _append_metrics(result, float(rho), lower, upper, y_test)


def _run_iso_drl(model, x_cal, y_cal, x_test, y_test, seed, alpha, radii, result):
    x_interval, y_interval, x_risk, y_risk = _split_interval_and_risk_sets(
        x_cal,
        y_cal,
        risk_fraction=RISK_FRACTION,
        random_state=seed,
    )
    risk_lower, risk_upper, _ = split_conformal_intervals(
        model,
        x_interval,
        y_interval,
        x_risk,
        alpha=alpha,
    )
    source_coverage = ((risk_lower <= y_risk) & (y_risk <= risk_upper)).astype(float)
    source_miscoverage = 1.0 - source_coverage
    projected_miscoverage = _project_risk(
        source_miscoverage,
        x_risk,
        x_cal,
        x_test,
        iso_mode=ISO_MODE,
        random_state=seed,
        clip_epsilon=1e-6,
        propensity_model="logistic",
    )

    for rho in radii:
        key_rho = float(rho)
        try:
            delta = _dro_delta(projected_miscoverage, rho=rho, f_div=ROBUST_KL_DIVERGENCE)
            alpha_effective = max(float(alpha) - delta, 0.0)
            if not np.isfinite(alpha_effective):
                alpha_effective = 0.0
            lower, upper, _ = split_conformal_intervals(
                model,
                x_interval,
                y_interval,
                x_test,
                alpha=alpha_effective,
            )
        except Exception as exc:
            warnings.warn(f"iso-DRL failed (seed={seed}, rho={rho}): {exc}")
            delta = np.nan
            alpha_effective = np.nan
            lower, upper, _ = split_conformal_intervals(
                model,
                x_cal,
                y_cal,
                x_test,
                alpha=alpha,
            )

        _append_metrics(result, key_rho, lower, upper, y_test)
        result["delta"][key_rho].append(float(delta))
        result["alpha_effective"][key_rho].append(float(alpha_effective))


def run_radius_sensitivity(datasets, metadata, methods, radii):
    alpha = float(metadata["alpha"])
    results = {
        "metadata": {
            **metadata,
            "prop_train": PROP_TRAIN,
            "radii": [float(rho) for rho in radii],
            "methods": list(methods),
            "data_dir": DATA_DIR,
        }
    }

    if "drocp" in methods:
        results["drocp"] = _init_method_result(radii)
        results["drocp"]["divergence"] = DRO_DIVERGENCE
    if "iso_drl" in methods:
        results["iso_drl"] = _init_method_result(radii)
        results["iso_drl"]["divergence"] = ROBUST_KL_DIVERGENCE
        results["iso_drl"]["iso_mode"] = ISO_MODE
        results["iso_drl"]["risk_fraction"] = RISK_FRACTION
        results["iso_drl"]["delta"] = {float(rho): [] for rho in radii}
        results["iso_drl"]["alpha_effective"] = {float(rho): [] for rho in radii}
    if "wrcp" in methods:
        results["wrcp"] = _init_method_result(radii)
        results["wrcp"]["divergence"] = ROBUST_KL_DIVERGENCE
        results["wrcp"]["propensity_model"] = "logistic_cv"

    print(f"Running radius sensitivity on {len(datasets)} replications")
    print(f"Target coverage: {1.0 - alpha:.1%}")
    print(f"Methods: {', '.join(methods)}")
    print(f"Radii: {[float(rho) for rho in radii]}")
    print("-" * 72)

    for i, dataset in enumerate(datasets, start=1):
        x_train, y_train, x_cal, y_cal = _source_split(dataset)
        x_test = dataset["x00"]
        y_test = dataset["y00"]
        seed = dataset["seed"]
        model = _fit_outcome_model(x_train, y_train)

        if "drocp" in methods:
            _run_drocp(model, x_cal, y_cal, x_test, y_test, alpha, radii, results["drocp"])
        if "iso_drl" in methods:
            _run_iso_drl(
                model,
                x_cal,
                y_cal,
                x_test,
                y_test,
                seed,
                alpha,
                radii,
                results["iso_drl"],
            )
        if "wrcp" in methods:
            # Use the main experiment's refitting and RNG sequence at each rho.
            # This keeps the sensitivity table consistent with its saved baseline.
            simulation = benchmark_wrcp(dataset, alpha=alpha, prop_train=PROP_TRAIN, rhos=radii)
            for rho in radii:
                key = f"wrcp_rho{rho}"
                _append_metrics(results["wrcp"], float(rho), simulation[key + "_lower"],
                                simulation[key + "_upper"], y_test)

        if i % 25 == 0 or i == len(datasets):
            print(f"Completed {i}/{len(datasets)}")

    return results


def summarize_results(results):
    rows = []
    radii = results["metadata"]["radii"]
    for method in ("drocp", "iso_drl", "wrcp"):
        if method not in results:
            continue
        method_result = results[method]
        for rho in radii:
            rho = float(rho)
            coverage = np.asarray(method_result["coverage"][rho], dtype=float)
            finite_width_mean = np.asarray(method_result["finite_width_mean"][rho], dtype=float)
            finite_width_sum = np.asarray(method_result["finite_width_sum"][rho], dtype=float)
            finite_width_count = np.asarray(method_result["finite_width_count"][rho], dtype=float)
            inf_percent = np.asarray(method_result["inf_percent"][rho], dtype=float)

            total_finite_count = np.sum(finite_width_count)
            avg_finite_width = (
                np.sum(finite_width_sum) / total_finite_count
                if total_finite_count > 0
                else np.nan
            )
            row = {
                "method": method,
                "rho": _rho_label(rho),
                "coverage_mean": np.mean(coverage),
                "coverage_sd": np.std(coverage),
                "avg_finite_width": avg_finite_width,
                "rep_finite_width_mean_sd": np.nanstd(finite_width_mean),
                "infinite_interval_percent": np.mean(inf_percent),
                "n_reps": len(coverage),
            }
            if method == "iso_drl":
                row["delta_mean"] = np.nanmean(method_result["delta"][rho])
                row["alpha_effective_mean"] = np.nanmean(method_result["alpha_effective"][rho])
            rows.append(row)
    return rows


def write_summary_csv(rows, path):
    fieldnames = [
        "method",
        "rho",
        "coverage_mean",
        "coverage_sd",
        "avg_finite_width",
        "rep_finite_width_mean_sd",
        "infinite_interval_percent",
        "delta_mean",
        "alpha_effective_mean",
        "n_reps",
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def print_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    print("\n" + "=" * 92)
    print("RADIUS SENSITIVITY SUMMARY")
    print("=" * 92)
    print(
        f"{'Method':<10} {'rho':>8} {'Coverage':>12} {'Finite width':>15} "
        f"{'Inf %':>10} {'Eff alpha':>10}"
    )
    print("-" * 92)
    for method in ("drocp", "iso_drl", "wrcp"):
        for row in grouped.get(method, []):
            eff = row.get("alpha_effective_mean", "")
            eff_text = f"{eff:.4f}" if isinstance(eff, float) and np.isfinite(eff) else ""
            print(
                f"{method:<10} {row['rho']:>8} "
                f"{row['coverage_mean']:>12.4f} "
                f"{row['avg_finite_width']:>15.4f} "
                f"{row['infinite_interval_percent']:>10.2f} "
                f"{eff_text:>10}"
            )
    print("=" * 92)


def load_datasets(data_dir, n_reps):
    datasets_path = os.path.join(data_dir, "simulation_datasets.pkl")
    metadata_path = os.path.join(data_dir, "metadata.pkl")
    if not os.path.exists(datasets_path):
        raise FileNotFoundError(f"Missing datasets: {datasets_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    with open(datasets_path, "rb") as handle:
        datasets = pickle.load(handle)
    with open(metadata_path, "rb") as handle:
        metadata = pickle.load(handle)

    if n_reps is not None:
        datasets = datasets[:n_reps]
        metadata = {**metadata, "n_simulations": len(datasets)}
    return datasets, metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description="Radius sensitivity for DRO-CP, iso-DRL, and WRCP."
    )
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--result_dir", default=RESULT_DIR)
    parser.add_argument("--n_reps", type=int, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["drocp", "iso_drl", "wrcp"],
        default=["drocp", "iso_drl", "wrcp"],
    )
    parser.add_argument(
        "--radii",
        nargs="+",
        type=float,
        default=RADIUS_GRID,
        help="Radius grid to evaluate.",
    )
    parser.add_argument(
        "--output_prefix",
        default="radius_sensitivity",
        help="Prefix for .npy and .csv outputs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.result_dir, exist_ok=True)

    print("Loading datasets...")
    datasets, metadata = load_datasets(args.data_dir, args.n_reps)
    print(f"Loaded {len(datasets)} datasets")
    print(f"Metadata: {metadata}")
    print()

    results = run_radius_sensitivity(
        datasets=datasets,
        metadata=metadata,
        methods=args.methods,
        radii=[float(rho) for rho in args.radii],
    )
    results["metadata"]["data_dir"] = os.path.abspath(args.data_dir)
    rows = summarize_results(results)
    print_summary(rows)

    results_path = os.path.join(args.result_dir, f"{args.output_prefix}_results.npy")
    summary_path = os.path.join(args.result_dir, f"{args.output_prefix}_summary.csv")
    np.save(results_path, results)
    write_summary_csv(rows, summary_path)
    print(f"\nSaved results to: {results_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
