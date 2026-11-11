"""Write a compact Markdown summary for one high-dimensional setting."""

import argparse
from datetime import datetime
import os
import pickle

import numpy as np


def load_result(result_dir, filename):
    path = os.path.join(result_dir, filename)
    return np.load(path, allow_pickle=True).item()


def load_optional_result(result_dir, filename):
    path = os.path.join(result_dir, filename)
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True).item()


def summarize_row(label, result, prefix):
    coverage = np.asarray(result[f"{prefix}_coverage"], dtype=float)
    widths = np.asarray(result[f"{prefix}_widths_all"], dtype=float)
    finite = widths[np.isfinite(widths)]
    mean_width = float(np.mean(finite)) if finite.size else float("nan")
    inf_rate = float(np.mean(~np.isfinite(widths))) if widths.size else float("nan")
    return label, float(np.mean(coverage)), mean_width, inf_rate, len(coverage)


def radius_prefixes(result, family):
    prefixes = []
    for key in result:
        if not key.startswith(f"{family}_rho") or not key.endswith("_coverage"):
            continue
        if "_projected_risk_" in key or "_source_risk_" in key:
            continue
        prefix = key[:-len("_coverage")]
        if f"{prefix}_widths_all" in result:
            rho = float(prefix.split("rho", 1)[1])
            prefixes.append((rho, prefix))
    return sorted(prefixes)


def format_number(value):
    return "—" if not np.isfinite(value) else f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting-dir", required=True)
    args = parser.parse_args()

    setting_dir = os.path.abspath(args.setting_dir)
    result_dir = os.path.join(setting_dir, "res")
    with open(os.path.join(setting_dir, "data", "metadata.pkl"), "rb") as handle:
        metadata = pickle.load(handle)

    core = load_result(result_dir, "benchmark_results.npy")
    cpcg = load_result(result_dir, "cpcg_benchmark_results.npy")
    dro = load_result(result_dir, "dro_cp_benchmark_results.npy")
    iso = load_result(result_dir, "iso_drl_benchmark_results.npy")
    wrcp = load_result(result_dir, "wrcp_benchmark_results.npy")
    eb_adaptive = load_optional_result(
        result_dir, "entropy_balancing_tolerance_grid_results.npy"
    )
    eb = eb_adaptive

    rows = [
        summarize_row("DRP", core, "drp"),
        summarize_row("WCP", core, "wcp"),
        summarize_row("SCP", core, "scp"),
        summarize_row("CPCG (RKHS, dedicated)", cpcg, "cpcg"),
    ]
    if eb is not None:
        eb_prefix = eb.get("method_key", "entropy_balancing_adaptive")
        eb_label = eb.get("method_label", "EB (adaptive tol)")
        rows.append(summarize_row(eb_label, eb, eb_prefix))
    for rho, prefix in radius_prefixes(dro, "drocp"):
        rows.append(summarize_row(f"DRO-CP (rho={rho:g})", dro, prefix))
    for prefix, label in (("drocp_ols", "DRO-CP (OLS)"),
                          ("drocp_svm", "DRO-CP (SVM)")):
        if f"{prefix}_coverage" in dro:
            rows.append(summarize_row(label, dro, prefix))
    for rho, prefix in radius_prefixes(iso, "iso_drl"):
        rows.append(summarize_row(f"iso-DRL (rho={rho:g})", iso, prefix))
    for rho, prefix in radius_prefixes(wrcp, "wrcp"):
        rows.append(summarize_row(f"WRCP (rho={rho:g})", wrcp, prefix))

    expected_reps = int(metadata["n_simulations"])
    incomplete = [
        f"{label}={n_reps}"
        for label, _, _, _, n_reps in rows
        if n_reps != expected_reps
    ]
    if incomplete:
        raise ValueError(
            f"Expected {expected_reps} replications for every result; found "
            + ", ".join(incomplete)
        )

    fallback_count = int(np.sum(cpcg.get("cpcg_fallback_used", [])))
    lines = [
        f"# High-Dimensional Setting {metadata.get('setting')} Results",
        "",
        f"Updated {datetime.now().astimezone().isoformat(timespec='seconds')} from "
        f"{metadata['n_simulations']} replications. Target coverage is "
        f"{1.0 - metadata['alpha']:.0%}.",
        "",
        "The data use an unweighted Gaussian source and airfoil-style weighted "
        "target resampling. Target-pool diagnostics averaged "
        f"ESS={metadata['mean_target_pool_ess']:.2f} and "
        f"{metadata['mean_unique_target_rows']:.2f}/{metadata['n_test']} unique "
        "rows in the resampled target.",
        "",
        f"Dedicated RKHS CPCG used split-conformal fallback in {fallback_count} "
        "replications.",
    ]
    if eb_adaptive is not None:
        eb_prefix = eb_adaptive.get(
            "method_key", "entropy_balancing_adaptive"
        )
        eb_fallback_count = int(np.sum(
            eb_adaptive.get(f"{eb_prefix}_fallback_used", [])
        ))
        selected_tolerances = np.asarray(
            eb_adaptive[f"{eb_prefix}_selected_balance_tol"], dtype=float
        )
        finite_tolerances = selected_tolerances[np.isfinite(selected_tolerances)]
        ess = np.asarray(
            eb_adaptive[f"{eb_prefix}_effective_sample_size"], dtype=float
        )
        max_imbalance = np.asarray(
            eb_adaptive[f"{eb_prefix}_max_moment_imbalance"], dtype=float
        )
        lines.extend([
            "",
            "EB (adaptive tol) balanced first and raw second moments of all "
            f"{metadata['p']} covariates. Each replication selected the smallest "
            "feasible tolerance from the prespecified grid using covariates only. "
            f"Selected tolerances ranged from {finite_tolerances.min():g} to "
            f"{finite_tolerances.max():g} (median {np.median(finite_tolerances):g}); "
            f"solver fallbacks: {eb_fallback_count}; mean ESS: {ess.mean():.1f}/"
            f"{metadata['n_cal']}; mean maximum moment imbalance: "
            f"{max_imbalance.mean():.4f}.",
        ])
    lines.extend([
        "",
        "| method | coverage | finite mean width | inf % | replications |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label, coverage, width, inf_rate, n_reps in rows:
        lines.append(
            f"| {label} | {format_number(coverage)} | {format_number(width)} | "
            f"{format_number(100 * inf_rate)} | {n_reps} |"
        )
    lines.append("")

    output_path = os.path.join(setting_dir, "RESULTS.md")
    with open(output_path, "w") as handle:
        handle.write("\n".join(lines))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
