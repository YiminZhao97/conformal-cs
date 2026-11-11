"""Validate completed Communities and Crime runs and write RESULTS.md."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import pickle

import numpy as np


SHIFT_SLUGS = (
    "racepctblack",
    "racepctwhite",
    "racepcthisp",
    "racepctasian",
)


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_result(result_dir: Path, filename: str):
    path = result_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return np.load(path, allow_pickle=True).item()


def _row(label: str, result: dict, prefix: str) -> tuple:
    coverage = np.asarray(result[f"{prefix}_coverage"], dtype=float)
    widths = np.asarray(result[f"{prefix}_widths_all"], dtype=float)
    finite_widths = widths[np.isfinite(widths)]
    return (
        label,
        float(np.mean(coverage)),
        float(np.std(coverage)),
        float(np.mean(finite_widths)) if finite_widths.size else np.nan,
        float(np.mean(~np.isfinite(widths))) if widths.size else np.nan,
        len(coverage),
    )


def _radius_prefixes(result: dict, family: str) -> list[tuple[float, str]]:
    prefixes = []
    for key in result:
        if not key.startswith(f"{family}_rho") or not key.endswith("_coverage"):
            continue
        if "_projected_risk_" in key or "_source_risk_" in key:
            continue
        prefix = key[: -len("_coverage")]
        if f"{prefix}_widths_all" not in result:
            continue
        prefixes.append((float(prefix.split("rho", 1)[1]), prefix))
    return sorted(prefixes)


def _fmt(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:.4f}"


def _rows_for_shift(result_dir: Path) -> tuple[list[tuple], int, int, dict]:
    core = _load_result(result_dir, "benchmark_results.npy")
    cpcg = _load_result(result_dir, "cpcg_benchmark_results.npy")
    dro = _load_result(result_dir, "dro_cp_benchmark_results.npy")
    iso = _load_result(result_dir, "iso_drl_benchmark_results.npy")
    wrcp = _load_result(result_dir, "wrcp_benchmark_results.npy")
    eb_grid_path = result_dir / "entropy_balancing_tolerance_grid_results.npy"
    if eb_grid_path.exists():
        eb = np.load(eb_grid_path, allow_pickle=True).item()
        eb_prefix = eb.get("method_key")
        if eb_prefix is None:
            raise ValueError(f"No selected entropy-balancing tolerance in {eb_grid_path}")
        selected_tolerance = float(eb["selected_balance_tol"])
        eb_label = f"Entropy balancing (tol={selected_tolerance:g})"
    else:
        eb = _load_result(result_dir, "entropy_balancing_benchmark_results.npy")
        eb_prefix = "entropy_balancing_both"
        selected_tolerance = None
        eb_label = "Entropy balancing"

    rows = [
        _row("DRP", core, "drp"),
        _row("WCP", core, "wcp"),
        _row("SCP", core, "scp"),
        _row("CPCG (RKHS)", cpcg, "cpcg"),
        _row(eb_label, eb, eb_prefix),
    ]
    for rho, prefix in _radius_prefixes(dro, "drocp"):
        rows.append(_row(f"DRO-CP (rho={rho:g})", dro, prefix))
    for prefix, label in (
        ("drocp_ols", "DRO-CP (OLS radius)"),
        ("drocp_svm", "DRO-CP (SVM radius)"),
    ):
        if f"{prefix}_coverage" in dro:
            rows.append(_row(label, dro, prefix))
    for rho, prefix in _radius_prefixes(iso, "iso_drl"):
        rows.append(_row(f"iso-DRL (rho={rho:g})", iso, prefix))
    for rho, prefix in _radius_prefixes(wrcp, "wrcp"):
        rows.append(_row(f"WRCP (rho={rho:g})", wrcp, prefix))

    cpcg_fallbacks = int(np.sum(cpcg.get("cpcg_fallback_used", [])))
    eb_fallbacks = int(
        np.sum(eb.get(f"{eb_prefix}_fallback_used", []))
    )
    eb_info = {
        "selected_tolerance": selected_tolerance,
        "mean_ess": float(np.mean(eb.get(f"{eb_prefix}_effective_sample_size", [np.nan]))),
        "mean_max_weight": float(np.mean(eb.get(f"{eb_prefix}_max_weight", [np.nan]))),
        "mean_max_imbalance": float(
            np.mean(eb.get(f"{eb_prefix}_max_moment_imbalance", [np.nan]))
        ),
    }
    return rows, cpcg_fallbacks, eb_fallbacks, eb_info


def summarize(experiment_dir: Path) -> Path:
    sections = [
        "# Communities and Crime Benchmark Results",
        "",
        f"Updated {datetime.now().astimezone().isoformat(timespec='seconds')}. "
        "Nominal coverage is 90%.",
        "",
        "Coverage is averaged over the target communities within each split and "
        "then across 1,000 source train/calibration splits. Width is averaged over "
        "all finite target intervals. `inf %` is the percentage of target intervals "
        "with non-finite width. Intervals are not truncated to `[0,1]`.",
        "",
    ]

    for slug in SHIFT_SLUGS:
        metadata = _load_pickle(experiment_dir / "data" / slug / "metadata.pkl")
        rows, cpcg_fallbacks, eb_fallbacks, eb_info = _rows_for_shift(
            experiment_dir / "res" / slug
        )
        expected = int(metadata["n_simulations"])
        incomplete = [f"{label}={n}" for label, *_, n in rows if n != expected]
        if incomplete:
            raise ValueError(
                f"{slug}: expected {expected} replications; found "
                + ", ".join(incomplete)
            )

        eb_description = f"Entropy-balancing fallbacks: `{eb_fallbacks}`."
        if eb_info["selected_tolerance"] is not None:
            n_calibration = metadata["n_source"] - int(
                metadata["n_source"] * metadata["prop_train"]
            )
            eb_description = (
                "Entropy balancing selected the first grid tolerance with zero "
                f"fallbacks: `{eb_info['selected_tolerance']:g}`; mean ESS "
                f"`{eb_info['mean_ess']:.1f}/{n_calibration}`; mean maximum "
                f"moment imbalance `{eb_info['mean_max_imbalance']:.4f}`."
            )

        sections.extend(
            [
                f"## `{metadata['shift_feature']}` shift",
                "",
                f"Median `{metadata['shift_median']:g}`; source "
                f"`{metadata['n_source']}` rows; target `{metadata['n_target']}` "
                f"rows. CPCG fallbacks: `{cpcg_fallbacks}`. {eb_description}",
                "",
                "| Method | Coverage | Coverage SD | Finite mean width | inf % | Replications |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, coverage, coverage_sd, width, inf_rate, n_reps in rows:
            sections.append(
                f"| {label} | {_fmt(coverage)} | {_fmt(coverage_sd)} | "
                f"{_fmt(width)} | {_fmt(100 * inf_rate)} | {n_reps} |"
            )
        sections.append("")

    output_path = experiment_dir / "RESULTS.md"
    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {output_path}")
    return output_path


def main() -> None:
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    summarize(args.experiment_dir.resolve())


if __name__ == "__main__":
    main()
