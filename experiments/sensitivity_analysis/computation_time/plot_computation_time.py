"""Plot the completed low-dimensional computation-time comparison."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_DIR = THIS_DIR / "res"
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULT_DIR / "computation_time_comparison"


def load_summaries(result_dir):
    rows = []
    for path in sorted(result_dir.glob("*/summary.json")):
        with path.open() as handle:
            row = json.load(handle)
        elapsed = float(row["avg_wall_seconds_per_trial"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid average wall time in {path}: {elapsed}")
        if not row.get("all_status_ok", False):
            raise ValueError(f"Timing results are incomplete or failed in {path}")
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No per-method summary.json files found under {result_dir}")
    return sorted(rows, key=lambda row: float(row["avg_wall_seconds_per_trial"]), reverse=True)


def method_label(row):
    label = row.get("method_label", row["method"])
    radius = row.get("radius", "")
    if radius not in ("", None, "adaptive_ols"):
        label += rf" ($\rho={float(radius):g}$)"
    return label


def duration_label(seconds):
    if seconds >= 3600:
        hours = int(seconds // 3600)
        minutes = int(round((seconds - 3600 * hours) / 60))
        if minutes == 60:
            hours += 1
            minutes = 0
        return f"{seconds:,.0f} s  ({hours} h {minutes:02d} min)"
    if seconds >= 60:
        return f"{seconds:,.1f} s  ({seconds / 60:.2f} min)"
    if seconds >= 1:
        return f"{seconds:,.2f} s"
    return f"{seconds:.3f} s"


def make_plot(rows, output_prefix, dpi):
    labels = [method_label(row) for row in rows]
    times = np.asarray([float(row["avg_wall_seconds_per_trial"]) for row in rows])
    y = np.arange(len(rows))

    cpcg_color = "#D55E00"
    other_color = "#2C7FB8"
    colors = [cpcg_color if row["method"] == "cpcg" else other_color for row in rows]

    x_min = min(times) / 1.7
    x_max = max(times) * 5.0
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.84, bottom=0.15)

    ax.hlines(y, x_min, times, color=colors, linewidth=2.4, alpha=0.72, zorder=2)
    ax.scatter(times, y, s=92, color=colors, edgecolor="white", linewidth=1.1, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.invert_yaxis()
    ax.set_yticks(y, labels=labels, fontsize=13.5)
    ax.tick_params(axis="y", length=0, pad=8)

    # Include a 5-hour reference so CPCG's 5.72-hour runtime is easy to read
    # correctly on the logarithmic axis.
    ticks = [0.01, 0.1, 1, 10, 60, 600, 3600, 18000, 36000]
    tick_labels = [
        "0.01 s",
        "0.1 s",
        "1 s",
        "10 s",
        "1 min",
        "10 min",
        "1 h",
        "5 h",
        "10 h",
    ]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    tick_text = ax.set_xticklabels(tick_labels, fontsize=12)
    # Keep the nearby 5 h and 10 h labels visually distinct.
    tick_text[-2].set_horizontalalignment("right")
    tick_text[-1].set_horizontalalignment("left")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", which="major", color="#D9D9D9", linewidth=0.9, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Average wall time per trial (logarithmic scale)",
        fontsize=14,
        labelpad=14,
    )

    for yi, elapsed, color in zip(y, times, colors):
        ax.annotate(
            duration_label(elapsed),
            xy=(elapsed, yi),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=11.5,
            color=color,
            fontweight="bold" if color == cpcg_color else "normal",
        )

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#777777")

    ax.set_title(
        "Computation Time Comparison",
        loc="center",
        fontsize=23,
        fontweight="bold",
        pad=34,
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    rows = load_summaries(args.result_dir)
    png_path, pdf_path = make_plot(rows, args.output_prefix, args.dpi)
    print(f"Plotted {len(rows)} methods")
    print(f"PNG ({args.dpi} DPI): {png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
