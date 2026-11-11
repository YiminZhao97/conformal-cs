"""Plot Ridge coefficient recovery for the conditional-model-correct setting."""

import argparse
import os
import pickle
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib-cmc"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SETTING_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(SETTING_DIR, "res", "benchmark_results.npy")
DEFAULT_METADATA = os.path.join(SETTING_DIR, "data", "metadata.pkl")
DEFAULT_OUTPUT = os.path.join(SETTING_DIR, "res", "ridge_recovery_plot.png")


def load_recovery_data(results_path, metadata_path):
    """Load fitted Ridge parameters and their data-generating truth."""
    results = np.load(results_path, allow_pickle=True).item()
    with open(metadata_path, "rb") as handle:
        metadata = pickle.load(handle)

    fitted_coef = np.asarray(results["ridge_coef"], dtype=float)
    fitted_intercept = np.asarray(results["ridge_intercept"], dtype=float)
    true_coef = np.asarray(metadata["true_coef"], dtype=float)
    true_intercept = float(metadata["true_intercept"])

    if fitted_coef.ndim != 2 or fitted_coef.shape[1] != len(true_coef):
        raise ValueError(
            "Fitted coefficient shape does not match metadata: "
            f"{fitted_coef.shape} versus {true_coef.shape}"
        )
    if fitted_intercept.shape != (fitted_coef.shape[0],):
        raise ValueError(
            "Expected one fitted intercept per simulation, got "
            f"{fitted_intercept.shape}"
        )

    fitted = np.column_stack([fitted_intercept, fitted_coef])
    truth = np.concatenate([[true_intercept], true_coef])
    l2_error = np.linalg.norm(fitted - truth, axis=1)
    return fitted, truth, l2_error


def plot_ridge_recovery(fitted, truth, l2_error, output_path):
    """Create the reference-style six-panel coefficient recovery plot."""
    n_simulations, n_parameters = fitted.shape
    if n_parameters != 5:
        raise ValueError(f"Expected intercept plus four slopes, got {n_parameters}")

    parameter_names = ["Intercept", "Slope x1", "Slope x2", "Slope x3", "Slope x4"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    error_color = "#E07B54"
    coefficient_color = "#5B84B1"

    ax = axes[0]
    mean_error = np.mean(l2_error)
    ax.hist(l2_error, bins=30, color=error_color, alpha=0.75, edgecolor="white")
    ax.axvline(mean_error, color=error_color, linewidth=2.5,
               label=f"Mean = {mean_error:.3f}")
    ax.set_xlabel("L2 norm (fitted vs true)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count", fontsize=14, fontweight="bold")
    ax.set_title("Overall coefficient error", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.tick_params(labelsize=12)

    for index, (name, true_value) in enumerate(zip(parameter_names, truth)):
        ax = axes[index + 1]
        estimates = fitted[:, index]
        mean_estimate = np.mean(estimates)
        ax.hist(estimates, bins=30, color=coefficient_color, alpha=0.75,
                edgecolor="white")
        ax.axvline(true_value, color="black", linestyle="--", linewidth=2,
                   label=f"True = {true_value:g}")
        ax.axvline(mean_estimate, color=coefficient_color, linewidth=2.5,
                   label=f"Mean = {mean_estimate:.3f}")
        ax.set_xlabel("Fitted value", fontsize=14, fontweight="bold")
        ax.set_ylabel("Count", fontsize=14, fontweight="bold")
        ax.set_title(name, fontsize=15, fontweight="bold")
        ax.legend(fontsize=11)
        ax.tick_params(labelsize=12)

    fig.suptitle(
        f"Ridge Regression: Coefficient Recovery across {n_simulations} Simulations",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def print_summary(fitted, truth, l2_error):
    """Print the numerical recovery summary represented by the plot."""
    names = ["Intercept", "x1", "x2", "x3", "x4"]
    print(f"Mean L2 error: {np.mean(l2_error):.6f}")
    print(f"SD L2 error:   {np.std(l2_error):.6f}")
    print("Parameter recovery:")
    for name, true_value, estimates in zip(names, truth, fitted.T):
        mean_estimate = np.mean(estimates)
        print(
            f"  {name:9s} true={true_value:8.4f}  "
            f"mean={mean_estimate:8.4f}  bias={mean_estimate - true_value:+.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Plot Ridge coefficient recovery across simulation replications."
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    fitted, truth, l2_error = load_recovery_data(args.results, args.metadata)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    plot_ridge_recovery(fitted, truth, l2_error, args.output)
    print_summary(fitted, truth, l2_error)
    print(f"Saved Ridge recovery plot to: {args.output}")


if __name__ == "__main__":
    main()
