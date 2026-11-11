"""
Plot benchmark results for the DRP simulation.
Loads benchmark_results.npy from result_dir and saves comparison plots.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import os


# ==============================================================================
# HELPERS
# ==============================================================================

def _finite(arr):
    """Return only finite (non-NaN, non-Inf) values."""
    a = np.asarray(arr, dtype=float)
    return a[np.isfinite(a)]


def _safe_xlim(arr, margin_frac=0.1):
    """Compute (lo, hi) xlim from finite values; return None if none exist."""
    f = _finite(arr)
    if len(f) == 0:
        return None
    lo, hi = f.min(), f.max()
    margin = (hi - lo) * margin_frac
    return (lo - margin, hi + margin)


def _plot_hist(ax, data, bins, color, alpha, density):
    """Histogram of finite values only."""
    f = _finite(data)
    if len(f) > 0:
        ax.hist(f, bins=bins, color=color, alpha=alpha,
                density=density, edgecolor='white')


def _rho_label(rho):
    """Compact, key-compatible rho label."""
    return f'{float(rho):g}'


def _rho_key(prefix, rho, suffix):
    return f'{prefix}_rho{_rho_label(rho)}_{suffix}'


def _available_rho_rows(results, prefix):
    """Return available radius rows as (rho, coverage_key, widths_key)."""
    rows = []
    for key in sorted(results):
        if not (key.startswith(f'{prefix}_rho') and key.endswith('_coverage')):
            continue
        if '_projected_risk_' in key or '_source_risk_' in key:
            continue
        base = key[:-len('_coverage')]
        rho = float(base.split('rho', 1)[1])
        widths_key = f'{base}_widths_all'
        if widths_key in results:
            rows.append((rho, key, widths_key))
    return rows


def _select_rho(results, prefix, alpha, requested_rho=None):
    """Select requested rho or the radius with mean coverage closest to target."""
    rows = _available_rho_rows(results, prefix)
    if not rows:
        available = [k for k in results if k.endswith('_coverage')]
        raise KeyError(f'No {prefix} radius coverage keys found. Available: {available}')

    if requested_rho is not None:
        rho = float(requested_rho)
        key_cov = _rho_key(prefix, rho, 'coverage')
        key_w = _rho_key(prefix, rho, 'widths_all')
        if key_cov not in results or key_w not in results:
            available = [r[1] for r in rows]
            raise KeyError(
                f"{prefix} rho={_rho_label(rho)} not found. Available: {available}"
            )
        return rho, key_cov, key_w

    target = 1.0 - alpha
    best = min(
        rows,
        key=lambda row: (
            abs(float(np.nanmean(np.asarray(results[row[1]], dtype=float))) - target),
            float(np.nanmean(_finite(results[row[2]]))),
        ),
    )
    return best


# ==============================================================================
# PLOTTING
# ==============================================================================

def plot_results(results, alpha=0.1, save_path='synthetic_comparison_plot.png',
                 drocp_results=None, cpcg_results=None, cpcg_cv_results=None,
                 drocp_rho=None,
                 wrcp_results=None, wrcp_rho=None,
                 iso_drl_results=None, iso_drl_rho=None,
                 entropy_balancing_results=None):
    """
    Landscape 2 x n_methods comparison plot.

    Row 0 = coverage histograms, Row 1 = width histograms. Each column is
    one method (DRP / WCP / SCP / CPCG, plus optional CPCG-CV and robust-method
    columns if their result dicts are supplied). Method name
    is the column title above the coverage panel.

    Non-finite widths are dropped from the histogram and from the mean
    line; per-method inf rate is annotated as "inf rate: X.X%" at the
    top-left of the width panel when non-zero.
    """
    drp_cov        = np.array(results['drp_coverage'])
    wcp_cov        = np.array(results['wcp_coverage'])
    scp_cov        = np.array(results['scp_coverage'])
    cpcg_source = cpcg_results if cpcg_results is not None else results
    cpcg_cov       = np.array(cpcg_source['cpcg_coverage'])
    drp_widths_all  = np.array(results['drp_widths_all'])
    wcp_widths_all  = np.array(results['wcp_widths_all'])
    scp_widths_all  = np.array(results['scp_widths_all'])
    cpcg_widths_all = np.array(cpcg_source['cpcg_widths_all'])

    width_arrays = [('drp_widths',  drp_widths_all),
                    ('wcp_widths',  wcp_widths_all),
                    ('scp_widths',  scp_widths_all),
                    ('cpcg_widths', cpcg_widths_all)]

    colors = {'DRP': '#FF6B6B', 'WCP': '#4D4D4D', 'SCP': '#95E1D3',
              'CPCG': '#4ECDC4', 'CPCG_CV': '#2A9D8F', 'DROCP': '#F5A623',
              'WRCP': '#8E44AD', 'ISO_DRL': '#3366CC', 'EB': '#D95F02'}

    method_info = [
        ('Full DRP', drp_cov,   drp_widths_all,   'DRP'),
        ('WCP',      wcp_cov,   wcp_widths_all,   'WCP'),
        ('SCP',      scp_cov,   scp_widths_all,   'SCP'),
        ('CPCG',     cpcg_cov,  cpcg_widths_all,  'CPCG'),
    ]

    if cpcg_cv_results is not None:
        cv_cov = np.array(cpcg_cv_results['cpcg_coverage'])
        cv_w   = np.array(cpcg_cv_results['cpcg_widths_all'])
        method_info.append(('CPCG-CV', cv_cov, cv_w, 'CPCG_CV'))
        width_arrays.append(('cpcg_cv_widths', cv_w))

    if drocp_results is not None:
        rho, key_cov, key_w = _select_rho(
            drocp_results, 'drocp', alpha, requested_rho=drocp_rho
        )
        drocp_cov = np.array(drocp_results[key_cov])
        drocp_w = np.array(drocp_results[key_w])
        method_info.append((f'DRO-CP (rho={_rho_label(rho)})', drocp_cov, drocp_w, 'DROCP'))
        width_arrays.append(('drocp_widths', drocp_w))
        print(f"Selected DRO-CP rho={_rho_label(rho)} for plot")

    if wrcp_results is not None:
        rho, key_cov, key_w = _select_rho(
            wrcp_results, 'wrcp', alpha, requested_rho=wrcp_rho
        )
        wrcp_cov = np.array(wrcp_results[key_cov])
        wrcp_w   = np.array(wrcp_results[key_w])
        method_info.append((f'WRCP (rho={_rho_label(rho)})', wrcp_cov, wrcp_w, 'WRCP'))
        width_arrays.append(('wrcp_widths', wrcp_w))
        print(f"Selected WRCP rho={_rho_label(rho)} for plot")

    if iso_drl_results is not None:
        rho, key_cov, key_w = _select_rho(
            iso_drl_results, 'iso_drl', alpha, requested_rho=iso_drl_rho
        )
        iso_cov = np.array(iso_drl_results[key_cov])
        iso_w   = np.array(iso_drl_results[key_w])
        method_info.append((f'iso-DRL (rho={_rho_label(rho)})', iso_cov, iso_w, 'ISO_DRL'))
        width_arrays.append(('iso_drl_widths', iso_w))
        print(f"Selected iso-DRL rho={_rho_label(rho)} for plot")

    if entropy_balancing_results is not None:
        moment = entropy_balancing_results.get('moment', 'both')
        key = entropy_balancing_results.get(
            'method_key', f'entropy_balancing_{moment}'
        )
        key_cov = f'{key}_coverage'
        key_w = f'{key}_widths_all'
        if key_cov not in entropy_balancing_results:
            available = [k for k in entropy_balancing_results if k.endswith('_coverage')]
            raise KeyError(
                f"Entropy balancing moment={moment} not found. Available: {available}"
            )
        eb_cov = np.array(entropy_balancing_results[key_cov])
        eb_w = np.array(entropy_balancing_results[key_w])
        label = entropy_balancing_results.get(
            'method_label', f'Entropy Balancing ({moment})'
        )
        method_info.append((label, eb_cov, eb_w, 'EB'))
        width_arrays.append(('entropy_balancing_widths', eb_w))

    for name, arr in width_arrays:
        n_bad = np.sum(~np.isfinite(arr))
        if n_bad > 0:
            warnings.warn(f"{name}: {n_bad} non-finite values dropped from plot")

    # Shared axis limits computed from finite values only
    cov_xlim = _safe_xlim(np.concatenate([cov for _, cov, _, _ in method_info]))
    width_xlim = _safe_xlim(np.concatenate([w for _, _, w, _ in method_info]))

    n_methods = len(method_info)
    fig, axes = plt.subplots(2, n_methods, figsize=(5 * n_methods, 10),
                             squeeze=False)

    for col_idx, (label, cov, widths, ckey) in enumerate(method_info):
        color     = colors[ckey]
        is_first  = (col_idx == 0)

        # --- Coverage (top row) ---
        ax = axes[0, col_idx]
        _plot_hist(ax, cov, bins=30, color=color, alpha=0.6, density=False)
        ax.axvline(x=1 - alpha, color='black', linestyle='--', linewidth=2)
        finite_cov = _finite(cov)
        if len(finite_cov) > 0:
            ax.axvline(x=finite_cov.mean(), color=color, linewidth=3)
        ax.set_title(label, fontsize=20, fontweight='bold')
        if is_first:
            ax.set_ylabel('Count', fontsize=20, fontweight='bold')
        if cov_xlim is not None:
            ax.set_xlim(cov_xlim)
        ax.set_xlabel('Coverage', fontsize=18, fontweight='bold')
        ax.tick_params(labelsize=14)

        # --- Width (bottom row) ---
        ax = axes[1, col_idx]
        _plot_hist(ax, widths, bins=40, color=color, alpha=0.6, density=True)
        finite_w = _finite(widths)
        if len(finite_w) > 0:
            ax.axvline(x=finite_w.mean(), color=color, linewidth=3)
        if width_xlim is not None:
            ax.set_xlim(width_xlim)
        if is_first:
            ax.set_ylabel('Density', fontsize=20, fontweight='bold')
        ax.set_xlabel('Width', fontsize=18, fontweight='bold')
        ax.tick_params(labelsize=14)

        w_arr = np.asarray(widths, dtype=float)
        if len(w_arr) > 0:
            inf_rate = np.sum(~np.isfinite(w_arr)) / len(w_arr)
            if inf_rate > 0:
                ax.text(0.05, 0.95, f"inf rate: {inf_rate:.4%}",
                        transform=ax.transAxes,
                        fontsize=14, fontweight='bold',
                        va='top', ha='left')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"\n✓ Plot saved to: {save_path}")
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot DRP simulation benchmark results.')
    parser.add_argument('--result_dir', type=str, required=True,
                        help='Directory containing benchmark_results.npy')
    parser.add_argument('--drocp_rho', type=float, default=None,
                        help='Which DRO-CP rho to plot (default: auto-select closest mean coverage to target)')
    parser.add_argument('--wrcp_rho', type=float, default=None,
                        help='Which WRCP rho to plot (default: auto-select closest mean coverage to target)')
    parser.add_argument('--iso_drl_rho', type=float, default=None,
                        help='Which iso-DRL rho to plot (default: auto-select closest mean coverage to target)')
    args = parser.parse_args()

    results_path = os.path.join(args.result_dir, 'benchmark_results.npy')
    if not os.path.exists(results_path):
        print(f"ERROR: Results not found at {results_path}")
        print("Please run run_benchmark.py first.")
        raise SystemExit(1)

    print(f"Loading results from {results_path} ...")
    results = np.load(results_path, allow_pickle=True).item()

    drocp_path = os.path.join(args.result_dir, 'dro_cp_benchmark_results.npy')
    drocp_results = None
    if os.path.exists(drocp_path):
        print(f"Loading DRO-CP results from {drocp_path} ...")
        drocp_results = np.load(drocp_path, allow_pickle=True).item()
    else:
        print(f"(No DRO-CP results found at {drocp_path}; skipping that column.)")

    cpcg_path = os.path.join(args.result_dir, 'cpcg_benchmark_results.npy')
    cpcg_results = None
    if os.path.exists(cpcg_path):
        print(f"Loading dedicated CPCG results from {cpcg_path} ...")
        cpcg_results = np.load(cpcg_path, allow_pickle=True).item()
    elif 'cpcg_coverage' in results:
        print("(No dedicated CPCG results found; using legacy benchmark CPCG.)")
    else:
        raise FileNotFoundError(
            "benchmark_results.npy excludes legacy CPCG and no dedicated "
            f"result exists at {cpcg_path}"
        )

    cpcg_cv_path = os.path.join(args.result_dir, 'cpcg_cv_benchmark_results.npy')
    cpcg_cv_results = None
    if os.path.exists(cpcg_cv_path):
        print(f"Loading CPCG-CV results from {cpcg_cv_path} ...")
        cpcg_cv_results = np.load(cpcg_cv_path, allow_pickle=True).item()
    else:
        print(f"(No CPCG-CV results found at {cpcg_cv_path}; skipping that column.)")

    wrcp_path = os.path.join(args.result_dir, 'wrcp_benchmark_results.npy')
    wrcp_results = None
    if os.path.exists(wrcp_path):
        print(f"Loading WRCP results from {wrcp_path} ...")
        wrcp_results = np.load(wrcp_path, allow_pickle=True).item()
    else:
        print(f"(No WRCP results found at {wrcp_path}; skipping that column.)")

    iso_drl_path = os.path.join(args.result_dir, 'iso_drl_benchmark_results.npy')
    iso_drl_results = None
    if os.path.exists(iso_drl_path):
        print(f"Loading iso-DRL results from {iso_drl_path} ...")
        iso_drl_results = np.load(iso_drl_path, allow_pickle=True).item()
    else:
        print(f"(No iso-DRL results found at {iso_drl_path}; skipping that column.)")

    eb_grid_path = os.path.join(
        args.result_dir, 'entropy_balancing_tolerance_grid_results.npy'
    )
    eb_path = os.path.join(args.result_dir, 'entropy_balancing_benchmark_results.npy')
    eb_oracle_path = os.path.join(
        args.result_dir, 'entropy_balancing_oracle_benchmark_results.npy'
    )
    entropy_balancing_results = None
    if os.path.exists(eb_grid_path):
        print(f"Loading entropy balancing tolerance-grid results from {eb_grid_path} ...")
        entropy_balancing_results = np.load(
            eb_grid_path, allow_pickle=True
        ).item()
    elif os.path.exists(eb_path):
        print(f"Loading entropy balancing results from {eb_path} ...")
        entropy_balancing_results = np.load(eb_path, allow_pickle=True).item()
    elif os.path.exists(eb_oracle_path):
        print(f"Loading oracle entropy balancing results from {eb_oracle_path} ...")
        entropy_balancing_results = np.load(
            eb_oracle_path, allow_pickle=True
        ).item()
    else:
        print(
            f"(No entropy balancing results found at {eb_path} or "
            f"{eb_oracle_path}; skipping that column.)"
        )

    alpha = results.get('alpha', 0.1)

    plot_path = os.path.join(args.result_dir, 'synthetic_comparison_plot.png')
    plot_results(results, alpha=alpha, save_path=plot_path,
                 drocp_results=drocp_results,
                 drocp_rho=args.drocp_rho,
                 cpcg_results=cpcg_results,
                 cpcg_cv_results=cpcg_cv_results,
                 wrcp_results=wrcp_results,
                 wrcp_rho=args.wrcp_rho,
                 iso_drl_results=iso_drl_results,
                 iso_drl_rho=args.iso_drl_rho,
                 entropy_balancing_results=entropy_balancing_results)
