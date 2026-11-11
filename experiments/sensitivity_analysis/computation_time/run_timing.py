"""Time low-dimensional Setting 3 conformal methods on the same compute setup.

The runner reads pre-generated Setting 3 datasets, runs one requested method on
the first ``n_reps`` replications, and reports total wall time divided by
``n_reps``.  It keeps all timing outputs under this computation_time directory.
"""

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


import argparse
import csv
import importlib.util
import json
import math
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge


ROOT_DIR = str(_REPOSITORY_ROOT)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SETTING3_DIR = os.path.join(
    ROOT_DIR, "experiments", "low_dim", "setting3"
)
DEFAULT_DATA_DIR = os.path.join(SETTING3_DIR, "data")
DEFAULT_RESULT_DIR = os.path.join(THIS_DIR, "res")


from conformal_cs._legacy.DRP import SplitDRP_Solver
from conformal_cs._legacy.DRO_CP import dro_split_conformal_inference, dro_split_conformal_inference_ols
from conformal_cs._legacy.entropy_balancing import entropy_balanced_split_conformal_intervals
from conformal_cs._legacy.iso_DRL import (
    _dro_delta,
    _project_risk,
    _split_interval_and_risk_sets,
    split_conformal_intervals,
)
from conformal_cs._legacy.wcp import weighted_split_conformal_inference_logistic
from conformal_cs._legacy.wrcp import wrcp_intervals


METHODS = [
    "scp",
    "wcp",
    "drp",
    "cpcg",
    "dro_cp_ols",
    "dro_cp",
    "iso_drl",
    "wrcp",
    "entropy_balancing",
]

METHOD_LABELS = {
    "scp": "SCP",
    "wcp": "WCP",
    "drp": "DRP",
    "cpcg": "CPCG",
    "dro_cp_ols": "DRO-CP-OLS",
    "dro_cp": "DRO-CP",
    "iso_drl": "iso-DRL",
    "wrcp": "WRCP",
    "entropy_balancing": "Entropy Balancing",
}

# Selected Setting 3 radii from the main low-dimensional results table.
DRO_CP_RHO = 0.05
ISO_DRL_RHO = 0.05
WRCP_RHO = 0.005

PROP_TRAIN = 0.5
DRO_DIVERGENCE = "chi2"
DRO_OLS_DELTA = 0.2
ISO_F_DIV = "kl"
ISO_MODE = "density_ratio"
ISO_RISK_FRACTION = 0.5
EB_MOMENT = "both"
EB_K = 10
EB_BALANCE_TOL = 0.0


def load_datasets(data_dir: str, n_reps: int):
    with open(os.path.join(data_dir, "simulation_datasets.pkl"), "rb") as handle:
        datasets = pickle.load(handle)
    with open(os.path.join(data_dir, "metadata.pkl"), "rb") as handle:
        metadata = pickle.load(handle)
    return datasets[:n_reps], metadata


def _true_coef_info(dataset: Dict, p: int):
    if "true_coef" in dataset:
        return np.asarray(dataset["true_coef"]), float(dataset["true_intercept"])
    if p == 4:
        return np.array([27.4, 13.7, 13.7, 13.7]), 210.0
    return np.ones(p), 0.0


def _source_split(dataset: Dict, prop_train: float = PROP_TRAIN):
    seed = int(dataset["seed"])
    x = dataset["x"]
    y = dataset["y"]
    x_test = dataset["x00"]
    y_test = dataset["y00"]

    np.random.seed(seed)
    n_train = int(len(x) * prop_train)
    ind_train = np.random.choice(len(x), n_train, replace=False)
    x_train = x[ind_train]
    y_train = y[ind_train]
    ind_cal = np.array([i for i in range(len(x)) if i not in ind_train])
    x_cal = x[ind_cal]
    y_cal = y[ind_cal]

    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    true_coef, true_intercept = _true_coef_info(dataset, model.coef_.shape[0])
    ridge_l2 = np.linalg.norm(
        np.concatenate([[model.intercept_], model.coef_])
        - np.concatenate([[true_intercept], true_coef])
    )

    return {
        "seed": seed,
        "x": x,
        "y": y,
        "x_test": x_test,
        "y_test": y_test,
        "x_train": x_train,
        "y_train": y_train,
        "x_cal": x_cal,
        "y_cal": y_cal,
        "ind_train": ind_train,
        "ind_cal": ind_cal,
        "model": model,
        "ridge_l2_norm": ridge_l2,
    }


def _interval_metrics(lower, upper, y_test):
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    widths = upper - lower
    finite = np.isfinite(widths)
    finite_width_mean = float(np.mean(widths[finite])) if finite.any() else math.nan
    finite_width_median = float(np.median(widths[finite])) if finite.any() else math.nan
    return {
        "coverage": float(np.mean((lower <= y_test) & (y_test <= upper))),
        "median_width": float(np.median(widths)),
        "finite_width_mean": finite_width_mean,
        "finite_width_median": finite_width_median,
        "infinite_interval_pct": float(100.0 * np.mean(~finite)),
    }


def run_scp(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    model = split["model"]
    residuals = np.abs(split["y_cal"] - model.predict(split["x_cal"]))
    n_cal = len(residuals)
    q_level = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    q_hat = np.quantile(residuals, q_level)
    pred = model.predict(split["x_test"])
    metrics = _interval_metrics(pred - q_hat, pred + q_hat, split["y_test"])
    metrics["radius"] = ""
    return metrics


def run_wcp(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    lower, upper, _ = weighted_split_conformal_inference_logistic(
        split["model"],
        split["x_cal"],
        split["y_cal"],
        split["x_test"],
        alpha,
        clip_epsilon=0.01,
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = ""
    return metrics


def run_drp(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    seed = split["seed"]
    x = split["x"]
    y = split["y"]
    x_test = split["x_test"]
    y_test = split["y_test"]
    model = split["model"]
    ind_train = split["ind_train"]
    ind_cal = split["ind_cal"]

    x_all = np.vstack([x, x_test])
    t_all = np.concatenate([np.zeros(len(x)), np.ones(len(x_test))])

    np.random.seed(seed)
    n_train1 = int(len(x_test) * PROP_TRAIN)
    ind_train1 = np.random.choice(len(x_test), n_train1, replace=False)
    ind_train_global = np.concatenate([ind_train, len(x) + ind_train1])
    ind_val_global = np.array(
        [i for i in range(len(x_all)) if i not in ind_train_global]
    )
    x_val = x_all[ind_val_global]
    t_val = t_all[ind_val_global]

    r_train = np.abs(y[ind_train] - model.predict(x[ind_train]))
    r_cal = np.abs(y[ind_cal] - model.predict(x[ind_cal]))
    r_0 = np.zeros(len(x))
    r_0[ind_train] = r_train
    r_0[ind_cal] = r_cal

    solver = SplitDRP_Solver(alpha=alpha, random_state=seed)
    solver.fit_pi(x_all, t_all)
    solver.set_m_training(x, r_0)
    solver.set_validation(x_val, t_val, r_cal)

    sorted_r0 = np.sort(r_0)
    init_bracket = (sorted_r0[7], np.max(r_0) / 2)
    try:
        solution = solver.solve_rhat(init_bracket, tol=0.1)
        rhat = solution.rhat
        if not solution.converged or np.isnan(rhat):
            rhat = np.median(r_0)
    except Exception:
        rhat = np.median(r_0)

    pred = model.predict(x_test)
    metrics = _interval_metrics(pred - rhat, pred + rhat, y_test)
    metrics["radius"] = ""
    return metrics


def _load_latest_cpcg_module():
    from conformal_cs.benchmarks import run_cpcg_benchmark
    return run_cpcg_benchmark


def run_cpcg(dataset: Dict, alpha: float):
    mod = _load_latest_cpcg_module()
    result = mod.benchmark_single_dataset(
        dataset,
        alpha=alpha,
        prop_train=PROP_TRAIN,
        max_test_points=None,
        max_calib_points=None,
        fallback_on_error=False,
    )
    metrics = _interval_metrics(result["cpcg_lower"], result["cpcg_upper"], dataset["y00"])
    metrics["radius"] = ""
    metrics["fallback_used"] = bool(result.get("cpcg_fallback_used", False))
    return metrics


def run_dro_cp_ols(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    lower, upper, _ = dro_split_conformal_inference_ols(
        split["model"],
        split["x_cal"],
        split["y_cal"],
        split["x_test"],
        alpha=alpha,
        delta=DRO_OLS_DELTA,
        divergence=DRO_DIVERGENCE,
        random_state=split["seed"],
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = "adaptive_ols"
    return metrics


def run_dro_cp(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    lower, upper, _ = dro_split_conformal_inference(
        split["model"],
        split["x_cal"],
        split["y_cal"],
        split["x_test"],
        alpha=alpha,
        rho=DRO_CP_RHO,
        divergence=DRO_DIVERGENCE,
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = str(DRO_CP_RHO)
    return metrics


def run_iso_drl(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    x_interval, y_interval, x_risk, y_risk = _split_interval_and_risk_sets(
        split["x_cal"],
        split["y_cal"],
        risk_fraction=ISO_RISK_FRACTION,
        random_state=split["seed"],
    )
    risk_lower, risk_upper, _ = split_conformal_intervals(
        split["model"], x_interval, y_interval, x_risk, alpha=alpha
    )
    source_coverage = ((risk_lower <= y_risk) & (y_risk <= risk_upper)).astype(float)
    source_miscoverage = 1.0 - source_coverage
    projected_miscoverage = _project_risk(
        source_miscoverage,
        x_risk,
        split["x_cal"],
        split["x_test"],
        iso_mode=ISO_MODE,
        random_state=split["seed"],
        clip_epsilon=1e-6,
    )
    delta = _dro_delta(projected_miscoverage, rho=ISO_DRL_RHO, f_div=ISO_F_DIV)
    alpha_effective = max(alpha - delta, 0.0)
    if not np.isfinite(alpha_effective):
        alpha_effective = 0.0
    lower, upper, _ = split_conformal_intervals(
        split["model"], x_interval, y_interval, split["x_test"], alpha=alpha_effective
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = str(ISO_DRL_RHO)
    metrics["alpha_effective"] = float(alpha_effective)
    return metrics


def run_wrcp(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    lower, upper, _ = wrcp_intervals(
        split["model"],
        split["x_cal"],
        split["y_cal"],
        split["x_test"],
        alpha=alpha,
        rho=WRCP_RHO,
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = str(WRCP_RHO)
    return metrics


def run_entropy_balancing(dataset: Dict, alpha: float):
    split = _source_split(dataset)
    lower, upper, _, info = entropy_balanced_split_conformal_intervals(
        split["model"],
        split["x_cal"],
        split["y_cal"],
        split["x_test"],
        alpha=alpha,
        K=EB_K,
        moment=EB_MOMENT,
        balance_tol=EB_BALANCE_TOL,
        return_info=True,
    )
    metrics = _interval_metrics(lower, upper, split["y_test"])
    metrics["radius"] = ""
    metrics["fallback_used"] = bool(info["entropy_balance"].fallback_used)
    metrics["solver_status"] = str(info["entropy_balance"].status)
    return metrics


METHOD_FUNCTIONS = {
    "scp": run_scp,
    "wcp": run_wcp,
    "drp": run_drp,
    "cpcg": run_cpcg,
    "dro_cp_ols": run_dro_cp_ols,
    "dro_cp": run_dro_cp,
    "iso_drl": run_iso_drl,
    "wrcp": run_wrcp,
    "entropy_balancing": run_entropy_balancing,
}


def _worker(payload):
    method, alpha, items = payload
    fn = METHOD_FUNCTIONS[method]
    rows = []
    for trial_index, dataset in items:
        seed = int(dataset.get("seed", trial_index))
        start = time.perf_counter()
        status = "ok"
        error = ""
        metrics = {}
        try:
            metrics = fn(dataset, alpha)
        except Exception as exc:
            status = "error"
            error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        elapsed = time.perf_counter() - start
        row = {
            "trial_index": trial_index,
            "seed": seed,
            "method": method,
            "method_label": METHOD_LABELS[method],
            "status": status,
            "elapsed_seconds": elapsed,
            "error": error,
        }
        row.update(metrics)
        rows.append(row)
    return rows


def _chunk_items(items: Sequence[Tuple[int, Dict]], n_chunks: int):
    n_chunks = max(1, min(n_chunks, len(items)))
    chunks = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        chunks[i % n_chunks].append(item)
    return chunks


def _mean(rows: List[Dict], key: str):
    vals = [float(row[key]) for row in rows if row.get(key) not in ("", None)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def run_timing(method: str, datasets: Sequence[Dict], alpha: float, workers: int):
    items = list(enumerate(datasets, start=1))
    chunks = _chunk_items(items, workers)
    payloads = [(method, alpha, chunk) for chunk in chunks]
    start = time.perf_counter()
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            parts = list(pool.map(_worker, payloads))
    else:
        parts = [_worker(payloads[0])]
    total_wall = time.perf_counter() - start
    rows = [row for part in parts for row in part]
    rows.sort(key=lambda row: row["trial_index"])
    return rows, total_wall


def write_csv(path: str, rows: List[Dict]):
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "trial_index",
        "seed",
        "method",
        "method_label",
        "status",
        "elapsed_seconds",
        "coverage",
        "median_width",
        "finite_width_mean",
        "finite_width_median",
        "infinite_interval_pct",
        "radius",
        "fallback_used",
        "solver_status",
        "alpha_effective",
        "error",
    ]
    fieldnames = [f for f in preferred if f in fieldnames] + [
        f for f in fieldnames if f not in preferred
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_summary(method: str, rows: List[Dict], total_wall: float, n_reps: int, workers: int):
    ok_rows = [row for row in rows if row["status"] == "ok"]
    radii = sorted({str(row.get("radius", "")) for row in ok_rows if row.get("radius", "")})
    return {
        "method": method,
        "method_label": METHOD_LABELS[method],
        "n_reps_requested": n_reps,
        "n_reps_completed": len(ok_rows),
        "workers": workers,
        "total_wall_seconds": total_wall,
        "avg_wall_seconds_per_trial": total_wall / n_reps,
        "mean_worker_trial_seconds": _mean(rows, "elapsed_seconds"),
        "coverage_mean": _mean(ok_rows, "coverage"),
        "finite_width_mean": _mean(ok_rows, "finite_width_mean"),
        "infinite_interval_pct_mean": _mean(ok_rows, "infinite_interval_pct"),
        "radius": ",".join(radii),
        "all_status_ok": len(ok_rows) == n_reps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--result_dir", default=None)
    parser.add_argument("--n_reps", type=int, default=10)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
    )
    args = parser.parse_args()

    workers = max(1, int(args.workers))
    datasets, metadata = load_datasets(args.data_dir, args.n_reps)
    alpha = float(metadata["alpha"])
    result_dir = args.result_dir or os.path.join(DEFAULT_RESULT_DIR, args.method)
    os.makedirs(result_dir, exist_ok=True)

    print(f"Method: {args.method} ({METHOD_LABELS[args.method]})", flush=True)
    print(f"Data: {args.data_dir}", flush=True)
    print(f"Replications: {len(datasets)}", flush=True)
    print(f"Workers: {workers}", flush=True)
    print(f"Target coverage: {1 - alpha:.3f}", flush=True)

    rows, total_wall = run_timing(args.method, datasets, alpha, workers)
    summary = make_summary(args.method, rows, total_wall, len(datasets), workers)
    summary["data_dir"] = args.data_dir
    summary["alpha"] = alpha
    summary["compute_config"] = {
        "time_limit": "4-00:00:00",
        "cpus_per_task": 4,
        "mem": "120G",
    }

    write_csv(os.path.join(result_dir, "per_trial_times.csv"), rows)
    with open(os.path.join(result_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    write_csv(os.path.join(result_dir, "summary.csv"), [summary])

    print("\nTIMING SUMMARY")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["all_status_ok"]:
        print("\nAt least one trial failed. See per_trial_times.csv for details.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
