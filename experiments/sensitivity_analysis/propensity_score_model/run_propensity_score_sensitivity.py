"""Propensity-score-model sensitivity analysis for low-dimensional Setting 3.

All outputs are written under this directory by default.  The runner reuses the
generated Setting 3 data and previous Setting 3 result arrays, but it does not
import any of the Kang-Schafer experiment runners.
"""

from __future__ import annotations

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


import argparse
import csv
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = str(_REPOSITORY_ROOT)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SETTING3_DIR = os.path.join(ROOT_DIR, "experiments", "low_dim", "setting3")
DEFAULT_DATA_DIR = os.path.join(SETTING3_DIR, "data")
DEFAULT_SOURCE_RESULT_DIR = os.path.join(SETTING3_DIR, "res")
DEFAULT_RESULT_DIR = os.path.join(THIS_DIR, "res")


from conformal_cs._legacy.DRP import SplitDRP_Solver  # noqa: E402
from conformal_cs._legacy.iso_DRL import (  # noqa: E402
    _dro_delta,
    _split_interval_and_risk_sets,
    split_conformal_intervals,
)
from conformal_cs._legacy.wrcp import invg_kl  # noqa: E402


PROP_TRAIN = 0.5
DEFAULT_RHOS = [0.005, 0.01, 0.015, 0.02, 0.025, 0.05]
F_DIV = "kl"
ISO_MODE = "density_ratio"
RISK_FRACTION = 0.5

CORE_FILENAME = "benchmark_results.npy"
WRCP_FILENAME = "wrcp_benchmark_results.npy"
ISO_FILENAME = "iso_drl_benchmark_results.npy"
SUMMARY_FILENAME = "summary.csv"


def make_logistic_classifier(random_state: Optional[int] = None):
    return LogisticRegression(
        solver="liblinear",
        max_iter=2000,
        random_state=random_state,
    )


def make_random_forest_classifier(random_state: Optional[int] = None, n_jobs: int = 1):
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=10,
        max_features="sqrt",
        random_state=random_state,
        n_jobs=n_jobs,
    )


def make_drp_superlearner(random_state: int = 0, n_jobs: int = 1):
    """Default DRP nuisance learner, with local n_jobs control."""
    base_learners = [
        (
            "lr",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000)),
                ]
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                random_state=random_state,
                n_jobs=n_jobs,
            ),
        ),
        ("gb", GradientBoostingClassifier(random_state=random_state)),
    ]
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=2000),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=n_jobs,
    )


def load_data(data_dir: str, n_reps: Optional[int] = None):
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
        metadata = dict(metadata)
        metadata["n_simulations"] = len(datasets)
    return datasets, metadata


def _is_per_rep_key(key: str) -> bool:
    per_rep_suffixes = (
        "_coverage",
        "_width",
        "_delta",
        "_alpha_effective",
        "_source_risk_coverage",
        "_projected_risk_coverage",
        "_fallback_used",
        "_solver_status",
    )
    return key in {"ridge_coef", "ridge_intercept", "ridge_l2_norm"} or key.endswith(per_rep_suffixes)


def slice_previous_results(results: Dict, datasets: Sequence[Dict]):
    """Slice prior result arrays to match --n_reps smoke runs."""
    n_reps = len(datasets)
    n_widths = sum(len(dataset["x00"]) for dataset in datasets)
    out = {}
    for key, value in results.items():
        if key.endswith("_widths_all") and hasattr(value, "__len__"):
            out[key] = list(value[:n_widths])
        elif _is_per_rep_key(key) and hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            out[key] = list(value[:n_reps])
        else:
            out[key] = value
    return out


def load_previous_results(source_result_dir: str, filename: str, datasets: Sequence[Dict]):
    path = os.path.join(source_result_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing previous result file: {path}")
    return slice_previous_results(np.load(path, allow_pickle=True).item(), datasets)


def load_rho_grid(source_result_dir: str) -> List[float]:
    for filename in (WRCP_FILENAME, ISO_FILENAME):
        path = os.path.join(source_result_dir, filename)
        if os.path.exists(path):
            results = np.load(path, allow_pickle=True).item()
            if "fixed_rhos" in results:
                return [float(rho) for rho in results["fixed_rhos"]]
    return list(DEFAULT_RHOS)


def split_dataset(dataset: Dict, prop_train: float = PROP_TRAIN):
    seed = dataset["seed"]
    x = np.asarray(dataset["x"])
    y = np.asarray(dataset["y"])
    x00 = np.asarray(dataset["x00"])
    y00 = np.asarray(dataset["y00"])

    rng = np.random.RandomState(seed)

    n_train0 = int(len(x) * prop_train)
    ind_train0 = rng.choice(len(x), n_train0, replace=False)
    train0_mask = np.zeros(len(x), dtype=bool)
    train0_mask[ind_train0] = True
    ind_val0 = np.flatnonzero(~train0_mask)

    n_train1 = int(len(x00) * prop_train)
    ind_train1 = rng.choice(len(x00), n_train1, replace=False)
    train1_mask = np.zeros(len(x00), dtype=bool)
    train1_mask[ind_train1] = True
    ind_val1 = np.flatnonzero(~train1_mask)

    x_all = np.vstack([x, x00])
    t_all = np.concatenate([np.zeros(len(x), dtype=int), np.ones(len(x00), dtype=int)])
    ind_val_global = np.concatenate([ind_val0, len(x) + ind_val1])

    return {
        "seed": seed,
        "x": x,
        "y": y,
        "x00": x00,
        "y00": y00,
        "x_all": x_all,
        "t_all": t_all,
        "x_train0": x[ind_train0],
        "y_train0": y[ind_train0],
        "x_val0": x[ind_val0],
        "y_val0": y[ind_val0],
        "x_val": x_all[ind_val_global],
        "t_val": t_all[ind_val_global],
    }


def fit_outcome(split: Dict):
    model = Ridge(alpha=1.0)
    model.fit(split["x_train0"], split["y_train0"])
    return model


def ridge_l2_norm(dataset: Dict, ridge: Ridge):
    p = ridge.coef_.shape[0]
    if "true_coef" in dataset:
        true_coef = np.asarray(dataset["true_coef"])
        true_intercept = float(dataset["true_intercept"])
    elif p == 4:
        true_coef = np.ones(p)
        true_intercept = 0.0
    else:
        true_coef = np.ones(p)
        true_intercept = 0.0
    return float(
        np.linalg.norm(
            np.concatenate([[ridge.intercept_], ridge.coef_])
            - np.concatenate([[true_intercept], true_coef])
        )
    )


def scp_fallback(model, x_val, y_val, x_test, alpha: float):
    scores = np.abs(y_val - model.predict(x_val))
    q_level = min(np.ceil((len(scores) + 1) * (1.0 - alpha)) / len(scores), 1.0)
    q = np.quantile(scores, q_level)
    pred = model.predict(x_test)
    return pred - q, pred + q


def fit_domain_classifier(x_source, x_target, model_name: str, random_state: int, n_jobs: int = 1):
    x_source = np.asarray(x_source, dtype=float)
    x_target = np.asarray(x_target, dtype=float)
    x = np.vstack([x_source, x_target])
    t = np.concatenate([np.zeros(len(x_source), dtype=int), np.ones(len(x_target), dtype=int)])
    if model_name == "logistic":
        clf = make_logistic_classifier(random_state)
    elif model_name == "random_forest":
        clf = make_random_forest_classifier(random_state, n_jobs=n_jobs)
    else:
        raise ValueError("model_name must be one of {'logistic', 'random_forest'}.")
    clf.fit(x, t)
    return clf


def classifier_odds(clf, x, clip_epsilon: float = 0.01):
    probs = clf.predict_proba(np.asarray(x, dtype=float))[:, 1]
    probs = np.clip(probs, clip_epsilon, 1.0 - clip_epsilon)
    return probs / (1.0 - probs)


def weighted_intervals_from_weights(
    model,
    x_cal,
    y_cal,
    x_test,
    beta: float,
    w_cal,
    w_test,
):
    scores = np.abs(y_cal - model.predict(x_cal))
    pred = model.predict(x_test)

    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_cum_weights = np.cumsum(np.asarray(w_cal, dtype=float)[order])
    cal_weight_sum = sorted_cum_weights[-1]

    thresholds = beta * (cal_weight_sum + np.asarray(w_test, dtype=float))
    idx = np.searchsorted(sorted_cum_weights, thresholds, side="left")

    q = np.empty(len(x_test), dtype=float)
    finite = idx < len(sorted_scores)
    q[finite] = sorted_scores[idx[finite]]
    q[~finite] = np.inf

    lower = pred - q
    upper = pred + q
    return lower, upper, upper - lower


def wcp_intervals(model, x_cal, y_cal, x_test, alpha: float, propensity_model: str, random_state: int):
    clf = fit_domain_classifier(x_cal, x_test, propensity_model, random_state=random_state, n_jobs=1)
    w_cal = classifier_odds(clf, x_cal, clip_epsilon=0.01)
    w_test = classifier_odds(clf, x_test, clip_epsilon=0.01)
    return weighted_intervals_from_weights(model, x_cal, y_cal, x_test, 1.0 - alpha, w_cal, w_test)


def wrcp_intervals_local(
    model,
    x_cal,
    y_cal,
    x_test,
    alpha: float,
    rho: float,
    propensity_model: str,
    random_state: int,
):
    clf = fit_domain_classifier(x_cal, x_test, propensity_model, random_state=random_state, n_jobs=1)
    p0 = len(x_cal)
    p1 = len(x_test)
    prior_correction = p0 / max(p1, 1)

    w_cal = prior_correction * classifier_odds(clf, x_cal, clip_epsilon=1e-10)
    w_test = prior_correction * classifier_odds(clf, x_test, clip_epsilon=1e-10)
    beta_star = invg_kl(1.0 - alpha, rho)
    return weighted_intervals_from_weights(model, x_cal, y_cal, x_test, beta_star, w_cal, w_test)


def project_risk_local(
    r,
    x_risk,
    x_density_source,
    x_test,
    iso_mode: str,
    propensity_model: str,
    random_state: int,
    clip_epsilon: float = 1e-6,
):
    r = np.asarray(r, dtype=float)
    if iso_mode == "none":
        return r
    if iso_mode != "density_ratio":
        raise ValueError("This sensitivity runner supports iso_mode='density_ratio' or 'none'.")

    clf = fit_domain_classifier(
        x_density_source,
        x_test,
        propensity_model,
        random_state=random_state,
        n_jobs=1,
    )
    odds = classifier_odds(clf, x_risk, clip_epsilon=clip_epsilon)
    prior_correction = len(x_density_source) / max(len(x_test), 1)
    log_ratio = np.log(np.maximum(prior_correction * odds, clip_epsilon))
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(log_ratio, r)
    return np.clip(iso.predict(log_ratio), 0.0, 1.0)


def run_drp_logistic_single(dataset: Dict, alpha: float, prop_train: float):
    split = split_dataset(dataset, prop_train)
    ridge = fit_outcome(split)

    r_train0 = np.abs(split["y_train0"] - ridge.predict(split["x_train0"]))
    r_val = np.abs(split["y_val0"] - ridge.predict(split["x_val0"]))
    r0_all = np.abs(split["y"] - ridge.predict(split["x"]))

    sl_pi = make_logistic_classifier(split["seed"])
    sl_m = make_drp_superlearner(split["seed"], n_jobs=1)
    solver = SplitDRP_Solver(alpha=alpha, sl_pi=sl_pi, sl_m=sl_m, random_state=split["seed"])
    solver.fit_pi(split["x_all"], split["t_all"])
    solver.set_m_training(split["x"], r0_all)
    solver.set_validation(split["x_val"], split["t_val"], r_val)

    sorted_r0 = np.sort(np.concatenate([r_train0, r_val]))
    init_bracket = (sorted_r0[min(7, len(sorted_r0) - 1)], np.max(sorted_r0) / 2.0)
    try:
        solution = solver.solve_rhat(init_bracket, tol=0.1)
        rhat = solution.rhat
        if not solution.converged or not np.isfinite(rhat):
            rhat = np.median(sorted_r0)
    except Exception:
        rhat = np.median(sorted_r0)

    pred = ridge.predict(split["x00"])
    lower = pred - rhat
    upper = pred + rhat
    return single_interval_result(lower, upper, split["y00"], ridge, dataset)


def run_wcp_rf_single(dataset: Dict, alpha: float, prop_train: float):
    split = split_dataset(dataset, prop_train)
    ridge = fit_outcome(split)
    lower, upper, _ = wcp_intervals(
        ridge,
        split["x_val0"],
        split["y_val0"],
        split["x00"],
        alpha=alpha,
        propensity_model="random_forest",
        random_state=split["seed"],
    )
    return single_interval_result(lower, upper, split["y00"], ridge, dataset)


def single_interval_result(lower, upper, y_test, ridge, dataset: Dict):
    width = upper - lower
    return {
        "coverage": float(np.mean((lower <= y_test) & (y_test <= upper))),
        "width": float(np.median(width)),
        "widths_all": width,
        "ridge_coef": ridge.coef_,
        "ridge_intercept": ridge.intercept_,
        "ridge_l2_norm": ridge_l2_norm(dataset, ridge),
    }


def run_wrcp_single(dataset: Dict, alpha: float, prop_train: float, rhos: Sequence[float], propensity_model: str):
    split = split_dataset(dataset, prop_train)
    ridge = fit_outcome(split)
    out = {
        "ridge_coef": ridge.coef_,
        "ridge_intercept": ridge.intercept_,
        "ridge_l2_norm": ridge_l2_norm(dataset, ridge),
    }

    for rho in rhos:
        key = f"wrcp_rho{rho:g}"
        lower, upper, _ = wrcp_intervals_local(
            ridge,
            split["x_val0"],
            split["y_val0"],
            split["x00"],
            alpha=alpha,
            rho=float(rho),
            propensity_model=propensity_model,
            random_state=split["seed"],
        )
        width = upper - lower
        out[f"{key}_coverage"] = float(np.mean((lower <= split["y00"]) & (split["y00"] <= upper)))
        out[f"{key}_width"] = float(np.median(width))
        out[f"{key}_widths_all"] = width
    return out


def run_iso_single(dataset: Dict, alpha: float, prop_train: float, rhos: Sequence[float], propensity_model: str):
    split = split_dataset(dataset, prop_train)
    ridge = fit_outcome(split)
    out = {
        "ridge_coef": ridge.coef_,
        "ridge_intercept": ridge.intercept_,
        "ridge_l2_norm": ridge_l2_norm(dataset, ridge),
    }

    try:
        x_interval, y_interval, x_risk, y_risk = _split_interval_and_risk_sets(
            split["x_val0"],
            split["y_val0"],
            risk_fraction=RISK_FRACTION,
            random_state=split["seed"],
        )
        risk_lower, risk_upper, _ = split_conformal_intervals(
            ridge, x_interval, y_interval, x_risk, alpha=alpha
        )
        source_coverage = ((risk_lower <= y_risk) & (y_risk <= risk_upper)).astype(float)
        projected_miscoverage = project_risk_local(
            1.0 - source_coverage,
            x_risk,
            split["x_val0"],
            split["x00"],
            iso_mode=ISO_MODE,
            propensity_model=propensity_model,
            random_state=split["seed"],
            clip_epsilon=1e-6,
        )
        projection_failed = False
    except Exception:
        x_interval = split["x_val0"]
        y_interval = split["y_val0"]
        source_coverage = np.array([np.nan])
        projected_miscoverage = np.array([np.nan])
        projection_failed = True

    for rho in rhos:
        key = f"iso_drl_rho{rho:g}"
        try:
            if projection_failed:
                raise RuntimeError("risk projection failed")
            delta = _dro_delta(projected_miscoverage, rho=float(rho), f_div=F_DIV)
            alpha_effective = max(alpha - delta, 0.0)
            if not np.isfinite(alpha_effective):
                alpha_effective = 0.0
            lower, upper, _ = split_conformal_intervals(
                ridge, x_interval, y_interval, split["x00"], alpha=alpha_effective
            )
        except Exception:
            delta = np.nan
            alpha_effective = alpha
            lower, upper = scp_fallback(
                ridge, split["x_val0"], split["y_val0"], split["x00"], alpha
            )
        width = upper - lower
        out[f"{key}_coverage"] = float(np.mean((lower <= split["y00"]) & (split["y00"] <= upper)))
        out[f"{key}_width"] = float(np.median(width))
        out[f"{key}_widths_all"] = width
        out[f"{key}_delta"] = float(delta)
        out[f"{key}_alpha_effective"] = float(alpha_effective)
        out[f"{key}_source_risk_coverage"] = float(np.nanmean(source_coverage))
        out[f"{key}_projected_risk_coverage"] = float(1.0 - np.nanmean(projected_miscoverage))
    return out


def run_per_dataset(
    datasets: Sequence[Dict],
    worker: Callable[[Dict], Dict],
    n_jobs: int,
    label: str,
):
    n_jobs = max(1, int(n_jobs))
    t0 = time.time()
    outputs = [None] * len(datasets)
    if n_jobs == 1:
        for idx, dataset in enumerate(datasets):
            outputs[idx] = worker(dataset)
            if (idx + 1) % 25 == 0 or idx + 1 == len(datasets):
                print(f"{label}: completed {idx + 1}/{len(datasets)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {pool.submit(worker, dataset): idx for idx, dataset in enumerate(datasets)}
            completed = 0
            for future in as_completed(futures):
                idx = futures[future]
                outputs[idx] = future.result()
                completed += 1
                if completed % 25 == 0 or completed == len(datasets):
                    print(f"{label}: completed {completed}/{len(datasets)}", flush=True)
    elapsed = (time.time() - t0) / 60.0
    print(f"{label}: finished in {elapsed:.1f} min", flush=True)
    return outputs


def save_results(path: str, results: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, results)
    print(f"Saved {path}")


def merge_single_results(outputs: Sequence[Dict], prefix: str, results: Dict):
    results[f"{prefix}_coverage"] = [out["coverage"] for out in outputs]
    results[f"{prefix}_width"] = [out["width"] for out in outputs]
    results[f"{prefix}_widths_all"] = list(np.concatenate([out["widths_all"] for out in outputs]))
    return results


def run_core_analysis(
    analysis: str,
    datasets: Sequence[Dict],
    metadata: Dict,
    source_result_dir: str,
    result_dir: str,
    prop_train: float,
    n_jobs: int,
):
    results = load_previous_results(source_result_dir, CORE_FILENAME, datasets)
    alpha = float(metadata["alpha"])

    if analysis == "logistic":
        print("Core/logistic: copying WCP logistic results and recomputing DRP with logistic propensity.")
        worker = partial(run_drp_logistic_single, alpha=alpha, prop_train=prop_train)
        outputs = run_per_dataset(datasets, worker, n_jobs=n_jobs, label="DRP logistic")
        merge_single_results(outputs, "drp", results)
        recomputed = ["drp"]
    elif analysis == "default":
        print("Core/default: copying DRP SuperLearner results and recomputing WCP with random forest.")
        worker = partial(run_wcp_rf_single, alpha=alpha, prop_train=prop_train)
        outputs = run_per_dataset(datasets, worker, n_jobs=n_jobs, label="WCP random_forest")
        merge_single_results(outputs, "wcp", results)
        recomputed = ["wcp"]
    else:
        raise ValueError("analysis must be one of {'logistic', 'default'}.")

    results["alpha"] = alpha
    results["analysis"] = analysis
    results["propensity_models"] = propensity_models_for_analysis(analysis)
    results["recomputed_methods"] = recomputed
    results["copied_from"] = os.path.join(source_result_dir, CORE_FILENAME)
    save_results(os.path.join(result_dir, CORE_FILENAME), results)
    print_core_summary(results, alpha)


def empty_grid_results(rhos: Sequence[float], prefix: str):
    results = {"ridge_coef": [], "ridge_intercept": [], "ridge_l2_norm": []}
    for rho in rhos:
        key = f"{prefix}_rho{rho:g}"
        results[f"{key}_coverage"] = []
        results[f"{key}_width"] = []
        results[f"{key}_widths_all"] = []
        if prefix == "iso_drl":
            results[f"{key}_delta"] = []
            results[f"{key}_alpha_effective"] = []
            results[f"{key}_source_risk_coverage"] = []
            results[f"{key}_projected_risk_coverage"] = []
    return results


def merge_grid_outputs(outputs: Sequence[Dict], rhos: Sequence[float], prefix: str):
    results = empty_grid_results(rhos, prefix)
    for out in outputs:
        results["ridge_coef"].append(out["ridge_coef"])
        results["ridge_intercept"].append(out["ridge_intercept"])
        results["ridge_l2_norm"].append(out["ridge_l2_norm"])
        for rho in rhos:
            key = f"{prefix}_rho{rho:g}"
            for suffix in ("coverage", "width"):
                results[f"{key}_{suffix}"].append(out[f"{key}_{suffix}"])
            results[f"{key}_widths_all"].extend(out[f"{key}_widths_all"])
            if prefix == "iso_drl":
                for suffix in (
                    "delta",
                    "alpha_effective",
                    "source_risk_coverage",
                    "projected_risk_coverage",
                ):
                    results[f"{key}_{suffix}"].append(out[f"{key}_{suffix}"])
    return results


def run_wrcp_analysis(
    analysis: str,
    datasets: Sequence[Dict],
    metadata: Dict,
    result_dir: str,
    prop_train: float,
    n_jobs: int,
    rhos: Sequence[float],
):
    alpha = float(metadata["alpha"])
    propensity_model = "logistic" if analysis == "logistic" else "random_forest"
    print(f"WRCP/{analysis}: recomputing with {propensity_model} propensity model.")
    worker = partial(
        run_wrcp_single,
        alpha=alpha,
        prop_train=prop_train,
        rhos=list(rhos),
        propensity_model=propensity_model,
    )
    outputs = run_per_dataset(datasets, worker, n_jobs=n_jobs, label=f"WRCP {propensity_model}")
    results = merge_grid_outputs(outputs, rhos, "wrcp")
    results.update(
        {
            "alpha": alpha,
            "analysis": analysis,
            "divergence": "kl",
            "fixed_rhos": list(rhos),
            "propensity_model": propensity_model,
        }
    )
    save_results(os.path.join(result_dir, WRCP_FILENAME), results)
    print_grid_summary(results, "wrcp", rhos, alpha)


def run_iso_analysis(
    analysis: str,
    datasets: Sequence[Dict],
    metadata: Dict,
    result_dir: str,
    prop_train: float,
    n_jobs: int,
    rhos: Sequence[float],
):
    alpha = float(metadata["alpha"])
    propensity_model = "logistic" if analysis == "logistic" else "random_forest"
    print(f"iso-DRL/{analysis}: recomputing with {propensity_model} propensity model.")
    worker = partial(
        run_iso_single,
        alpha=alpha,
        prop_train=prop_train,
        rhos=list(rhos),
        propensity_model=propensity_model,
    )
    outputs = run_per_dataset(datasets, worker, n_jobs=n_jobs, label=f"iso-DRL {propensity_model}")
    results = merge_grid_outputs(outputs, rhos, "iso_drl")
    results.update(
        {
            "alpha": alpha,
            "analysis": analysis,
            "divergence": F_DIV,
            "iso_mode": ISO_MODE,
            "risk_fraction": RISK_FRACTION,
            "fixed_rhos": list(rhos),
            "propensity_model": propensity_model,
        }
    )
    save_results(os.path.join(result_dir, ISO_FILENAME), results)
    print_grid_summary(results, "iso_drl", rhos, alpha)


def propensity_models_for_analysis(analysis: str):
    if analysis == "logistic":
        return {
            "drp": "logistic",
            "wcp": "logistic_copied_from_setting3",
            "iso_drl": "logistic",
            "wrcp": "logistic",
        }
    if analysis == "default":
        return {
            "drp": "default_superlearner_copied_from_setting3",
            "wcp": "random_forest",
            "iso_drl": "random_forest",
            "wrcp": "random_forest",
        }
    raise ValueError("analysis must be one of {'logistic', 'default'}.")


def print_core_summary(results: Dict, alpha: float):
    print("\nCORE SUMMARY")
    print(f"Target coverage: {1.0 - alpha:.3f}")
    for method in ("drp", "wcp", "scp", "cpcg"):
        cov_key = f"{method}_coverage"
        width_key = f"{method}_width"
        if cov_key in results and width_key in results:
            cov = np.asarray(results[cov_key], dtype=float)
            width = np.asarray(results[width_key], dtype=float)
            print(
                f"{method.upper():<6} coverage {np.nanmean(cov):.4f} "
                f"({np.nanstd(cov):.4f}); width {np.nanmean(width):.4f} "
                f"({np.nanstd(width):.4f})"
            )
    print()


def print_grid_summary(results: Dict, prefix: str, rhos: Sequence[float], alpha: float):
    print(f"\n{prefix.upper()} SUMMARY")
    print(f"Target coverage: {1.0 - alpha:.3f}")
    for rho in rhos:
        key = f"{prefix}_rho{rho:g}"
        cov = np.asarray(results[f"{key}_coverage"], dtype=float)
        width = np.asarray(results[f"{key}_width"], dtype=float)
        print(
            f"{key:<18} coverage {np.nanmean(cov):.4f} ({np.nanstd(cov):.4f}); "
            f"width {np.nanmean(width):.4f} ({np.nanstd(width):.4f})"
        )
    print()


def finite_mean(values: Iterable[float]):
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if len(arr) else np.nan


def finite_median(values: Iterable[float]):
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else np.nan


def result_row(
    analysis: str,
    method: str,
    propensity_model: str,
    rho,
    coverage,
    width,
    widths_all,
):
    coverage = np.asarray(coverage, dtype=float)
    width = np.asarray(width, dtype=float)
    return {
        "analysis": analysis,
        "method": method,
        "propensity_model": propensity_model,
        "rho": "" if rho is None else rho,
        "n_reps": len(coverage),
        "coverage_mean": float(np.nanmean(coverage)),
        "coverage_sd": float(np.nanstd(coverage)),
        "rep_median_width_mean": float(np.nanmean(width)),
        "rep_median_width_sd": float(np.nanstd(width)),
        "point_width_mean": finite_mean(widths_all),
        "point_width_median": finite_median(widths_all),
    }


def collect_summary_rows(result_dir: str, analysis: str):
    rows = []
    prop_models = propensity_models_for_analysis(analysis)

    core_path = os.path.join(result_dir, CORE_FILENAME)
    if os.path.exists(core_path):
        results = np.load(core_path, allow_pickle=True).item()
        for method in ("drp", "wcp"):
            rows.append(
                result_row(
                    analysis,
                    method.upper(),
                    prop_models[method],
                    None,
                    results[f"{method}_coverage"],
                    results[f"{method}_width"],
                    results[f"{method}_widths_all"],
                )
            )

    wrcp_path = os.path.join(result_dir, WRCP_FILENAME)
    if os.path.exists(wrcp_path):
        results = np.load(wrcp_path, allow_pickle=True).item()
        for rho in results.get("fixed_rhos", DEFAULT_RHOS):
            key = f"wrcp_rho{float(rho):g}"
            if f"{key}_coverage" in results:
                rows.append(
                    result_row(
                        analysis,
                        "WRCP",
                        results.get("propensity_model", prop_models["wrcp"]),
                        float(rho),
                        results[f"{key}_coverage"],
                        results[f"{key}_width"],
                        results[f"{key}_widths_all"],
                    )
                )

    iso_path = os.path.join(result_dir, ISO_FILENAME)
    if os.path.exists(iso_path):
        results = np.load(iso_path, allow_pickle=True).item()
        for rho in results.get("fixed_rhos", DEFAULT_RHOS):
            key = f"iso_drl_rho{float(rho):g}"
            if f"{key}_coverage" in results:
                rows.append(
                    result_row(
                        analysis,
                        "iso-DRL",
                        results.get("propensity_model", prop_models["iso_drl"]),
                        float(rho),
                        results[f"{key}_coverage"],
                        results[f"{key}_width"],
                        results[f"{key}_widths_all"],
                    )
                )
    return rows


def write_summary(result_dir: str, analysis: str):
    rows = collect_summary_rows(result_dir, analysis)
    if not rows:
        print(f"No result files found for summary in {result_dir}")
        return
    path = os.path.join(result_dir, SUMMARY_FILENAME)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def write_combined_summary(result_root: str, analyses: Sequence[str]):
    rows = []
    for analysis in analyses:
        rows.extend(collect_summary_rows(os.path.join(result_root, analysis), analysis))
    if not rows:
        return
    path = os.path.join(result_root, "propensity_score_sensitivity_summary.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=["logistic", "default", "both"], default="both")
    parser.add_argument("--task", choices=["core", "wrcp", "iso", "summary", "all"], default="all")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--source_result_dir", default=DEFAULT_SOURCE_RESULT_DIR)
    parser.add_argument("--result_dir", default=DEFAULT_RESULT_DIR)
    parser.add_argument("--n_reps", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--prop_train", type=float, default=PROP_TRAIN)
    parser.add_argument("--rhos", nargs="*", type=float, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    datasets, metadata = load_data(args.data_dir, args.n_reps)
    rhos = args.rhos if args.rhos is not None and len(args.rhos) else load_rho_grid(args.source_result_dir)
    analyses = ["logistic", "default"] if args.analysis == "both" else [args.analysis]
    tasks = ["core", "wrcp", "iso", "summary"] if args.task == "all" else [args.task]

    os.makedirs(args.result_dir, exist_ok=True)
    print(f"Loaded {len(datasets)} datasets from {args.data_dir}")
    print(f"Source results: {args.source_result_dir}")
    print(f"Output root: {args.result_dir}")
    print(f"Rho grid: {rhos}")
    print(f"n_jobs: {args.n_jobs}")
    print()

    for analysis in analyses:
        result_dir = os.path.join(args.result_dir, analysis)
        os.makedirs(result_dir, exist_ok=True)
        print("=" * 80)
        print(f"Analysis: {analysis}")
        print("=" * 80)
        if "core" in tasks:
            run_core_analysis(
                analysis,
                datasets,
                metadata,
                args.source_result_dir,
                result_dir,
                args.prop_train,
                args.n_jobs,
            )
        if "wrcp" in tasks:
            run_wrcp_analysis(
                analysis,
                datasets,
                metadata,
                result_dir,
                args.prop_train,
                args.n_jobs,
                rhos,
            )
        if "iso" in tasks:
            run_iso_analysis(
                analysis,
                datasets,
                metadata,
                result_dir,
                args.prop_train,
                args.n_jobs,
                rhos,
            )
        if "summary" in tasks:
            write_summary(result_dir, analysis)
        elif any(task in tasks for task in ("core", "wrcp", "iso")):
            write_summary(result_dir, analysis)

    write_combined_summary(args.result_dir, analyses)


if __name__ == "__main__":
    main()
