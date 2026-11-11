"""Run CPCG simulations as resumable Slurm-array batches.

This module changes only orchestration.  Each worker calls the existing
``run_cpcg_benchmark.run_benchmark`` implementation on one dataset.  Successful
simulations are checkpointed individually, progress is reported in fixed-size
milestones, and the standard ``cpcg_benchmark_results.npy`` artifact is assembled
once every requested simulation is present.
"""

from pathlib import Path
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


import argparse
import contextlib
import fcntl
import importlib.util
import math
import os
import pickle
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np


ROOT = str(_REPOSITORY_ROOT)
FINAL_FILENAME = "cpcg_benchmark_results.npy"
CHECKPOINT_RE = re.compile(r"^sim_(\d+)\.npy$")


def _load_cpcg_module():
    from conformal_cs.benchmarks import run_cpcg_benchmark
    return run_cpcg_benchmark


def _run_one(payload):
    """Run the unchanged CPCG benchmark on one indexed simulation."""
    (
        simulation_index,
        dataset,
        alpha,
        prop_train,
        max_test_points,
        max_calib_points,
        fallback_on_error,
    ) = payload
    module = _load_cpcg_module()
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        results = module.run_benchmark(
            [dataset],
            alpha=alpha,
            prop_train=prop_train,
            max_test_points=max_test_points,
            max_calib_points=max_calib_points,
            fallback_on_error=fallback_on_error,
        )
    return simulation_index, int(dataset.get("seed", simulation_index)), results


def _atomic_save_npy(path, value):
    """Durably write a NumPy object before atomically exposing its final path."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, value, allow_pickle=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _atomic_write_text(path, value):
    directory = os.path.dirname(path)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _checkpoint_path(checkpoint_dir, simulation_index):
    return os.path.join(checkpoint_dir, f"sim_{simulation_index:04d}.npy")


def _load_checkpoint(path, expected_index=None):
    artifact = np.load(path, allow_pickle=True).item()
    simulation_index = int(artifact["simulation_index"])
    if expected_index is not None and simulation_index != expected_index:
        raise ValueError(
            f"Checkpoint {path} contains simulation {simulation_index}, "
            f"expected {expected_index}."
        )
    results = artifact["results"]
    if len(results.get("cpcg_coverage", [])) != 1:
        raise ValueError(f"Checkpoint {path} does not contain one CPCG result.")
    return artifact


def _completed_indices(checkpoint_dir, total_simulations):
    completed = set()
    for filename in os.listdir(checkpoint_dir):
        match = CHECKPOINT_RE.match(filename)
        if match is None:
            continue
        simulation_index = int(match.group(1))
        if 0 <= simulation_index < total_simulations:
            completed.add(simulation_index)
    return completed


def _merge_checkpoints(checkpoint_dir, total_simulations, alpha, final_path):
    """Merge simulation checkpoints in dataset order into the legacy result format."""
    merged = {}
    for simulation_index in range(total_simulations):
        artifact = _load_checkpoint(
            _checkpoint_path(checkpoint_dir, simulation_index),
            expected_index=simulation_index,
        )
        for key, values in artifact["results"].items():
            merged.setdefault(key, []).extend(values)
    merged["alpha"] = alpha
    _atomic_save_npy(final_path, merged)
    return merged


def _update_progress_and_maybe_merge(
    checkpoint_dir,
    total_simulations,
    progress_every,
    alpha,
    final_path,
):
    """Serialize milestone reporting and final merging across array tasks."""
    lock_path = os.path.join(checkpoint_dir, "progress.lock")
    state_path = os.path.join(checkpoint_dir, "last_reported.txt")
    progress_path = os.path.join(checkpoint_dir, "progress.log")

    with open(lock_path, "a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        completed = len(_completed_indices(checkpoint_dir, total_simulations))

        last_reported = 0
        if os.path.exists(state_path):
            with open(state_path) as state_handle:
                state_value = state_handle.read().strip()
            if state_value:
                last_reported = int(state_value)

        latest_milestone = (completed // progress_every) * progress_every
        if latest_milestone > last_reported:
            with open(progress_path, "a") as progress_handle:
                for milestone in range(
                    last_reported + progress_every,
                    latest_milestone + 1,
                    progress_every,
                ):
                    message = (
                        f"{datetime.now().astimezone().isoformat(timespec='seconds')} "
                        f"Completed {milestone}/{total_simulations} CPCG simulations"
                    )
                    print(message, flush=True)
                    progress_handle.write(message + "\n")
                progress_handle.flush()
                os.fsync(progress_handle.fileno())
            _atomic_write_text(state_path, f"{latest_milestone}\n")

        if completed == total_simulations:
            needs_merge = True
            if os.path.exists(final_path):
                try:
                    existing = np.load(final_path, allow_pickle=True).item()
                    needs_merge = (
                        len(existing.get("cpcg_coverage", [])) != total_simulations
                    )
                except Exception:
                    needs_merge = True
            if needs_merge:
                merged = _merge_checkpoints(
                    checkpoint_dir, total_simulations, alpha, final_path
                )
                print(
                    f"Merged {len(merged['cpcg_coverage'])}/{total_simulations} "
                    f"simulations into {final_path}",
                    flush=True,
                )
        return completed


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--batch_id", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
    )
    parser.add_argument("--total_simulations", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--prop_train", type=float, default=0.5)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--max_test_points", type=int, default=None)
    parser.add_argument("--max_calib_points", type=int, default=None)
    parser.add_argument(
        "--scp_fallback_simulations",
        type=int,
        nargs="*",
        default=(),
        metavar="N",
        help=(
            "One-based simulation numbers allowed to use split conformal when "
            "RKHS CPCG fails. All other simulations still fail on a CPCG error."
        ),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.batch_id < 0:
        raise ValueError("--batch_id must be nonnegative.")
    if args.batch_size <= 0 or args.n_jobs <= 0 or args.progress_every <= 0:
        raise ValueError("Batch size, worker count, and progress interval must be positive.")

    with open(os.path.join(args.data_dir, "simulation_datasets.pkl"), "rb") as handle:
        datasets = pickle.load(handle)
    with open(os.path.join(args.data_dir, "metadata.pkl"), "rb") as handle:
        metadata = pickle.load(handle)

    total_simulations = len(datasets)
    if args.total_simulations is not None:
        total_simulations = min(total_simulations, args.total_simulations)
    datasets = datasets[:total_simulations]
    invalid_fallback_numbers = sorted(
        number
        for number in set(args.scp_fallback_simulations)
        if number < 1 or number > total_simulations
    )
    if invalid_fallback_numbers:
        invalid_values = ", ".join(map(str, invalid_fallback_numbers))
        raise ValueError(
            "SCP fallback simulation numbers must be within "
            f"1..{total_simulations}; received: {invalid_values}."
        )
    fallback_indices = {
        number - 1 for number in args.scp_fallback_simulations
    }
    alpha = float(metadata["alpha"])
    batch_count = math.ceil(total_simulations / args.batch_size)
    if args.batch_id >= batch_count:
        raise ValueError(
            f"Batch {args.batch_id} is outside the valid range 0..{batch_count - 1}."
        )

    start = args.batch_id * args.batch_size
    stop = min(start + args.batch_size, total_simulations)
    batch_indices = list(range(start, stop))
    checkpoint_dir = args.checkpoint_dir or os.path.join(
        args.result_dir, "cpcg_checkpoints"
    )
    final_path = os.path.join(args.result_dir, FINAL_FILENAME)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(
        f"CPCG array batch {args.batch_id + 1}/{batch_count}: "
        f"simulations {start + 1}-{stop} of {total_simulations}",
        flush=True,
    )
    print(
        f"Workers: {min(args.n_jobs, len(batch_indices))} | "
        f"checkpoints: {checkpoint_dir}",
        flush=True,
    )

    missing_indices = []
    for simulation_index in batch_indices:
        path = _checkpoint_path(checkpoint_dir, simulation_index)
        if os.path.exists(path):
            _load_checkpoint(path, expected_index=simulation_index)
        else:
            missing_indices.append(simulation_index)

    if missing_indices:
        payloads = [
            (
                simulation_index,
                datasets[simulation_index],
                alpha,
                args.prop_train,
                args.max_test_points,
                args.max_calib_points,
                simulation_index in fallback_indices,
            )
            for simulation_index in missing_indices
        ]
        failures = []
        worker_count = min(args.n_jobs, len(payloads))
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futures = {pool.submit(_run_one, payload): payload[0] for payload in payloads}
            for future in as_completed(futures):
                simulation_index = futures[future]
                try:
                    completed_index, seed, results = future.result()
                    if completed_index != simulation_index:
                        raise ValueError(
                            f"Worker returned simulation {completed_index}; "
                            f"expected {simulation_index}."
                        )
                    artifact = {
                        "format_version": 1,
                        "simulation_index": simulation_index,
                        "seed": seed,
                        "results": results,
                    }
                    if results.get("cpcg_fallback_used", [False])[0]:
                        failure_message = results.get(
                            "cpcg_failure_message", ["unknown RKHS CPCG error"]
                        )[0]
                        print(
                            f"Simulation {simulation_index + 1}/{total_simulations}: "
                            "saved SCP fallback after RKHS CPCG failure: "
                            f"{failure_message}",
                            flush=True,
                        )
                    _atomic_save_npy(
                        _checkpoint_path(checkpoint_dir, simulation_index), artifact
                    )
                    _update_progress_and_maybe_merge(
                        checkpoint_dir,
                        total_simulations,
                        args.progress_every,
                        alpha,
                        final_path,
                    )
                except Exception as error:
                    failures.append((simulation_index, error))
                    print(
                        f"Simulation {simulation_index + 1}/{total_simulations} failed: "
                        f"{error}",
                        flush=True,
                    )
        if failures:
            failed_numbers = ", ".join(str(index + 1) for index, _ in failures)
            raise RuntimeError(f"CPCG simulations failed: {failed_numbers}")
    else:
        print("All simulations in this batch were already checkpointed.", flush=True)

    completed = _update_progress_and_maybe_merge(
        checkpoint_dir,
        total_simulations,
        args.progress_every,
        alpha,
        final_path,
    )
    print(
        f"Batch {args.batch_id + 1}/{batch_count} complete; "
        f"{completed}/{total_simulations} simulations are checkpointed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
