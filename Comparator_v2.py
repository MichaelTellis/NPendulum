import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from pathlib import Path
import numpy as np

# ------------------- Configuration -------------------

VARIABLES = [
    ("links", "Link count", int),
    ("masses", "Mass (kg)", float),
    ("lengths", "Pendulum length (m)", float),
    ("moment_inertia_factors", "Moment of Inertia Factor", float),
    ("a_cm", "Horizontal COM shift (m)", float),
    ("b_cm", "Vertical COM shift (m)", float),
    ("thetas", "Initial Angles (degrees)", float),
    ("omegas", "Initial Angular Velocity (degrees/second)", float),
    ("pga", "PGA (x gravity)", float),
    ("seed", "Seed for solving", int),
    ("damping", "Damping factor", float),
]

MAX_WORKERS = 9
OUTPUT_FOLDER = Path("pendulum_output")
CSV_PATH = Path("output1.csv")
FAILED_PATH = Path("failed_trials1.csv")

BASE_COMMAND = [
    "/Users/nolanmccracken/miniconda3/envs/physics-python/bin/python",
    "AnyPendulum_v2.py",
    "methods=DOP853",
    "pivot=earthquake",
    "plot_show=False",
    "run_phase_space=False",
    "save_images=False",
    "results_only=True",
    "physical=True",
    "end=20",
]


# ------------------- Resume Helpers -------------------

def cleanup_orphaned_temp_dirs(folder: Path):
    """Removes any leftover trial_* folders from a previous disconnected run."""
    for item in folder.glob("trial_*"):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def get_completed_params(
    csv_path: Path, failed_path: Path, active_vars: list[str], type_map: dict
) -> set[tuple]:
    """Reads already completed/failed parameter tuples so they are skipped."""
    completed = set()

    for path in (csv_path, failed_path):
        if not path.exists():
            continue
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    params = tuple(type_map[var](row[var]) for var in active_vars)
                    completed.add(params)
                except (ValueError, KeyError, TypeError):
                    # Skip partial/corrupted line if disconnected mid-write
                    continue

    return completed


# ------------------- Simulation -------------------

def run_simulation(trial: tuple, active_vars: list[str]):
    index, params = trial
    config = dict(zip(active_vars, params))

    trial_folder = Path(
        tempfile.mkdtemp(prefix=f"trial_{index}_", dir=OUTPUT_FOLDER)
    )

    try:
        # Format arguments as key=value to match BASE_COMMAND style
        cli_args = [f"{name}={val}" for name, val in config.items()]
        cmd = BASE_COMMAND + [f"output={trial_folder}"] + cli_args

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["MPLBACKEND"] = "Agg"

        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        result_path = trial_folder / "results.csv"
        with open(result_path, newline="") as f:
            result = next(csv.DictReader(f))

        row = list(params) + [
            float(result["max_horizontal_acceleration"]),
            float(result["max_resid_error"]),
        ]

        return index, row, None

    except Exception as e:
        error = str(e)
        if isinstance(e, subprocess.CalledProcessError):
            error += f"\n{e.stderr}"
        return index, list(params), error

    finally:
        shutil.rmtree(trial_folder, ignore_errors=True)


# ------------------- Main -------------------

def prompt_parameters() -> tuple[dict, dict]:
    variables_assigned = {}
    type_map = {}

    for variable, description, dtype in VARIABLES:
        type_map[variable] = dtype
        print(f"Enter values of {variable} to test (press Enter to skip)")
        print("Values separated by commas (no spaces)")
        raw_input = input(f"{description}? ").strip()

        if raw_input == "":
            print("Skipped.\n")
        else:
            parsed = np.unique(np.array(raw_input.split(","), dtype=dtype))
            variables_assigned[variable] = [dtype(x) for x in parsed]
            print()

    return variables_assigned, type_map


def main():
    variables_assigned, type_map = prompt_parameters()

    if not variables_assigned:
        print("No parameters entered. Exiting.")
        return

    print("Selected parameters:", variables_assigned)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    cleanup_orphaned_temp_dirs(OUTPUT_FOLDER)

    active_vars = list(variables_assigned.keys())
    headers = active_vars + ["max_horizontal_acceleration", "max_resid_error"]

    all_combinations = list(product(*(variables_assigned[v] for v in active_vars)))
    already_done = get_completed_params(CSV_PATH, FAILED_PATH, active_vars, type_map)

    remaining_trials = [
        (idx, params)
        for idx, params in enumerate(all_combinations)
        if params not in already_done
    ]

    total_all = len(all_combinations)
    total_remaining = len(remaining_trials)

    print(f"\nTotal simulations: {total_all}", flush=True)
    print(f"Already completed: {len(already_done)}", flush=True)
    print(f"Remaining to run:  {total_remaining}", flush=True)
    print(f"Parallel workers:  {MAX_WORKERS}", flush=True)

    if total_remaining == 0:
        print("All simulations are already complete!", flush=True)
        return

    completed = 0
    successful = 0
    failed = 0

    trials = iter(remaining_trials)
    write_out_header = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    write_fail_header = not FAILED_PATH.exists() or FAILED_PATH.stat().st_size == 0

    with open(CSV_PATH, "a", newline="") as output_file, open(
        FAILED_PATH, "a", newline=""
    ) as failed_file:
        writer = csv.writer(output_file)
        failed_writer = csv.writer(failed_file)

        if write_out_header:
            writer.writerow(headers)
        if write_fail_header:
            failed_writer.writerow(["trial_index"] + active_vars + ["error"])

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}

            for _ in range(min(MAX_WORKERS, total_remaining)):
                trial = next(trials)
                future = executor.submit(run_simulation, trial, active_vars)
                futures[future] = trial

            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)

                for future in done:
                    trial = futures.pop(future)
                    index, params = trial

                    try:
                        _, row, error = future.result()
                    except Exception as e:
                        row = list(params)
                        error = str(e)

                    if error is None:
                        writer.writerow(row)
                        output_file.flush()
                        successful += 1
                    else:
                        failed_writer.writerow([index] + row + [error])
                        failed_file.flush()
                        failed += 1

                    completed += 1

                    if completed % 100 == 0 or completed == total_remaining:
                        print(
                            f"Session: {completed}/{total_remaining} | "
                            f"Overall: {len(already_done) + completed}/{total_all} | "
                            f"Successful: {successful} | "
                            f"Failed: {failed}",
                            flush=True,
                        )

                    next_trial = next(trials, None)
                    if next_trial is not None:
                        new_future = executor.submit(
                            run_simulation, next_trial, active_vars
                        )
                        futures[new_future] = next_trial

    print("\nFinished all simulations.", flush=True)
    print(f"Session Successful: {successful}", flush=True)
    print(f"Session Failed: {failed}", flush=True)
    print(f"Results: {CSV_PATH.resolve()}", flush=True)

    if failed:
        print(f"Failed trials: {FAILED_PATH.resolve()}", flush=True)


if __name__ == "__main__":
    main()
