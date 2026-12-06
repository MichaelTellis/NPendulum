import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

# ------------------- Parameters -------------------

links_num = [1, 2, 3, 4, 5, 6]
masses = [.25, 1, 4, 16, 48]
lengths = [.25, 1, 4, 16, 48]
pgas = [.1, .3, .5, .7]
seeds = [0, 1, 2, 3, 4]
dampings = [0, .2, .4, .6]

max_workers = 9

output_folder = Path("pendulum_output")
output_folder.mkdir(parents=True, exist_ok=True)

csv_path = Path("output1.csv")
failed_path = Path("failed_trials1.csv")

base_command = [
    "/Users/nolanmccracken/miniconda3/envs/physics-python/bin/python",
    "AnyPendulum_v2.py",
    "thetas=0",
    "methods=DOP853",
    "pivot=earthquake",
    "plot_show=False",
    "run_phase_space=False",
    "save_images=False",
    "results_only=True",
    "physical=True",
    "end=20",
]

headers = [
    "links",
    "mass",
    "length",
    "pga",
    "seed",
    "damping",
    "max_horizontal_acceleration",
    "max_resid_error"
]

parameter_headers = headers[:6]


# ------------------- Resume Helpers -------------------

def cleanup_orphaned_temp_dirs(folder):
    """Removes any leftover trial_* folders from a previous disconnected run."""
    for item in folder.glob("trial_*"):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def get_completed_params(csv_path, failed_path):
    """Reads already completed/failed parameter tuples so they are skipped."""
    completed = set()

    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    params = (
                        int(row["links"]),
                        float(row["mass"]),
                        float(row["length"]),
                        float(row["pga"]),
                        int(row["seed"]),
                        float(row["damping"]),
                    )
                    completed.add(params)
                except (ValueError, KeyError, TypeError):
                    # Skip partial/corrupted line if disconnected mid-write
                    continue

    if failed_path.exists():
        with open(failed_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    params = (
                        int(row["links"]),
                        float(row["mass"]),
                        float(row["length"]),
                        float(row["pga"]),
                        int(row["seed"]),
                        float(row["damping"]),
                    )
                    completed.add(params)
                except (ValueError, KeyError, TypeError):
                    continue

    return completed


# ------------------- Simulation -------------------

def run_simulation(trial):
    index, params = trial
    link, mass, length, pga, seed, damping = params

    # Temporary directory is created only when a worker starts.
    trial_folder = Path(tempfile.mkdtemp(
        prefix=f"trial_{index}_",
        dir=output_folder
    ))

    try:
        cmd = base_command + [
            f"output={trial_folder}",
            f"links={link}",
            f"masses={mass}",
            f"lengths={length}",
            f"pga={pga}",
            f"seed={seed}",
            f"damping={damping}",
        ]

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["MPLBACKEND"] = "Agg"

        process = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env
        )

        result_path = trial_folder / "results.csv"

        with open(result_path, newline="") as f:
            result = next(csv.DictReader(f))

        row = [
            link,
            mass,
            length,
            pga,
            seed,
            damping,
            float(result["max_horizontal_acceleration"]),
            float(result["max_resid_error"])
        ]

        return index, row, None

    except Exception as e:
        error = str(e)

        if isinstance(e, subprocess.CalledProcessError):
            error += f"\n{e.stderr}"

        return index, list(params), error

    finally:
        # Always delete temporary files, including failed trials.
        shutil.rmtree(trial_folder, ignore_errors=True)


# ------------------- Main -------------------

def main():
    cleanup_orphaned_temp_dirs(output_folder)

    all_combinations = list(product(
        links_num,
        masses,
        lengths,
        pgas,
        seeds,
        dampings
    ))

    # Normalize types (int/float) so tuple lookups match CSV values exactly
    all_combinations = [
        (int(l), float(m), float(le), float(p), int(s), float(d))
        for l, m, le, p, s, d in all_combinations
    ]

    already_done = get_completed_params(csv_path, failed_path)

    remaining_trials = [
        (idx, params)
        for idx, params in enumerate(all_combinations)
        if params not in already_done
    ]

    total_all = len(all_combinations)
    total_remaining = len(remaining_trials)

    print(f"Total simulations: {total_all}", flush=True)
    print(f"Already completed: {len(already_done)}", flush=True)
    print(f"Remaining to run:  {total_remaining}", flush=True)
    print(f"Parallel workers:  {max_workers}", flush=True)

    if total_remaining == 0:
        print("All simulations are already complete!", flush=True)
        return

    completed = 0
    successful = 0
    failed = 0

    trials = iter(remaining_trials)

    write_out_header = not csv_path.exists() or csv_path.stat().st_size == 0
    write_fail_header = not failed_path.exists() or failed_path.stat().st_size == 0

    with open(csv_path, "a", newline="") as output_file, \
         open(failed_path, "a", newline="") as failed_file:

        writer = csv.writer(output_file)
        failed_writer = csv.writer(failed_file)

        if write_out_header:
            writer.writerow(headers)
        if write_fail_header:
            failed_writer.writerow(
                ["trial_index"] + parameter_headers + ["error"]
            )

        with ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:

            # Submit only max_workers jobs initially.
            futures = {}

            for _ in range(min(max_workers, total_remaining)):
                trial = next(trials)
                future = executor.submit(run_simulation, trial)
                futures[future] = trial

            while futures:
                done, _ = wait(
                    futures,
                    return_when=FIRST_COMPLETED
                )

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
                        failed_writer.writerow(
                            [index] + row + [error]
                        )
                        failed_file.flush()
                        failed += 1

                    completed += 1

                    if completed % 100 == 0 or completed == total_remaining:
                        print(
                            f"Session: {completed}/{total_remaining} | "
                            f"Overall: {len(already_done) + completed}/{total_all} | "
                            f"Successful: {successful} | "
                            f"Failed: {failed}",
                            flush=True
                        )

                    # Submit one new trial when a worker finishes.
                    next_trial = next(trials, None)

                    if next_trial is not None:
                        new_future = executor.submit(
                            run_simulation,
                            next_trial
                        )
                        futures[new_future] = next_trial

    print("\nFinished all simulations.", flush=True)
    print(f"Session Successful: {successful}", flush=True)
    print(f"Session Failed: {failed}", flush=True)
    print(f"Results: {csv_path.resolve()}", flush=True)

    if failed:
        print(
            f"Failed trials: {failed_path.resolve()}",
            flush=True
        )


if __name__ == "__main__":
    main()
