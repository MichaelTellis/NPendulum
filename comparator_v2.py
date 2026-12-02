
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

links_num = [2,3,4,5,6]
masses = [.25, .5, 1, 2, 4, 8, 16]
lengths = [.25, .5, 1, 2, 4, 8, 16]
a_cms = [-.6, -.4, -.2, 0, .2, .4, .6]
b_cms = [0, .2, .4, .6, .8, 1]
damping_values = [0, .2, .4, .6, .8, 1]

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
    "a_cm",
    "b_cm",
    "damping",
    "max_horizontal_acceleration",
    "max_resid_error"
]

parameter_headers = headers[:6]


# ------------------- Simulation -------------------

def run_simulation(trial):
    index, params = trial
    link, mass, length, a_cm, b_cm, damping = params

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
            f"a_cm={a_cm}",
            f"b_cm={b_cm}",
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
            a_cm,
            b_cm,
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
    combinations = list(product(
        links_num,
        masses,
        lengths,
        a_cms,
        b_cms,
        damping_values
    ))

    total = len(combinations)

    print(f"Total simulations: {total}", flush=True)
    print(f"Parallel workers: {max_workers}", flush=True)

    completed = 0
    successful = 0
    failed = 0

    trials = iter(enumerate(combinations))

    with open(csv_path, "w", newline="") as output_file, \
         open(failed_path, "w", newline="") as failed_file:

        writer = csv.writer(output_file)
        failed_writer = csv.writer(failed_file)

        writer.writerow(headers)
        failed_writer.writerow(
            ["trial_index"] + parameter_headers + ["error"]
        )

        with ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:

            # Submit only max_workers jobs initially.
            futures = {}

            for _ in range(min(max_workers, total)):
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

                    if completed % 100 == 0 or completed == total:
                        print(
                            f"Completed {completed}/{total} | "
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
    print(f"Successful: {successful}", flush=True)
    print(f"Failed: {failed}", flush=True)
    print(f"Results: {csv_path.resolve()}", flush=True)

    if failed:
        print(
            f"Failed trials: {failed_path.resolve()}",
            flush=True
        )


if __name__ == "__main__":
    main()
