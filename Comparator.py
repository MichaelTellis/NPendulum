import csv
from pathlib import Path
import subprocess
import sys
from itertools import product

links_num = list(range(1, 8))
masses = [.25, .5, 1, 2, 4, 8, 16]
lengths = [.25, .5, 1, 2, 4, 8, 16]
a_cms = [-.6, -.4, -.2, 0, .2, .4, .6]
b_cms = [0, .2, .4, .6, .8, 1]
damping_values = [0, .2, .4, .6, .8, 1]

output_folder = Path("pendulum_output")
output_folder.mkdir(parents=True, exist_ok=True)

base_command = [
    sys.executable,
    "AnyPendulum_v2.py",
    "thetas=0",
    "methods=DOP853",
    "pivot=earthquake",
    "plot_show=False",
    "run_phase_space=False",
    "physical=True",
    "end=60",
    f"output={output_folder}",
]

csv_path = Path("output.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "links", "mass", "length", "a_cm", "b_cm", "damping",
        "max_horizontal_acceleration", "max_resid_error"
    ])

    for link, mass, length, a_cm, b_cm, damping in product(
        links_num, masses, lengths, a_cms, b_cms, damping_values
    ):
        cmd = base_command + [
            f"links={link}",
            f"masses={mass}",
            f"lengths={length}",
            f"a_cm={a_cm}",
            f"b_cm={b_cm}",
            f"damping={damping}",
        ]

        print(
            f"Running: links={link}, mass={mass}, length={length}, "
            f"a_cm={a_cm}, b_cm={b_cm}, damping={damping}",
            flush=True
        )

        subprocess.run(cmd, check=True)

        with open(output_folder / "results.csv", newline="") as result_file:
            result = next(csv.DictReader(result_file))

        writer.writerow([
            link, mass, length, a_cm, b_cm, damping,
            float(result["max_horizontal_acceleration"]),
            float(result["max_resid_error"])
        ])

        f.flush()

print(f"Finished. Results saved to {csv_path}")