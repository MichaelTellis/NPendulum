from pathlib import Path
import subprocess
import sys
import numpy as np

bobs = list(range(1,20))

output_folder = "pendulum_output"

base_command = [
    sys.executable,
    "AnyPendulum_v2.py",
    "thetas=00",
    "methods=DOP853",
    "pivot=earthquake",
    "plot_show=False",
    'physical=False',
    f"output={output_folder}",
]

# 1. Run simulations
for bob in bobs:
  cmd = base_command + [f"links={bob}"]
  print(f"Running bob={bob}...")
  subprocess.run(cmd, check=True)