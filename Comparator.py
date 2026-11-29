from pathlib import Path
import subprocess
import sys
import numpy as np

bobs = [1,2,4,8][::-1]
a_cms = [-.6,-.4,-.2,-.1,0,.1,.2,.4,.6]
dampings = [0,.2,.4,.6,.8,1]

output_folder = "pendulum_output"

base_command = [
    sys.executable,
    "AnyPendulum_v2.py",
    "thetas=00",
    "methods=DOP853",
    "pivot=earthquake",
    "plot_show=False",
    'physical=True',
    "b_cm=1",
    f"output={output_folder}",
]

# 1. Run simulations
for a_cm in a_cms:
  cmd = base_command + [f"a_cm={a_cm}"]
  print(f"Running bob={a_cm}...")
  subprocess.run(cmd, check=True)