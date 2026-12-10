
'''
AnyPendulum_v2.py - smulates an N-link pendulum with arbitrary masses, lengths, and initial conditions from the command line.

Type settings as name=value to change the default settings. Seperate using spaces. They can be in any order, and will use default settings if not specified. 

Lists use commas with no spaces.

For example, to simulate a 2-link pendulum with starting angle of 90 degrees for the first link and 0 degrees for the second link, using the DOP853 solver, run:
    python AnyPendulum_v2.py links=2 thetas=90,0 methods=DOP853 IVP_test_quick=True
Run  python AnyPendulum_v2.py help  to see every setting.
'''
import math
import csv
import time
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, cumulative_trapezoid
import matplotlib
import matplotlib.pyplot as plt
import argparse

import pendulum_library as pendulum
from pathlib import Path
import sys
from pprint import pprint


all_methods = ["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]
TOLS = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12] #adjustable: 1e-10 and 1e-12 omitted for speed

# ------------------- Configuration -------------------
#default config
DEFAULTS = {
    #pendulum setup
    "links": (4, "Number of pendulum links"),
    "masses": ([1.0], "Mass of each link"),
    "lengths": ([1.0], "Length of each link"),
    "moment_inertia_factor": ([0.08333], "Moment of inertial factor (multiply by mass * length**2 to get actual moment)"),
    "vertical": (False, "Initialize each link with its center of mass vertically below its pivot"),
    "physical": (False, "Whether to use physical pendulum model"),
    "a_cm": ([0.4], "with physical=true: sideways offset of center of mass"),
    "b_cm": ([0.5], "with physical=true: downward offset of center of mass"),
    #initial conditions
    "thetas": ([0.0], "Initial angles of each link DEGREES"),
    "omegas": ([0.0], "Initial angular velocities of each link, RAD/SEC"),
    #physics and taylor approx
    "pivot": ("none", "Pivot type: none, other (a_x = -t), or earthquake"),
    "earthquake": ("real", "Earthquake type: real or fake"),
    "pga": (0.3, "with earthquake=fake: peak ground acceleration in g"),
    "seed": (0, "with earthquake=fake: random seed for the simulated quake"),
    "earthquake_data_folder": ("Earthquake Acceleration Data", "Earthquake data folder path"),
    "earthquake_specific": ("RSN31_PARKF_C08050.AT2", "Earthquake file path"),
    "damping": (0.3, "Damping coefficient (0 for no damping)"),
    "order": ("none", "none = exact sol. Specifies order of taylor approx"),
    "g": (9.81, "Gravitational acceleration"),
    #time
    "start": (0.0, "Start time (s)"),
    "end": (60.0, "End time (s)"),
    "framerate": (60, "calculations per simulated second, this is how many points per step are saved"),
    #integration
    "methods": (["DOP853"], "solvers to run: all or any in " + ",".join(all_methods)),
    "rtol": (1e-10, "Relative tolerance for solvers"),
    "atol": (1e-12, "Absolute tolerance for solvers"),
    "IVP_test": (False, "Evaluate each  IVP method"),
    "IVP_test_quick": (False, "Evaluate all IVP methods together"),
    #output
    "output": ("pendulum_output", "Output folder"),
    "results_only": (False, "Calculate metrics without generating plots or animations"),
    "save_images": (False, "Whether to save images and GIFs"),
    "gif": (False, "Whether to make GIFs, note: GIFs are only made if save_images is True as well"),
    "gif_framerate": (40, "Framerate for GIFs"),
    "trace_path": (True, "Whether to trace the path of the pendulum"),
    "run_phase_space": (True, "Whether to determine the phase space of the pendulum."),
    "playback": (0.5, "Playback speed for GIFs"),
    "follow_pivot": (True, "Whether to follow the pivot point in the animation"),
    "plot_show": (True, "Whether to show plots and animations"),
    "wrap_angles": (True, "Whether to wrap angles to [-pi, pi] for plotting")
}
TRUE_VALUES = {"true", "1", "yes"}
FALSE_VALUES = {"false", "0", "no"}

#As permitted, AI wrote the validation functions: stop and print_help(): which are used a lot later.
def print_help():
    print(__doc__)
    print("Settings (name=default):")
    for name, (default, description) in DEFAULTS.items():
        if isinstance(default, list):
            default = ",".join(str(v) for v in default)
        print(f"  {name + '=' + str(default):<32} {description}")

def stop(message):
    sys.exit(f"Error: {message}\nRun  python AnyPendulum_v2.py help  to see every setting.")

def get_settings(argv=None):
    settings = {name: default for name, (default, _) in DEFAULTS.items()}
    for arg in argv:
        if arg.lower() == "help":
            print_help()
            sys.exit(0)
        if "=" not in arg:
            stop(f"'{arg}' format is name=value, for example: links=3.")
        name, text = arg.split("=", 1)

        
        if name not in settings:
            stop(f"Unknown setting '{name}'.")
        settings[name] = convert(name, text, DEFAULTS[name][0])
    return settings

def convert(name, text, default):
    if isinstance(default,bool):
        if text.lower() in TRUE_VALUES:
            return True
        elif text.lower() in FALSE_VALUES:
            return False
        else:
            stop(f"Wrong boolean value for '{name}': {text}. Use true/false, 1/0, yes/no.")
    elif isinstance(default, list):     
        return [convert(name,piece_of_text, default[0]) for piece_of_text in text.split(",")]
    #AI wrote this following section of the if statement since otherwise I was checking every single setting and that is dumb.
    try:
        return type(default)(text)
    except (ValueError, TypeError):
        stop(f"Invalid value for '{name}': '{text}'. Expected type: {type(default).__name__}.")
    
# ------------------- Validation -------------------
def validate_settings(settings):
    # Check that the number of links in the pendulum is at least 1
    N = settings["links"]
    if N < 1:
        stop("Number of links must be at least 1.")
    
    for arr_name in ["masses", "lengths", "thetas", "omegas", "a_cm", "b_cm"]:
        arr = settings[arr_name]

        # If only one value is provided, set all bobs to this characteristic value
        if len(arr) == 1:
            arr = np.full(N, arr[0])

        # If not, the total number of values must match number of bobs
        elif len(arr) != N:
            stop(f"Length of '{arr_name}' must be equal to number of links ({N}).")
        settings[arr_name] = np.array(arr, dtype=float)

    # Conv degree to rads
    settings["thetas"] = np.radians(settings["thetas"])  

    # Ensure that mass, moment of inertia, and length are both non-negative
    if np.any(settings["masses"] <= 0) or np.any(settings["lengths"] <= 0) or np.any(np.array(settings["moment_inertia_factor"]).astype(float) <= 0):
        raise ValueError("Invalid masses, lengths, or inertias.")

    # Establish trig approximation for simulation; none == no approximation
    if settings["order"] == "none":
        settings["order"] = None
    elif settings["order"].isdigit() and int(settings["order"]) >=1:
        settings["order"] = int(settings["order"])
    else:
        stop(f"Order is not valid, must be 'none' or a positive int.")

    # Earthquake validation
    if settings["pivot"] not in ("none", "other", "earthquake"):
        stop(f"Pivot type must be 'none', 'other', or 'earthquake'.")
    if settings["methods"] == ["all"]:
        settings["methods"] = all_methods
    else:
        for method in settings["methods"]:
            if method not in all_methods:
                stop(f"unknown integration method {method}. must be in this list: {all_methods}")

    # Ensure earthquake and damping parameters are within acceptible ranges
    if np.any(settings["pga"] < 0) or np.any(settings["damping"] < 0):
        raise ValueError("PGA and damping cannot be negative.")

    if settings["start"] >= settings["end"]:
        stop("Start time must be less than end time.")

    return settings

settings = get_settings(sys.argv[1:])
settings = validate_settings(settings)

if settings["earthquake"] not in ("real", "fake"):
    stop("Earthquake must be 'real' or 'fake'.")

if settings["pivot"] == "earthquake" and settings["earthquake"] == "real":
    if not (Path(settings["earthquake_data_folder"]) / settings["earthquake_specific"]).is_file():
        stop("Earthquake file does not exist.")

#--------- Get configuration -------------------

N = settings["links"]

masses = settings["masses"]
lengths = settings["lengths"]

initial_thetas = settings["thetas"]
initial_omegas = settings["omegas"]

ORDER =settings["order"]
PHYSICAL_PENDULUM = settings["physical"]
INITIALLY_VERTICAL = settings["vertical"]

# Reset for if not physical but point masses
if PHYSICAL_PENDULUM:
    # Local coordinates: +a to the right, +b down when theta = 0
    I_cm = masses * lengths**2 * settings["moment_inertia_factor"]
    a_cm = settings["a_cm"]
    b_cm = settings["b_cm"]
else:
    I_cm = np.zeros(N)
    a_cm = np.zeros(N)
    b_cm = lengths

if INITIALLY_VERTICAL:
    initial_thetas = -np.arctan2(a_cm, b_cm)

USE_EARTHQUAKE = settings["pivot"] == "earthquake"
USE_OTHER_ACCELERATION = settings["pivot"] == "other"
REAL_EARTHQUAKE = settings["earthquake"] == "real"
earthquake_specific = Path(settings["earthquake_data_folder"]) / settings["earthquake_specific"]
USE_DAMPING = settings["damping"] != 0 
DAMPING = settings["damping"]
PGA = settings["pga"]
SEED = settings["seed"]

FOLLOW_PIVOT = settings["follow_pivot"]
TRACE_PATH = settings["trace_path"]
PHASE = settings["run_phase_space"]
WRAP_ANGLES = settings["wrap_angles"]
GIF_FRAMERATE = settings["gif_framerate"]
SAVE_IMAGES = settings["save_images"]
SAVE_GIF = settings["gif"] and SAVE_IMAGES
METHOD = settings["methods"]
RUN_ALL = len(settings["methods"])>1 # runs all integration techniques
RESULTS_ONLY = settings["results_only"]

START, END, FRAMERATE, PLAY_BACK = settings["start"], settings["end"], settings["framerate"], settings["playback"]
RUNTIME = END - START
OUTPUT_FOLDER = Path(settings["output"])

G = settings["g"]
RTOL, ATOL = settings["rtol"], settings["atol"]
IVP_TEST = settings ["IVP_test"]
IVP_TEST_QUICK = settings ["IVP_test_quick"]

PLOT_SHOW = settings["plot_show"]
if not PLOT_SHOW:
    matplotlib.use("Agg")

# ------------------- Numerical Integration -------------------
# Times for which solve_ivp data is saved
t = np.linspace(START, END, int(RUNTIME*FRAMERATE))

# Initial state of the pendulum
y0 = np.column_stack((
    initial_thetas,
    initial_omegas
)).ravel()

# Inputs to solve_ivp for motion as a tuple
motion_args = (
    N, masses, I_cm, lengths, a_cm, b_cm,
    initial_thetas, ORDER, G,
    USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
    REAL_EARTHQUAKE, earthquake_specific,
    USE_DAMPING, DAMPING,
    PGA, SEED
)

solutions = {}
solver_runtimes = {}

for m in settings["methods"]:
    start_time = time.perf_counter()
    solutions[m] = solve_ivp(
        pendulum.motion,    # Function for solving motion
        (START, END),       # Time range for solving motion
        y0,                 # Initial state conditions
        t_eval=t,           # Times for which solve_ivp data is saved
        method=m,           # solve_ivp integration method
        rtol=RTOL,          # relative tolerance for each time step
        atol=ATOL,          # total tolerance for all time steps combined
        args=motion_args    # input arguments for pendulum.motion
    )

    # Get change in time for solver for runtime evaluation
    solver_runtimes[m] = time.perf_counter() - start_time

# ------------------- High-Accuracy Reference -------------------

if RUN_ALL:
    reference = solve_ivp(
        pendulum.motion, (START, END), y0, t_eval=t,
        method="DOP853", rtol=1e-12, atol=1e-14,
        args=motion_args
    )
    if not reference.success:
        raise RuntimeError(f"Reference integration failed: {reference.message}")
    theta_reference = reference.y[0::2]


# ------------------- Creating Plots -------------------

angular_errors = []
function_evaluations = []
errors = []

for method, solution in solutions.items():
    print(f"Processing {method}")

    if not solution.success:
        print(f"{method} failed: {solution.message}")
        angular_errors.append(np.nan)
        errors.append(np.nan)
        function_evaluations.append(solution.nfev)
        continue

    method_folder = OUTPUT_FOLDER / method
    method_folder.mkdir(parents=True, exist_ok=True)

    function_evaluations.append(solution.nfev)

    if RUN_ALL:
        angle_difference = np.arctan2(
            np.sin(solution.y[0::2] - theta_reference),
            np.cos(solution.y[0::2] - theta_reference)
        )
        mean_squared_error = np.mean(angle_difference**2, axis=0)
        angular_errors.append(np.sqrt(
            np.trapezoid(mean_squared_error, x=solution.t)
            / (solution.t[-1] - solution.t[0])
        ))

    if RESULTS_ONLY:
        max_horizontal_acceleration, max_resid_error = (
            pendulum.simulation_metrics(
                N, solution,
                masses, I_cm, lengths, a_cm, b_cm,
                G, None,
                USE_EARTHQUAKE, USE_OTHER_ACCELERATION, REAL_EARTHQUAKE, earthquake_specific,
                USE_DAMPING, DAMPING,
                FOLLOW_PIVOT, TRACE_PATH, PHASE,
                FRAMERATE, GIF_FRAMERATE, PLAY_BACK, RESULTS_ONLY,
                errors, motion_args, PGA, SEED, wrap_angles=WRAP_ANGLES
            )
        )

        OUTPUT_FOLDER.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            OUTPUT_FOLDER / "results.csv",
            "w",
            newline=""
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "max_horizontal_acceleration",
                "max_resid_error"
            ])

            writer.writerow([
                max_horizontal_acceleration,
                max_resid_error
            ])

        print(
            f"Maximum horizontal acceleration: "
            f"{max_horizontal_acceleration:.6f} m/s^2"
        )

        print(
            f"Maximum energy residual: "
            f"{max_resid_error:.6e} J"
        )

        continue

    fig, fig_angles, fig_energy, fig_x, fig_angular_x, animation, fig_phase, animation_phase, fig_combined, combined_animation, max_bottom_angular_acceleration, max_resid_error = pendulum.simulation_metrics(
        N, solution, masses, I_cm, lengths, a_cm, b_cm,
        G, ORDER,
        USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
        REAL_EARTHQUAKE, earthquake_specific,
        USE_DAMPING, DAMPING,
        FOLLOW_PIVOT, TRACE_PATH, PHASE,
        FRAMERATE, GIF_FRAMERATE, PLAY_BACK, RESULTS_ONLY,
        errors, motion_args, PGA, SEED, wrap_angles=WRAP_ANGLES
    )

    with open(OUTPUT_FOLDER / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "max_horizontal_acceleration",
            "max_resid_error"
        ])
        writer.writerow([
            max_bottom_angular_acceleration,
            max_resid_error
        ])

    if SAVE_IMAGES:
        # Save all static plots
        fig_angles.savefig(
            method_folder / "angles.png",
            dpi=300, bbox_inches="tight"
        )

        fig_energy.savefig(
            method_folder / "energy.png",
            dpi=300, bbox_inches="tight"
        )

        fig_x.savefig(
            method_folder / "x_position.png",
            dpi=300, bbox_inches="tight"
        )

        fig_angular_x.savefig(
            method_folder / "x_angular_acceleration.png",
            dpi=300, bbox_inches="tight"
        )

    if SAVE_GIF:
        # Save pendulum animation as GIF
        print(f"Saving {method} GIF...", flush=True)
        animation.save(
            method_folder / "pendulum.gif",
            writer="pillow",
            fps=FRAMERATE * PLAY_BACK / max(1, round(FRAMERATE / GIF_FRAMERATE)),
            dpi=80
        )

        if PHASE:
            # Save pendulum phase space animation as GIF
            print(f"Saving {method} Phase Space GIF...", flush=True)
            animation_phase.save(
                method_folder / "pendulum_phase.gif",
                writer="pillow",
                fps=FRAMERATE * PLAY_BACK / max(1, round(FRAMERATE / GIF_FRAMERATE)),
                dpi=80
            )

            # Save pendulum phase space animation as GIF
            print(f"Saving {method} Combined Pendulum & Phase Space GIF...", flush=True)
            combined_animation.save(
                method_folder / "combined_pendulum_phase.gif",
                writer="pillow",
                fps=FRAMERATE * PLAY_BACK / max(1, round(FRAMERATE / GIF_FRAMERATE)),
                dpi=80
            )

        print(f"Finished {method} GIFs.", flush=True)
    if PLOT_SHOW:
        plt.show()

    plt.close('all')

# ------------------- Solver Accuracy Comparison -------------------
if RUN_ALL: pendulum.solver_accuracy(settings["methods"], angular_errors, errors, solver_runtimes, function_evaluations, OUTPUT_FOLDER)

print("Finished all simulations.")
if SAVE_IMAGES:
    print(f"All output saved to {OUTPUT_FOLDER.resolve()}")

if PLOT_SHOW:
    plt.show()
plt.close('all')

if IVP_TEST_QUICK:
    print("IVP testing begun.")
    pendulum.test_method(
        settings['methods'][0],
        START,
        END,
        TOLS,
        y0,
        motion_args,
        masses,
        I_cm,
        lengths,
        a_cm,
        b_cm,
        G,
    )  # Works for any method obviously

if IVP_TEST:
    all_results = {}

    for method in all_methods:

        print(f"\nStarting simulation: {method}", flush=True)

        result = pendulum.test_method(method, START, END, TOLS, y0, motion_args, masses, I_cm, lengths, a_cm, b_cm, G)

        if result is not None:
            all_results[method] = result

        print(f"Finished simulation: {method}", flush=True)


    if not all_results:
        raise RuntimeError("No integration methods completed successfully.")

    comparison_df = pd.DataFrame([
        data["results"]
        for data in all_results.values()
    ])

    # ------------------- Energy Error vs Time -------------------

    plt.figure(figsize=(12, 6))

    for method, data in all_results.items():
        plt.plot(
            data["time"],
            data["errors"],
            label=method
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Relative Energy Error")
    plt.title(f"Energy Conservation Comparison (rtol={RTOL:.0e})")
    plt.yscale("symlog", linthresh=1e-14)
    plt.legend()
    plt.grid()
    plt.tight_layout()


    # ------------------- Total Energy -------------------

    plt.figure(figsize=(12, 6))

    for method, data in all_results.items():
        plt.plot(
            data["time"],
            data["energy"]["Total"],
            label=method
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Total Energy (J)")
    plt.title("Total Energy Comparison")
    plt.legend()
    plt.grid()
    plt.tight_layout()


    # ------------------- Computational Cost vs Accuracy -------------------

    error_column = "99th Percentile Absolute Energy Error"

    plt.figure(figsize=(10, 6))

    plt.scatter(
        comparison_df["Function Evaluations"],
        comparison_df[error_column]
    )

    for _, row in comparison_df.iterrows():
        plt.annotate(
            row["Method"],
            (row["Function Evaluations"], row[error_column]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.xlabel("Number of Function Evaluations")
    plt.ylabel("99th Percentile Absolute Energy Error")
    plt.title("Computational Cost vs Energy Accuracy")
    plt.yscale("log")
    plt.xscale("log")
    plt.grid(True, which="both")
    plt.tight_layout()


    # ------------------- Runtime vs Accuracy -------------------

    plt.figure(figsize=(10, 6))

    plt.scatter(
        comparison_df["Execution Time (s)"],
        comparison_df[error_column]
    )

    for _, row in comparison_df.iterrows():
        plt.annotate(
            row["Method"],
            (row["Execution Time (s)"], row[error_column]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.xlabel("Execution Time (s)")
    plt.ylabel("99th Percentile Absolute Energy Error")
    plt.title("Execution Time vs Energy Accuracy")
    plt.yscale("log")
    plt.xscale("log")
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.show()

    print("\nINTEGRATION METHOD COMPARISON")
    print(comparison_df.to_string(index=False))