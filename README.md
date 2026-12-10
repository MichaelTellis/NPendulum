# **Note:** The maintained version of this project can be found [here](https://github.com/nolan-mccracken/Pendulums-and-Earthquakes)

# Pendulums & Earthquakes

This project focuses on pendulum behavior as a predictable behavior, utilizing energy, or more specifically the Lagrangian, instead of dynamics, to solve for pendulum motion where a closed form solution is often not feasible.

The code written utilizes this energy form for complex scenarios for pendulums to exist within, solving for the motion, with some estimated error, utilizing scipy integration techniques. Example scenarios include friction within the pivot and free-moving pivot of predetermined acceleration, and thus path.

By focusing on the real-world scenario of damping or acting as a buffer against the impulse caused by earthquakes, our model can be evaluated for relevance and implications.

## Table of Contents
- [Project Description](#pendulums--earthquakes)
- [Installation](#installation)
- [Features](#features)
- [Usage & Examples](#usage--examples)
- [License](#license)
- [Authors](#authors)


## Installation

Uses **Python 3.13**.

1. Create a virtual environment inside project folder:

   ```
   python3.13 -m venv .venv
   ```

2. Activate virtual environment:

   ```
   source .venv/bin/activate        # macOS / Linux
   .venv\Scripts\activate           # Windows
   ```

3. Install required dependencies:

   ```
   pip install -r requirements.txt
   ```

To see all available settings you can adjust:

```
python AnyPendulum_v2.py help
```

Refer to [**AnyPendulum_v2 Examples**](#anypendulum_v2-examples) to see example simulations to run.


## Features
Due to the varied condition variables that can be assigned to the pendulum system and environment, this project contains a variety of features useful to simulation and analysis.

For running individual simulations under a variety of conditions, [AnyPendulum_v2.py](AnyPendulum_v2.py) allows for scipy-solved initial value problems, visualizing the motion of the pendulum system while presenting additional information such as the horizontal acceleration and position of the bottom bob over time and energy conservation validations. Example tests can be seen in [AnyPendulum_v2 Examples](#anypendulum_v2-examples).

[Comparator.py](Comparator.py) allows for the analysis/testing of a variety of conditions, iterating over all conditions, providing a full picture of pendulum behavior, primarily the maximum acceleration of the bottom bob, useful when minimizing the impulse on a system that is pendulum-isolated. Example tests can be seen in [Comparator Examples](#comparator-examples).

Testing of integration techniques (Oren)...

## Usage & Examples

### Important Variables
For running the pendulum algorithm, there are a variety of manipulable variables, allowing for varied environments/conditions.

#### Pendulum Physical Variables
- **links**: an integer describing the number of pendulum links
- **masses**: a float describing the mass of each link in kg
- **lengths**: a float describing the length, or the distance between pivots
- **moment_inertia_factor**: a factor describing the moment of inertia, calculated by multiplying by length and mass
- **a_cm**: horizontal relative position of the center of mass, in meters (left - negative, right - positive)
- **b_cm**: vertical relative position of the center of mass, in meters (up - negative, down - positive)

#### Initial State Condition Variables
- **thetas**: the initial angle with respect to the vertical each link, in degrees (left - negative, right - positive)
- **omegas**: the initial angular velocity for each link around its center of mass, in radians/second (left - negative, right - positive)

#### External Force Variables
- **pivot**: a state of movement for the top pivot in the pendulum system ("none" for no pivot acceleration, "other" for a defined acceleration, "earthquake" for an earthquake defined acceleration)
- **earthquake**: a state of pivot movement, ignored if pivot != "earthquake", defined as "real" or "fake", the former using quantitative measurements of acceleration for historical events and the latter using an earthquake model
- **pga**: the peak ground acceleration in g for the modeled earthquake
- **seed**: random seed for the simulated earthquake
- **damping**: a float describing the damping coefficient for Rayleigh Damping (0 for no damping)
- **g**: a float describing the gravitational acceleration felt by all pendulums

#### Simulation Variables
- **start**: a float describing the start time for the simulation
- **end**: a float describing the end time for the simulation
- **framerate**: an integer characterising the number of calculations saved per simulated second
- **methods**: a list of IVP methods used for solving the equations of motion resulting from initial conditions
- **rtol**: the relative tolerance used by the integration method, controls significant figures
- **atol**: the absolute tolerance used by the integration method (|a-b| <= atol + |b|*rtol)
- **trace_path**: a boolean defining whether to trace the path of the center of mass of the bottom pendulum
- **follow_pivot**: a boolean defining whether to center the top pivot in images

#### Simulation Output Variables
- **output**: a string establishing the output folder for all saved info
- **results_only**: a boolean defining whether to calculate metrics without generating plots or animations
- **save_images**: a boolean defining whether to save images and GIFs
- **gif**: a boolean defining whether to save GIFs, ignored if save_images="False"
- **gif_framerate**: an integer characterising the number of calculations saved and turned into images per simulated second for the GIF
- **run_phase_space**: a boolean defining whether to determine the phase space of the pendulum, displayed via GIF
- **wrap_angles**: a boolean defining whether to wrap the phase space angles to the range -π to π (default true). Only changes the plot when a link rotates past ±π; set to false to plot the total angle, including full rotations
- **playback**: a float describing the playback speed for GIFs
- **plot_show**: a boolean defining whether to show plots and animations

#### Other Variables
- **order**: an integer describing the order of the Taylor Approximation for the simulation ("none" for no approximation)
- **earthquake_data_folder**: a string defining the path for the acceleration files for historical events, providing the earthquake_specific files defining the pivot acceleration when pivot="earthquake" and earthquake="real"
- **earthquake_specific**: a string defining the path for the acceleration file for a historical events, important when pivot="earthquake" and earthquake="real"
- **IVP_test_quick**: Replaces the equation solver/animator with a test of a certain integration method with the same initial conditions. This function iterates over tolerances and creates graphs that show various metrics of energy error and computational cost.
- **IVP_test**: Replaces the equation solver/animator with a test of all integration methods with the same initial conditions. This function generates graphs that compares computational cost and energy error, over time and with comparison to one another.

### AnyPendulum_v2 Examples
#### Example 1
Simple Pendulums: A 4 link simple pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg.
To run in command line:
```
python3 AnyPendulum_v2.py links=4 thetas=90.0 lengths=1 masses=1 damping=0.0 save_images=true gif=true end=20 wrap_angles=true
```

The outer links flip all the way over in this example, so the phase space wraps each angle to the range -π to π (`wrap_angles=true`): a trail that leaves one side of the plot continues from the other. Set `wrap_angles=false` to plot the total angle instead, which keeps counting up or down with each rotation.

Expected output (pendulum and phase space):

![Example 1: simple pendulum, no damping](GIFs_for_readme/default_simple_combined_pendulum_phase.gif)

#### Example 2
Physical Pendulums, links of irregular extended bodies: A 4 link physical pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg. Instead, the center of mass of each body is located 0.4 m to the side (a_cm=0.4) and 0.5 m down (b_cm=0.5) from its own origin of the body's frame (located at the above pivot).
To run in command line:
```
python3 AnyPendulum_v2.py physical=true links=4 thetas=90.0 lengths=1 masses=1 damping=0.0 save_images=true gif=true end=20 wrap_angles=true
```

As in Example 1, the phase space angles are wrapped to -π to π.

Expected output (pendulum and phase space):

![Example 2: physical pendulum, no damping](GIFs_for_readme/default_physical_combined_pendulum_phase.gif)

#### Example 3
Simulated earthquake: A 4 link simple pendulum system starting at rest, hanging straight down, each link with a length of 1 m and mass of 1 kg. The top pivot is shaken horizontally by a simulated earthquake with a peak ground acceleration of 0.5 g, and a light damping coefficient of 0.05. The ground motion is generated from a Kanai-Tajimi spectrum with random phases (models soil shaking as a damped-driven harmonic oscillator). Using the same `seed` reproduces the exact same earthquake every run; changing it gives a different earthquake with the same strength and frequency contents.
To run in command line:
```
python3 AnyPendulum_v2.py links=4 thetas=0.0 lengths=1 masses=1 pivot=earthquake earthquake=fake seed=0 pga=0.5 damping=0.05 save_images=true gif=true plot_show=true end=20
```

Expected output (pendulum and phase space):

![Example 3: simulated earthquake](GIFs_for_readme/sim_earthquake_combined_pendulum_phase.gif)

#### Example 4
Simple Pendulum System Dynamics Under Real Earthquake: A 4 link simple pendulum system starting at rest, hanging straight down, each link with a length of 1 m and mass of 1 kg, with a light damping coefficient of 0.05. The top pivot is shaken horizontally by the recorded ground acceleration from the 1966 Parkfield, California earthquake (saved as RSN31 in Earthquake Acceleration Data). The record lasts about 26 seconds and peaks at 0.25 g around 4.7 seconds in; the simulation covers the first 20 seconds, which contain about 99% of the record's shaking. Other records can be used by placing their `.AT2` acceleration file in the `Earthquake Acceleration Data` folder and setting `earthquake_specific` to its file name.
To run in command line: 
```
python3 AnyPendulum_v2.py pivot=earthquake earthquake=real earthquake_specific=RSN31_PARKF_C08050.AT2 damping=0.05 save_images=true gif=true plot_show=true end=20 links=4 thetas=0.0 lengths=1 masses=1
```

Expected output (pendulum and phase space):

![Example 4: real earthquake (1966 Parkfield)](GIFs_for_readme/real_earthquake_combined_pendulum_phase.gif)

#### Example 5
Simple Pendulums with damping: A 4 link simple pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg, with a damping coefficient of 0.3 (changed using damping=float).
To run in command line:
```
python3 AnyPendulum_v2.py links=4 thetas=90.0 lengths=1 masses=1 damping=0.3 save_images=true gif=true end=20
```

Expected output (pendulum and phase space):

![Example 5: simple pendulum with damping 0.3](GIFs_for_readme/damping_simple_combined_pendulum_phase.gif)

### Comparator Examples
To compare the effect of different parameters on the overall pendulum behavior, this code iterates over parameters selected. Running in the terminal prompts the entering of varied parameters for testing.
To run in command line:
```
python3 Comparator_v2.py
```
```
Enter values of links to test (press Enter to skip)
Values separated by commas (no spaces)
Link count? 1,3,5

Enter values of masses to test (press Enter to skip)
Values separated by commas (no spaces)
Mass (kg)? .3,15,7

Enter values of lengths to test (press Enter to skip)
Values separated by commas (no spaces)
Pendulum length (m)? .1,.7,3

Enter values of moment_inertia_factors to test (press Enter to skip)
Values separated by commas (no spaces)
Moment of Inertia Factor? .125

Enter values of a_cm to test (press Enter to skip)
Values separated by commas (no spaces)
Horizontal COM shift (m)? 0

Enter values of b_cm to test (press Enter to skip)
Values separated by commas (no spaces)
Vertical COM shift (m)? 0

Enter values of thetas to test (press Enter to skip)
Values separated by commas (no spaces)
Initial Angles (degrees)? 90

Enter values of omegas to test (press Enter to skip)
Values separated by commas (no spaces)
Initial Angular Velocity (degrees/second)? 0

Enter values of pga to test (press Enter to skip)
Values separated by commas (no spaces)
PGA (x gravity)? .3,.5,.7

Enter values of seed to test (press Enter to skip)
Values separated by commas (no spaces)
Seed for solving? 1,2,3,4

Enter values of damping to test (press Enter to skip)
Values separated by commas (no spaces)
Damping factor? .3,.6

Selected parameters: {'links': [1, 3, 5], 'masses': [0.3, 7.0, 15.0], 'lengths': [0.1, 0.7, 3.0], 'moment_inertia_factors': [0.125], 'a_cm': [0.0], 'b_cm': [0.0], 'thetas': [90.0], 'omegas': [0.0], 'pga': [0.3, 0.5, 0.7], 'seed': [1, 2, 3, 4], 'damping': [0.3, 0.6]}

Total simulations: 648
Already completed: 0
Remaining to run:  648
Parallel workers:  9
```

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Authors

- [@adlerbliske](https://github.com/adlerbliske)
- [@nolan-mccracken](https://github.com/nolan-mccracken)
- [@MichaelTellis](https://github.com/MichaelTellis)
- [@nehrlich146](https://github.com/nehrlich-boop)
- [@okrcgn](https://github.com/okrcgn)
- [@orencohen-a11y](https://github.com/orencohen-a11y)
