
# Pendulums & Earthquakes

This project focuses on pendulum behavior as a predictable behavior, utilizing energy, or more specifically the Lagrangian, instead of dynamics, to solve for pendulum motion where a closed form solution is often not feasible.

The code written utilizes this energy form for complex scenarios for pendulums to exist within, solving for the motion, with some estimated error, utilizing scipy intergration techniques. Example scenarios include friction within the pivot and free-moving pivot of predetermined acceleration, and thus path.

By focusing on the real-world scenario of damping or acting as a buffer against the impulse caused by earthquakes, our model can be evaluated for relevance and implications.

## Table of Contents
- [Project Description](#pendulums--earthquakes)
- [Installation](#installation)
- [Features](#features)
- [Usage & Examples](#usage--examples)
- [License](#license)
- [Authors](#authors)


## Installation

Necessary pip install for running the project
```bash
pip install numpy scipy matplotlib pypalettes pandas
```

## Features
Due to the varied condition variables that can be assigned to the pendulum system and environment, this project contains a variety of features useful to simulation and analysis.

For running individual simulations under a variety of conditions, Any_Pendulum_v2.py allows for scipy-solved initial value problems, visualizing the motion of the pendulum system while presenting additional information such as the horizontal acceleration and position of the bottom bob over time and energy conservation validations. Example tests can be seen in [Any_Pendulum_v2 Examples](#any_pendulum_v2-examples).

Comparator.py allows for the analysis/testing of a variety of conditions, iterating over all conditions, providing a full picture of pendulum behavior, primarily the maximum acceleration of the bottom bob, useful when minimizing the impulse on a system that is pendulum-isolated. Example tests can be seen in [Comparator Examples](#comparator-examples).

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
- **omegas**: the initial anglular velocity for each link around its center of mass, in degrees/second (left - negative, right - positive)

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
- **atol**: the relative tolerance used by the integration method (|a-b| <= atol + |b|*rtol)
- **trace_path**: a boolean defining whether to trace the path of the center of mass of the bottom pendulum
- **follow_pivot**: a boolean defining whether to center the top pivot in images

#### Simulation Output Variables
- **output**: a string establishing the output folder for all saved info
- **results_only**: a boolean defining whether to calculate metrics without generating plots or animations
- **save_images**: a boolean defining whether to save images and GIFs
- **gif**: a boolean defining whether to save GIFs, ignored if save_images="False"
- **gif_framerate**: an integer characterising the number of calculations saved and turned into images per simulated second for the GIF
- **run_phase_space**: a boolean defining whether to determine the phase space of the pendulum, displayed via GIF
- **playback**: a float describing the playback speed for GIFs
- **plot_show**: a boolean defining whether to show plots and animations

#### Other Variables
- **order**: an integer describing the order of the Taylor Approximation for the simulation ("None" for no approximation)
- **earthquake_data_folder**: a string defining the path for the acceleration files for historical events, providing the earthquake_specific files defining the pivot acceleration when pivot="earthquake" and earthquake="true"
- **earthquake_specific**: a string defining the path for the acceleration file for a historical events, important when pivot="earthquake" and earthquake="true"
- **IVP_test**: Replaces the equation solver/animator with a test of a certain integration method with the same initial conditions. This function iterates over tolerances and creates graphs that show various metrics of energy error and computational cost.
- **IVP_test_quick**: Replaces the equation solver/animator with a test of all integration methods with the same initial conditions. This function generates graphs that compares computational cost and energy error, over time and with comparison to one another.

### Any_Pendulum_v2 Examples
#### Example 1
Simple Pendulums: A 4 link simple pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg.
To run in command line:
- python3 AnyPendulum_v2.py links=4 thetas=90.0 length=1 mass=1 damping=0.0

expected result: 
(we should put a gif here with an animation of the expected output for each ex)

#### Example 2
Links of irregular extended bodies: A 4 link physical pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg. Instead, the center of mass of each body is located at x=0.4m and y=-0.5m relative to its own origin of the body's frame (located at the above pivot).
To run in command line:
- python3 AnyPendulum_v2.py physical=true links=4 thetas=90.0 length=1 mass=1 damping=0.0

#### Example 3
Earthquake simulation:  (idk never did this so once I can pull the codebase i will look -michael)
- python3 AnyPendulum_v2.py links=4 thetas=0.0 length=1 mass=1 earthquake=fake pivot=earthquake

#### Example 4
Simple Pendulums with damping: A 4 link simple pendulum system starting at rest lying 90 degrees from the vertical each with a length 1m and mass 1kg, with a damping coefficient of 0.3 (can be changed).
- python3 AnyPendulum_v2.py links=4 thetas=90.0 length=1 mass=1 damping=0.3

### Comparator Examples
#### Example 1
To compare the effect of 
## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Authors

- [@adlerbliske](https://github.com/adlerbliske)
- [@nolan-mccracken](https://github.com/nolan-mccracken)
- [@MichaelTellis](https://github.com/MichaelTellis)
- [@nehrlich146](https://github.com/nehrlich-boop)
- [@okrcgn](https://github.com/okrcgn)
- [@orencohen-a11y](https://github.com/orencohen-a11y)