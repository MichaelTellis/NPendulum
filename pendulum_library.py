import math
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pypalettes import load_cmap
from pathlib import Path
from realsimquake import load_real_quake, simulate_earthquake
from functools import lru_cache
import time
import pandas as pd

# Taylor approximation for sin and cos
def trig(theta, order=None):
    """
    Return approximations to sin(theta), cos(theta).

    order=None uses exact NumPy trigonometric functions.

    For integer order, retain polynomial terms up to
    the specified degree.

    QUADRANT_REDUCTION controls whether the argument
    is reduced before Taylor evaluation.
    """
    theta = np.asarray(theta, dtype=float)

    if order is None:
        return np.sin(theta), np.cos(theta)

    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError(
            "ORDER must be a positive integer or None."
        )

    # Quadrant reduction
    quadrant = np.rint(
        theta / (np.pi/2)
    ).astype(np.int64)
    r = theta - quadrant*(np.pi/2)

    s = np.zeros_like(r, dtype=float)
    c = np.zeros_like(r, dtype=float)

    for i in range((order + 1)//2):
        s += (
            (-1)**i * r**(2*i + 1)
            / math.factorial(2*i + 1)
        )

    for i in range(order//2 + 1):
        c += (
            (-1)**i * r**(2*i)
            / math.factorial(2*i)
        )

    q = quadrant % 4

    sine = np.select(
        [q == 0, q == 1, q == 2, q == 3],
        [s, c, -s, -c]
    )

    cosine = np.select(
        [q == 0, q == 1, q == 2, q == 3],
        [c, -s, -c, s]
    )

    return sine, cosine

# ------------------- Pivot Acceleration -------------------

@lru_cache(maxsize=16)
def _load_earthquake_data(real_earthquake, earthquake_specific, pga_g, seed):
    """Cached loader. Arguments must be hashable (no arrays), which is why the
    cache lives on this function and not on the Earthquake class."""
    if real_earthquake:
        EQ_t, EQ_a = load_real_quake(earthquake_specific)
    else:
        EQ_t, EQ_a = simulate_earthquake(pga_g=pga_g, seed=seed)

    return np.asarray(EQ_t), np.asarray(EQ_a)


class Earthquake:
    def __init__(self, t=None, real_earthquake=True, earthquake_specific: Path = None, pga_g=0.3, seed=0):
        self.t = t
        self.real_earthquake = real_earthquake
        self.earthquake_specific = earthquake_specific
        self.pga_g = pga_g
        self.seed = seed


    def earthquake_data(self):
        return _load_earthquake_data(
            self.real_earthquake, self.earthquake_specific, self.pga_g, self.seed
        )


    def earthquake(self):
        EQ_t, EQ_a = self.earthquake_data()

        t = np.asarray(self.t, dtype=float)
        ax = np.interp(t, EQ_t, EQ_a, left=0.0, right=0.0)

        return ax, np.zeros_like(t, dtype=float)


class AcceleratedMotion:
    def __init__(self, USE_EARTHQUAKE, USE_OTHER_ACCELERATION, real_earthquake = True, earthquake_specific: Path = None, pga_g=0.3, seed=0):
        self.USE_EARTHQUAKE = USE_EARTHQUAKE
        self.USE_OTHER_ACCELERATION = USE_OTHER_ACCELERATION
        self.real_earthquake = real_earthquake
        self.earthquake_specific = earthquake_specific
        self.pga_g = pga_g
        self.seed = seed


    def acceleration(self, t):
        """
        If USE_EARTHQUAKE, alternative accelerations are ignored.
        If USE_EARTHQUAKE is True, either a specific earthquake acceleration file is selected
        or a modeled acceleration is created.
        """
        def other_acceleration(t):
            t = np.asarray(t)
            return -t, np.zeros_like(t, dtype=float)

        if self.USE_EARTHQUAKE:
            return Earthquake(t, self.real_earthquake, self.earthquake_specific, self.pga_g, self.seed).earthquake()

        if self.USE_OTHER_ACCELERATION:
            return other_acceleration(t)

        else:
            return (0.0, 0.0)


    def pivot_trajectory(self, t, x0=0.0, y0=0.0, vx0=0.0, vy0=0.0):
        t = np.asarray(t, dtype=float)

        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("t must be a strictly increasing array.")

        ax, ay = self.acceleration(t)

        ax = np.broadcast_to(ax, t.shape)
        ay = np.broadcast_to(ay, t.shape)

        vx = vx0 + cumulative_trapezoid(ax, t, initial=0.0)
        vy = vy0 + cumulative_trapezoid(ay, t, initial=0.0)

        x = x0 + cumulative_trapezoid(vx, t, initial=0.0)
        y = y0 + cumulative_trapezoid(vy, t, initial=0.0)

        return x, y

# ------------------- Derived Matrix Equations -------------------

class SolverMatrix:
    def __init__(self, link_count, masses, I_cm, lengths, a_cm, b_cm, thetas, order):
        self.link_count = link_count
        self.masses = masses
        self.I_cm = I_cm
        self.lengths = lengths
        self.a_cm = a_cm
        self.b_cm = b_cm
        self.thetas = thetas
        self.order = order

    def dd_theta_matrix(self):
        N = self.link_count
        matrix = np.zeros((N, N))

        for k in range(N):
            for j in range(N):

                # Rotational inertia about center of mass
                if k == j:
                    matrix[k, j] = self.I_cm[k]

                # Translational inertia contributions
                for n in range(max(k, j), N):
                    theta_nk = PendulumGeometry(self.a_cm, self.b_cm, thetas=self.thetas).angle_defined(k, n)
                    theta_nj = PendulumGeometry(self.a_cm, self.b_cm, thetas=self.thetas).angle_defined(j, n)

                    length_nk = PendulumGeometry(self.a_cm, self.b_cm, lengths=self.lengths).length_defined(k, n)
                    length_nj = PendulumGeometry(self.a_cm, self.b_cm, lengths=self.lengths).length_defined(j, n)

                    matrix[k, j] += (
                        self.masses[n]
                        * length_nk
                        * length_nj
                        * trig(
                            theta_nk - theta_nj, self.order
                        )[1]
                    )

        return matrix


    def d_theta_matrix(self):
        N = self.link_count
        matrix = np.zeros((N, N))

        for k in range(N):
            for j in range(N):

                for n in range(max(k, j), N):

                    theta_nk = PendulumGeometry(self.a_cm, self.b_cm, thetas=self.thetas).angle_defined(k, n)
                    theta_nj = PendulumGeometry(self.a_cm, self.b_cm, thetas=self.thetas).angle_defined(j, n)

                    length_nk = PendulumGeometry(self.a_cm, self.b_cm, lengths=self.lengths).length_defined(k, n)
                    length_nj = PendulumGeometry(self.a_cm, self.b_cm, lengths=self.lengths).length_defined(j, n)

                    matrix[k, j] += (
                        self.masses[n]
                        * length_nk
                        * length_nj
                        * trig(
                            theta_nk - theta_nj, self.order
                        )[0]
                    )

        return matrix


    def theta_matrix(self, t, g=9.81, use_earthquake=False, use_other_acceleration = False, real_earthquake = True, earthquake_specific: Path = None, pga_g=0.3, seed=0):
        N = len(self.masses)
        vector = np.zeros(N)

        ax, ay = AcceleratedMotion(use_earthquake, use_other_acceleration, real_earthquake, earthquake_specific, pga_g, seed).acceleration(t)

        for k in range(N):
            for n in range(k, N):

                theta_nk = PendulumGeometry(self.a_cm, self.b_cm, thetas=self.thetas).angle_defined(k, n)
                length_nk = PendulumGeometry(self.a_cm, self.b_cm, lengths=self.lengths).length_defined(k, n)

                vector[k] += (
                    self.masses[n]
                    * length_nk
                    * ax * trig(theta_nk, self.order)[1]
                    + self.masses[n]
                    * length_nk
                    * (ay + g) * trig(theta_nk, self.order)[0]
                )

        return vector


    def applied_torques(self, t, theta_dots, USE_DAMPING, DAMPING):
        """
        Applied torque separate from gravity
        """
        # Rayleigh Dissipation
        if USE_DAMPING:
            rayleigh_dissipation =  - DAMPING * theta_dots
        else:
            rayleigh_dissipation = np.zeros_like(theta_dots, dtype=float)
        # Extra torque
        extra_torque = 0.0

        return rayleigh_dissipation + extra_torque

# ------------------- Equations of Motion -------------------

def motion(t, state, link_count, masses, I_cm, lengths, a_cm, b_cm,
        thetas, ORDER, G, USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
        real_earthquake, earthquake_specific,
        USE_DAMPING, DAMPING, pga_g=0.3, seed=0):

    # Initial state conditions
    thetas = state[0::2]
    theta_dots = state[1::2]

    matrices = SolverMatrix(link_count, masses, I_cm, lengths, a_cm, b_cm, thetas, ORDER)
    A = matrices.dd_theta_matrix()

    B = matrices.d_theta_matrix()

    C = matrices.theta_matrix(
        t=t, g=G,
        use_earthquake=USE_EARTHQUAKE,
        use_other_acceleration=USE_OTHER_ACCELERATION,
        real_earthquake=real_earthquake, earthquake_specific=earthquake_specific,
        pga_g=pga_g, seed=seed
    )

    F = matrices.applied_torques(t, theta_dots, USE_DAMPING, DAMPING)

    theta_ddot = np.linalg.solve(
        A,
        F - B @ (theta_dots**2) - C
    )

    derivative = np.empty_like(state)
    derivative[0::2] = theta_dots
    derivative[1::2] = theta_ddot

    return derivative

# ------------------- Geometry for Visualization -------------------

class PendulumGeometry():
    def __init__(self, a_cm, b_cm, thetas=None, lengths=None):
        self.thetas = thetas
        self.a_cm = a_cm
        self.b_cm = b_cm
        self.lengths = lengths

        self.R = np.hypot(self.a_cm, self.b_cm)
        self.phi = np.arctan2(self.a_cm, self.b_cm)

    # ------------------- Adjusted Length and Angles -------------------

    def length_defined(self, index, pendulum_number):
        if index < pendulum_number:
            return self.lengths[index]
        elif index == pendulum_number:
            distance_to_cm = (self.a_cm[index] ** 2 + self.b_cm[index] ** 2) ** (1/2)
            return distance_to_cm
        elif index > pendulum_number:
            return 0


    def angle_defined(self, index, pendulum_number):
        if index < pendulum_number:
            return self.thetas[index]
        elif index == pendulum_number:
            phi = math.atan2(self.a_cm[index], self.b_cm[index])
            return self.thetas[index] + phi
        elif index > pendulum_number:
            return 0

    # Adjustment factor for physical pendulums
    def geometry(self):
        n = len(self.thetas)

        s, c = np.sin(self.thetas), np.cos(self.thetas)

        joint = np.zeros((n + 1, 2))
        com = np.zeros((n, 2))

        for k in range(n):
            com[k] = joint[k] + np.array([
                self.a_cm[k] * c[k] + self.b_cm[k] * s[k],
                self.a_cm[k] * s[k] - self.b_cm[k] * c[k]
            ])

            joint[k + 1] = joint[k] + self.lengths[k] * np.array([
                s[k], -c[k]
            ])

        return com, joint

# ------------------- Energy -------------------

def relative_energy(state, link_count, masses, I_cm, lengths, a_cm, b_cm, G):
    thetas = state[0::2]
    theta_dots = state[1::2]

    A = SolverMatrix(link_count, masses, I_cm, lengths, a_cm, b_cm, thetas, order=None).dd_theta_matrix()

    T = 0.5 * theta_dots @ A @ theta_dots

    com, _ = PendulumGeometry(a_cm, b_cm, thetas, lengths).geometry()
    V = G * masses @ com[:, 1]

    return T, V, T + V


def power_balance(link_count, t, state, masses, I_cm, lengths, a_cm, b_cm,
        USE_EARTHQUAKE, USE_OTHER_ACCELERATION, USE_DAMPING, DAMPING,
        real_earthquake = True, earthquake_specific: Path = None, pga_g=0.3, seed=0):
    thetas = state[0::2]
    theta_dots = state[1::2]

    ax, ay = AcceleratedMotion(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, real_earthquake, earthquake_specific, pga_g, seed).acceleration(t)

    R = PendulumGeometry(a_cm, b_cm).R
    phi = PendulumGeometry(a_cm, b_cm).phi

    P_pivot = 0.0

    for k in range(len(masses)):
        vx = (
            np.sum(
                lengths[:k] * np.cos(thetas[:k])
                * theta_dots[:k]
            )
            + R[k] * np.cos(thetas[k] + phi[k])
            * theta_dots[k]
        )

        vy = (
            np.sum(
                lengths[:k] * np.sin(thetas[:k])
                * theta_dots[:k]
            )
            + R[k] * np.sin(thetas[k] + phi[k])
            * theta_dots[k]
        )

        P_pivot -= masses[k] * (
            float(ax) * vx + float(ay) * vy
        )

    P_torque = SolverMatrix(link_count, masses, I_cm, lengths, a_cm, b_cm, thetas, order=None).applied_torques(t, theta_dots, USE_DAMPING, DAMPING) @ theta_dots

    return P_pivot + P_torque


def simulation_metrics( # same as solve but without plotting
    link_count, sol,
    masses, I_cm, lengths, a_cm, b_cm,
    G, ORDER,
    USE_EARTHQUAKE, USE_OTHER_ACCELERATION, real_earthquake, earthquake_specific,
    USE_DAMPING, DAMPING,
    FOLLOW_PIVOT, TRACE_PATH, PHASE,
    FRAMERATE, GIF_FRAMERATE, PLAY_BACK, RESULTS_ONLY,
    errors, motion_args = None, pga_g=0.3, seed=0, wrap_angles=True
):

    # ------------------- Pivot and Link Positions -------------------
    xp, yp = AcceleratedMotion(USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
            real_earthquake, earthquake_specific, pga_g, seed).pivot_trajectory(sol.t)    

    theta = sol.y[0::2]
    omega = sol.y[1::2]

    frames = len(sol.t)
    
    joints = np.zeros((link_count + 1, 2, frames))
    centers = np.zeros((link_count, 2, frames))

    # Calculating the center of COM and joint positions for all measured times
    for f in range(frames):

        com, joint = PendulumGeometry(a_cm, b_cm, theta[:, f], lengths).geometry()
    
        centers[:, :, f] = com + np.array([xp[f], yp[f]])
        joints[:, :, f] = joint + np.array([xp[f], yp[f]])


    # Calculate angular accelerations at each saved time
    angular_acceleration = np.array([
        motion(
            sol.t[i],
            sol.y[:, i],
            *motion_args
        )[1::2]
        for i in range(len(sol.t))
    ]).T

    # Bottom physical body's center-of-mass geometry
    R = PendulumGeometry(a_cm[-1], b_cm[-1]).R
    phi = PendulumGeometry(a_cm[-1], b_cm[-1]).phi

    # Contribution from all preceding links
    horizontal_acceleration = np.zeros(len(sol.t))

    for i in range(link_count - 1):
        horizontal_acceleration += lengths[i] * (
            angular_acceleration[i] * np.cos(theta[i])
            - omega[i]**2 * np.sin(theta[i])
        )

    # Contribution from bottom body's center of mass
    horizontal_acceleration += R * (
        angular_acceleration[-1]
        * np.cos(theta[-1] + phi)
        - omega[-1]**2
        * np.sin(theta[-1] + phi)
    )

    # Add horizontal acceleration of the moving pivot
    ax, _ = AcceleratedMotion(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, real_earthquake, earthquake_specific, pga_g, seed).acceleration(sol.t)
    
    # acceleration(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, sol.t, real_earthquake, earthquake_specific, pga_g, seed)

    horizontal_acceleration += ax

    max_horizontal_acceleration = float(
        np.max(np.abs(horizontal_acceleration))
    )

    # ---------------- ENERGY RESIDUAL ----------------
    E = np.array([
        relative_energy(
            sol.y[:, i],
            link_count, masses, I_cm, lengths,
            a_cm, b_cm, G
        )
        for i in range(len(sol.t))
    ])

    power = np.array([
        power_balance(
            link_count,
            sol.t[i],
            sol.y[:, i],
            masses, I_cm, lengths, a_cm, b_cm,
            USE_EARTHQUAKE,
            USE_OTHER_ACCELERATION,
            USE_DAMPING,
            DAMPING,
            real_earthquake,
            earthquake_specific,
            pga_g,
            seed
        )
        for i in range(len(sol.t))
    ])

    work = cumulative_trapezoid(
        power, sol.t, initial=0.0
    )

    residual = E[:, 2] - E[0, 2] - work

    max_resid_error = float(
        np.max(np.abs(residual))
    )

    if not RESULTS_ONLY:
        # ------------------- Angle Plot -------------------
        
        fig_angles, ax_angles = plt.subplots(figsize=(9, 4))
        
        for k in range(link_count):
            ax_angles.plot(sol.t, theta[k], label=f"Link {k+1}")
        
        ax_angles.set(
            xlabel="Time (s)",
            ylabel="Angle (rad)",
            title="Link Angles"
        )
        
        ax_angles.legend()
        ax_angles.grid(True)
        fig_angles.tight_layout()
        
        
        # ------------------- Energy Plot -------------------
        
        energy_scale = max(
            np.max(np.abs(E[:, 0])),
            np.max(np.abs(E[:, 1])),
            np.max(np.abs(work)),
            1e-12
        )
        
        residual_fraction = residual / energy_scale
        int_error = np.trapezoid(np.abs(residual_fraction), x=sol.t) / (sol.t[-1] - sol.t[0])
        errors.append(int_error)
        
        fig_energy, axes = plt.subplots(
            3, 1, figsize=(9, 7), sharex=True
        )
        
        axes[0].plot(
            sol.t,
            E[:, 2] - E[0, 2],
            label="Measured Relative Energy Change"
        )
        
        axes[0].plot(
            sol.t,
            work,
            "--",
            label="Integrated External Work"
        )
        
        axes[0].legend()
        axes[0].grid(True)
        axes[0].set_ylabel("Energy (J)")
        
        axes[1].plot(
            sol.t,
            residual,
            label="Energy Balance Residual"
        )
        
        axes[1].set(
            ylabel="Residual (J)"
        )
        
        axes[1].legend()
        axes[1].grid(True)
        
        axes[2].plot(
            sol.t,
            residual_fraction,
            label="Energy Balance Residual Fraction"
        )
        
        axes[2].set(
            xlabel="Time (s)",
            ylabel="Residual (Fraction)"
        )
        
        axes[2].legend()
        axes[2].grid(True)
        
        fig_energy.tight_layout()
        
        print(
            "Maximum energy balance residual (J):",
            np.max(np.abs(residual))
        )
        
        if ORDER is not None:
            print(
                "Note: finite Taylor order may not preserve "
                "exact Lagrangian energy identities."
            )
        
        # ------------------ Phase Space ------------------

        if PHASE:
            
            fig_phase, ax_phase = plt.subplots(figsize=(8, 8))
            if wrap_angles:
                theta = (np.mod(theta+np.pi,2*np.pi)-np.pi) #Wraps angles to [-pi,pi]
                wrap_times = np.abs(np.diff(theta, axis=1)) > np.pi #find wrap times
                theta_trail = theta.copy()
                theta_trail[:,1:][wrap_times] = np.nan #set theta trail to nan if there is a wrap
            else:
                theta_trail = theta.copy()
                ax_phase.set_aspect(.25)
            

            ax_phase.grid(True)

            ax_phase.set(
                xlabel='Angle (rad)',
                xlim=((1.2*theta.min(), 1.2*theta.max()) if not wrap_angles else (-np.pi, np.pi)),
                ylabel='Angular Velocity (rad/s)',
                ylim=(1.2*omega.min(), 1.2*omega.max()),
                title='Phase Space for Pendulum'
            )
            phase_paths = [None]*link_count
            phase_points = [None]*link_count
            for k in range(link_count):
                phase_paths[k]  = ax_phase.plot([], [], alpha=0.5, label=f'Pendulum {k+1}')[0]
                phase_points[k] = ax_phase.plot([], [], marker='o', markerfacecolor='r', color='k')[0]
            
            ax_phase.legend(loc='upper right',
                bbox_to_anchor=(0.5, -0.15),
                ncol=3,
                fontsize='x-small'
            )

            def update_phase(f):
                for k, line in enumerate(phase_paths):
                    line.set_data(theta_trail[k, :f], omega[k, :f])
                for k, line in enumerate(phase_points):
                    line.set_data([theta[k, f]], [omega[k, f]])

                return *phase_paths, *phase_points,


            animation_phase = FuncAnimation(
                fig_phase,
                update_phase,
                frames=range(0, frames, max(1, round(FRAMERATE / GIF_FRAMERATE))),
                blit=True,
                interval=1000 * max(1, round(FRAMERATE / GIF_FRAMERATE)) / FRAMERATE / PLAY_BACK,
                repeat=False
            )

            fig_phase._animation = animation_phase

        # ------------------- Animation -------------------

        # Simple pendulums are point masses, so every moment of inertia is zero
        pendulum_type = "Simple" if np.all(np.asarray(I_cm) == 0) else "Physical"

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_facecolor("#ffffff")                  # Inner plot background
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        
        ax.set(
            xlabel="x (m)",
            ylabel="y (m)",
            title=f"{pendulum_type} Multi-Link Pendulum"
        )
        
        margin = 1.3 * (
            np.sum(lengths) + np.max(np.hypot(a_cm, b_cm))
        )
        
        if FOLLOW_PIVOT:
            ax.set_xlim(xp[0] - margin, xp[0] + margin)
            ax.set_ylim(yp[0] - margin, yp[0] + margin)
        else:
            ax.set_xlim(np.min(xp) - margin, np.max(xp) + margin)
            ax.set_ylim(np.min(yp) - margin, np.max(yp) + margin)
        
        rods, = ax.plot(
            [], [], "o-",
            color="black",
            lw=2,
            ms=4
        )
        
        cms = ax.scatter(
            [], [],
            s=65,
            color="tab:red",
            label="Centers of Mass",
            zorder=4
        )
        
        pivot, = ax.plot([], [], "ko", ms=8)
        
        trace, = ax.plot(
            [], [],
            color="tab:red",
            alpha=0.35
        )
        
        clock = ax.text(
            0.02, 0.95, "",
            transform=ax.transAxes
        )
        
        ax.legend(loc="upper right")
        
        
        def update(f):
            rods.set_data(
                joints[:, 0, f],
                joints[:, 1, f]
            )
        
            cms.set_offsets(centers[:, :, f])
        
            pivot.set_data(
                [xp[f]],
                [yp[f]]
            )
        
            clock.set_text(f"t = {sol.t[f]:.2f} s")
        
            if TRACE_PATH:
                trace.set_data(
                    centers[-1, 0, :f+1],
                    centers[-1, 1, :f+1]
                )
        
            if FOLLOW_PIVOT:
                ax.set_xlim(xp[f] - margin, xp[f] + margin)
                ax.set_ylim(yp[f] - margin, yp[f] + margin)
        
            return rods, cms, pivot, trace, clock
        
        # Full redraw is required because FOLLOW_PIVOT changes axis limits.
        blit = False

        animation = FuncAnimation(
            fig,
            update,
            frames=range(0, frames, max(1, round(FRAMERATE / GIF_FRAMERATE))),
            init_func=lambda: update(0),
            blit=blit,
            interval=1000 * max(1, round(FRAMERATE / GIF_FRAMERATE)) / FRAMERATE / PLAY_BACK,
            repeat=False
        )

        fig._animation = animation

        # ----- Plot for Phase space and pendulum movement
        if PHASE:
            fig_combined, (ax_phase_combined, ax_pendulum_combined) = plt.subplots(
                1, 2, figsize=(14, 7)
            )

            # Copy phase-space plot settings
            ax_phase_combined.set(
                xlabel="Angle (rad)",
                ylabel="Angular Velocity (rad/s)",
                title="Phase Space",
                xlim=ax_phase.get_xlim(),
                ylim=ax_phase.get_ylim()
            )
            ax_phase_combined.grid(True)

            combined_phase_paths = []
            combined_phase_points = []

            for k in range(link_count):
                line, = ax_phase_combined.plot(
                    [], [], alpha=0.5, label=f"Pendulum {k+1}"
                )
                point, = ax_phase_combined.plot(
                    [], [], "o", color=line.get_color()
                )

                combined_phase_paths.append(line)
                combined_phase_points.append(point)

            ax_phase_combined.legend()

            # Copy pendulum plot settings
            ax_pendulum_combined.set(
                xlabel="x (m)",
                ylabel="y (m)",
                title=f"{pendulum_type} Multi-Link Pendulum"
            )

            ax_pendulum_combined.set_aspect("equal")
            ax_pendulum_combined.grid(True)

            ax_pendulum_combined.set_xlim(ax.get_xlim())
            ax_pendulum_combined.set_ylim(ax.get_ylim())

            combined_rods, = ax_pendulum_combined.plot(
                [], [], "o-", color="black", lw=2, ms=4
            )

            combined_cms = ax_pendulum_combined.scatter(
                [], [], s=65, color="tab:red"
            )

            combined_pivot, = ax_pendulum_combined.plot(
                [], [], "ko", ms=8
            )

            combined_trace, = ax_pendulum_combined.plot(
                [], [], color="tab:red", alpha=0.35
            )

            combined_clock = ax_pendulum_combined.text(
                0.02, 0.95, "",
                transform=ax_pendulum_combined.transAxes
            )

            def update_combined(f):
                # Phase space
                for k in range(link_count):
                    combined_phase_paths[k].set_data(
                        theta_trail[k, :f+1], omega[k, :f+1]
                    )
                    combined_phase_points[k].set_data(
                        [theta[k, f]], [omega[k, f]]
                    )

                # Pendulum
                combined_rods.set_data(
                    joints[:, 0, f], joints[:, 1, f]
                )

                combined_cms.set_offsets(centers[:, :, f])

                combined_pivot.set_data([xp[f]], [yp[f]])

                combined_clock.set_text(f"t = {sol.t[f]:.2f} s")

                if TRACE_PATH:
                    combined_trace.set_data(
                        centers[-1, 0, :f+1],
                        centers[-1, 1, :f+1]
                    )

                if FOLLOW_PIVOT:
                    ax_pendulum_combined.set_xlim(
                        xp[f] - margin, xp[f] + margin
                    )
                    ax_pendulum_combined.set_ylim(
                        yp[f] - margin, yp[f] + margin
                    )

                return (
                    *combined_phase_paths,
                    *combined_phase_points,
                    combined_rods,
                    combined_cms,
                    combined_pivot,
                    combined_trace,
                    combined_clock
                )

            combined_animation = FuncAnimation(
                fig_combined,
                update_combined,
                frames=range(
                    0, frames,
                    max(1, round(FRAMERATE / GIF_FRAMERATE))
                ),
                init_func=lambda: update_combined(0),
                blit=False,
                interval=1000 * max(
                    1, round(FRAMERATE / GIF_FRAMERATE)
                ) / FRAMERATE / PLAY_BACK,
                repeat=False
            )

            fig_combined._animation = combined_animation
            fig_combined.tight_layout()

        else:
            fig_combined = None
            combined_animation = None

        # ----- Plot for x_movement over time - goal of minimizing for earthquake

        x_bottom = centers[-1, 0, :]

        fig_x, ax_x = plt.subplots(figsize=(9, 4))

        ax_x.plot(sol.t, x_bottom - xp, label="Bottom Pendulum - Top Pendulum")

        ax_x.set(
            xlabel="Time (s)",
            ylabel="Relative Horizontal Position (m)",
            title="Bottom Pendulum Horizontal Position Relative to Top Pendulum"
        )

        ax_x.legend()
        ax_x.grid(True)
        fig_x.tight_layout()

        # ----- Plot for x_angular_acceleration over time - goal of minimizing for earthquake

        angular_acceleration = np.array([
            motion(
                sol.t[i],
                sol.y[:, i],
                *motion_args
            )[1::2]
            for i in range(len(sol.t))
        ])

        bottom_angular_acceleration = angular_acceleration[:, -1]
        max_bottom_angular_acceleration = max(np.abs(bottom_angular_acceleration))
        print(f"Maximum angular acceleration: {max_bottom_angular_acceleration}")

        fig_angular_x, angular_x = plt.subplots(figsize=(9, 4))
        angular_x.plot(sol.t, bottom_angular_acceleration)
        angular_x.set(
            xlabel="Time (s)",
            ylabel="Angular Acceleration (rad/s^2)",
            title="Bottom Link Angular Acceleration"
        )
        angular_x.grid(True)
        fig_angular_x.tight_layout()

        return (
            fig,
            fig_angles,
            fig_energy,
            fig_x,
            fig_angular_x,
            animation,
            fig_phase if PHASE else None,
            animation_phase if PHASE else None,
            fig_combined,
            combined_animation,
            max_bottom_angular_acceleration,
            max_resid_error
        )
    return max_horizontal_acceleration, max_resid_error


def test_method(subject, START, END, TOLS, y0, motion_args, masses, I_cm, lengths, a_cm, b_cm, G):
    
    print(f"\nTesting solver: {subject}")
    t = np.linspace(START, END, 1000)#1000 is completely arbitrary; we should change this

    results = []
    energy_results = []
    error_results = []



    for tolerance in TOLS:
        print(f"\nTesting rtol: {tolerance} and atol: {tolerance*1e-2}")
        start_time = time.perf_counter()
        sol = solve_ivp(
            motion,
            (START, END),
            y0,
            t_eval=t,
            method=subject,
            rtol=tolerance,
            atol=tolerance * 1e-2,
            args=motion_args
            )
        elapsed_time = time.perf_counter() - start_time
        if not sol.success:
            print(f"Solver failed at tolerance {tolerance}: {sol.message}")
            continue

        states = sol.y
    
        energy_components = np.array([
            relative_energy(
                states[:, i], len(masses),
                masses, I_cm, lengths, a_cm, b_cm, G
            )
            for i in range(len(t))
        ])
    
        T = energy_components[:, 0]
        V = energy_components[:, 1]
        E = energy_components[:, 2]
    
        still_potentials = [masses*np.cumsum(lengths)]
        #This list, the potential energies of the bobs when hung straight down,
        #is used to scale energy error; the denominator of energy error
        #is somewhat arbitrarily initial energy minus this static potential
        
        if not np.isfinite(E[0]) or np.abs(E[0] - (G*np.sum(still_potentials))) <= 1e-10:
            raise ValueError("Energy scale is zero or invalid.")
        relative_error = np.abs((E - E[0]) / (E[0] - (G*np.sum(still_potentials))))
        # Exclude non-finite values
        valid_errors = relative_error[np.isfinite(relative_error)]
        
        max_error_99 = np.percentile(np.abs(valid_errors), 99)
        #error excluding the 1% outliers
        rms_error = np.sqrt(np.mean(valid_errors**2))
        #root mean squared of all valid errors
        mean_error = np.mean(relative_error)
        #mean of all valid errors
        final_error = relative_error[-1]
        #A single value, energy error at the end of the runtime
        energy_drift = np.polyfit(t, relative_error, 1)[0]
        #slope of the relative error over time line of best fit
    
        results.append({
            "Tolerance": tolerance,
            "99th Percentile Absolute Energy Error": max_error_99,
            "RMS Error": rms_error,
            "Mean Error": mean_error,
            "Final Error": final_error,
            "Energy Drift (1/s)": energy_drift,
            "Function Evaluations": sol.nfev,
            "Execution Time (s)": elapsed_time
            })
    
        energy_results.append({
            "Tolerance": tolerance,
            "Kinetic": T,
            "Potential": V,
            "Total": E
        })
    
        error_results.append(relative_error)
    
    
    
    plt.figure(figsize=(10, 5))
    
    
    for tolerance, error in zip(
        [r["Tolerance"] for r in results],
        error_results
    ):
        plt.plot(
            t,
            np.where(np.abs(error) < 1e-3, error, np.nan),
            label=f"rtol={tolerance:.0e}"
        )
    
    plt.xlabel("Time (s)")
    plt.ylabel("Relative Energy Error")
    plt.title("Energy conservation for different tolerances")
    plt.legend()
    plt.grid()
    plt.yscale("symlog", linthresh=1e-14)
    plt.tight_layout()
    
    
    
    best = energy_results[-1]
    
    plt.figure(figsize=(10, 5))
    
    plt.plot(t, best["Kinetic"], label="Kinetic energy")
    plt.plot(t, best["Potential"], label="Potential energy")
    plt.plot(t, best["Total"], label="Total energy", linewidth=2)
    
    plt.xlabel("Time (s)")
    plt.ylabel("Energy (J)")
    plt.title(f"Energy components (rtol={best['Tolerance']:.0e})")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    
    
    df = pd.DataFrame(results)
    
    plt.figure(figsize=(8, 5))
    
    plt.loglog(
        df["Tolerance"],
        df["99th Percentile Absolute Energy Error"],
        "o-"
    )
    
    plt.xlabel("Relative tolerance (rtol)")
    plt.ylabel("Maximum relative energy error")
    plt.title("Energy error vs tolerance: "+ subject)
    plt.gca().invert_xaxis()
    plt.grid(True, which="both")
    plt.tight_layout()
    
    
    
    
    plt.figure(figsize=(8, 5))
    
    plt.loglog(
        df["Function Evaluations"],
        df["99th Percentile Absolute Energy Error"],
        "o-"
    )
    
    plt.xlabel("Number of function evaluations")
    plt.ylabel("Maximum relative energy error")
    plt.title("Computational cost vs energy accuracy: "+subject)
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()
    
    
    
    print("\nENERGY CONSERVATION RESULTS")
    print(df.to_string(index=False))
    
    import json

    with open("results", "w") as f:
        json.dump(results, f, indent=4)


def solver_accuracy(methods, angular_errors, errors, solver_runtimes, function_evaluations, OUTPUT_FOLDER):
    cmap = load_cmap("Sunset", keep_first_n=len(methods))
    hex_colors = cmap.colors

    fig_bar, ax_bar = plt.subplots(figsize=(9, 4))

    ax_bar.bar(methods, errors, color=hex_colors)
    ax_bar.set_yscale("log")
    ax_bar.set_ylabel("Mean Absolute Energy Balance Residual (Fraction)")
    ax_bar.set_xlabel("Numerical Integration Methods")

    fig_bar.tight_layout()

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    fig_bar.savefig(
        OUTPUT_FOLDER / "solver_comparison.png",
        dpi=300, bbox_inches="tight"
    )

    # ----
    
    # Energy residuals above test energy balance; this chart compares trajectories.
    fig_accuracy, ax_accuracy = plt.subplots(figsize=(9, 4))
    ax_accuracy.bar(methods, angular_errors, color=hex_colors)
    ax_accuracy.set_yscale("log")
    ax_accuracy.set(
        xlabel="Numerical Integration Methods",
        ylabel="RMS Angular Difference (rad)",
        title="Trajectory Difference from High-Accuracy DOP853 Reference"
    )
    ax_accuracy.grid(axis="y", alpha=0.3)
    fig_accuracy.tight_layout()
    fig_accuracy.savefig(OUTPUT_FOLDER / "trajectory_accuracy.png", dpi=300, bbox_inches="tight")

    fig_cost, ax_cost = plt.subplots(figsize=(9, 4))
    ax_cost.bar(methods, [solver_runtimes[m] for m in methods], color=hex_colors)
    ax_cost.set(
        xlabel="Numerical Integration Methods",
        ylabel="Integration Runtime (s)",
        title="Numerical Solver Runtime (Excluding Plots and GIFs)"
    )
    ax_cost.grid(axis="y", alpha=0.3)
    fig_cost.tight_layout()
    fig_cost.savefig(OUTPUT_FOLDER / "solver_runtime.png", dpi=300, bbox_inches="tight")

    print("\nMethod | RMS angle difference (rad) | Runtime (s) | Function evaluations")
    for m, error, nfev in zip(methods, angular_errors, function_evaluations):
        print(f"{m:6s} | {error:.6e} | {solver_runtimes[m]:.3f} | {nfev}")