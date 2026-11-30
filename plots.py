from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

# 1. Global Styling
plt.rcParams.update({
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})

# 2. Organize Data
datasets = [
    {
        "x": np.array([.25, .5, 1, 2, 4, 8, 16][::-1]),
        "y": np.array([0.01291654106, 0.04741897404, 0.1262004549, 0.323944844, 0.8702197973, 1.498582241, 2.649387379]) * np.array([.25, .5, 1, 2, 4, 8, 16][::-1]),
        "xlabel": "Bob Length",
        "title": "Bob Length",
    },
    {
        "x": [.25, .5, 1, 2, 4, 8, 16][::-1],
        "y": [1.5500892661950993, 1.379979703651469, 1.11658045285521, 1.0185725392248615, 0.8702197973, 0.6145900479788008, 0.43382081643254156],
        "xlabel": "Bob Mass",
        "title": "Bob Mass",
    },
    {
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        "y": [1.712763193,
            0.8702197973,
            0.8694297096,
            0.8851231507,
            1.071681193,
            0.9559091168,
            0.9842933517,
            1.010550902,
            1.0355977637598488,
            1.057781338546449,
            1.0790660805176426,
            1.0979840669553287,
            1.3054398308815127,
            1.3905175463062314,
            1.1991765581099818,
            1.1664517998471235,
            1.1808534505599015],
        "xlabel": "Bob Count",
        "title": "Bob Count",
    },
    {
        "x": [-.6, -.4, -.2, -.1, 0, .1, .2, .4, .6],
        "y": [4.741659645716448, 4.082579903028684, 2.535663735118222, 1.362345441612552, 0.7391310735278545, 1.1534094502207712, 2.222186922117253, 3.8623043856222443, 4.736629267241289],
        "xlabel": "Horizontal Displacement (Fraction of Length)",
        "title": "Horizontal COM Displacement",
        "vline": 0,  # Highlight symmetry center
    },
    {
        "x": [0, .2, .4, .6, .8, 1],
        "y": [0, 0.9219821650309125, 1.544569796255927, 1.4098535716232883, 1.0313729044103828, 0.7391310735278545],
        "xlabel": "Vertical Displacement (Fraction of Length)",
        "title": "Vertical COM Displacement",
    },
    {
        "x": [0, .2, .4, .6, .8, 1],
        "y": [1.544816176289568, 0.9781598969199322, 0.8026613216505709, 0.6669557186480162, 0.5605126854526679, 0.48450777760388325],
        "xlabel": "Damping Coefficient",
        "title": "Damping Strength",
    },
]

# 3. Create Figure
fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150, constrained_layout=True)
fig.suptitle(
    r"Maximum Acceleration ($\alpha$) Sensitivity Analysis",
    fontsize=15,
    fontweight="bold",
    color="#0F172A",
)

# 4. Plot Each Subplot
for ax, data in zip(axes.flat, datasets):
    if "vline" in data:
        ax.axvline(data["vline"], color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)

    ax.plot(
        data["x"],
        data["y"],
        color="#2563EB",
        linewidth=2,
        marker="o",
        markersize=6,
        markerfacecolor="#2563EB",
        markeredgecolor="white",
        markeredgewidth=1.2,
        zorder=3,
    )

    ax.set_title(data["title"], fontsize=11.5, fontweight="semibold", color="#1E293B", pad=10)
    ax.set_xlabel(data["xlabel"], fontsize=9.5, color="#475569", labelpad=6)
    ax.set_ylabel(r"$\alpha \cdot bob length$ ($\mathrm{m rad/s^2}$)", fontsize=9.5, color="#475569")

    # Styling & Grid
    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#475569", labelsize=8.5)
    ax.margins(x=0.08, y=0.12)

fig.savefig('comparator.png')
plt.show()
