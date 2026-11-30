
import os

import matplotlib.pyplot as plt
import numpy as np


# --- Einstellungen -----------------------------------------------------------

PLOT_FILE = "results/4/ellipsen.png"
FIG_SIZE = (6.3, 6.3)
DPI = 300
N_COLS = 2

MEASUREMENTS = [
    {
        "title": "Zirkular polarisiert (L)",
        "stokes": (1, -0.06366395927762455, 0.006415089555836221, 0.9946334156407262),
        "expected": (1, 0, 0, 1),
    },
    {
        "title": "Zirkular polarisiert (R)",
        "stokes": (1, -0.0731045044588205, -0.006804893018171301, -0.9848044772973493),
        "expected": (1, 0, 0, -1),
    },
    {
        "title": "Linear polarisiert (π/4)",
        "stokes": (1, 2.610076870379601e-06, 1.022015709414384, -0.004584126902840674),
        "expected": (1, 0, 1, 0),
    },
    {
        "title": "Linear polarisiert (vertikal)",
        "stokes": (1, -0.9981227793921746, 1.536628844445799e-07, 0.00954753344909516),
        "expected": (1, -1, 0, 0),
    },
]


# --- Physik ------------------------------------------------------------------

def calculate_ellipse(S):
    S0, S1, S2, S3 = S

    a = np.sqrt((S0 + np.sqrt(S1**2 + S2**2)) / 2)
    b = np.sqrt((S0 - np.sqrt(S1**2 + S2**2)) / 2)

    psi = 0.5 * np.arctan2(S2, S1)

    theta = np.linspace(0, 2 * np.pi, 721)

    x = (
        a * np.cos(theta) * np.cos(psi)
        - b * np.sin(theta) * np.sin(psi)
    )

    y = (
        a * np.cos(theta) * np.sin(psi)
        + b * np.sin(theta) * np.cos(psi)
    )

    if S3 < 0:
        y = -y

    return x, y, a, b, psi


# --- Plot --------------------------------------------------------------------

def plot_ellipse(ax, measurement):

    # Gemessene Polarisationsellipse
    S = measurement["stokes"]
    x, y, a, b, psi = calculate_ellipse(S)

    ax.plot(
        x, y,
        color="black",
        linestyle="-",
        label="Messung"
    )

    # Durchlaufrichtung der Messung
    i = 90

    ax.annotate(
        "",
        xy=(x[i + 1], y[i + 1]),
        xytext=(x[i], y[i]),
        arrowprops={
            "arrowstyle": "->",
            "color": "tab:blue",
            "lw": 1.2,
        },
    )

    # Erwartete Polarisationsellipse (optional)
    if "expected" in measurement:

        S_expected = measurement["expected"]

        x_expected, y_expected, a_expected, b_expected, psi_expected = (
            calculate_ellipse(S_expected)
        )

        ax.plot(
            x_expected,
            y_expected,
            color="tab:orange",
            linestyle="--",
            label="Theorie"
        )

        limit = max(a, b, a_expected, b_expected) * 1.2

    else:
        limit = max(a, b) * 1.2

    # Beschriftung
    ax.set_title(measurement["title"])
    ax.set_xlabel(r"$E_x$")
    ax.set_ylabel(r"$E_y$")

    ax.set_aspect("equal")
    ax.grid(True, linewidth=0.5)

    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)


# --- Formatierung ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.1,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.7,
})


# --- Main --------------------------------------------------------------------

def main():

    n = len(MEASUREMENTS)
    n_rows = int(np.ceil(n / N_COLS))

    fig, axes = plt.subplots(
        n_rows,
        N_COLS,
        figsize=FIG_SIZE,
        squeeze=False,
        layout="constrained",
    )

    for i, measurement in enumerate(MEASUREMENTS):
        ax = axes.flat[i]
        plot_ellipse(ax, measurement)

    handles, labels = [], []
    for ax in axes.flat[:len(MEASUREMENTS)]:
        h, l = ax.get_legend_handles_labels()

        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=3)


    for ax in axes.flat[n:]:
        ax.remove()

    os.makedirs(os.path.dirname(PLOT_FILE), exist_ok=True)

    fig.savefig(PLOT_FILE, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
