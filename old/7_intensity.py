
"""
Polarisation experiment: intensity plots and optional fitting.
"""

import os
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.optimize import curve_fit


# =============================================================================
# SETTINGS
# =============================================================================

DATA_DIR = "data/7"
PLOT_FILE = "results/7/intensity.png"

FIG_SIZE = (6.3, 17.4)
DPI = 300
N_COLS = 2

ALPHA = 0
DELTA = 1.4921

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.1,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.7,
})


# =============================================================================
# MEASUREMENTS
# =============================================================================

MEASUREMENTS = [
    {"name":"0_4", "title":"0.4 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"0_8", "title":"0.8 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"1_2", "title":"1.2 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"1_6", "title":"1.6 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"1_7", "title":"1.7 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"1_8", "title":"1.8 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"1_9", "title":"1.9 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"2_0", "title":"2.0 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"2_1", "title":"2.1 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"2_2", "title":"2.2 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"3_0", "title":"3.0 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"4_0", "title":"4.0 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
    {"name":"5_0", "title":"5.0 mA", "stokes":(1, -1, 0, 0), "fit":True, "show_theory":True},
]


# =============================================================================
# PHYSICS
# =============================================================================

def intensity(beta, S):
    """Theoretical intensity according to equation (8)."""
    S0, S1, S2, S3 = S

    c = np.cos(2 * beta)
    s = np.sin(2 * beta)

    return 0.5 * (
        S0
        + (S1 * c + S2 * s) * np.cos(2 * ALPHA - 2 * beta)
        + (
            (S2 * c - S1 * s) * np.cos(DELTA)
            - S3 * np.sin(DELTA)
        ) * np.sin(2 * ALPHA - 2 * beta)
    )


# =============================================================================
# DATA AND FITTING
# =============================================================================

def load_data(name):
    """Load measurement data and convert angles to radians."""
    path = os.path.join(DATA_DIR, f"{name}.txt")
    beta, measured = np.loadtxt(path, usecols=(0, 1), unpack=True)
    return np.deg2rad(beta), measured


def fit_intensity(beta, measured, S):
    """
    Fit I0, beta0 and all normalized Stokes parameters.

    S is used only as the initial guess.
    """

    S0, S1, S2, S3 = S

    # Normalize initial Stokes parameters
    initial_S = [1, S1 / S0, S2 / S0, S3 / S0]

    def model(b, I0, beta0, s1, s2, s3):
        return I0 * intensity(b + beta0, (1, s1, s2, s3))

    fits = []

    for start in np.linspace(-np.pi / 2, np.pi / 2, 9):
        try:
            p, cov = curve_fit(
                model,
                beta,
                measured,
                p0=[
                    2 * measured.mean(),
                    start,
                    *initial_S[1:]
                ],
                bounds=(
                    [0, -np.pi / 2, -1, -1, -1],
                    [np.inf, np.pi / 2, 1, 1, 1]
                ),
                maxfev=50000,
            )

            p[1] = (p[1] + np.pi / 2) % np.pi - np.pi / 2

            cost = np.sum((measured - model(beta, *p)) ** 2)
            err = np.sqrt(np.diag(cov))

            fits.append((cost, p, err))

        except (RuntimeError, ValueError):
            continue

    if not fits:
        raise RuntimeError("All fitting attempts failed.")

    best = min(f[0] for f in fits)

    _, p, err = min(
        (f for f in fits if f[0] <= 1.000001 * best),
        key=lambda f: abs(f[1][1]),
    )

    return model, p, err


def scale_theory(beta, measured, S):
    """Scale theory to measurements without fitting beta0."""
    theory = intensity(beta, S)
    denominator = np.sum(theory ** 2)

    if denominator == 0:
        return 0.0

    return np.sum(measured * theory) / denominator


# =============================================================================
# FORMATTING
# =============================================================================

def pi_text(angle):
    """Format angles as multiples of pi."""
    frac = Fraction(angle / np.pi).limit_denominator(12)

    if not np.isclose(float(frac) * np.pi, angle):
        return f"{angle:.3g}".replace(".", ",")

    if frac == 0:
        return "0"

    num = {1: "", -1: "−"}.get(frac.numerator, frac.numerator)

    return f"{num}π" + (
        f"/{frac.denominator}" if frac.denominator > 1 else ""
    )


def format_error(value, error):
    """Format value and uncertainty."""
    if error <= 0 or not np.isfinite(error):
        return f"{value:.4g}".replace(".", ",")

    digits = max(0, 1 - int(np.floor(np.log10(error))))
    value = round(value, digits) + 0.0

    return (
        f"({value:.{digits}f} ± {error:.{digits}f})"
        .replace(".", ",")
        .replace("-", "−")
    )


def format_axis(ax, title):
    ax.set_title(title, pad=4)

    if ax.get_subplotspec().is_first_col():
        ax.set_ylabel("Intensität $I$", labelpad=18)

    ax.tick_params(axis="x", pad=-1)

    ticks = np.arange(8) * np.pi / 4
    ax.set_xticks(ticks, [pi_text(t) for t in ticks])

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="lower"))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
    )


# =============================================================================
# PLOTTING
# =============================================================================

def plot_measurement(ax, measurement, beta, measured):
    S = measurement["stokes"]
    do_fit = measurement["fit"]
    show_theory = measurement["show_theory"]

    fine = np.linspace(0, 2 * np.pi, 721)

    ax.plot(beta, measured, "ko", ms=2.2, zorder=3, label="Messwerte")

    p = err = None

    if do_fit:
        model, p, err = fit_intensity(beta, measured, S)

        # Fitted Stokes vector
        fitted_S = (1, *p[2:])

        if show_theory:
            ax.plot(
                fine, model(fine, p[0], 0, *p[2:]),
                "--", color="tab:orange",
                label=r"Theorie ($\beta_0 = 0°$)",
            )

        ax.plot(
            fine, model(fine, *p),
            color="tab:blue",
            label="Anpassung",
        )

        beta0, beta0_err = np.rad2deg([p[1], err[1]])

        ax.set_xlabel(
            rf"$\beta_0$ = {format_error(beta0, beta0_err)}°",
            labelpad=2,
        )

        minimum = fine[np.argmin(model(fine, *p))]
        ax.set_rlabel_position(np.rad2deg(minimum))

        # Print fitted Stokes parameters
        print(f"\n{measurement['title']}:")
        print(f"  S = {fitted_S}")
        print(f"  DOP = {np.linalg.norm(fitted_S[1:]):.5f}")

    elif show_theory:
        I0 = scale_theory(beta, measured, S)
        theory = I0 * intensity(fine, S)

        ax.plot(
            fine, theory,
            "--", color="tab:orange",
            label="Theorie",
        )

        minimum = fine[np.argmin(theory)]
        ax.set_rlabel_position(np.rad2deg(minimum))

    format_axis(ax, measurement["title"])

    return p, err


# =============================================================================
# MAIN
# =============================================================================

def main():
    if not MEASUREMENTS:
        raise ValueError("No measurements configured.")

    rows = (len(MEASUREMENTS) + N_COLS - 1) // N_COLS

    fig, axes = plt.subplots(
        rows, N_COLS,
        figsize=FIG_SIZE,
        squeeze=False,
        layout="constrained",
        subplot_kw={"projection": "polar"},
    )

    fit_results = {}

    for ax, letter, measurement in zip(
        axes.flat, "abcdefghijklmnopqrstuvwxyz", MEASUREMENTS
    ):
        name = measurement["name"]
        beta, measured = load_data(name)

        p, err = plot_measurement(ax, measurement, beta, measured)

        if p is not None:
            beta0, beta0_err = np.rad2deg([p[1], err[1]])

            fit_results[name] = (
                beta0, beta0_err, p[0], err[0]
            )

        print(f"Plotted ({letter}): {measurement['title']}")

    for ax in axes.flat[len(MEASUREMENTS):]:
        ax.remove()

    # Print fit results
    print("\n# beta0 and uncertainty in degrees")
    print("BETA0 = {")

    for name, (beta0, beta0_err, I0, I0_err) in fit_results.items():
        print(
            f'    "{name}": ({beta0:.6g}, {beta0_err:.6g}),'
            f"  # I0 = {I0:.6g} ± {I0_err:.2g}"
        )

    print("}")

    # Shared legend
    handles, labels = [], []

    for ax in axes.flat[:len(MEASUREMENTS)]:
        h, l = ax.get_legend_handles_labels()

        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=3)

    output_dir = os.path.dirname(PLOT_FILE)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig.savefig(PLOT_FILE, dpi=DPI)


if __name__ == "__main__":
    main()
