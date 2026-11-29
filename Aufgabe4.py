import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


def expected_intensity(beta, alpha, delta, S):
    """Equation (8). All angles in degrees."""
    S0, S1, S2, S3 = S
    a, b, d = np.deg2rad(alpha), np.deg2rad(beta), np.deg2rad(delta)
    return 0.5 * (S0
                  + (S1 * np.cos(2*b) + S2 * np.sin(2*b)) * np.cos(2*a - 2*b)
                  + ((S2 * np.cos(2*b) - S1 * np.sin(2*b)) * np.cos(d)
                     - S3 * np.sin(d)) * np.sin(2*a - 2*b))


def PlotData(filename, shift=0, alpha=0, delta=90, S=(1, 0, 0, 1)):
    """Fit I(beta) = I0 * I_T(beta + beta0). shift is the start value for beta0."""
    angles, intensities = np.loadtxt(f"2026_11_18_MarieAkram/{filename}.txt",
                                     usecols=(0, 1), unpack=True)

    def model(beta, I0, beta0):
        return I0 * expected_intensity(beta + beta0, alpha, delta, S)

    # several start values (closest to shift first) to avoid a wrong minimum
    fits = [curve_fit(model, angles, intensities, p0=[2 * intensities.mean(), shift + d])
            for d in (0, 30, -30, 60, -60, 90)]
    costs = [np.sum((intensities - model(angles, *popt))**2) for popt, _ in fits]
    popt, pcov = next(f for f, c in zip(fits, costs) if c <= min(costs) * 1.000001)

    I0, beta0 = popt
    beta0 = shift + (beta0 - shift + 90) % 180 - 90        # within shift ± 90°
    beta0_err = np.sqrt(pcov[1, 1])
    result = f"β0 = ({beta0:.2f} ± {beta0_err:.2f})°,  I0 = {I0:.4g}"
    print(f"{filename}: {result}")

    beta = np.linspace(0, 360, 721)
    fig, ax = plt.subplots(figsize=(6, 7), subplot_kw={"projection": "polar"})
    ax.plot(np.deg2rad(angles), intensities, "ko", label="measured")
    ax.plot(np.deg2rad(beta), model(beta, I0, 0), "--", color="tab:orange",
            label="expected (β0 = 0)")
    ax.plot(np.deg2rad(beta), model(beta, I0, beta0), color="tab:blue", label="fit")
    ax.set_title(f"{filename}\nα = {alpha}°, δ = {delta}°, S = {S}\n{result}", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)

    os.makedirs("results", exist_ok=True)
    fig.savefig(f"results/{filename}.png", dpi=250, bbox_inches="tight")


if __name__ == "__main__":
    PlotData("aufgabe4_circ_pol1", shift=0, alpha=0, delta=90, S=(1, 0, 0, 1))
    PlotData("aufgabe4_circ_pol2", shift=0, alpha=0, delta=90, S=(1, 0, 0, -1))
    PlotData("aufgabe4_circ_lin_45", shift=0, alpha=0, delta=90, S=(1, 0, 1, 0))
    PlotData("aufgabe4_circ_lin_vert", shift=0, alpha=0, delta=90, S=(1, -1, 0, 0))