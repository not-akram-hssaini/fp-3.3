import os

import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.optimize import curve_fit


class Helper:
    def __init__(self, DATA_DIR, RESULT_DIR, FIG_SIZE=(6.3, 7.4), DPI=300,
                 N_COLs=2, ALPHA=0, DELTA=1.4921, DELTA_ERR=0.0331,
                 ELLIPSE_FIG_SIZE=(6.3, 7.4)):
        self.DATA_DIR, self.DPI, self.N_COLs = DATA_DIR, DPI, N_COLs
        self.FIG_SIZE, self.ELLIPSE_FIG_SIZE = FIG_SIZE, ELLIPSE_FIG_SIZE
        self.PLOT_FILE = os.path.join(RESULT_DIR, "intensity.png")
        self.ELLIPSE_FILE = os.path.join(RESULT_DIR, "ellipses.png")
        self.STOKES_FILE = os.path.join(RESULT_DIR, "stokes.txt")
        os.makedirs(RESULT_DIR, exist_ok=True)
        self.ALPHA, self.DELTA, self.DELTA_ERR = ALPHA, DELTA, DELTA_ERR  # rad
        self.MEASUREMENTS = []

        rcParams.update({
            "font.family": "STIXGeneral", "mathtext.fontset": "stix",
            "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 9,
            "xtick.labelsize": 8, "ytick.labelsize": 7,
            "lines.linewidth": 1.1, "grid.linewidth": 0.5, "axes.linewidth": 0.7,
        })

    def Add_Measurement(self, name, title, stokes_guess, fit=True,
                        show_theory=True, show_ellipse=True):
        """Load <name>.txt (angle in deg, intensity) and store it.

        fit=False:   no fit, beta0 = 0 +- 0.
        show_theory: show the theory in the intensity and ellipse plot.
        show_ellipse=False: skip this measurement in the ellipse plot.
        """
        path = os.path.join(self.DATA_DIR, f"{name}.txt")
        beta, intensity = np.loadtxt(path, usecols=(0, 1), unpack=True)

        results = dict.fromkeys([
            "I0", "beta0", "beta0_err",                 # Fit_Measurements
            "stokes", "stokes_err",                     # Calc_Stokes
            "stokes_norm", "stokes_norm_err",
            "dop", "dop_err",
            "ellipse", "ellipse_expected",
        ])
        self.MEASUREMENTS.append({
            "name": name, "title": title, "stokes_guess": stokes_guess,
            "fit": fit, "show_theory": show_theory, "show_ellipse": show_ellipse,
            "beta": np.deg2rad(beta), "intensity": intensity,
            **results,
        })
        if not fit:  # no offset assumed
            self.MEASUREMENTS[-1].update(beta0=0.0, beta0_err=0.0)

    # --- calculations --------------------------------------------------------

    def calc_intensity(self, beta, S):
        """Theoretical intensity according to equation (8)."""
        S0, S1, S2, S3 = S
        c, s = np.cos(2 * beta), np.sin(2 * beta)
        angle = 2 * self.ALPHA - 2 * beta

        return 0.5 * (
            S0
            + (S1 * c + S2 * s) * np.cos(angle)
            + ((S2 * c - S1 * s) * np.cos(self.DELTA)
               - S3 * np.sin(self.DELTA)) * np.sin(angle)
        )

    def Fit_Measurements(self):
        """Fit I(beta) = I0 * I_theory(beta + beta0)."""
        for m in self.MEASUREMENTS:
            if not m["fit"]:
                continue

            # scale to order 1, the measured intensities are small numbers
            scale = np.max(np.abs(m["intensity"]))
            y = m["intensity"] / scale

            def model(b, I0, beta0):
                return I0 * self.calc_intensity(b + beta0, m["stokes_guess"])

            fits = []
            for start in np.linspace(-np.pi / 2, np.pi / 2, 9):
                try:
                    p, cov = curve_fit(model, m["beta"], y,
                                       p0=[2 * y.mean(), start], maxfev=20000)
                except (RuntimeError, ValueError):
                    continue

                p[1] = (p[1] + np.pi / 2) % np.pi - np.pi / 2
                cost = np.sum((y - model(m["beta"], *p)) ** 2)
                fits.append((cost, p, np.sqrt(np.diag(cov))))

            if not fits:
                raise RuntimeError(f"All fitting attempts failed for {m['name']}.")

            # several minima can be equally good: take the smallest |beta0|
            best = min(f[0] for f in fits)
            _, p, err = min((f for f in fits if f[0] <= 1.000001 * best),
                            key=lambda f: abs(f[1][1]))

            m.update(I0=p[0] * scale, beta0=np.rad2deg(p[1]),
                     beta0_err=np.rad2deg(err[1]))

    def Calc_Stokes(self):
        """Stokes parameters (eq. 10a-d), DOP, errors and ellipses.

        Every measurement uses its own beta0 (0 if fit=False).
        """
        a, d = self.ALPHA, self.DELTA

        for m in self.MEASUREMENTS:
            if m["beta0"] is None:
                raise ValueError(f"No beta0 for {m['name']}: "
                                 "run Fit_Measurements first.")

            b0, b0_err = np.deg2rad([m["beta0"], m["beta0_err"]])
            beta, I = m["beta"], m["intensity"]

            if beta[-1] - beta[0] >= np.deg2rad(359.5):  # 360 deg measured twice
                beta, I = beta[:-1], I[:-1]

            N = len(I)

            # Fourier coefficients
            c0 = 1 / N * np.sum(I)
            s2 = 2 / N * np.sum(I * np.sin(2 * beta))
            c4 = 2 / N * np.sum(I * np.cos(4 * beta))
            s4 = 2 / N * np.sum(I * np.sin(4 * beta))

            # Stokes parameters (10a-d) and DOP
            x, y, z = 2 * a - 4 * b0, 2 * a - 2 * b0, 4 * a - 4 * b0
            g = (1 + np.cos(d)) / (1 - np.cos(d))

            S1 = 4 / (1 - np.cos(d)) * (c4 * np.cos(x) + s4 * np.sin(x))
            S2 = 4 / (1 - np.cos(d)) * (s4 * np.cos(x) - c4 * np.sin(x))
            S3 = 2 * s2 / (np.sin(d) * np.cos(y))
            S0 = 2 * c0 - 2 * g * (c4 * np.cos(z) + s4 * np.sin(z))

            S = np.array([S0, S1, S2, S3])
            n = S[1:] / S0
            DOP = np.sqrt(np.sum(n**2))

            # Gaussian error propagation: derivatives for beta0 and delta
            dS_b = np.array([
                8 * g * (s4 * np.cos(z) - c4 * np.sin(z)),
                -4 * S2,
                4 * S1,
                -2 * S3 * np.tan(y),
            ])
            f = np.sin(d) / (1 - np.cos(d))
            dS_d = np.array([
                4 * f / (1 - np.cos(d)) * (c4 * np.cos(z) + s4 * np.sin(z)),
                -S1 * f,
                -S2 * f,
                -S3 / np.tan(d),
            ])
            S_err = np.sqrt((dS_b * b0_err)**2 + (dS_d * self.DELTA_ERR)**2)

            # quotient rule for S_i / S0
            dn_b = (dS_b[1:] - n * dS_b[0]) / S0
            dn_d = (dS_d[1:] - n * dS_d[0]) / S0
            n_err = np.sqrt((dn_b * b0_err)**2 + (dn_d * self.DELTA_ERR)**2)

            # chain rule for DOP
            DOP_err = np.sqrt((np.dot(n, dn_b) * b0_err)**2
                              + (np.dot(n, dn_d) * self.DELTA_ERR)**2) / DOP

            guess = np.array(m["stokes_guess"]) / m["stokes_guess"][0]

            m.update(
                stokes=S, stokes_err=S_err,
                stokes_norm=(1, *n), stokes_norm_err=(0, *n_err),
                dop=DOP, dop_err=DOP_err,
                ellipse=self.Calc_Ellipse((1, *n)),
                ellipse_expected=self.Calc_Ellipse(guess),
            )

    def Calc_Ellipse(self, S):
        """Ellipse of the polarized part of S, valid for every orientation.

        a, b: semi-axes (b < 0 means S3 < 0), psi: orientation in rad.
        """
        _, S1, S2, S3 = S
        linear = np.hypot(S1, S2)
        polarized = np.hypot(linear, S3)  # never smaller than linear

        a = np.sqrt((polarized + linear) / 2)
        b = np.copysign(np.sqrt((polarized - linear) / 2), S3)
        psi = 0.5 * np.arctan2(S2, S1)  # -90 deg < psi <= 90 deg

        t = np.linspace(0, 2 * np.pi, 721)
        x = a * np.cos(t) * np.cos(psi) - b * np.sin(t) * np.sin(psi)
        y = a * np.cos(t) * np.sin(psi) + b * np.sin(t) * np.cos(psi)

        return {"x": x, "y": y, "a": a, "b": b, "psi": psi}

    # --- output --------------------------------------------------------------

    def PrintFit(self):
        print("Fit results")
        for m in self.MEASUREMENTS:
            if not m["fit"]:
                print(f"  {m['name']}: not fitted, beta0 = 0")
            elif m["I0"] is not None:
                print(f"  {m['name']}: beta0 = ({m['beta0']:.2f} +- "
                      f"{m['beta0_err']:.2f}) deg, I0 = {m['I0']:.4g}")

        if any(m["stokes"] is not None for m in self.MEASUREMENTS):
            print("\n" + self._stokes_report())

    def Save_Stokes(self):
        """Write all Stokes parameters, errors and DOP to stokes.txt."""
        report = self._stokes_report()
        if not report:
            raise RuntimeError("Run Calc_Stokes first.")

        with open(self.STOKES_FILE, "w", encoding="utf-8") as file:
            file.write(report + "\n")

    def _stokes_report(self):
        names = ["S0", "S1", "S2", "S3", "S1/S0", "S2/S0", "S3/S0", "DOP"]
        blocks = []

        for m in self.MEASUREMENTS:
            if m["stokes"] is None:
                continue
            values = [*m["stokes"], *m["stokes_norm"][1:], m["dop"]]
            errors = [*m["stokes_err"], *m["stokes_norm_err"][1:], m["dop_err"]]

            blocks.append("\n".join([m["name"]] + [
                f"  {name:5} = {value:.5g} ± {error:.2g}"
                for name, value, error in zip(names, values, errors)
            ]))

        return "\n\n".join(blocks)

    def Plot_Measurements(self):
        """Polar plot of data, theory (beta0 = 0) and fit.

        The fit curve uses the Stokes parameters from Calc_Stokes.
        """
        if any(m["fit"] and m["stokes"] is None for m in self.MEASUREMENTS):
            raise RuntimeError("Run Calc_Stokes first.")
        self._plot_grid(self._plot_polar, self.MEASUREMENTS, self.FIG_SIZE,
                         self.PLOT_FILE, subplot_kw={"projection": "polar"})


    def Plot_Ellipses(self):
        """Plot measured and expected polarization ellipses.

        Measurements added with show_ellipse=False are skipped.
        """
        selected = [m for m in self.MEASUREMENTS if m["show_ellipse"]]
        if not selected:
            raise RuntimeError("No measurements selected for the ellipse plot.")
        if any(m["ellipse"] is None for m in selected):
            raise RuntimeError("Run Calc_Stokes first.")
        self._plot_grid(self._plot_ellipse, selected, self.ELLIPSE_FIG_SIZE,
                        self.ELLIPSE_FILE)

    def _plot_grid(self, plot, measurements, fig_size, file, **kwargs):
        """One panel per measurement, shared legend, save to file."""
        n_rows = int(np.ceil(len(measurements) / self.N_COLs))
        # Figure without pyplot: saves to file without loading a GUI backend
        fig = Figure(figsize=fig_size, layout="constrained")
        axes = fig.subplots(n_rows, self.N_COLs, squeeze=False, **kwargs)
        handles = {}

        for i, ax in enumerate(axes.flat):
            if i >= len(measurements):
                ax.remove()
                continue
            plot(ax, measurements[i])
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)

        if "projection" in str(kwargs):
            for ax in axes[:, 0]:
                ax.set_ylabel(r"Intensität $I$", labelpad=22)

        labels = sorted(handles, key=lambda k: k == "Anpassung")  # fit last
        fig.legend([handles[k] for k in labels], labels,
                   loc="outside lower center", ncols=3)

        fig.savefig(file, dpi=self.DPI)

    def _plot_polar(self, ax, m):
        fine = np.linspace(0, 2 * np.pi, 721)
        S = m["stokes_guess"]
        fitted = m["I0"] is not None  # I0 only exists after a fit
        curve = None

        ax.plot(m["beta"], m["intensity"], "ko", ms=2.2, zorder=3, label="Messwerte")

        if m["show_theory"]:
            I0 = m["I0"]
            if not fitted:  # only scale the theory to the data
                theory = self.calc_intensity(m["beta"], S)
                I0 = np.sum(m["intensity"] * theory) / np.sum(theory**2)
            curve = I0 * self.calc_intensity(fine, S)
            ax.plot(fine, curve, "--", color="tab:orange",
                    label=r"Theorie ($\beta_0 = 0°$)")

        if fitted:
            curve = self.calc_intensity(fine + np.deg2rad(m["beta0"]), m["stokes"])
            ax.plot(fine, curve, color="tab:blue", label="Anpassung")
            value = self._format_error(m["beta0"], m["beta0_err"])
            ax.set_xlabel(rf"$\beta_0 = {value}°$", labelpad=2)

        if curve is not None:  # radial labels where the curve is smallest
            ax.set_rlabel_position(np.rad2deg(fine[np.argmin(curve)]))

        ax.set_title(m["title"], pad=4)
        ax.set_xticks(np.arange(8) * np.pi / 4,
                      ["0", "π/4", "π/2", "3π/4", "π", "5π/4", "3π/2", "7π/4"])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=4, steps=[1, 2, 2.5, 3, 5, 10], prune="both"))
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        ax.grid(True)

    def _plot_ellipse(self, ax, m):
        e = m["ellipse"]
        x, y, limit = e["x"], e["y"], e["a"]
        ax.plot(x, y, color="black", linewidth=1.8, zorder=3, label="Messung")

        # rotation direction of the measurement
        ax.annotate("", xy=(x[91], y[91]), xytext=(x[90], y[90]),
                    arrowprops={"arrowstyle": "->", "color": "tab:blue", "lw": 1.2})

        if m["show_theory"]:
            e = m["ellipse_expected"]
            ax.plot(e["x"], e["y"], "--", color="tab:orange", zorder=4,
                    label="Theorie")
            limit = max(limit, e["a"])

        ax.set_title(m["title"])
        ax.set_xlabel(r"$E_x$")
        ax.set_ylabel(r"$E_y$")
        ax.tick_params(labelsize=8)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.axhline(0, color="grey", linewidth=0.5, zorder=1)
        ax.axvline(0, color="grey", linewidth=0.5, zorder=1)
        ax.set_xlim(-1.2 * limit, 1.2 * limit)
        ax.set_ylim(-1.2 * limit, 1.2 * limit)

    @staticmethod
    def _format_error(value, err):
        """Value and error, error with two significant digits."""
        if not (np.isfinite(err) and err > 0):
            return f"{value:.2f}".replace(".", "{,}")

        digits = max(0, 1 - int(np.floor(np.log10(err))))
        v, e = (f"{x:.{digits}f}".replace(".", "{,}") for x in (value, err))
        return rf"({v} \pm {e})"