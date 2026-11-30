from Helper import Helper

help = Helper(
    DATA_DIR = "data/7",
    RESULT_DIR = "results/7",
    ELLIPSE_FIG_SIZE = (6.3, 2.8),
    FIG_SIZE = (6.3, 18),
    DPI = 300,
    N_COLs = 3,
    ALPHA = 0,
    DELTA = 1.4921,
    DELTA_ERR = 0.0331
)
help.Add_Measurement("0_4", "0_4", (1, -1, 0, 0), True, True)
help.Add_Measurement("0_8", "0_8", (1, -1, 0, 0), True, True)
help.Add_Measurement("1_2", "1_2", (1, -1, 0, 0), True, True)
help.Add_Measurement("1_6", "1_6", (1, -1, 0, 0), True, True)
help.Add_Measurement("1_7", "1_7", (1, -1, 0, 0), True, True)
help.Add_Measurement("1_8", "1_8", (1, -1, 0, 0), True, True)
help.Add_Measurement("1_9", "1_9", (1, -1, 0, 0), True, True)
help.Add_Measurement("2_0", "2_0", (1, -1, 0, 0), True, True)
help.Add_Measurement("2_1", "2_1", (1, -1, 0, 0), True, True)
help.Add_Measurement("2_2", "2_2", (1, -1, 0, 0), True, True)
help.Add_Measurement("3_0", "3_0", (1, -1, 0, 0), True, True)
help.Add_Measurement("4_0", "4_0", (1, -1, 0, 0), True, True)
help.Add_Measurement("5_0", "5_0", (1, -1, 0, 0), True, True)

help.Fit_Measurements()
help.Calc_Stokes()
help.Save_Stokes()
help.PrintFit()


import os

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

XLABEL = "Messparameter"  # replace with your quantity and unit

# x values from the names: "1_6" -> 1.6
data = sorted(help.MEASUREMENTS, key=lambda m: float(m["name"].replace("_", ".")))
x = [float(m["name"].replace("_", ".")) for m in data]
S = np.array([m["stokes_norm"][1:] for m in data])
S_err = np.array([m["stokes_norm_err"][1:] for m in data])

fig = Figure(figsize=(6.3, 3.5), layout="constrained")
ax = fig.subplots()

styles = [("o", "tab:blue"), ("s", "tab:orange"), ("^", "black")]
for i, (marker, color) in enumerate(styles):
    ax.errorbar(
        x, S[:, i], yerr=S_err[:, i],
        marker=marker, color=color, ms=3, capsize=2,
        label=rf"$S_{i + 1}/S_0$",
    )

ax.set_xlabel(XLABEL)
ax.set_ylabel(r"Normierte Stokes-Parameter $S_i/S_0$")
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.xaxis.set_major_formatter(comma)
ax.yaxis.set_major_formatter(comma)
ax.axhline(0, color="grey", linewidth=0.5, zorder=1)
ax.grid(True)
fig.legend(loc="outside lower center", ncols=3)

fig.savefig(os.path.join(os.path.dirname(help.STOKES_FILE), "stokes_normiert.png"),
            dpi=help.DPI)