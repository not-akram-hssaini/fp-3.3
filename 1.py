import matplotlib.pyplot as plt
import numpy as np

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

Current, Intensity = np.loadtxt("data/1.txt", usecols=(0, 1), unpack=True)
Intensity_Corrected = (Intensity-Intensity[0]) * 1e6

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(Current, Intensity_Corrected, "ko", ms=2.2, label="Messwerte")
ax.plot(Current, Intensity_Corrected, "--", ms=2.2, label="P-I-Kennlinie", color="tab:blue")

ax.legend(loc="lower right")
ax.set_xlabel("Strom $I$ in mA")
ax.set_ylabel("Intensität $I$ in $µW/m^2$")
ax.set_xlim(0,52)
ax.set_ylim(0,None)
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("results/1.png", dpi=300)
# plt.show()