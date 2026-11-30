"""Aufgabe 4: Stokes-Parameter (Gl. 10a-d), DOP und Fehlerfortpflanzung."""

import os

import numpy as np


# --- Einstellungen ----------------------------------------------------------
DATA_DIR = "data/4"
STOKES_FILE = "results/4/stokes_parameters.txt"
MEASUREMENTS_FILE = "results/4/measurements_stokes.txt"

ALPHA = 0                       # Bogenmaß
DELTA = 1.4921                  # Bogenmaß
DELTA_ERR = 0.0331              # Unsicherheit von DELTA

# (beta0, Fehler) in Grad:
BETA0 = {
    "circ_L": (6.85158, 0.176032),  # I0 = 1.09545e-06 ± 3.9e-09
    "circ_R": (6.77791, 0.147184),  # I0 = 1.09869e-06 ± 3.3e-09
    "lin_45": (12.1588, 0.0870269),  # I0 = 1.21215e-06 ± 2.3e-09
    "lin_vert": (7.04955, 0.0489351),  # I0 = 1.22832e-06 ± 2.4e-09
}

NAMES = [
    "S0", "S1", "S2", "S3",
    "S1/S0", "S2/S0", "S3/S0", "DOP"
]

reports = []
measurements = []


# --- Berechnung -------------------------------------------------------------
for filename, values in BETA0.items():

    if None in values:
        raise SystemExit(
            f"Bitte beta0 für {filename} in BETA0 eintragen."
        )

    b0, b0_err = np.deg2rad(values)
    a, d = ALPHA, DELTA

    # --- Messwerte ----------------------------------------------------------
    angles, I = np.loadtxt(
        os.path.join(DATA_DIR, f"{filename}.txt"),
        usecols=(0, 1),
        unpack=True
    )

    if angles[-1] - angles[0] >= 359.5:
        # 360° doppelt gemessen
        angles, I = angles[:-1], I[:-1]

    beta = np.deg2rad(angles)
    N = len(I)

    # --- Fourierkoeffizienten -----------------------------------------------
    c0 = 1 / N * np.sum(I)
    s2 = 2 / N * np.sum(I * np.sin(2 * beta))
    c4 = 2 / N * np.sum(I * np.cos(4 * beta))
    s4 = 2 / N * np.sum(I * np.sin(4 * beta))

    # --- Stokes-Parameter (10a-d) und DOP ----------------------------------
    x = 2 * a - 4 * b0
    y = 2 * a - 2 * b0
    z = 4 * a - 4 * b0

    g = (1 + np.cos(d)) / (1 - np.cos(d))

    S1 = 4 / (1 - np.cos(d)) * (
        c4 * np.cos(x) + s4 * np.sin(x)
    )

    S2 = 4 / (1 - np.cos(d)) * (
        s4 * np.cos(x) - c4 * np.sin(x)
    )

    S3 = 2 * s2 / (np.sin(d) * np.cos(y))

    S0 = 2 * c0 - 2 * g * (
        c4 * np.cos(z) + s4 * np.sin(z)
    )

    S = np.array([S0, S1, S2, S3])

    n = np.array([S1, S2, S3]) / S0
    DOP = np.sqrt(np.sum(n**2))

    # --- Gaußsche Fehlerfortpflanzung ---------------------------------------
    # Ableitungen nach beta0
    dS_b = np.array([
        8 * g * (s4 * np.cos(z) - c4 * np.sin(z)),
        -4 * S2,
        4 * S1,
        -2 * S3 * np.tan(y)
    ])

    # Ableitungen nach delta
    f = np.sin(d) / (1 - np.cos(d))

    dS_d = np.array([
        4 * f / (1 - np.cos(d)) * (
            c4 * np.cos(z) + s4 * np.sin(z)
        ),
        -S1 * f,
        -S2 * f,
        -S3 / np.tan(d)
    ])

    S_err = np.sqrt(
        (dS_b * b0_err)**2 +
        (dS_d * DELTA_ERR)**2
    )

    # --- Quotientenregel für S_i/S0 -----------------------------------------
    dn_b = (dS_b[1:] - n * dS_b[0]) / S0
    dn_d = (dS_d[1:] - n * dS_d[0]) / S0

    n_err = np.sqrt(
        (dn_b * b0_err)**2 +
        (dn_d * DELTA_ERR)**2
    )

    # --- Kettenregel für DOP ------------------------------------------------
    DOP_err = np.sqrt(
        (np.dot(n, dn_b) * b0_err)**2 +
        (np.dot(n, dn_d) * DELTA_ERR)**2
    ) / DOP

    # --- Ausgabe der Stokes-Parameter ---------------------------------------
    results = [*S, *n, DOP]
    errors = [*S_err, *n_err, DOP_err]

    lines = [f"{filename}  (N = {N})"]

    for name, value, error in zip(NAMES, results, errors):
        lines.append(
            f"  {name:5} = {value} ± {error}".replace(".", ",")
        )

    reports.append("\n".join(lines))

    # --- Daten für MEASUREMENTS ---------------------------------------------
    measurements.append({
        "title": filename,
        "stokes": tuple(n)
    })


# --- Ausgabe der Stokes-Ergebnisse ------------------------------------------
report = "\n\n".join(reports)

print(report)

os.makedirs(os.path.dirname(STOKES_FILE), exist_ok=True)

with open(STOKES_FILE, "w", encoding="utf-8") as file:
    file.write(report + "\n")


# --- Ausgabe im Python-Format für Ellipsen ----------------------------------
measurement_lines = ["MEASUREMENTS = ["]

for measurement in measurements:

    s1, s2, s3 = measurement["stokes"]

    measurement_lines.append("    {")
    measurement_lines.append(
        f'        "title": "{measurement["title"]}",'
    )
    measurement_lines.append(
        f'        "stokes": (1, {s1}, {s2}, {s3}),'
    )
    measurement_lines.append("    },")

measurement_lines.append("]")

measurement_report = "\n".join(measurement_lines)

print("\n\n" + measurement_report)

with open(MEASUREMENTS_FILE, "w", encoding="utf-8") as file:
    file.write(measurement_report + "\n")

print(f"\nStokes-Ergebnisse gespeichert: {STOKES_FILE}")
print(f"MEASUREMENTS gespeichert: {MEASUREMENTS_FILE}")
