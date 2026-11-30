from Helper import Helper




help = Helper(
    DATA_DIR = "data/4",
    RESULT_DIR = "results/4",
    ELLIPSE_FIG_SIZE = (6.3, 6.3),
    FIG_SIZE = (6.3, 7.4),
    DPI = 300,
    N_COLs = 2,
    ALPHA = 0,
    DELTA = 1.4921,
    DELTA_ERR = 0.0331
)

help.Add_Measurement(
    "circ_L",
    "Zirkular polarisiert (L)",
    (1, 0, 0, 1),
    True,
    True,
)
help.Add_Measurement(
    "circ_R",
    "Zirkular polarisiert (R)",
    (1, 0, 0, -1),
    True,
    True,
)
help.Add_Measurement(
    "lin_45",
    "Linear polarisiert (π/4)",
    (1, 0, 1, 0),
    True,
    True,
)
help.Add_Measurement(
    "lin_vert",
    "Linear polarisiert (vertikal)",
    (1, -1, 0, 0),
    True,
    True,
)

help.Fit_Measurements()
help.Calc_Stokes()
help.Save_Stokes()
help.PrintFit()


help.Plot_Measurements()
help.Plot_Ellipses()