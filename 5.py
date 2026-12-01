from Helper import Helper

help = Helper(
    DATA_DIR = "data/5",
    RESULT_DIR = "results/5",
    ELLIPSE_FIG_SIZE = (4, 2.5),
    FIG_SIZE = (6.3, 2.8),
    DPI = 300,
    N_COLs = 3,
    ALPHA = 0,
    DELTA = 1.4921,
    DELTA_ERR = 0.0331
)

help.Add_Measurement(
    "led",
    "LED Alleine",
    (1, 0, 0, 0),
    False,
    False,
    False,
)
help.Add_Measurement(
    "brille_aussen",
    "Brille von Aussen",
    (1, 0, 1, 0),
    True,
    False,
    True,
)
help.Add_Measurement(
    "brille_innen",
    "Brille von Innen",
    (1, 0, 0, 1),
    True,
    False,
    True,
)

help.Fit_Measurements()
help.Calc_Stokes()
help.Save_Stokes()
help.PrintFit()


help.Plot_Measurements()

help.N_COLs = 2
help.Plot_Ellipses()