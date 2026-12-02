"""Plot existing fixed-bin CIs and conditional failure; no inference/refitting."""
from quantlang import ROOT,plots
import pandas as pd

for path in sorted((ROOT/"results/tables").glob("*-margin-bins.csv")):
    stem=path.name.removesuffix("-margin-bins.csv")
    plots.margin_bins(pd.read_csv(path),stem)
    print("Refreshed",stem,"margin/flip/failure confidence intervals")
