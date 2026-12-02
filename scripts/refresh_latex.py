"""Export escaped LaTeX from existing measured CSVs without inference/analysis."""
from quantlang import ROOT
import pandas as pd

paths=sorted((ROOT/"results/tables").glob("*.csv"))
for path in paths:
    frame=pd.read_csv(path)
    path.with_suffix(".tex").write_text(frame.to_latex(index=False,float_format="%.6g",escape=True))
print("Exported",len(paths),"escaped LaTeX tables from measured CSVs; numeric data unchanged")
