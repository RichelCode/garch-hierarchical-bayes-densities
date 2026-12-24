"""Stage 1: clean the raw prices and macro series and build the modelling panel."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from hbgarch import config as C
from hbgarch.data import build_panel, cleaning_report, load_prices

rep = cleaning_report(load_prices())
rep.to_csv(C.TABLES / "data_cleaning_report.csv", index=False)
print(rep.to_string(index=False))

panel = build_panel()
panel.to_parquet(C.PROC / "panel.parquet", index=False)
summ = panel.groupby("split").agg(rows=("Date", "size"), days=("Date", "nunique"),
                                  start=("Date", "min"), end=("Date", "max"))
summ.to_csv(C.TABLES / "splits.csv")
print(summ)
