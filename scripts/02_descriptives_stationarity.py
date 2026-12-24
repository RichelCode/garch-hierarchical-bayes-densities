"""Stage 2: descriptive statistics of returns and unit-root tests on every candidate series."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from hbgarch import config as C
from hbgarch.data import load_macro, load_prices
from hbgarch.stationarity import test_series

px = load_prices()[C.TICKERS + [C.MARKET, C.VIX]].dropna()
px = px[(px.index >= C.SAMPLE_START - pd.Timedelta(days=45)) & (px.index <= pd.Timestamp("2025-12-30"))]
macro = load_macro(px.index)
win = (px.index >= C.SAMPLE_START)
lr = np.log(px).diff()

# ---- descriptive statistics of daily log returns, full sample -----------------
rows = []
for tk in C.TICKERS + [C.MARKET]:
    r = lr.loc[win, tk].dropna()
    jb = stats.jarque_bera(r)
    rows.append({"ticker": tk, "n": len(r), "mean_pct": 100 * r.mean(), "sd_pct": 100 * r.std(),
                 "ann_return_pct": 100 * 252 * r.mean(), "ann_vol_pct": 100 * np.sqrt(252) * r.std(),
                 "skew": stats.skew(r), "excess_kurt": stats.kurtosis(r),
                 "min_pct": 100 * r.min(), "max_pct": 100 * r.max(), "jb_stat": jb.statistic, "jb_p": jb.pvalue})
desc = pd.DataFrame(rows)
desc.to_csv(C.TABLES / "descriptives.csv", index=False)
print(desc.round(3).to_string(index=False))

# by split: volatility regime
panel = pd.read_parquet(C.PROC / "panel.parquet")
bysplit = panel.groupby(["split", "Ticker"])["target_ret"].std().unstack(0) * 100 * np.sqrt(252)
bysplit = bysplit[["train", "val", "test"]]
bysplit.to_csv(C.TABLES / "ann_vol_by_split.csv")
print(bysplit.round(1))

# ---- unit-root tests --------------------------------------------------------------
res = []
for tk in C.TICKERS + [C.MARKET]:
    res.append(test_series(f"{tk} log price", np.log(px.loc[win, tk]), "level"))
    res.append(test_series(f"{tk} log return", lr.loc[win, tk], "return"))
vix = np.log(px.loc[win, C.VIX])
res.append(test_series("VIX (log level)", vix, "level"))
res.append(test_series("VIX (log change)", vix.diff(), "change"))
m = macro.loc[win]
res.append(test_series("S&P 500 index level", m["SP500"], "level"))
res.append(test_series("S&P 500 log return", np.log(m["SP500"]).diff(), "change"))
res.append(test_series("Effective fed funds rate", m["DFF"], "level"))
res.append(test_series("Effective fed funds rate, daily change", m["DFF"].diff(), "change"))
res.append(test_series("10-year Treasury yield", m["DGS10"], "level"))
res.append(test_series("10-year Treasury yield, daily change", m["DGS10"].diff(), "change"))
ur = pd.DataFrame(res)
ur.to_csv(C.TABLES / "unit_root_tests.csv", index=False)
print(ur.round(4).to_string(index=False))
