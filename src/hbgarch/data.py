"""Raw data loading, cleaning and feature engineering.

Every feature is observable at the close of day t and the target is the log
return from t to t+1. Market, VIX and macro inputs enter with a one-day lag
(their value at t-1), so that no input depends on data published after the
close of t. Macro series are first aligned to the trading calendar
(last available value on or before each trading day) and differenced over
trading days, so weekend and holiday changes are carried into the next
trading day instead of being lost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

BASE_FEATURES = [
    "ret", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10",
    "ret_vol5", "ret_vol10", "ret_vol20",
    "mkt_ret_lag1", "vix_log_lag1", "vix_ret_lag1",
    "DFF_diff_lag1", "DGS10_diff_lag1",
]
LEVEL_FEATURES = ["SP500_lag1", "DFF_lag1", "DGS10_lag1"]   # non-stationary, audit only


def load_prices() -> pd.DataFrame:
    px = pd.read_csv(C.RAW / "prices_adj_close.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    return px


def load_macro(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    fr = pd.read_csv(C.RAW / "fred_macro.csv", parse_dates=["DATE"]).set_index("DATE").sort_index()
    fr = fr.apply(pd.to_numeric, errors="coerce")
    # last value published on or before each trading day
    return fr.reindex(fr.index.union(trading_days)).ffill().reindex(trading_days)


def cleaning_report(px: pd.DataFrame) -> pd.DataFrame:
    """Missing values and non-positive prices per series inside the study window."""
    win = px.loc[(px.index >= C.SAMPLE_START - pd.Timedelta(days=60)) & (px.index <= C.SAMPLE_END + pd.Timedelta(days=5))]
    rows = []
    for col in C.TICKERS + [C.MARKET, C.VIX]:
        s = win[col]
        rows.append({"series": col, "first": s.first_valid_index().date(), "last": s.last_valid_index().date(),
                     "n": int(s.notna().sum()), "missing": int(s.isna().sum()),
                     "non_positive": int((s <= 0).sum())})
    return pd.DataFrame(rows)


def build_panel() -> pd.DataFrame:
    px = load_prices()
    cols = C.TICKERS + [C.MARKET, C.VIX]
    # Trading calendar = days on which every series has a price.
    px = px[cols].dropna()
    days = px.index
    macro = load_macro(days)

    logp = np.log(px)
    lr = logp.diff()
    mkt = lr[C.MARKET]
    vix_log = np.log(px[C.VIX])
    common = pd.DataFrame(index=days)
    common["mkt_ret_lag1"] = mkt.shift(1)
    common["vix_log_lag1"] = vix_log.shift(1)
    common["vix_ret_lag1"] = vix_log.diff().shift(1)
    common["DFF_diff_lag1"] = macro["DFF"].diff().shift(1)
    common["DGS10_diff_lag1"] = macro["DGS10"].diff().shift(1)
    common["SP500_lag1"] = macro["SP500"].shift(1)
    common["DFF_lag1"] = macro["DFF"].shift(1)
    common["DGS10_lag1"] = macro["DGS10"].shift(1)

    frames = []
    for tk in C.TICKERS:
        r = lr[tk]
        f = pd.DataFrame(index=days)
        f["Ticker"] = tk
        f["target_ret"] = r.shift(-1)
        f["ret"] = r
        for k in (1, 2, 3, 5, 10):
            f[f"ret_lag{k}"] = r.shift(k)
        for w in (5, 10, 20):
            f[f"ret_vol{w}"] = r.rolling(w).std()
        f = f.join(common)
        frames.append(f)
    panel = pd.concat(frames).reset_index(names="Date")
    panel["target_date"] = panel.groupby("Ticker")["Date"].shift(-1)
    panel = panel[(panel["Date"] >= C.SAMPLE_START) & (panel["Date"] <= C.SAMPLE_END)]
    panel = panel.dropna(subset=["target_ret"] + BASE_FEATURES + LEVEL_FEATURES)
    panel["split"] = panel["Date"].map(C.split_of)
    panel = panel.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return panel
