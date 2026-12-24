"""Shared design matrices, scale selection and predictive helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data import BASE_FEATURES

SIGMA_MAIN = "EGARCH(1,1)-t expanding"     # selected by validation QLIKE (stage 3)
SIGMA_DRAFT = "GARCH(1,1)-t"               # frozen GARCH(1,1)-t, as in the first draft


def load() -> pd.DataFrame:
    p = pd.read_parquet(C.PROC / "panel.parquet")
    s = pd.read_parquet(C.PROC / "sigma.parquet")
    df = p.merge(s, on=["Date", "Ticker"], how="left", validate="one_to_one")
    df["g"] = df["Ticker"].map({t: i for i, t in enumerate(C.TICKERS)}).astype(int)
    return df


def standardise(df: pd.DataFrame, features=BASE_FEATURES):
    tr = df[df.split == "train"]
    mu, sd = tr[features].mean(), tr[features].std()
    return ((df[features] - mu) / sd).to_numpy(float), mu, sd


def iqr_factor(z: np.ndarray, df: float) -> float:
    """Scale factor that matches the interquartile range of standardised residuals z
    to that of the model's own standard predictive distribution."""
    target = 2 * (stats.t.ppf(0.75, df) if np.isfinite(df) else stats.norm.ppf(0.75))
    return float(np.subtract(*np.percentile(z, [75, 25])) / target)


def t_scale_from_sd(sd, df):
    df = np.asarray(df, float)
    return np.where(np.isfinite(df), sd * np.sqrt(np.where(np.isfinite(df), (df - 2) / df, 1.0)), sd)
