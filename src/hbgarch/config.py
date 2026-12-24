"""Project-wide constants: paths, sample, splits and tickers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
PAPER_TABLES = ROOT / "paper" / "tables"
PAPER_FIGURES = ROOT / "paper" / "figures"

TICKERS = ["AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "ORCL", "TSLA"]
MARKET = "SPY"
VIX = "^VIX"

# Panel rows are keyed by date t; the target is the log return from t to t+1.
SAMPLE_START = pd.Timestamp("2016-03-02")   # first row with a full 20-day warm-up for every feature
SAMPLE_END = pd.Timestamp("2025-12-29")     # last row whose target (30 Dec 2025 close) is observed
TRAIN_END = pd.Timestamp("2019-12-30")
VAL_END = pd.Timestamp("2022-12-29")

# Episodes shaded in time-series figures.
EPISODES = {
    "COVID-19 crash": (pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23")),
    "Fed tightening": (pd.Timestamp("2022-03-16"), pd.Timestamp("2023-07-26")),
}

SEED = 20261224

for _d in (PROC, TABLES, FIGURES, PAPER_TABLES, PAPER_FIGURES):
    _d.mkdir(parents=True, exist_ok=True)


def split_of(date: pd.Timestamp) -> str:
    if date <= TRAIN_END:
        return "train"
    if date <= VAL_END:
        return "val"
    return "test"
