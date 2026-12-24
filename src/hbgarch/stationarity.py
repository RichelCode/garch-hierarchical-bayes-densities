"""Unit-root and stationarity tests (ADF, Phillips-Perron, KPSS)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch.unitroot import ADF, KPSS, PhillipsPerron


def test_series(name: str, s: pd.Series, kind: str) -> dict:
    s = s.dropna().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = ADF(s, trend="c", method="aic")
        pp = PhillipsPerron(s, trend="c")
        kpss = KPSS(s, trend="c")
    adf_p, pp_p, kpss_p = float(adf.pvalue), float(pp.pvalue), float(kpss.pvalue)
    # Unit root rejected by ADF and PP at 5%, and stationarity not rejected by KPSS at 5%.
    if adf_p < 0.05 and pp_p < 0.05 and kpss_p >= 0.05:
        verdict = "stationary"
    elif adf_p >= 0.05 and pp_p >= 0.05 and kpss_p < 0.05:
        verdict = "unit root"
    else:
        verdict = "mixed"
    return {"series": name, "kind": kind, "n": len(s),
            "adf_stat": float(adf.stat), "adf_p": adf_p, "adf_lags": int(adf.lags),
            "pp_stat": float(pp.stat), "pp_p": pp_p,
            "kpss_stat": float(kpss.stat), "kpss_p": kpss_p, "verdict": verdict}
