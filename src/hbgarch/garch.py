"""Conditional-variance models: specification search, estimation and one-step forecasts.

Returns are modelled in percent (the arch package's recommended scaling) and
forecasts are converted back to decimal log-return units before they are used
anywhere else. The value stored at date t is sigma_{t+1|t}, the forecast of the
conditional SD of the return realised on t+1, built from information through t.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

SPECS = {
    "GARCH(1,1)-N": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "GARCH(1,1)-t": dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "GARCH(1,1)-skt": dict(vol="GARCH", p=1, o=0, q=1, dist="skewt"),
    "GARCH(1,2)-t": dict(vol="GARCH", p=1, o=0, q=2, dist="t"),
    "GARCH(2,1)-t": dict(vol="GARCH", p=2, o=0, q=1, dist="t"),
    "GARCH(2,2)-t": dict(vol="GARCH", p=2, o=0, q=2, dist="t"),
    "GJR-GARCH(1,1)-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1)-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}


def _fit(y_pct: pd.Series, spec: dict, last_obs=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = arch_model(y_pct, mean="Zero", rescale=False, **spec)
        return mod.fit(disp="off", update_freq=0, last_obs=last_obs, options={"maxiter": 2000})


def arch_effect_tests(r: pd.Series, lags: int = 10) -> dict:
    """Ljung-Box on returns and squared returns, and Engle's ARCH-LM test."""
    r = r.dropna()
    lb_r = acorr_ljungbox(r, lags=[lags], return_df=True).iloc[0]
    lb_r2 = acorr_ljungbox(r**2, lags=[lags], return_df=True).iloc[0]
    lm = het_arch(r - r.mean(), nlags=5)
    return {"LB_r_stat": lb_r.lb_stat, "LB_r_p": lb_r.lb_pvalue,
            "LB_r2_stat": lb_r2.lb_stat, "LB_r2_p": lb_r2.lb_pvalue,
            "ARCH_LM_stat": lm[0], "ARCH_LM_p": lm[1]}


def specification_search(y_pct: pd.Series) -> pd.DataFrame:
    rows = []
    for name, spec in SPECS.items():
        res = _fit(y_pct, spec)
        rows.append({"spec": name, "loglik": res.loglikelihood, "aic": res.aic, "bic": res.bic,
                     "k": len(res.params), "converged": res.convergence_flag == 0})
    return pd.DataFrame(rows)


def fit_fixed(y_pct: pd.Series, spec: dict, n_train: int):
    """Estimate on the first n_train observations, then filter forward with frozen parameters.

    Returns (sigma_decimal aligned to y's index, fitted result)."""
    res = _fit(y_pct, spec, last_obs=n_train)
    fc = res.forecast(horizon=1, start=0, reindex=True, align="origin")
    sigma = np.sqrt(fc.variance.iloc[:, 0]) / 100.0
    return sigma, res


def fit_expanding(y_pct: pd.Series, spec: dict, refit_dates: list[pd.Timestamp]) -> pd.Series:
    """Re-estimate on all data before each refit date and filter forward to the next one."""
    out = pd.Series(np.nan, index=y_pct.index)
    idx = y_pct.index
    for k, d in enumerate(refit_dates):
        last_obs = int((idx < d).sum())
        res = _fit(y_pct, spec, last_obs=last_obs)
        fc = res.forecast(horizon=1, start=0, reindex=True, align="origin")
        sig = np.sqrt(fc.variance.iloc[:, 0]) / 100.0
        end = refit_dates[k + 1] if k + 1 < len(refit_dates) else idx[-1] + pd.Timedelta(days=1)
        # Rows d .. end-1 use parameters estimated only on returns dated before d;
        # the forecast at row t still filters returns through t.
        sel = (idx >= d) & (idx < end)
        out[sel] = sig[sel]
    return out


def ewma_sigma(r: pd.Series, lam: float = 0.94, init_n: int = 60) -> pd.Series:
    """RiskMetrics EWMA one-step-ahead SD: sigma2_{t+1|t} = lam*sigma2_{t|t-1} + (1-lam)*r_t^2."""
    r = r.astype(float)
    s2 = np.empty(len(r))
    s2_prev = float(np.var(r.iloc[:init_n]))
    for i, x in enumerate(r.to_numpy()):
        s2_prev = lam * s2_prev + (1 - lam) * x * x
        s2[i] = s2_prev
    return pd.Series(np.sqrt(s2), index=r.index)


def standardized_residual_tests(res, n_train: int, lags: int = 10) -> dict:
    z = (res.resid / res.conditional_volatility).iloc[:n_train].dropna()
    lb = acorr_ljungbox(z, lags=[lags], return_df=True).iloc[0]
    lb2 = acorr_ljungbox(z**2, lags=[lags], return_df=True).iloc[0]
    lm = het_arch(z, nlags=5)
    return {"z_LB_p": lb.lb_pvalue, "z2_LB_p": lb2.lb_pvalue, "z_ARCH_LM_p": lm[1]}
