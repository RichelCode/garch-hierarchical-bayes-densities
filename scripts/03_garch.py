"""Stage 3: test for ARCH effects, select the volatility specification from the data,
estimate it on the training block and produce one-step-ahead conditional SDs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from hbgarch import config as C
from hbgarch.garch import (SPECS, arch_effect_tests, ewma_sigma, fit_expanding, fit_fixed,
                           specification_search, standardized_residual_tests)

panel = pd.read_parquet(C.PROC / "panel.parquet")
tests, search, params, resid_tests, sig_frames = [], [], [], [], []

for tk in C.TICKERS:
    g = panel[panel.Ticker == tk].set_index("Date").sort_index()
    y = g["ret"] * 100.0                      # return realised on t, percent
    n_train = int((g.index <= C.TRAIN_END).sum())
    ytr = y.iloc[:n_train]

    tests.append({"ticker": tk, **arch_effect_tests(ytr)})
    s = specification_search(ytr)
    s.insert(0, "ticker", tk)
    search.append(s)

    out = pd.DataFrame(index=g.index)
    for name in ["GARCH(1,1)-N", "GARCH(1,1)-t", "GJR-GARCH(1,1)-t", "EGARCH(1,1)-t"]:
        sig, res = fit_fixed(y, SPECS[name], n_train)
        if not (res.convergence_flag == 0 and np.isfinite(res.params).all() and sig.max() < 1.0):
            raise RuntimeError(f"{tk} {name}: fit failed validation")
        out[name] = sig
        if name == "GARCH(1,1)-t":
            p, se = res.params, res.std_err
            params.append({"ticker": tk, "omega": p["omega"], "omega_se": se["omega"],
                           "alpha": p["alpha[1]"], "alpha_se": se["alpha[1]"],
                           "beta": p["beta[1]"], "beta_se": se["beta[1]"],
                           "nu": p["nu"], "nu_se": se["nu"],
                           "persistence": p["alpha[1]"] + p["beta[1]"],
                           "half_life_days": np.log(0.5) / np.log(p["alpha[1]"] + p["beta[1]"]),
                           "uncond_ann_vol_pct": np.sqrt(252 * p["omega"] / (1 - p["alpha[1]"] - p["beta[1]"])),
                           "loglik": res.loglikelihood, "aic": res.aic, "bic": res.bic})
            resid_tests.append({"ticker": tk, **standardized_residual_tests(res, n_train)})
    refits = [d for d in pd.date_range("2020-01-01", "2025-12-01", freq="MS")]
    refits = [g.index[g.index >= d][0] for d in refits]
    for name in ["GARCH(1,1)-t", "GJR-GARCH(1,1)-t", "EGARCH(1,1)-t"]:
        exp = fit_expanding(y, SPECS[name], refits)
        out[f"{name} expanding"] = exp.where(g.index >= refits[0], out[name])
    out["EWMA(0.94)"] = ewma_sigma(y) / 100.0
    out["Rolling 20-day"] = g["ret_vol20"]
    out["Ticker"] = tk
    sig_frames.append(out.reset_index())
    print(f"{tk}: done", flush=True)

pd.DataFrame(tests).to_csv(C.TABLES / "arch_effect_tests.csv", index=False)
search = pd.concat(search)
search.to_csv(C.TABLES / "garch_specification_search.csv", index=False)
params = pd.DataFrame(params)
params.to_csv(C.TABLES / "garch11t_parameters.csv", index=False)
pd.DataFrame(resid_tests).to_csv(C.TABLES / "garch11t_residual_tests.csv", index=False)
sig = pd.concat(sig_frames)
sig.to_parquet(C.PROC / "sigma.parquet", index=False)

print(pd.DataFrame(tests).round(4).to_string(index=False))
best = search.loc[search.groupby("ticker")["bic"].idxmin(), ["ticker", "spec"]]
print("BIC-best:", best.to_string(index=False))
best_aic = search.loc[search.groupby("ticker")["aic"].idxmin(), ["ticker", "spec"]]
print("AIC-best:", best_aic.to_string(index=False))
print(search.pivot(index="spec", columns="ticker", values="bic").round(1))
print(params.round(4).to_string(index=False))
print(pd.DataFrame(resid_tests).round(3).to_string(index=False))
