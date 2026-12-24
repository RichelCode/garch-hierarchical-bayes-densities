"""Stage 6: leave-one-ticker-out transfer. The hierarchical layer is re-estimated
without the held-out ticker, whose intercept is integrated over the population
distribution. Two scales are compared for the held-out ticker: its own
re-estimated EGARCH(1,1)-t forecast, and a forecast filtered with parameters
borrowed from the other seven tickers (no estimation on the held-out asset)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from hbgarch import config as C
from hbgarch.design import SIGMA_MAIN, load, standardise
from hbgarch.hb import fit, predict_unseen, predictive_df
from hbgarch.scoring import coverage, log_score, pit
from scipy import stats

df = load()
X, _, _ = standardise(df)
y_all = df.target_ret.to_numpy()

# EGARCH(1,1)-t training-block parameters for every ticker
params = {}
for tk in C.TICKERS:
    g = df[df.Ticker == tk].sort_values("Date")
    yy = g["ret"].to_numpy() * 100
    n_tr = int((g.Date <= C.TRAIN_END).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params[tk] = arch_model(yy[:n_tr], mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="t",
                                rescale=False).fit(disp="off").params
params = pd.DataFrame(params).T


def borrowed_sigma(tk):
    others = params.drop(index=tk).median()
    g = df[df.Ticker == tk].sort_values("Date")
    yy = pd.Series(g["ret"].to_numpy() * 100, index=g.Date)
    mod = arch_model(yy, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="t", rescale=False)
    res = mod.fix(others.to_numpy())
    fc = res.forecast(horizon=1, start=0, reindex=True, align="origin")
    return pd.Series(np.sqrt(fc.variance.iloc[:, 0].to_numpy()) / 100, index=g.Date), float(others["nu"])


rows = []
for k, tk in enumerate(C.TICKERS):
    keep_tr = ((df.split == "train") & (df.Ticker != tk)).to_numpy()
    others = [t for t in C.TICKERS if t != tk]
    gmap = {t: i for i, t in enumerate(others)}
    g = df.loc[keep_tr, "Ticker"].map(gmap).to_numpy()
    post = fit(X[keep_tr], y_all[keep_tr], g, df.loc[keep_tr, SIGMA_MAIN].to_numpy(), n_groups=7,
               n_chains=4, n_iter=20000, burn=10000, thin=2, seed=C.SEED + k, dist="t")
    nu = predictive_df(post)
    te = ((df.split == "test") & (df.Ticker == tk)).to_numpy()
    yt = y_all[te]
    sig_b, _ = borrowed_sigma(tk)
    sig_b = sig_b.reindex(df.loc[te, "Date"]).to_numpy()
    for label, sig in (("own scale", df.loc[te, SIGMA_MAIN].to_numpy()), ("borrowed scale", sig_b)):
        mu, sc, _ = predict_unseen(X[te], sig, post)
        u = pit(yt, mu, sc, nu)
        rows.append({"ticker": tk, "scale": label, "log_score": float(log_score(yt, mu, sc, nu).mean()),
                     "cov90": coverage(yt, mu, sc, nu, 0.90), "cov95": coverage(yt, mu, sc, nu, 0.95),
                     "pit_ks_p": float(stats.kstest(u, "uniform").pvalue),
                     "nu": nu, "tau_alpha": float(np.sqrt(post.tau_a2).mean())})
    print(rows[-2], rows[-1], flush=True)

res = pd.DataFrame(rows)
# the same tickers scored by the in-sample model, for reference
ins = pd.read_parquet(C.PROC / "pred_hb_main.parquet")
ins = ins[ins.split == "test"]
ref = []
for tk in C.TICKERS:
    d = ins[ins.Ticker == tk]
    ref.append({"ticker": tk, "scale": "in-sample model", "log_score": float(log_score(d.target_ret, d.mu, d.scale_uncal, d.df).mean()),
                "cov90": coverage(d.target_ret, d.mu, d.scale_uncal, d.df.iloc[0], 0.90),
                "cov95": coverage(d.target_ret, d.mu, d.scale_uncal, d.df.iloc[0], 0.95),
                "pit_ks_p": float(stats.kstest(pit(d.target_ret, d.mu, d.scale_uncal, d.df), "uniform").pvalue)})
res = pd.concat([res, pd.DataFrame(ref)], ignore_index=True)
res.to_csv(C.TABLES / "transfer_loto.csv", index=False)
print(res.groupby("scale")[["log_score", "cov90", "cov95"]].mean().round(4))
params.to_csv(C.TABLES / "egarch_t_training_params.csv")
