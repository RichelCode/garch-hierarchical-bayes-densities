"""Stage 4: estimate the hierarchical Bayesian layer by blocked Gibbs sampling,
check convergence and produce posterior predictive densities."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import arviz as az
import numpy as np
import pandas as pd

from hbgarch import config as C
from hbgarch.data import BASE_FEATURES
from hbgarch.design import SIGMA_DRAFT, SIGMA_MAIN, iqr_factor, load, standardise
from hbgarch.hb import fit, inclusion_summary, predict_seen, predictive_df

N_ITER, BURN, THIN, CHAINS = 40000, 20000, 4, 4


def run(df, X, sigma_col, tag):
    tr = (df.split == "train").to_numpy()
    post = fit(X[tr], df.target_ret.to_numpy()[tr], df.g.to_numpy()[tr], df[sigma_col].to_numpy()[tr],
               n_groups=len(C.TICKERS), n_chains=CHAINS, n_iter=N_ITER, burn=BURN, thin=THIN,
               seed=C.SEED, dist="t")
    np.savez_compressed(C.PROC / f"posterior_{tag}.npz", **{k: getattr(post, k) for k in
                        ["beta", "alpha", "mu_alpha", "tau_a2", "s2", "tau_b2", "lambda2", "nu"]},
                        n_chains=CHAINS, xtwx_diag=post.xtwx_diag)

    # ---- convergence diagnostics ------------------------------------------
    named = {"mu_alpha": post.by_chain("mu_alpha"), "tau_alpha": np.sqrt(post.by_chain("tau_a2")),
             "s": np.sqrt(post.by_chain("s2")), "nu": post.by_chain("nu"),
             "tau_beta": np.sqrt(post.by_chain("tau_b2"))}
    for j, t in enumerate(C.TICKERS):
        named[f"alpha[{t}]"] = post.by_chain("alpha")[:, :, j]
    for j, f in enumerate(BASE_FEATURES):
        named[f"beta[{f}]"] = post.by_chain("beta")[:, :, j]
    idata = az.from_dict({"posterior": named})
    summ = az.summary(idata, kind="all", ci_prob=0.95, round_to="none")
    summ.to_csv(C.TABLES / f"posterior_summary_{tag}.csv")
    inc = inclusion_summary(post, BASE_FEATURES)
    inc.to_csv(C.TABLES / f"horseshoe_{tag}.csv", index=False)

    # ---- predictive -------------------------------------------------------
    nu = predictive_df(post)
    out = {}
    for sp in ("val", "test"):
        m = (df.split == sp).to_numpy()
        mu, sc, _ = predict_seen(X[m], df.g.to_numpy()[m], df[sigma_col].to_numpy()[m], post)
        out[sp] = (mu, sc)
    mv, sv = out["val"]
    yv = df.target_ret.to_numpy()[(df.split == "val").to_numpy()]
    c = iqr_factor((yv - mv) / sv, nu)
    pred = df.loc[df.split.isin(["val", "test"]), ["Date", "Ticker", "split", "target_ret"]].copy()
    pred["mu"] = np.concatenate([out["val"][0], out["test"][0]])
    pred["scale_uncal"] = np.concatenate([out["val"][1], out["test"][1]])
    pred["scale"] = pred["scale_uncal"] * c
    pred["df"] = nu
    pred.to_parquet(C.PROC / f"pred_hb_{tag}.parquet", index=False)
    meta = {"tag": tag, "sigma": sigma_col, "nu_post_mean": nu, "calib_iqr": c,
            "max_rhat": float(summ["r_hat"].max()), "min_ess_bulk": float(summ["ess_bulk"].min()),
            "min_ess_tail": float(summ["ess_tail"].min()), "draws": int(len(post.s2))}
    print(meta, flush=True)
    return meta


df = load()
X, _, _ = standardise(df)
metas = [run(df, X, SIGMA_MAIN, "main"), run(df, X, SIGMA_DRAFT, "draftscale")]
pd.DataFrame(metas).to_csv(C.TABLES / "hb_fit_meta.csv", index=False)
