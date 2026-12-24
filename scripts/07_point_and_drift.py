"""Stage 7: point forecasts of the conditional mean, and the predictor-drift audit.

Fixed-origin protocol: models are estimated on the training block, tuning
choices are made on the validation block, and the test block is scored once.
The reference forecast is the per-ticker training-block mean."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests

from hbgarch import config as C
from hbgarch.data import BASE_FEATURES, LEVEL_FEATURES
from hbgarch.design import SIGMA_MAIN, load, standardise
from hbgarch.hb import fit, predict_seen
from hbgarch.scoring import dm_test

df = load()
tr, va, te = (df.split == s for s in ("train", "val", "test"))
y = df.target_ret.to_numpy()
ref = df.Ticker.map(df[tr].groupby("Ticker").target_ret.mean()).to_numpy()


def ridge_rf(features, tag):
    X, _, _ = standardise(df, features)
    out = {}
    best = min(np.logspace(-2, 6, 33), key=lambda a: np.mean((Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[va]) - y[va])**2))
    out["Ridge, pooled"] = Ridge(alpha=best).fit(X[tr], y[tr]).predict(X)
    grid = [(d, l) for d in (3, 5, 8) for l in (50, 200, 800)]
    def rf(d, l):
        return RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=l, max_features=0.5,
                                     n_jobs=4, random_state=C.SEED).fit(X[tr], y[tr])
    bd, bl = min(grid, key=lambda p: np.mean((rf(*p).predict(X[va]) - y[va])**2))
    out["Random forest, pooled"] = rf(bd, bl).predict(X)
    print(tag, "ridge alpha", best, "rf", bd, bl, flush=True)
    return out, X


preds = {"Zero": np.zeros(len(df))}
ar = np.zeros(len(df))
for t in C.TICKERS:
    m = (df.Ticker == t).to_numpy()
    a = df[m & tr]
    b = np.polyfit(a["ret"], a["target_ret"], 1)
    ar[m] = np.polyval(b, df.loc[m, "ret"])
preds["AR(1), per ticker"] = ar
v2, X2 = ridge_rf(BASE_FEATURES, "v2")
preds.update(v2)
hb = pd.read_parquet(C.PROC / "pred_hb_main.parquet")
hbmu = np.full(len(df), np.nan)
hbmu[(df.split != "train").to_numpy()] = hb["mu"].to_numpy()
preds["Hierarchical Bayes"] = hbmu


def r2(yt, p, r):
    return 100 * (1 - np.sum((yt - p)**2) / np.sum((yt - r)**2))


rows, tests = [], []
for name, p in preds.items():
    row = {"model": name}
    for t in C.TICKERS:
        m = (te & (df.Ticker == t)).to_numpy()
        row[t] = r2(y[m], p[m], ref[m])
        d = dm_test((y[m] - p[m])**2, (y[m] - ref[m])**2)
        tests.append({"model": name, "ticker": t, "dm_stat": d["dm_stat"], "p": d["p"]})
    row["Mean"] = np.mean([row[t] for t in C.TICKERS])
    row["Pooled"] = r2(y[te], p[te], ref[te])
    d = dm_test((y[te] - p[te])**2, (y[te] - ref[te])**2, df.loc[te, "Date"].to_numpy())
    row["dm_p_date"] = d["p"]
    rows.append(row)
tab = pd.DataFrame(rows).set_index("model")
tests = pd.DataFrame(tests)
tests = tests[tests.model != "Zero"].copy()
tests["p_bh"] = multipletests(tests.p, method="fdr_bh")[1]
tests["p_bonf"] = multipletests(tests.p, method="bonferroni")[1]
tab.to_csv(C.TABLES / "point_r2.csv")
tests.to_csv(C.TABLES / "point_dm_per_ticker.csv", index=False)
print(tab.round(3).to_string())
print("tests:", len(tests), "uncorrected rejections:", int((tests.p < 0.05).sum()),
      "BH:", int((tests.p_bh < 0.05).sum()), "Bonferroni:", int((tests.p_bonf < 0.05).sum()))
print("forecast SD (test), % of return SD:",
      {k: round(float(np.std(v[te]) / np.std(y[te]) * 100), 2) for k, v in preds.items()})

# ---- predictor-drift audit: v1 feature set includes the non-stationary levels ----
V1 = BASE_FEATURES + LEVEL_FEATURES
mu_tr, sd_tr = df[tr][V1].mean(), df[tr][V1].std()
drift = pd.DataFrame({
    "test_mean_z": (df[te][V1].mean() - mu_tr) / sd_tr,
    "share_beyond_3sd": ((df[te][V1] - mu_tr).abs() / sd_tr > 3).mean() * 100,
})
drift.to_csv(C.TABLES / "drift_audit.csv")
print(drift.round(2).sort_values("test_mean_z", ascending=False).to_string())
v1, X1 = ridge_rf(V1, "v1")
post = fit(X1[tr], y[tr], df.g.to_numpy()[tr], df.loc[tr, SIGMA_MAIN].to_numpy(), 8,
           n_chains=4, n_iter=20000, burn=10000, thin=2, seed=C.SEED, dist="t")
mu1, _, _ = predict_seen(X1[te], df.g.to_numpy()[te], df.loc[te, SIGMA_MAIN].to_numpy(), post)
hb1 = np.full(len(df), np.nan); hb1[te] = mu1
v1["Hierarchical Bayes"] = hb1
cmp = []
for name in ["Ridge, pooled", "Random forest, pooled", "Hierarchical Bayes"]:
    for tag, p in (("v1 (levels included)", v1[name]), ("v2 (declared stationary set)", preds[name])):
        per = [r2(y[(te & (df.Ticker == t)).to_numpy()], p[(te & (df.Ticker == t)).to_numpy()],
                  ref[(te & (df.Ticker == t)).to_numpy()]) for t in C.TICKERS]
        cmp.append({"model": name, "features": tag, "mean_r2_pct": np.mean(per), "min_r2_pct": np.min(per)})
cmp = pd.DataFrame(cmp)
cmp.to_csv(C.TABLES / "drift_v1_v2.csv", index=False)
print(cmp.round(3).to_string(index=False))
