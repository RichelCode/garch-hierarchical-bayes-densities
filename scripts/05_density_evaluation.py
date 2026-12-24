"""Stage 5: score every predictive density on the test block, test the differences,
build the model confidence set, backtest Value-at-Risk and decompose the gain."""
import sys
from itertools import permutations, product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from hbgarch import config as C
from hbgarch.design import SIGMA_DRAFT, SIGMA_MAIN, iqr_factor, load, t_scale_from_sd
from hbgarch.scoring import (quantile, crps, dm_test, kupiec_christoffersen, log_score, model_confidence_set,
                             pit, summary)

df = load()
val = df[df.split == "val"].reset_index(drop=True)
test = df[df.split == "test"].reset_index(drop=True)
train = df[df.split == "train"]

hb_main = pd.read_parquet(C.PROC / "pred_hb_main.parquet")
hb_draft = pd.read_parquet(C.PROC / "pred_hb_draftscale.parquet")
key = ["Date", "Ticker"]
for name, h in (("hb_main", hb_main), ("hb_draft", hb_draft)):
    assert (h[h.split == "test"][key].reset_index(drop=True) == test[key]).all().all()

# GARCH(1,1)-t degrees of freedom per ticker, from the stage-3 training fit
gp = pd.read_csv(C.TABLES / "garch11t_parameters.csv").set_index("ticker")["nu"]


def egarch_nu():
    out = {}
    for tk in C.TICKERS:
        g = df[df.Ticker == tk].sort_values("Date")
        y = g["ret"].to_numpy() * 100
        n_tr = int((g.Date <= C.TRAIN_END).sum())
        r = arch_model(y[:n_tr], mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
        out[tk] = float(r.params["nu"])
    return pd.Series(out)


eg_nu = egarch_nu()

# ---- predictive densities: (mu, scale, df) on val and test --------------------
def per_ticker(frame, s):
    return frame["Ticker"].map(s).to_numpy(float)


tr_mean = train.groupby("Ticker")["target_ret"].mean()
tr_sd = train.groupby("Ticker")["target_ret"].std()

models = {}
def add(name, fn, calibrate=True):
    """fn(frame) -> (mu, scale, df_array). Adds the raw model and, if requested,
    a version whose scale is recalibrated on the validation block by IQR matching."""
    mv, sv, dv = fn(val)
    mt, st, dt = fn(test)
    models[name] = (mt, st, dt)
    if calibrate:
        z = (val.target_ret.to_numpy() - mv) / sv
        # one factor for the whole panel, matched to the model's own standard shape
        c = iqr_factor(z, float(np.median(dv)))
        models[name + ", calibrated"] = (mt, st * c, dt)
        return c


inf = np.full
calib = {}
calib["Historical, Gaussian"] = add("Historical, Gaussian",
    lambda f: (per_ticker(f, tr_mean), per_ticker(f, tr_sd), inf(len(f), np.inf)))
calib["GARCH(1,1)-N"] = add("GARCH(1,1)-N",
    lambda f: (np.zeros(len(f)), f["GARCH(1,1)-N"].to_numpy(), inf(len(f), np.inf)))
calib["EWMA, Gaussian"] = add("EWMA, Gaussian",
    lambda f: (np.zeros(len(f)), f["EWMA(0.94)"].to_numpy(), inf(len(f), np.inf)))
calib["GARCH(1,1)-t"] = add("GARCH(1,1)-t",
    lambda f: (np.zeros(len(f)), t_scale_from_sd(f[SIGMA_DRAFT].to_numpy(), per_ticker(f, gp)), per_ticker(f, gp)))
calib["EGARCH(1,1)-t, re-estimated"] = add("EGARCH(1,1)-t, re-estimated",
    lambda f: (np.zeros(len(f)), t_scale_from_sd(f[SIGMA_MAIN].to_numpy(), per_ticker(f, eg_nu)), per_ticker(f, eg_nu)))

def hb(pred, cal):
    def fn(f):
        p = pred[pred.split == f.split.iloc[0]].reset_index(drop=True)
        return p["mu"].to_numpy(), p["scale" if cal else "scale_uncal"].to_numpy(), p["df"].to_numpy()
    return fn
add("HB, GARCH(1,1)-t scale (draft)", hb(hb_draft, False), calibrate=False)
add("HB, GARCH(1,1)-t scale (draft), calibrated", hb(hb_draft, True), calibrate=False)
add("HB, EGARCH-t scale", hb(hb_main, False), calibrate=False)
add("HB, EGARCH-t scale, calibrated", hb(hb_main, True), calibrate=False)
FULL = "HB, EGARCH-t scale, calibrated"

y = test.target_ret.to_numpy()
dates = test.Date.to_numpy()
rows, ls_by_date = [], {}
for name, (mu, sc, dfv) in models.items():
    ls, cr, u = log_score(y, mu, sc, dfv), crps(y, mu, sc, dfv), pit(y, mu, sc, dfv)
    q = lambda lv: quantile(0.5 + lv / 2, dfv)
    r = {"model": name, "log_score": ls.mean(), "crps": cr.mean()}
    for lv in (0.5, 0.8, 0.9, 0.95):
        r[f"cov{int(lv*100)}"] = float(np.mean(np.abs(y - mu) <= q(lv) * sc))
    r["mace"] = np.mean([abs(r[f"cov{int(l*100)}"] - l) for l in (0.5, 0.8, 0.9, 0.95)])
    r["pit_ks"] = stats.kstest(u, "uniform").statistic
    r["pit_ks_p_naive"] = stats.kstest(u, "uniform").pvalue
    # per-ticker KS (each a single time series of 751 days)
    r["pit_ks_reject_tickers_5pct"] = int(sum(stats.kstest(u[test.Ticker == t], "uniform").pvalue < 0.05 for t in C.TICKERS))
    # VaR backtests at 1% and 5% (left tail), pooled hit series ordered by ticker then date
    for a in (0.01, 0.05):
        qa = quantile(a, dfv)
        hits = (y < mu + qa * sc).astype(int)
        res_t = [kupiec_christoffersen(hits[test.Ticker == t], a) for t in C.TICKERS]
        r[f"var{int(a*100)}_hit"] = hits.mean()
        r[f"var{int(a*100)}_uc_reject"] = int(sum(x["p_uc"] < 0.05 for x in res_t))
        r[f"var{int(a*100)}_cc_reject"] = int(sum(x["p_cc"] < 0.05 for x in res_t))
    rows.append(r)
    ls_by_date[name] = pd.Series(-ls).groupby(dates).mean()
    models[name] = (mu, sc, dfv, ls, cr)

tab = pd.DataFrame(rows).set_index("model")
# DM against the full model, date-averaged (751 obs) and naive pooled (6008 obs)
full_ls, full_cr = models[FULL][3], models[FULL][4]
for name in tab.index:
    if name == FULL:
        continue
    d1 = dm_test(-models[name][3], -full_ls, dates)       # log-score loss = -log score
    d2 = dm_test(-models[name][3], -full_ls)
    d3 = dm_test(models[name][4], full_cr, dates)
    tab.loc[name, "dm_ls_p_date"] = d1["p"]; tab.loc[name, "dm_ls_stat_date"] = d1["dm_stat"]
    tab.loc[name, "dm_ls_p_pooled"] = d2["p"]
    tab.loc[name, "dm_crps_p_date"] = d3["p"]; tab.loc[name, "dm_crps_stat_date"] = d3["dm_stat"]
tab.to_csv(C.TABLES / "density_test.csv")
pd.Series(calib).to_csv(C.TABLES / "calibration_factors.csv", header=["iqr_factor"])
pd.set_option("display.width", 250)
print(tab[["log_score", "crps", "cov50", "cov80", "cov90", "cov95", "mace", "pit_ks", "dm_ls_p_date", "dm_crps_p_date"]].round(5))
print(tab[["var1_hit", "var1_uc_reject", "var1_cc_reject", "var5_hit", "var5_uc_reject", "var5_cc_reject", "pit_ks_reject_tickers_5pct"]])
print(pd.Series(calib).round(4))

# ---- model confidence set on date-averaged log-score loss ------------------------
mcs_models = [m for m in tab.index]
L = pd.DataFrame({m: ls_by_date[m] for m in mcs_models})
mcs = model_confidence_set(L, alpha=0.10, B=1000, block=10, seed=C.SEED)
mcs.to_csv(C.TABLES / "mcs_logscore.csv")
print(mcs.sort_values("mcs_p", ascending=False))

# ---- per-ticker DM: full model vs GARCH(1,1)-t calibrated ------------------------
pt = []
for t in C.TICKERS:
    m = (test.Ticker == t).to_numpy()
    for comp in ["GARCH(1,1)-t, calibrated", "EGARCH(1,1)-t, re-estimated, calibrated", "Historical, Gaussian"]:
        d = dm_test(-models[comp][3][m], -full_ls[m])
        pt.append({"ticker": t, "versus": comp, "gain_nats": d["mean_diff"], "p": d["p"]})
pd.DataFrame(pt).to_csv(C.TABLES / "dm_per_ticker.csv", index=False)
print(pd.DataFrame(pt).pivot(index="ticker", columns="versus", values="gain_nats").round(4))

# ---- decomposition: Shapley values over four ingredients ------------------------
post = np.load(C.PROC / "posterior_main.npz")
nu_hb = float(post["nu"].mean())
hbm = hb_main[hb_main.split == "test"]["mu"].to_numpy()
hbm_v = hb_main[hb_main.split == "val"]["mu"].to_numpy()
tr_y = train.target_ret.to_numpy()
sig_tr, sig_v, sig_t = (train[SIGMA_MAIN].to_numpy(), val[SIGMA_MAIN].to_numpy(), test[SIGMA_MAIN].to_numpy())
const_tr, const_v, const_t = (per_ticker(train, tr_sd), per_ticker(val, tr_sd), per_ticker(test, tr_sd))


def combo(V, S, Cc, M):
    base_tr, base_v, base_t = (sig_tr, sig_v, sig_t) if V else (const_tr, const_v, const_t)
    nu = nu_hb if S else np.inf
    k = np.std(tr_y / base_tr)                     # training-matched SD multiplier
    sc_v, sc_t = t_scale_from_sd(k * base_v, nu), t_scale_from_sd(k * base_t, nu)
    mu_v, mu_t = (hbm_v, hbm) if M else (np.zeros(len(val)), np.zeros(len(test)))
    if Cc:
        c = iqr_factor((val.target_ret.to_numpy() - mu_v) / sc_v, nu)
        sc_t = sc_t * c
    return log_score(y, mu_t, sc_t, nu)


ing = ["V", "S", "C", "M"]
names = {"V": "Conditional variance (EGARCH-t, re-estimated)", "S": "Student-t shape",
         "C": "Validation scale calibration", "M": "Conditional mean (HB posterior)"}
vals = {}
for bits in product([0, 1], repeat=4):
    vals[bits] = combo(*bits)
base = vals[(0, 0, 0, 0)].mean()
shap = {i: 0.0 for i in ing}
perms = list(permutations(range(4)))
for pm in perms:
    cur = [0, 0, 0, 0]
    for j in pm:
        before = vals[tuple(cur)].mean(); cur[j] = 1; after = vals[tuple(cur)].mean()
        shap[ing[j]] += (after - before) / len(perms)
total = vals[(1, 1, 1, 1)].mean() - base
ladder, cur = [], [0, 0, 0, 0]
for j in range(4):
    prev = vals[tuple(cur)]; cur[j] = 1; nxt = vals[tuple(cur)]
    d = dm_test(-prev, -nxt, dates)
    ladder.append({"step": names[ing[j]], "gain": nxt.mean() - prev.mean(), "dm_p_date": d["p"],
                   "level_after": nxt.mean()})
dec = pd.DataFrame({"ingredient": [names[i] for i in ing], "shapley_gain": [shap[i] for i in ing],
                    "shapley_share": [shap[i] / total for i in ing]})
dec.to_csv(C.TABLES / "decomposition_shapley.csv", index=False)
pd.DataFrame(ladder).to_csv(C.TABLES / "decomposition_ladder.csv", index=False)
print("null level", base, "total", total, "full HB", full_ls.mean())
print(dec.round(4)); print(pd.DataFrame(ladder).round(5))
