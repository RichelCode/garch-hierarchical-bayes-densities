"""Stage 9: LaTeX tables for the paper (booktabs), written to paper/tables/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from hbgarch import config as C
from hbgarch.design import load
from hbgarch.scoring import dm_test

T = C.TABLES


def write(name, body):
    (C.PAPER_TABLES / f"{name}.tex").write_text(body)


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# descriptives -----------------------------------------------------------------
d = pd.read_csv(T / "descriptives.csv")
v = pd.read_csv(T / "ann_vol_by_split.csv", index_col=0)
rows = []
for _, r in d.iterrows():
    vs = v.loc[r.ticker] if r.ticker in v.index else None
    tail = f"{vs['train']:.1f} & {vs['val']:.1f} & {vs['test']:.1f}" if vs is not None else "-- & -- & --"
    rows.append(f"{r.ticker} & {r.ann_return_pct:.1f} & {r.ann_vol_pct:.1f} & {r["skew"]:.2f} & {r.excess_kurt:.1f} & "
                f"{r.min_pct:.1f} & {r.max_pct:.1f} & {tail} \\\\")
write("tab_descriptives", r"""\begin{tabular}{lrrrrrrrrr}
\toprule
 & \multicolumn{6}{c}{Daily log returns, 2 Mar 2016 -- 30 Dec 2025} & \multicolumn{3}{c}{Annualised volatility (\%)} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Ticker & Ann.\ mean (\%) & Ann.\ vol.\ (\%) & Skew & Ex.\ kurt. & Min (\%) & Max (\%) & Train & Val. & Test \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# unit roots -----------------------------------------------------------------------
u = pd.read_csv(T / "unit_root_tests.csv")
def agg(mask, label):
    s = u[mask]
    return (f"{label} & {s.adf_stat.min():.2f} to {s.adf_stat.max():.2f} & {fmt_p(s.adf_p.max())} & "
            f"{fmt_p(s.pp_p.max())} & {s.kpss_stat.min():.2f} to {s.kpss_stat.max():.2f} & {fmt_p(s.kpss_p.min())} & {s.verdict.iloc[0]} \\\\")
rows = [agg(u.series.str.endswith("log price") & ~u.series.str.startswith("SPY"), "Log prices, 8 stocks"),
        agg(u.series.str.endswith("log return") & ~u.series.str.startswith("SPY") & ~u.series.str.contains("S&P"), "Log returns, 8 stocks")]
for _, r in u[u.series.str.startswith("SPY") | ~u.series.str.contains("log price|log return") | u.series.str.contains("S&P")].iterrows():
    if r.series.endswith(("log price", "log return")) and not r.series.startswith("SPY") and "S&P" not in r.series:
        continue
    name = r.series.replace("&", r"\&")
    rows.append(f"{name} & {r.adf_stat:.2f} & {fmt_p(r.adf_p)} & {fmt_p(r.pp_p)} & {r.kpss_stat:.2f} & {fmt_p(r.kpss_p)} & {r.verdict} \\\\")
write("tab_unitroot", r"""\begin{tabular}{lllllll}
\toprule
Series & ADF stat. & ADF $p$ & PP $p$ & KPSS stat. & KPSS $p$ & Verdict \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ARCH effects and specification search ---------------------------------------------
a = pd.read_csv(T / "arch_effect_tests.csv").set_index("ticker")
s = pd.read_csv(T / "garch_specification_search.csv")
b = s.pivot(index="ticker", columns="spec", values="bic")
db = b.sub(b.min(axis=1), axis=0)
order = ["GARCH(1,1)-N", "GARCH(1,1)-t", "GARCH(1,2)-t", "GARCH(2,1)-t", "GARCH(2,2)-t", "GARCH(1,1)-skt", "GJR-GARCH(1,1)-t", "EGARCH(1,1)-t"]
rows = []
for t in C.TICKERS:
    rows.append(f"{t} & {fmt_p(a.loc[t,'LB_r_p'])} & {fmt_p(a.loc[t,'LB_r2_p'])} & {fmt_p(a.loc[t,'ARCH_LM_p'])} & "
                + " & ".join(f"{db.loc[t,o]:.1f}" for o in order) + r" \\")
hdr = " & ".join(["(1,1)-N", "(1,1)-t", "(1,2)-t", "(2,1)-t", "(2,2)-t", "(1,1)-skt", "GJR-t", "EGARCH-t"])
write("tab_garch_selection", r"""\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{ARCH-effect tests ($p$-values)} & \multicolumn{8}{c}{$\Delta$BIC relative to the best specification} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-12}
Ticker & LB$(10)$ $r$ & LB$(10)$ $r^2$ & ARCH-LM$(5)$ & """ + hdr + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# GARCH(1,1)-t parameters --------------------------------------------------------------
gp = pd.read_csv(T / "garch11t_parameters.csv")
rt = pd.read_csv(T / "garch11t_residual_tests.csv").set_index("ticker")
rows = [f"{r.ticker} & {r.omega:.3f} ({r.omega_se:.3f}) & {r.alpha:.3f} ({r.alpha_se:.3f}) & {r.beta:.3f} ({r.beta_se:.3f}) & "
        f"{r.nu:.2f} ({r.nu_se:.2f}) & {r.persistence:.3f} & {r.half_life_days:.0f} & {fmt_p(rt.loc[r.ticker,'z2_LB_p'])} \\\\"
        for r in gp.itertuples()]
write("tab_garch_params", r"""\begin{tabular}{lrrrrrrr}
\toprule
Ticker & $\omega$ & $\alpha$ & $\beta$ & $\nu$ & $\alpha+\beta$ & Half-life (days) & LB$(10)$ $z^2$ $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# volatility comparison --------------------------------------------------------------
df = load()
cand = ["GARCH(1,1)-N", "GARCH(1,1)-t", "GJR-GARCH(1,1)-t", "EGARCH(1,1)-t", "GARCH(1,1)-t expanding",
        "GJR-GARCH(1,1)-t expanding", "EGARCH(1,1)-t expanding", "EWMA(0.94)", "Rolling 20-day"]
ql = lambda f, c: np.log(f[c]**2) + f.target_ret**2 / f[c]**2
rows = []
for c in cand:
    vq = ql(df[df.split == "val"], c).mean(); te = df[df.split == "test"]; tq = ql(te, c)
    d = dm_test(tq, ql(te, "EGARCH(1,1)-t expanding"), te.Date.to_numpy()) if c != "EGARCH(1,1)-t expanding" else None
    lab = c.replace(" expanding", ", re-estimated monthly")
    rows.append(f"{lab} & {vq:.4f} & {tq.mean():.4f} & " + (f"{d['dm_stat']:.2f} & {fmt_p(d['p'])}" if d else "-- & --") + r" \\")
write("tab_volatility", r"""\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Mean QLIKE (lower is better)} & \multicolumn{2}{c}{DM vs selected, test} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Conditional-variance model & Validation & Test & Stat. & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# posterior summary -------------------------------------------------------------------
ps = pd.read_csv(T / "posterior_summary_main.csv", index_col=0)
hs = pd.read_csv(T / "horseshoe_main.csv").set_index("feature")
lbl = {"mu_alpha": r"$\mu_\alpha$ (population intercept)", "tau_alpha": r"$\tau_\alpha$ (between-ticker SD)",
       "s": r"$s$ (scale on EGARCH-$t$ SD)", "nu": r"$\nu$ (degrees of freedom)", "tau_beta": r"$\tau_\beta$ (global shrinkage)"}
rows = []
for k, name in lbl.items():
    r = ps.loc[k]
    scale = 1e4 if k in ("mu_alpha", "tau_alpha", "tau_beta") else 1
    unit = r" $\times10^{-4}$" if scale != 1 else ""
    rows.append(f"{name}{unit} & {r['mean']*scale:.3f} & {r['sd']*scale:.3f} & [{r['eti95_lb']*scale:.3f}, {r['eti95_ub']*scale:.3f}] & -- & {r['ess_bulk']:.0f} & {r['r_hat']:.4f} \\\\")
rows.append(r"\midrule")
for f in hs.index:
    r = ps.loc[f"beta[{f}]"]
    rows.append(f"$\\beta$: \\texttt{{{f.replace('_', chr(92)+'_')}}} $\\times10^{{-4}}$ & {r['mean']*1e4:.2f} & {r['sd']*1e4:.2f} & "
                f"[{r['eti95_lb']*1e4:.2f}, {r['eti95_ub']*1e4:.2f}] & {hs.loc[f,'weight_1_minus_kappa']:.2f} & {r['ess_bulk']:.0f} & {r['r_hat']:.4f} \\\\")
write("tab_posterior", r"""\begin{tabular}{lrrrrrr}
\toprule
Parameter & Mean & SD & 95\% interval & $1-\bar\kappa$ & ESS (bulk) & $\hat R$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# density table ------------------------------------------------------------------------
dt = pd.read_csv(T / "density_test.csv", index_col=0)
FULL = "HB, EGARCH-t scale"
dmf = {}
y = df[df.split == "test"]
order = ["Historical, Gaussian", "GARCH(1,1)-N", "EWMA, Gaussian", "GARCH(1,1)-t", "GARCH(1,1)-t, calibrated",
         "EGARCH(1,1)-t, re-estimated", "EGARCH(1,1)-t, re-estimated, calibrated",
         "HB, GARCH(1,1)-t scale (draft), calibrated", "HB, EGARCH-t scale, calibrated", FULL]
names = {FULL: r"\textbf{HB, EGARCH-$t$ scale (proposed)}", "HB, EGARCH-t scale, calibrated": "HB, EGARCH-$t$ scale, calibrated",
         "HB, GARCH(1,1)-t scale (draft), calibrated": "HB, GARCH(1,1)-$t$ scale, calibrated (first draft)"}
rows = []
for m in order:
    r = dt.loc[m]
    nm = names.get(m, m.replace("-t", "-$t$"))
    rows.append(f"{nm} & {r.log_score:.4f} & {1e2*r.crps:.4f} & {r.cov50:.3f} & {r.cov80:.3f} & {r.cov90:.3f} & {r.cov95:.3f} & "
                f"{r.pit_ks:.3f} & {int(r.pit_ks_reject_tickers_5pct)}/8 \\\\")
write("tab_density", r"""\begin{tabular}{lrrrrrrrr}
\toprule
Predictive density & Log score & CRPS$\times10^2$ & 50\% & 80\% & 90\% & 95\% & PIT KS & KS rej. \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
Nominal & & & 0.500 & 0.800 & 0.900 & 0.950 & & \\
\bottomrule
\end{tabular}""")
print("density table rows:", len(rows))

# tests against the proposed model, MCS and VaR -----------------------------------------
import importlib.util
from hbgarch.scoring import crps as crps_f, log_score as ls_f
from scipy import stats as st
spec = {}
hbm = pd.read_parquet(C.PROC / "pred_hb_main.parquet"); hbm = hbm[hbm.split == "test"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
tr = df[df.split == "train"]
gpn = pd.read_csv(T / "garch11t_parameters.csv").set_index("ticker")["nu"]
egn = pd.read_csv(T / "egarch_t_training_params.csv", index_col=0)["nu"]
cal = pd.read_csv(T / "calibration_factors.csv", index_col=0)["iqr_factor"]
yv = te.target_ret.to_numpy()
def tsc(sd, nu): return sd * np.sqrt((nu - 2) / nu)
nu1 = te.Ticker.map(gpn).to_numpy(); nu2 = te.Ticker.map(egn).to_numpy()
mods = {
    "Historical, Gaussian": (te.Ticker.map(tr.groupby("Ticker").target_ret.mean()).to_numpy(), te.Ticker.map(tr.groupby("Ticker").target_ret.std()).to_numpy(), np.inf),
    "GARCH(1,1)-N": (0, te["GARCH(1,1)-N"].to_numpy(), np.inf),
    "EWMA, Gaussian": (0, te["EWMA(0.94)"].to_numpy(), np.inf),
    "GARCH(1,1)-t": (0, tsc(te["GARCH(1,1)-t"].to_numpy(), nu1), nu1),
    "GARCH(1,1)-t, calibrated": (0, cal["GARCH(1,1)-t"] * tsc(te["GARCH(1,1)-t"].to_numpy(), nu1), nu1),
    "EGARCH(1,1)-t, re-estimated": (0, tsc(te["EGARCH(1,1)-t expanding"].to_numpy(), nu2), nu2),
    "EGARCH(1,1)-t, re-estimated, calibrated": (0, cal["EGARCH(1,1)-t, re-estimated"] * tsc(te["EGARCH(1,1)-t expanding"].to_numpy(), nu2), nu2),
    "HB, EGARCH-t scale, calibrated": (hbm.mu.to_numpy(), hbm.scale.to_numpy(), hbm.df.to_numpy()),
}
P = (hbm.mu.to_numpy(), hbm.scale_uncal.to_numpy(), hbm.df.to_numpy())
lsP, crP = ls_f(yv, *P), crps_f(yv, *P)
assert abs(lsP.mean() - dt.loc[FULL, "log_score"]) < 1e-9
mcs = pd.read_csv(T / "mcs_logscore.csv", index_col=0)["mcs_p"]
rows, recs = [], []
for m, (mu, sc, nu) in mods.items():
    ls, cr = ls_f(yv, mu, sc, nu), crps_f(yv, mu, sc, nu)
    assert abs(ls.mean() - dt.loc[m, "log_score"]) < 1e-6, m
    d1 = dm_test(-ls, -lsP, te.Date.to_numpy()); d2 = dm_test(cr, crP, te.Date.to_numpy()); d3 = dm_test(-ls, -lsP)
    r = dt.loc[m]
    recs.append({"model": m, "ls_gap": d1["mean_diff"], "dm_ls_date_p": d1["p"], "dm_ls_pooled_p": d3["p"], "dm_crps_date_p": d2["p"]})
    nm = names.get(m, m.replace("-t", "-$t$"))
    rows.append(f"{nm} & {d1['mean_diff']:+.4f} & {d1['dm_stat']:.2f} & {fmt_p(d1['p'])} & {fmt_p(d3['p'])} & {fmt_p(d2['p'])} & {mcs[m]:.3f} & "
                f"{100*r.var1_hit:.2f} & {int(r.var1_cc_reject)}/8 & {100*r.var5_hit:.2f} & {int(r.var5_cc_reject)}/8 \\\\")
r = dt.loc[FULL]
rows.append(f"{names[FULL]} & -- & -- & -- & -- & -- & {mcs[FULL]:.3f} & {100*r.var1_hit:.2f} & {int(r.var1_cc_reject)}/8 & {100*r.var5_hit:.2f} & {int(r.var5_cc_reject)}/8 \\\\")
pd.DataFrame(recs).to_csv(T / "dm_vs_proposed.csv", index=False)
write("tab_tests", r"""\begin{tabular}{lrrrrrrrrrr}
\toprule
 & \multicolumn{5}{c}{Diebold--Mariano against the proposed model} & & \multicolumn{4}{c}{VaR backtests} \\
\cmidrule(lr){2-6}\cmidrule(lr){8-11}
 & Gain (nats) & Stat. & $p$ (date) & $p$ (pooled) & $p$ CRPS & MCS $p$ & 1\% hits & CC rej. & 5\% hits & CC rej. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
print(pd.DataFrame(recs).round(4))

# decomposition --------------------------------------------------------------------------
lad = pd.read_csv(T / "decomposition_ladder.csv"); sh = pd.read_csv(T / "decomposition_shapley.csv")
rows = [f"{a.step} & {a.gain:+.4f} & {fmt_p(a.dm_p_date)} & {b.shapley_gain:+.4f} & {100*b.shapley_share:.1f}\\% \\\\"
        for a, b in zip(lad.itertuples(), sh.itertuples())]
tot = sh.shapley_gain.sum()
write("tab_decomposition", r"""\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Sequential (in this order)} & \multicolumn{2}{c}{Shapley (all 24 orders)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Ingredient & Gain (nats) & DM $p$ & Gain (nats) & Share \\
\midrule
""" + "\n".join(rows) + f"\n\\midrule\nTotal & {lad.gain.sum():+.4f} & & {tot:+.4f} & 100\\% \\\\\n" + r"""\bottomrule
\end{tabular}""")

# transfer -------------------------------------------------------------------------------
tf = pd.read_csv(T / "transfer_loto.csv")
piv = tf.pivot(index="ticker", columns="scale", values="log_score")
cv = tf.pivot(index="ticker", columns="scale", values="cov90")
cols = ["in-sample model", "own scale", "borrowed scale"]
rows = [f"{t} & " + " & ".join(f"{piv.loc[t,c]:.4f}" for c in cols) + " & " + " & ".join(f"{cv.loc[t,c]:.3f}" for c in cols) + r" \\" for t in C.TICKERS]
rows.append(r"\midrule")
rows.append("Mean & " + " & ".join(f"{piv[c].mean():.4f}" for c in cols) + " & " + " & ".join(f"{cv[c].mean():.3f}" for c in cols) + r" \\")
write("tab_transfer", r"""\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Mean log score, test} & \multicolumn{3}{c}{Coverage of 90\% interval} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Held-out ticker & In sample & Own scale & Borrowed scale & In sample & Own scale & Borrowed scale \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# point accuracy -------------------------------------------------------------------------
pr = pd.read_csv(T / "point_r2.csv", index_col=0)
rows = [f"{m} & " + " & ".join(f"{pr.loc[m,t]:.2f}" for t in C.TICKERS) + f" & {pr.loc[m,'Mean']:.2f} & {fmt_p(pr.loc[m,'dm_p_date'])} \\\\" for m in pr.index]
write("tab_point", r"""\begin{tabular}{lrrrrrrrrrr}
\toprule
Model & """ + " & ".join(C.TICKERS) + r""" & Mean & DM $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# drift ----------------------------------------------------------------------------------
dv = pd.read_csv(T / "drift_v1_v2.csv")
rows = [f"{r.model} & {r.features} & {r.mean_r2_pct:.2f} & {r.min_r2_pct:.2f} \\\\" for r in dv.itertuples()]
write("tab_drift", r"""\begin{tabular}{llrr}
\toprule
Model & Feature set & Mean OOS $R^2$ (\%) & Worst ticker (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
print("all tables written")

# full unit-root table for the appendix ---------------------------------------------------
rows = [f"{r.series.replace('&', chr(92)+'&')} & {r.adf_stat:.2f} & {fmt_p(r.adf_p)} & {r.adf_lags} & {r.pp_stat:.2f} & {fmt_p(r.pp_p)} & {r.kpss_stat:.2f} & {fmt_p(r.kpss_p)} & {r.verdict} \\\\"
        for r in u.itertuples()]
write("tab_unitroot_full", r"""\begin{tabular}{lrrrrrrrl}
\toprule
Series & ADF & $p$ & Lags & PP & $p$ & KPSS & $p$ & Verdict \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
