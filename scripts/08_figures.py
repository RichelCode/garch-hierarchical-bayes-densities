"""Stage 8: every figure in the paper."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from hbgarch import config as C
from hbgarch.data import BASE_FEATURES, load_prices
from hbgarch.design import SIGMA_MAIN, load
from hbgarch.scoring import pit as pitf

OK = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#882255", "#999933", "#999999"]
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False, "font.family": "serif"})


def save(fig, name):
    for d in (C.FIGURES, C.PAPER_FIGURES):
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(C.FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def shade(ax, label=True):
    cols = {"COVID-19 crash": "#D55E00", "Fed tightening": "#0072B2"}
    for k, (a, b) in C.EPISODES.items():
        ax.axvspan(a, b, color=cols[k], alpha=0.12, lw=0, label=k if label else None)
    for d in (C.TRAIN_END, C.VAL_END):
        ax.axvline(d, color="0.35", lw=0.8, ls="--")


# 1. prices, 2016-2025 -----------------------------------------------------------
px = load_prices()[C.TICKERS + [C.MARKET]].dropna()
px = px[(px.index >= C.SAMPLE_START) & (px.index <= "2025-12-30")]
norm = px / px.iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, t in enumerate(C.TICKERS):
    ax.plot(norm.index, norm[t], lw=0.9, color=OK[i], label=t)
ax.plot(norm.index, norm[C.MARKET], lw=1.6, color="k", label="SPY (market)")
ax.set_yscale("log"); ax.set_ylabel("Growth of \\$1 invested on 2 Mar 2016 (log scale)")
shade(ax)
ymax = ax.get_ylim()[1]
for x, s in ((pd.Timestamp("2017-12-15"), "Training"), (pd.Timestamp("2021-06-15"), "Validation"), (pd.Timestamp("2024-06-15"), "Test")):
    ax.text(x, ymax * 0.7, s, ha="center", fontsize=8, color="0.3")
ax.legend(ncol=5, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12))
ax.set_title("Eight large-cap technology stocks and the market, 2016–2025")
save(fig, "fig_prices")

# 2. returns and conditional SD -----------------------------------------------------
df = load()
fig, axes = plt.subplots(4, 2, figsize=(7.2, 7.2), sharex=True)
for ax, t in zip(axes.ravel(), C.TICKERS):
    g = df[df.Ticker == t]
    ax.plot(g.Date, 100 * g.ret, lw=0.35, color="0.6", label="Daily log return")
    ax.plot(g.Date, 200 * g[SIGMA_MAIN], lw=0.8, color=OK[3], label="±2 × EGARCH(1,1)-t SD")
    ax.plot(g.Date, -200 * g[SIGMA_MAIN], lw=0.8, color=OK[3])
    shade(ax, label=False)
    ax.set_title(t); ax.set_ylim(-30, 30)
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0, 0].legend(fontsize=7, loc="lower left")
fig.supylabel("Percent"); fig.tight_layout()
save(fig, "fig_returns_sigma")

# 3. ACF of returns and squared returns (training block) ----------------------------
tr = df[df.split == "train"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
lags = np.arange(1, 21)
for i, t in enumerate(C.TICKERS):
    r = tr[tr.Ticker == t].ret.to_numpy()
    axes[0].plot(lags, acf(r, nlags=20)[1:], marker="o", ms=2, lw=0.7, color=OK[i], label=t)
    axes[1].plot(lags, acf(r**2, nlags=20)[1:], marker="o", ms=2, lw=0.7, color=OK[i])
band = 1.96 / np.sqrt(len(tr) / 8)
for ax, ttl in zip(axes, ("Returns", "Squared returns")):
    ax.axhspan(-band, band, color="0.85", lw=0); ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"Autocorrelation: {ttl.lower()}"); ax.set_xlabel("Lag (trading days)")
axes[0].legend(ncol=2, fontsize=6.5)
save(fig, "fig_acf")

# 4. MCMC traces --------------------------------------------------------------------
post = np.load(C.PROC / "posterior_main.npz")
nc = int(post["n_chains"])
j = BASE_FEATURES.index("DFF_diff_lag1")
pars = {r"$\mu_\alpha$": post["mu_alpha"], r"$\tau_\alpha$": np.sqrt(post["tau_a2"]), r"$s$": np.sqrt(post["s2"]),
        r"$\nu$": post["nu"], r"$\tau_\beta$": np.sqrt(post["tau_b2"]), r"$\beta_{\Delta \mathrm{DFF}}$": post["beta"][:, j]}
fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.4))
for ax, (k, v) in zip(axes.ravel(), pars.items()):
    v = v.reshape(nc, -1)
    for c in range(nc):
        ax.plot(v[c], lw=0.3, alpha=0.8, color=OK[c])
    ax.set_title(k); ax.set_xlabel("Retained draw")
fig.tight_layout(); save(fig, "fig_traces")

# 5-6. coverage and PIT -----------------------------------------------------------
tab = pd.read_csv(C.TABLES / "density_test.csv", index_col=0)
show = ["Historical, Gaussian", "GARCH(1,1)-N", "GARCH(1,1)-t", "EGARCH(1,1)-t, re-estimated", "HB, EGARCH-t scale"]
lab = {"HB, EGARCH-t scale": "Hierarchical Bayes (proposed)"}
fig, ax = plt.subplots(figsize=(4.2, 3.4))
nom = np.array([50, 80, 90, 95])
ax.plot([45, 97], [45, 97], color="0.5", lw=0.8, ls="--")
ax.text(70, 66, "perfect calibration", rotation=37, fontsize=7, color="0.4")
for i, m in enumerate(show):
    ax.plot(nom, 100 * tab.loc[m, ["cov50", "cov80", "cov90", "cov95"]].to_numpy(float), marker="o", ms=3,
            lw=1.0, color=OK[i], label=lab.get(m, m))
ax.set_xlabel("Nominal level (%)"); ax.set_ylabel("Empirical coverage (%)")
ax.legend(fontsize=7)
save(fig, "fig_coverage")

hb = pd.read_parquet(C.PROC / "pred_hb_main.parquet"); hb = hb[hb.split == "test"]
te = df[df.split == "test"]
gp = pd.read_csv(C.TABLES / "garch11t_parameters.csv").set_index("ticker")["nu"]
nu_t = te.Ticker.map(gp).to_numpy()
pits = {
    "Historical, Gaussian": pitf(te.target_ret, te.Ticker.map(df[df.split == "train"].groupby("Ticker").target_ret.mean()),
                                 te.Ticker.map(df[df.split == "train"].groupby("Ticker").target_ret.std()), np.inf),
    "GARCH(1,1)-t": pitf(te.target_ret, 0, te["GARCH(1,1)-t"] * np.sqrt((nu_t - 2) / nu_t), nu_t),
    "Hierarchical Bayes (proposed)": pitf(hb.target_ret, hb.mu, hb.scale_uncal, hb.df.iloc[0]),
}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, (k, u) in zip(axes, pits.items()):
    ax.hist(u, bins=20, range=(0, 1), density=True, color=OK[0], alpha=0.8, edgecolor="white")
    ax.axhline(1, color="k", lw=0.8, ls="--"); ax.set_title(k, fontsize=8.5); ax.set_xlabel("PIT value")
axes[0].set_ylabel("Density")
save(fig, "fig_pit")

# 7. decomposition ------------------------------------------------------------------
lad = pd.read_csv(C.TABLES / "decomposition_ladder.csv")
sh = pd.read_csv(C.TABLES / "decomposition_shapley.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
levels = [lad.level_after[0] - lad.gain[0]] + list(lad.level_after)
names = ["Null:\nzero mean,\nconst. var.", "+ EGARCH-t\nvariance", "+ Student-t\nshape", "+ validation\ncalibration", "+ HB\nmean"]
axes[0].plot(range(5), levels, marker="o", color=OK[0])
for i, v in enumerate(levels):
    axes[0].text(i + 0.12, v - 0.016, f"{v:.3f}", ha="left", fontsize=7)
axes[0].set_xticks(range(5)); axes[0].set_xticklabels(names, fontsize=7)
axes[0].set_ylabel("Mean log score (nats)"); axes[0].set_title("Sequential build-up, test block")
short = ["Variance", "t shape", "Calibration", "Mean"]
axes[1].barh(short[::-1], sh.shapley_gain[::-1], color=[OK[i] for i in (3, 2, 1, 0)])
for i, (g, s) in enumerate(zip(sh.shapley_gain[::-1], sh.shapley_share[::-1])):
    axes[1].text(g + 0.002, i, f"{g:.3f} ({100*s:.0f}%)", va="center", fontsize=7)
axes[1].set_xlabel("Shapley gain (nats)"); axes[1].set_title("Order-free attribution")
axes[1].set_xlim(0, 0.21)
fig.tight_layout(); save(fig, "fig_decomposition")

# 8. shrinkage -------------------------------------------------------------------------
hs = pd.read_csv(C.TABLES / "horseshoe_main.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.barh(hs.feature, hs.weight_1_minus_kappa, color=[OK[3] if e else OK[0] for e in hs.excludes_zero])
ax.set_xlabel(r"Horseshoe weight $1-\bar\kappa_j$"); ax.set_xlim(0, 1)
ax.set_title("Which predictors survive shrinkage")
save(fig, "fig_shrinkage")

# 9. drift -------------------------------------------------------------------------------
dr = pd.read_csv(C.TABLES / "drift_audit.csv", index_col=0).sort_values("test_mean_z")
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.barh(dr.index, dr.test_mean_z, color=[OK[3] if f.endswith(("SP500_lag1", "DFF_lag1", "DGS10_lag1")) else OK[0] for f in dr.index])
ax.axvline(3, color="0.4", ls="--", lw=0.8); ax.text(3.1, 0.2, "3 training SDs", fontsize=7)
ax.set_xlabel("Test-block mean, in training standard deviations")
ax.set_title("Predictor drift: levels (red) versus the declared set")
save(fig, "fig_drift")
print("figures written")
